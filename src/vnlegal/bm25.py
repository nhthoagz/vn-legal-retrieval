"""BM25Okapi on a sparse (scipy) matrix — lighter on memory than rank_bm25 for 61k documents.

Formula (equivalent to rank_bm25's BM25Okapi, with the non-negative Lucene idf variant):

    idf(t)   = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    w(d, t)  = idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
    score(d, q) = sum_{t in q} w(d, t)      (each query token counted once)
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75, min_df: int = 1) -> None:
        self.k1 = k1
        self.b = b
        self.min_df = min_df
        self.vocab_: dict[str, int] = {}
        self.weights_: sp.csr_matrix | None = None
        self.n_docs_: int = 0

    def fit(self, tokenized_docs: Sequence[Sequence[str]]) -> BM25Index:
        vec = CountVectorizer(analyzer=lambda toks: toks, min_df=self.min_df, dtype=np.float32)
        counts = vec.fit_transform(tokenized_docs).tocsr().astype(np.float32)
        self.vocab_ = vec.vocabulary_
        self.n_docs_ = counts.shape[0]
        df = np.asarray((counts > 0).sum(axis=0)).ravel().astype(np.float64)
        idf = np.log(1.0 + (self.n_docs_ - df + 0.5) / (df + 0.5))
        dl = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
        avgdl = float(dl.mean()) if dl.size else 1.0
        rows = np.repeat(np.arange(self.n_docs_), np.diff(counts.indptr))
        tf = counts.data.astype(np.float64)
        denom = tf + self.k1 * (1.0 - self.b + self.b * dl[rows] / max(avgdl, 1e-9))
        self.weights_ = counts.copy()
        self.weights_.data = (tf * (self.k1 + 1.0) / denom * idf[counts.indices]).astype(np.float32)
        return self

    def scores(self, query_tokens: Sequence[str]) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("BM25Index is not fitted yet")
        # dense query vector: each distinct token gets weight 1; csr @ dense is faster
        q = np.zeros(self.weights_.shape[1], dtype=np.float32)
        cols = [self.vocab_[t] for t in set(query_tokens) if t in self.vocab_]
        if not cols:
            return np.zeros(self.n_docs_, dtype=np.float64)
        q[cols] = 1.0
        return (self.weights_ @ q).astype(np.float64)

    def search(self, query_tokens: Sequence[str], k: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Return (doc_indices, scores) of the k highest-scoring documents, scores descending."""
        s = self.scores(query_tokens)
        k = min(k, s.size)
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top], kind="stable")]
        return top, s[top]

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        sp.save_npz(directory / "bm25_weights.npz", self.weights_)
        meta = {"k1": self.k1, "b": self.b, "n_docs": self.n_docs_, "vocab": self.vocab_}
        (directory / "bm25_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> BM25Index:
        directory = Path(directory)
        meta = json.loads((directory / "bm25_meta.json").read_text(encoding="utf-8"))
        idx = cls(k1=meta["k1"], b=meta["b"])
        idx.vocab_ = meta["vocab"]
        idx.n_docs_ = meta["n_docs"]
        idx.weights_ = sp.load_npz(directory / "bm25_weights.npz").tocsr()
        return idx
