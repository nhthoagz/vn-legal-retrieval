"""Searcher used by the demo: BM25, dense or hybrid (RRF)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from vnlegal.bm25 import BM25Index
from vnlegal.data import load_corpus
from vnlegal.dense import DenseEncoder, doc_text
from vnlegal.fusion import rrf_fuse
from vnlegal.text import expand_abbreviations, tokenize


def snippet(text: str, max_chars: int = 320) -> str:
    text = " ".join(text.split())
    return text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + "…"


class Searcher:
    """Search over the loaded corpus; dense is optional (needs model + embeddings)."""

    def __init__(
        self,
        bm25_index: BM25Index | None = None,
        bm25_ngrams: Sequence[int] = (1, 2),
        expand_abbrev: bool = False,
        dense_encoder: DenseEncoder | None = None,
        doc_emb: np.ndarray | None = None,
        rrf_k: int = 60,
        weights: Sequence[float] = (1.0, 1.0),
        corpus=None,
        segment: str | None = None,
    ) -> None:
        self.corpus = load_corpus() if corpus is None else corpus
        self.corpus_ids = self.corpus.corpus_id.tolist()
        self.titles = self.corpus.title.tolist()
        self.texts = self.corpus.text.tolist()
        self.bm25 = bm25_index
        self.bm25_ngrams = tuple(bm25_ngrams)
        self.expand_abbrev = expand_abbrev
        self.dense_encoder = dense_encoder
        self.doc_emb = doc_emb
        self.rrf_k = rrf_k
        self.weights = list(weights)
        self.segment = segment

    @classmethod
    def from_disk(
        cls,
        bm25_name: str = "bm25_bi_tuned",
        index_dir: Path = Path("data/index"),
        model_name: str | None = None,
        max_length: int = 256,
        segment: str | None = None,
        device: str | None = None,
        expand_abbrev: bool = False,
        weights: Sequence[float] = (1.0, 1.0),
    ) -> Searcher:
        bm25 = BM25Index.load(Path(index_dir) / bm25_name)
        encoder = doc_emb = None
        if model_name:
            from vnlegal.dense import slugify_model_name

            encoder = DenseEncoder(model_name, device=device, max_length=max_length)
            seg_tag = "_seg" if segment else ""
            slug = slugify_model_name(model_name)
            emb_path = Path(index_dir) / f"emb_{slug}_len{max_length}{seg_tag}.npy"
            doc_emb = np.load(emb_path)
        obj = cls(
            bm25_index=bm25,
            expand_abbrev=expand_abbrev,
            dense_encoder=encoder,
            doc_emb=doc_emb,
            weights=weights,
            segment=segment,
        )
        return obj

    def _bm25_ids(self, query: str, depth: int) -> list[int]:
        q = expand_abbreviations(query) if self.expand_abbrev else query
        top, _ = self.bm25.search(tokenize(q, self.bm25_ngrams), k=depth)
        return top.tolist()

    def _dense_ids(self, query: str, depth: int) -> list[int]:
        if self.segment == "pyvi":
            from vnlegal.text import word_segment

            query = word_segment(query)
        qv = self.dense_encoder.encode([query])
        sims = (self.doc_emb @ qv[0]).astype(np.float32)
        k = min(depth, sims.size)
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top], kind="stable")]
        return top.tolist()

    def search(self, query: str, k: int = 10, mode: str = "hybrid", depth: int = 100) -> list[dict]:
        candidates: dict[int, dict] = {}
        if mode in ("bm25", "hybrid") and self.bm25 is not None:
            for r, i in enumerate(self._bm25_ids(query, depth), start=1):
                w0 = self.weights[0] if mode == "hybrid" else 1.0
                meta = candidates.setdefault(i, {"rank": r, "score": w0 / (self.rrf_k + r)})
                meta["bm25_rank"] = r
        if mode in ("dense", "hybrid") and self.doc_emb is not None:
            for r, i in enumerate(self._dense_ids(query, depth), start=1):
                entry = candidates.setdefault(i, {"rank": r, "score": 0.0})
                entry["dense_rank"] = r
                weight = self.weights[1] if mode == "hybrid" else 1.0
                entry["score"] += weight / (self.rrf_k + r)
        ranked = sorted(candidates.items(), key=lambda kv: (-kv[1]["score"], kv[0]))[:k]
        results = []
        for rank, (i, meta) in enumerate(ranked, start=1):
            results.append(
                {
                    "rank": rank,
                    "corpus_id": self.corpus_ids[i],
                    "title": self.titles[i],
                    "snippet": snippet(self.texts[i]),
                    "score": round(meta["score"], 5),
                    "bm25_rank": meta.get("bm25_rank"),
                    "dense_rank": meta.get("dense_rank"),
                }
            )
        return results


__all__ = ["Searcher", "snippet", "doc_text", "rrf_fuse"]
