"""Dense retrieval with sentence-transformers (Vietnamese), brute-force search with numpy.

61,425 documents x 768 dimensions (float32) ~ 188 MB -> fits in RAM, no FAISS needed.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def doc_text(title: str, text: str) -> str:
    """Text fed to the encoder: title + body."""
    title = (title or "").strip()
    text = (text or "").strip()
    if title and text:
        return f"{title}. {text}"
    return title or text


def slugify_model_name(model_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")


class DenseEncoder:
    """SentenceTransformer wrapper: L2-normalises so a dot product equals cosine similarity."""

    def __init__(
        self,
        model_name: str,
        device: str | None = None,
        batch_size: int = 64,
        max_length: int | None = None,
        dtype: str | None = None,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        model_kwargs = {}
        if dtype == "float16":
            model_kwargs["torch_dtype"] = torch.float16
            model_kwargs["attn_implementation"] = "eager"
        self.model = SentenceTransformer(model_name, device=device, model_kwargs=model_kwargs)
        if max_length is not None:
            self.model.max_seq_length = max_length
        self.batch_size = batch_size
        self.dtype = dtype
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(
        self, texts: list[str], batch_size: int | None = None, show_progress: bool = False
    ) -> np.ndarray:
        emb = self.model.encode(
            texts,
            batch_size=batch_size or self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=show_progress,
        )
        return np.asarray(emb, dtype=np.float32)


def search_dense(
    doc_emb: np.ndarray,
    query_emb: np.ndarray,
    k: int = 100,
    query_chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices, scores) of shape (n_queries, k), scores descending."""
    n_q = query_emb.shape[0]
    k = min(k, doc_emb.shape[0])
    all_idx = np.empty((n_q, k), dtype=np.int32)
    all_scores = np.empty((n_q, k), dtype=np.float32)
    for start in range(0, n_q, query_chunk):
        sims = query_emb[start : start + query_chunk] @ doc_emb.T  # (chunk, n_docs)
        part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        rows = np.arange(sims.shape[0])[:, None]
        part_scores = sims[rows, part]
        order = np.argsort(-part_scores, axis=1, kind="stable")
        all_idx[start : start + query_chunk] = part[rows, order]
        all_scores[start : start + query_chunk] = part_scores[rows, order]
    return all_idx, all_scores


def embeddings_to_run(
    query_ids: list[str],
    corpus_ids: list[str],
    indices: np.ndarray,
    scores: np.ndarray,
) -> dict[str, list[str]]:
    run: dict[str, list[str]] = {}
    corpus_ids_arr = np.asarray(corpus_ids, dtype=object)
    for qid, idx, sc in zip(query_ids, indices, scores, strict=True):
        # keep docs with score > -1 (cosine on normalised vectors); still k results for most queries
        run[qid] = [str(c) for c, s in zip(corpus_ids_arr[idx], sc, strict=True) if s > -1.0]
    return run


def load_or_encode(
    encoder: DenseEncoder,
    texts: list[str],
    cache_path: Path | None,
    show_progress: bool = True,
) -> np.ndarray:
    if cache_path is not None and Path(cache_path).exists():
        emb = np.load(cache_path)
        if emb.shape[0] == len(texts):
            return emb
    emb = encoder.encode(texts, show_progress=show_progress)
    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, emb)
    return emb
