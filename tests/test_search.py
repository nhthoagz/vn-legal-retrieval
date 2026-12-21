"""Unit tests for the demo Searcher using a fake BM25 + fake encoder — no real model needed."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import vnlegal.text as vn_text
from vnlegal.dense import slugify_model_name
from vnlegal.search import Searcher, snippet


class FakeEncoder:
    """Fake encoder: always returns a fixed vector and records the input it receives."""

    def __init__(self, vec: list[float]) -> None:
        self.vec = np.asarray([vec], dtype=np.float32)
        self.seen: list[list[str]] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.seen.append(list(texts))
        return self.vec


class FakeBM25:
    """Fake BM25: returns a fixed index order."""

    def __init__(self, order: list[int]) -> None:
        self.order = order

    def search(self, tokens, k: int = 100):
        return np.asarray(self.order[:k]), np.asarray([1.0] * min(k, len(self.order)))


CORPUS = pd.DataFrame(
    {
        "corpus_id": ["c0", "c1", "c2"],
        "title": ["Điều 1. Một", "Điều 2. Hai", "Điều 3. Ba"],
        "text": ["nội dung không", "nội dung hai", "nội dung ba rất dài " * 40],
    }
)
# doc_emb: for query [1, 0] -> dense order 0, 2, 1
DOC_EMB = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7]], dtype=np.float32)


def make_searcher(order, **kwargs) -> tuple[Searcher, FakeEncoder]:
    enc = FakeEncoder([1.0, 0.0])
    s = Searcher(
        bm25_index=FakeBM25(order),
        dense_encoder=enc,
        doc_emb=DOC_EMB,
        corpus=CORPUS,
        **kwargs,
    )
    return s, enc


def test_snippet_short_and_long():
    assert snippet("  a   b  ", max_chars=10) == "a b"
    long = "x" * 50
    out = snippet(long, max_chars=20)
    assert out.endswith("…")
    assert len(out) <= 21


def test_bm25_mode_follows_index_order_and_skips_dense():
    s, enc = make_searcher([2, 1, 0])
    res = s.search("bất kỳ", k=3, mode="bm25")
    assert [r["corpus_id"] for r in res] == ["c2", "c1", "c0"]
    assert [r["bm25_rank"] for r in res] == [1, 2, 3]
    assert all(r["dense_rank"] is None for r in res)
    assert enc.seen == []
    assert res[0]["score"] == pytest.approx(1 / 61, abs=1e-4)


def test_dense_mode_follows_cosine_order():
    s, enc = make_searcher([2, 1, 0])
    res = s.search("bất kỳ", k=3, mode="dense")
    assert [r["corpus_id"] for r in res] == ["c0", "c2", "c1"]
    assert [r["dense_rank"] for r in res] == [1, 2, 3]
    assert all(r["bm25_rank"] is None for r in res)
    assert enc.seen == [["bất kỳ"]]


def test_hybrid_rrf_scores_and_ranks():
    s, _ = make_searcher([2, 1, 0], rrf_k=60)
    res = s.search("q", k=3, mode="hybrid")
    # doc2: bm25 r1 + dense r2 ; doc0: bm25 r3 + dense r1 ; doc1: bm25 r2 + dense r3
    assert [r["corpus_id"] for r in res] == ["c2", "c0", "c1"]
    assert res[0]["score"] == pytest.approx(1 / 61 + 1 / 62, abs=1e-4)
    assert res[1]["score"] == pytest.approx(1 / 63 + 1 / 61, abs=1e-4)
    assert res[2]["score"] == pytest.approx(1 / 62 + 1 / 63, abs=1e-4)
    assert [(r["bm25_rank"], r["dense_rank"]) for r in res] == [(1, 2), (3, 1), (2, 3)]


def test_hybrid_weights_favour_dense():
    s, _ = make_searcher([2, 1, 0], weights=(0.0, 1.0))
    res = s.search("q", k=3, mode="hybrid")
    assert [r["corpus_id"] for r in res] == ["c0", "c2", "c1"]


def test_k_limits_results_and_fields_present():
    s, _ = make_searcher([2, 1, 0])
    res = s.search("q", k=2, mode="hybrid")
    assert len(res) == 2
    assert set(res[0]) == {
        "rank",
        "corpus_id",
        "title",
        "snippet",
        "score",
        "bm25_rank",
        "dense_rank",
    }
    assert res[0]["rank"] == 1 and res[1]["rank"] == 2
    assert len(res[0]["snippet"]) <= 321


def test_segment_pyvi_applies_word_segmentation_to_query(monkeypatch):
    s, enc = make_searcher([2, 1, 0], segment="pyvi")
    monkeypatch.setattr(vn_text, "word_segment", lambda t: "đã_tách " + t)
    s.search("học sinh", k=1, mode="dense")
    assert enc.seen == [["đã_tách học sinh"]]
    s2, enc2 = make_searcher([2, 1, 0])
    s2.search("học sinh", k=1, mode="dense")
    assert enc2.seen == [["học sinh"]]


def test_from_disk_loads_index_and_embeddings(tmp_path, monkeypatch):
    from vnlegal.bm25 import BM25Index

    idx = BM25Index()
    idx.fit([["a", "b"], ["b", "c"], ["c", "d"]])
    idx.save(tmp_path / "tiny")
    model = "Org/Model-X"
    np.save(tmp_path / f"emb_{slugify_model_name(model)}_len128_seg.npy", DOC_EMB)

    created = {}

    class FakeDense(FakeEncoder):
        def __init__(self, model_name, device=None, max_length=None):
            super().__init__([1.0, 0.0])
            created.update(model_name=model_name, device=device, max_length=max_length)

    monkeypatch.setattr("vnlegal.search.DenseEncoder", FakeDense)
    monkeypatch.setattr("vnlegal.search.load_corpus", lambda *a, **k: CORPUS)
    s = Searcher.from_disk(
        bm25_name="tiny",
        index_dir=tmp_path,
        model_name=model,
        max_length=128,
        segment="pyvi",
        device="cpu",
    )
    assert s.segment == "pyvi"
    assert created == {"model_name": model, "device": "cpu", "max_length": 128}
    assert np.allclose(s.doc_emb, DOC_EMB)
    assert s.search("b", k=2, mode="hybrid")
    with pytest.raises(FileNotFoundError):
        Searcher.from_disk(bm25_name="tiny", index_dir=tmp_path, model_name=model, max_length=64)
