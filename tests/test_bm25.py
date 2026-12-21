import math

import numpy as np
import pytest

from vnlegal.bm25 import BM25Index


def test_bm25_score_matches_hand_computation():
    # 3 docs; "hợp đồng" appears only in d1 -> high idf; "lao" is in d1 and d2
    docs = [
        ["hợp", "đồng", "lao", "động"],
        ["lao", "động", "nghỉ", "phép"],
        ["thuế", "thu", "nhập"],
    ]
    idx = BM25Index(k1=1.5, b=0.75).fit(docs)
    n = 3
    avgdl = 11 / 3  # 4 + 4 + 3 token

    def idf(df):
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def w(tf, df, dl):
        return idf(df) * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * dl / avgdl))

    got = idx.scores(["hợp", "lao"])
    expected_d0 = w(1, 1, 4) + w(1, 2, 4)
    expected_d1 = 0 + w(1, 2, 4)
    expected_d2 = 0.0
    assert got[0] == pytest.approx(expected_d0, rel=1e-5)
    assert got[1] == pytest.approx(expected_d1, rel=1e-5)
    assert got[2] == pytest.approx(expected_d2)


def test_bm25_search_ranks_relevant_doc_first_and_ignores_oov():
    docs = [["luật", "đất", "đai"], ["luật", "lao", "động"], ["bảo", "hiểm", "y", "tế"]]
    idx = BM25Index().fit(docs)
    ids, scores = idx.search(["bảo", "hiểm", "khôngcótừnày"], k=2)
    assert ids[0] == 2
    assert scores[0] > scores[1] >= 0
    ids_empty, _ = idx.search(["khôngcótừnày"], k=2)
    assert len(ids_empty) == 2  # still returns k results, with score 0


def test_bm25_save_load_roundtrip(tmp_path):
    docs = [["a", "b"], ["b", "c"], ["c", "d"]]
    idx = BM25Index(k1=1.2, b=0.6).fit(docs)
    idx.save(tmp_path / "bm25")
    loaded = BM25Index.load(tmp_path / "bm25")
    assert loaded.k1 == 1.2 and loaded.b == 0.6
    np.testing.assert_allclose(idx.scores(["b"]), loaded.scores(["b"]))
