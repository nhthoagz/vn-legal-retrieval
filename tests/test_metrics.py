import math

import numpy as np
import pytest

from vnlegal.metrics import (
    ap_at_k,
    bootstrap_ci,
    mrr_at_k,
    ndcg_at_k,
    paired_bootstrap,
    per_query_scores,
    recall_at_k,
)


def test_single_gold_metrics():
    ranked = ["d1", "d2", "d3"]
    gold = {"d2"}
    assert recall_at_k(ranked, gold, 1) == 0.0
    assert recall_at_k(ranked, gold, 2) == 1.0
    assert mrr_at_k(ranked, gold, 10) == pytest.approx(0.5)
    assert ndcg_at_k(ranked, gold, 10) == pytest.approx(1 / math.log2(3))
    assert ap_at_k(ranked, gold, 10) == pytest.approx(0.5)


def test_multi_gold_metrics_hand_computed():
    ranked = ["d1", "d2", "d3", "d4"]
    gold = {"d2", "d3", "d9"}
    assert recall_at_k(ranked, gold, 3) == pytest.approx(2 / 3)
    dcg = 1 / math.log2(3) + 1 / math.log2(4)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(ranked, gold, 10) == pytest.approx(dcg / idcg)
    # AP: hits at rank 2 and 3; divided by min(|gold|, k) = 3
    assert ap_at_k(ranked, gold, 10) == pytest.approx((1 / 2 + 2 / 3) / 3)


def test_empty_gold_and_missing_run():
    assert recall_at_k(["a"], set(), 5) == 0.0
    scores = per_query_scores({"q1": ["a", "b"]}, {"q1": {"b"}, "q2": {"a"}}, ks=(1,))
    assert set(scores) == {"recall@1", "hit@1", "mrr@1", "ndcg@1", "map@1"}
    assert len(scores["recall@1"]) == 1  # q2 is not in the run, so it is skipped


def test_bootstrap_ci_contains_mean_and_is_reproducible():
    vals = np.array([1.0, 0.0, 0.5, 0.5, 1.0, 0.0, 0.25, 0.75])
    mean, lo, hi = bootstrap_ci(vals, n_boot=500, seed=1)
    assert mean == pytest.approx(vals.mean())
    assert lo <= mean <= hi
    assert (mean, lo, hi) == bootstrap_ci(vals, n_boot=500, seed=1)


def test_paired_bootstrap_detects_clear_difference_and_not_noise():
    a = np.ones(100)
    b = np.zeros(100)
    res = paired_bootstrap(a, b, n_boot=300, seed=0)
    assert res["mean_diff"] == pytest.approx(1.0)
    assert res["p_value"] < 0.01
    same = paired_bootstrap(a, a.copy(), n_boot=300, seed=0)
    assert same["mean_diff"] == 0.0
    assert same["p_value"] == pytest.approx(1.0)


def test_paired_bootstrap_shape_mismatch():
    with pytest.raises(ValueError):
        paired_bootstrap(np.zeros(3), np.zeros(4))
