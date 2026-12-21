import json

import numpy as np
import pytest

from vnlegal.evaluate import compare_runs, evaluate_run, load_run, save_result, save_run


@pytest.fixture
def tiny():
    qrels = {"q1": {"d1"}, "q2": {"d2", "d3"}, "q3": {"d4"}}
    run_a = {"q1": ["d1", "d2"], "q2": ["d9", "d2", "d3"], "q3": ["d5", "d6"]}
    run_b = {"q1": ["d2", "d1"], "q2": ["d2", "d3"], "q3": ["d4"]}
    return qrels, run_a, run_b


def test_evaluate_run_structure_and_values(tiny):
    qrels, run_a, _ = tiny
    res = evaluate_run(run_a, qrels, ks=(1, 10), n_boot=200)
    assert res["n_queries_scored"] == 3
    assert res["n_test_queries"] == 3
    m = res["metrics"]
    assert m["recall@1"]["mean"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["mrr@10"]["mean"] == pytest.approx((1 + 0.5 + 0) / 3, abs=1e-4)
    assert m["recall@10"]["mean"] == pytest.approx((1 + 1 + 0) / 3, abs=1e-4)
    lo, hi = m["ndcg@10"]["ci95"]
    assert lo <= m["ndcg@10"]["mean"] <= hi


def test_evaluate_run_rejects_missing_queries(tiny):
    qrels, run_a, _ = tiny
    del run_a["q3"]
    with pytest.raises(ValueError):
        evaluate_run(run_a, qrels, ks=(10,), n_boot=10)


def test_compare_runs_reports_improvement(tiny):
    qrels, run_a, run_b = tiny
    res = compare_runs(run_a, run_b, qrels, metric="ndcg@10", n_boot=200)
    q2_ndcg = (1 / np.log2(3) + 1 / np.log2(4)) / (1 + 1 / np.log2(3))
    assert res["mean_a"] == pytest.approx((1 + q2_ndcg + 0) / 3, abs=1e-3)
    assert res["mean_b"] == pytest.approx((1 / np.log2(3) + 1 + 1) / 3, abs=1e-3)
    assert res["mean_diff"] < 0
    assert res["ci_lo"] <= res["mean_diff"] <= res["ci_hi"]


def test_save_and_load_run_roundtrip(tmp_path):
    run = {"q1": ["d1", "d2"], "q2": ["d3"]}
    path = tmp_path / "run.jsonl"
    save_run(run, path)
    assert load_run(path) == run


def test_save_result_roundtrip(tmp_path):
    path = tmp_path / "m.json"
    save_result("x", {"k": 1}, {"ndcg@10": {"mean": 0.5}}, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["name"] == "x" and payload["metrics"]["ndcg@10"]["mean"] == 0.5
    assert "date" in payload
