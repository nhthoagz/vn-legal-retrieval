"""Score a retrieval run on the test split and save the result as JSON.

Protocol:
- Test query set = 818 rows in `queries/test-*.parquet`, but only 788 distinct query_ids
  (30 rows are exact duplicates: same id, same text) -> deduplicated to 788 queries.
- All 788 queries have qrels: 793 relevant pairs (5 queries with 2 gold passages, 447 distinct
  target documents).
- Main metrics are computed over these 788 queries, matching how MTEB / Zalo AI score.
- The train split (qrels/train.jsonl: 2,432 queries, 2,505 pairs) is only used for
  tuning/fine-tuning; 24 query_ids appear in both train and test -> exclude them when
  tuning/fine-tuning.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import numpy as np

from vnlegal.data import DEFAULT_RAW_DIR, load_qrels, load_test_queries
from vnlegal.metrics import bootstrap_ci, paired_bootstrap, per_query_scores

DEFAULT_KS = (1, 5, 10, 20)
MAIN_METRICS = ("ndcg@10", "mrr@10", "recall@1", "recall@5", "recall@10", "recall@20", "map@10")


def load_test_qrels(raw_dir: Path = DEFAULT_RAW_DIR) -> dict[str, set[str]]:
    """Test qrels for the 818 test queries: query_id -> set of relevant corpus_ids."""
    queries = load_test_queries(raw_dir)
    qrels_df = load_qrels("test", raw_dir)
    qrels: dict[str, set[str]] = {q: set() for q in queries.query_id}
    for qid, cid in zip(qrels_df.query_id, qrels_df.corpus_id, strict=True):
        qrels.setdefault(qid, set()).add(cid)
    return qrels


def evaluate_run(
    run: Mapping[str, Sequence[str]],
    qrels: Mapping[str, set[str]],
    ks: Sequence[int] = DEFAULT_KS,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Mean metrics + 95% bootstrap CIs over the queries that have gold passages."""
    scored = {q: g for q, g in qrels.items() if g}
    missing = [q for q in scored if q not in run]
    if missing:
        raise ValueError(
            f"Run is missing {len(missing)}/{len(scored)} queries with qrels, e.g. {missing[:3]}"
        )
    pq = per_query_scores(run, scored, ks)
    summary = {}
    for name, values in pq.items():
        mean, lo, hi = bootstrap_ci(values, n_boot=n_boot, seed=seed)
        summary[name] = {"mean": round(mean, 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return {
        "n_queries_scored": len(scored),
        "n_test_queries": len(qrels),
        "n_test_queries_without_gold": len(qrels) - len(scored),
        "n_boot": n_boot,
        "metrics": summary,
    }


def per_query_table(
    run: Mapping[str, Sequence[str]], qrels: Mapping[str, set[str]]
) -> dict[str, np.ndarray]:
    scored = {q: g for q, g in qrels.items() if g}
    return per_query_scores(run, scored, ks=(10,))


def compare_runs(
    run_a: Mapping[str, Sequence[str]],
    run_b: Mapping[str, Sequence[str]],
    qrels: Mapping[str, set[str]],
    metric: str = "ndcg@10",
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Paired bootstrap for A - B over the same query set."""
    scored = {q: g for q, g in qrels.items() if g}
    pa = per_query_scores(run_a, scored, ks=(10,))[metric]
    pb = per_query_scores(run_b, scored, ks=(10,))[metric]
    res = paired_bootstrap(pa, pb, n_boot=n_boot, seed=seed)
    res["metric"] = metric
    res["mean_a"] = float(pa.mean())
    res["mean_b"] = float(pb.mean())
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}


def save_run(run: Mapping[str, Sequence[str]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for qid, docs in run.items():
            f.write(json.dumps({"query_id": qid, "docs": list(docs)}, ensure_ascii=False) + "\n")


def load_run(path: Path) -> dict[str, list[str]]:
    run: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                run[row["query_id"]] = row["docs"]
    return run


def save_result(
    name: str, config: Mapping, metrics: Mapping, path: Path, extra: Mapping | None = None
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name,
        "date": date.today().isoformat(),
        "config": dict(config),
        "metrics": dict(metrics),
    }
    if extra:
        payload.update(extra)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
