"""Retrieval metrics and bootstrap.

- recall@k, hit@k, mrr@k, ndcg@k (binary), map@k
- 95% confidence intervals via bootstrap over queries
- Paired bootstrap when comparing two systems on the same query set
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

Run = Mapping[str, Sequence[str]]  # query_id -> ranked list of corpus_ids
Qrels = Mapping[str, set[str]]  # query_id -> set of relevant corpus_ids


def recall_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(ranked[:k]) & gold) / len(gold)


def hit_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    return float(bool(set(ranked[:k]) & gold))


def mrr_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    for i, doc in enumerate(ranked[:k], start=1):
        if doc in gold:
            return 1.0 / i
    return 0.0


def _dcg(rels: Sequence[int]) -> float:
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels))


def ndcg_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    rels = [1 if d in gold else 0 for d in ranked[:k]]
    dcg = _dcg(rels)
    ideal = _dcg([1] * min(len(gold), k))
    return dcg / ideal if ideal > 0 else 0.0


def ap_at_k(ranked: Sequence[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    hits = 0
    total = 0.0
    for i, doc in enumerate(ranked[:k], start=1):
        if doc in gold:
            hits += 1
            total += hits / i
    return total / min(len(gold), k)


METRICS = {
    "recall": recall_at_k,
    "hit": hit_at_k,
    "mrr": mrr_at_k,
    "ndcg": ndcg_at_k,
    "map": ap_at_k,
}


def per_query_scores(
    run: Run, qrels: Qrels, ks: Sequence[int] = (1, 5, 10, 20)
) -> dict[str, np.ndarray]:
    """Return dict metric name (e.g. 'ndcg@10') -> per-query score array (same order as qrels)."""
    qids = [q for q in qrels if q in run]
    out: dict[str, np.ndarray] = {}
    for k in ks:
        for name, fn in METRICS.items():
            out[f"{name}@{k}"] = np.array([fn(run[q], qrels[q], k) for q in qids], dtype=float)
    return out


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(mean, lower bound, upper bound) of the bootstrap mean."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(values.mean()), float(lo), float(hi)


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> dict[str, float]:
    """Compare systems A - B on the same query set (per-query scores).

    Returns mean_diff, ci_lo, ci_hi, p_value (two-sided).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("a and b must have the same number of queries")
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    p_low = (np.sum(boots <= 0) + 1) / (n_boot + 1)
    p_high = (np.sum(boots >= 0) + 1) / (n_boot + 1)
    p = min(1.0, 2 * min(p_low, p_high))
    return {
        "mean_diff": float(diff.mean()),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_value": float(p),
    }
