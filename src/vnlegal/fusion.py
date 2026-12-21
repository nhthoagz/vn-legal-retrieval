"""Merge ranked lists: Reciprocal Rank Fusion (RRF) and score-based fusion."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

Run = Mapping[str, Sequence[str]]


def rrf_fuse(
    runs: Sequence[Run],
    weights: Sequence[float] | None = None,
    rrf_k: int = 60,
    depth: int = 100,
    top_k: int = 100,
) -> dict[str, list[str]]:
    """RRF: score(d) = sum_i w_i / (rrf_k + rank_i(d)), rank starts at 1."""
    if weights is None:
        weights = [1.0] * len(runs)
    if len(weights) != len(runs):
        raise ValueError("weights must have the same length as runs")
    qids = set().union(*(set(r) for r in runs))
    fused: dict[str, list[str]] = {}
    for qid in qids:
        scores: dict[str, float] = {}
        for run, w in zip(runs, weights, strict=True):
            for rank, doc in enumerate(run.get(qid, [])[:depth], start=1):
                scores[doc] = scores.get(doc, 0.0) + w / (rrf_k + rank)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        fused[qid] = [d for d, _ in ranked]
    return fused


def minmax_fuse(
    run_scores: Sequence[Mapping[str, Sequence[tuple[str, float]]]],
    weights: Sequence[float] | None = None,
    top_k: int = 100,
) -> dict[str, list[str]]:
    """Score-based fusion: min-max normalise each list, then take the weighted sum."""
    if weights is None:
        weights = [1.0] * len(run_scores)
    qids = set().union(*(set(r) for r in run_scores))
    fused: dict[str, list[str]] = {}
    for qid in qids:
        scores: dict[str, float] = {}
        for run, w in zip(run_scores, weights, strict=True):
            items = list(run.get(qid, []))
            if not items:
                continue
            vals = [s for _, s in items]
            lo, hi = min(vals), max(vals)
            span = hi - lo if hi > lo else 1.0
            for doc, s in items:
                scores[doc] = scores.get(doc, 0.0) + w * ((s - lo) / span if hi > lo else 1.0)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        fused[qid] = [d for d, _ in ranked]
    return fused
