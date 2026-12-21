"""Error analysis: sample queries by stratum (failure / near-miss / success) for manual
labelling into results/error_analysis_manual.csv.

Usage:
    python scripts/error_analysis.py --run hybrid_bm25tuned_bkaiseg --out results/err_pool.csv \
        --n-fail 9 --n-near 10 --n-success 8
After inspecting each query yourself, fill in the `error_type` and `note` columns of the CSV.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vnlegal.data import load_corpus, load_test_queries  # noqa: E402
from vnlegal.evaluate import load_run, load_test_qrels  # noqa: E402


def gold_rank(qid: str, run: dict[str, list[str]], gold: set[str], depth: int = 20) -> int | None:
    for r, doc in enumerate(run.get(qid, [])[:depth], start=1):
        if doc in gold:
            return r
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-fail", type=int, default=40, help="gold not in top-20")
    ap.add_argument("--n-near", type=int, default=0, help="gold at rank 11-20 (near-miss)")
    ap.add_argument("--n-success", type=int, default=0, help="gold at rank 1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    run = load_run(Path("results/runs") / f"{args.run}.jsonl")
    qrels = load_test_qrels()
    queries = load_test_queries().drop_duplicates("query_id").set_index("query_id").text.to_dict()
    corpus = load_corpus().set_index("corpus_id")

    ranks = {qid: gold_rank(qid, run, gold) for qid, gold in qrels.items()}
    failures = sorted(q for q, r in ranks.items() if r is None)
    near = sorted(q for q, r in ranks.items() if r is not None and 11 <= r <= 20)
    top1 = sorted(q for q, r in ranks.items() if r == 1)

    rng = random.Random(args.seed)
    chosen: list[tuple[str, int | None]] = []
    for pool, n in ((near, args.n_near), (failures, args.n_fail), (top1, args.n_success)):
        picked = pool if len(pool) <= n else rng.sample(pool, n)
        chosen.extend((q, ranks[q]) for q in sorted(picked))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "query_id",
                "query",
                "gold_rank",
                "gold_titles",
                "top1_title",
                "gold_text",
                "top1_text",
                "error_type",
                "note",
            ]
        )
        for qid, rank in chosen:
            gold = qrels[qid]
            gold_ids = [g for g in sorted(gold) if g in corpus.index]
            gold_titles = " || ".join(str(corpus.loc[g].title) for g in gold_ids)
            gold_text = " || ".join(
                " ".join(str(corpus.loc[g].text).split())[:300] for g in gold_ids
            )
            top1 = run[qid][0] if run.get(qid) else ""
            row_c = corpus.loc[top1] if top1 in corpus.index else None
            w.writerow(
                [
                    qid,
                    queries.get(qid, ""),
                    rank if rank is not None else ">20",
                    gold_titles,
                    row_c.title if row_c is not None else "",
                    gold_text,
                    (" ".join(str(row_c.text).split())[:300] if row_c is not None else ""),
                    "",
                    "",
                ]
            )
    n_q = len(qrels)
    print(
        f"failures@20: {len(failures)}/{n_q} ({len(failures) / n_q:.1%}); "
        f"near-miss (11-20): {len(near)}; success@1: {len(top1)}; "
        f"wrote {len(chosen)} rows -> {out}"
    )


if __name__ == "__main__":
    main()
