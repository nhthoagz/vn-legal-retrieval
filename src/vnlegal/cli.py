"""CLI: python -m vnlegal.cli <command> ..."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from vnlegal.bm25 import BM25Index
from vnlegal.data import (
    DEFAULT_RAW_DIR,
    download_raw,
    load_corpus,
    load_qrels,
    load_test_queries,
)
from vnlegal.dense import (
    DenseEncoder,
    doc_text,
    load_or_encode,
    search_dense,
    slugify_model_name,
)
from vnlegal.evaluate import (
    DEFAULT_KS,
    compare_runs,
    evaluate_run,
    load_run,
    load_test_qrels,
    save_result,
    save_run,
)
from vnlegal.fusion import rrf_fuse
from vnlegal.text import expand_abbreviations, tokenize, word_segment

INDEX_DIR = Path("data/index")
RUNS_DIR = Path("results/runs")
METRICS_DIR = Path("results/metrics")


def _prepare(text: str, ngrams: tuple[int, ...], expand: bool) -> str:
    return expand_abbreviations(text) if expand else text


def cmd_download(args: argparse.Namespace) -> None:
    paths = download_raw(Path(args.raw_dir))
    print(json.dumps({k: str(v) for k, v in paths.items()}, ensure_ascii=False, indent=2))


def _build_bm25(
    ngrams: tuple[int, ...], k1: float, b: float, expand: bool, min_df: int = 1
) -> tuple[BM25Index, list[str]]:
    corpus = load_corpus()
    corpus_ids = corpus.corpus_id.tolist()
    texts = [doc_text(t, x) for t, x in zip(corpus.title, corpus.text, strict=True)]
    docs_tokens = [tokenize(_prepare(t, ngrams, expand), ngrams) for t in texts]
    idx = BM25Index(k1=k1, b=b, min_df=min_df).fit(docs_tokens)
    return idx, corpus_ids


def cmd_bm25(args: argparse.Namespace) -> None:
    ngrams = tuple(int(n) for n in args.ngrams.split(","))
    t0 = time.perf_counter()
    idx, corpus_ids = _build_bm25(ngrams, args.k1, args.b, args.expand_abbrev)
    build_s = time.perf_counter() - t0
    index_path = INDEX_DIR / args.name
    idx.save(index_path)

    tq = load_test_queries()
    qrels = load_test_qrels()
    t0 = time.perf_counter()
    run: dict[str, list[str]] = {}
    for qid, text in zip(tq.query_id, tq.text, strict=True):
        top, _ = idx.search(
            tokenize(_prepare(text, ngrams, args.expand_abbrev), ngrams), k=args.depth
        )
        run[qid] = [corpus_ids[i] for i in top]
    search_s = time.perf_counter() - t0

    save_run(run, RUNS_DIR / f"{args.name}.jsonl")
    metrics = evaluate_run(run, qrels, ks=DEFAULT_KS, n_boot=args.n_boot)
    config = {
        "type": "bm25",
        "k1": args.k1,
        "b": args.b,
        "ngrams": list(ngrams),
        "expand_abbrev": args.expand_abbrev,
        "depth": args.depth,
        "build_seconds": round(build_s, 1),
        "search_seconds_818q": round(search_s, 2),
        "ms_per_query": round(1000 * search_s / len(tq), 2),
    }
    save_result(args.name, config, metrics, METRICS_DIR / f"{args.name}.json")
    print(
        args.name,
        json.dumps(metrics["metrics"]["ndcg@10"]),
        f"build {build_s:.1f}s search {search_s:.1f}s",
    )


def cmd_dense(args: argparse.Namespace) -> None:
    corpus = load_corpus()
    tq = load_test_queries().drop_duplicates("query_id")
    qrels = load_test_qrels()
    t0 = time.perf_counter()
    encoder = DenseEncoder(
        args.model,
        device=args.device,
        batch_size=args.batch,
        max_length=args.max_length,
        dtype=args.dtype,
    )
    texts = [doc_text(t, x) for t, x in zip(corpus.title, corpus.text, strict=True)]
    queries = tq.text.tolist()
    if args.segment == "pyvi":
        texts = [word_segment(t) for t in texts]
        queries = [word_segment(t) for t in queries]
    slug = slugify_model_name(args.model)
    seg_tag = "_seg" if args.segment else ""
    emb_path = INDEX_DIR / f"emb_{slug}_len{args.max_length}{seg_tag}.npy"
    doc_emb = load_or_encode(encoder, texts, emb_path)
    t_docs = time.perf_counter() - t0
    t0 = time.perf_counter()
    q_emb = encoder.encode(queries)
    t_q = time.perf_counter() - t0
    t0 = time.perf_counter()
    indices, scores = search_dense(doc_emb, q_emb, k=args.depth)
    t_search = time.perf_counter() - t0
    corpus_ids = corpus.corpus_id.tolist()
    run = {qid: [corpus_ids[i] for i in idx] for qid, idx in zip(tq.query_id, indices, strict=True)}
    save_run(run, RUNS_DIR / f"{args.name}.jsonl")
    metrics = evaluate_run(run, qrels, ks=DEFAULT_KS, n_boot=args.n_boot)
    config = {
        "type": "dense",
        "model": args.model,
        "max_length": args.max_length,
        "segment": args.segment,
        "dtype": args.dtype,
        "dim": encoder.dim,
        "depth": args.depth,
        "device": str(encoder.model.device),
        "seconds_encode_corpus": round(t_docs, 1),
        "seconds_encode_queries": round(t_q, 2),
        "seconds_search_818q": round(t_search, 2),
    }
    save_result(args.name, config, metrics, METRICS_DIR / f"{args.name}.json")
    print(
        args.name,
        json.dumps(metrics["metrics"]["ndcg@10"]),
        f"corpus {t_docs:.1f}s q {t_q:.1f}s search {t_search:.1f}s",
    )


def cmd_fuse(args: argparse.Namespace) -> None:
    runs = [load_run(RUNS_DIR / f"{name}.jsonl") for name in args.runs]
    weights = args.weights or [1.0] * len(runs)
    fused = rrf_fuse(runs, weights=weights, rrf_k=args.rrf_k, depth=args.depth, top_k=args.top_k)
    qrels = load_test_qrels()
    save_run(fused, RUNS_DIR / f"{args.name}.jsonl")
    metrics = evaluate_run(fused, qrels, ks=DEFAULT_KS, n_boot=args.n_boot)
    config = {
        "type": "rrf",
        "runs": args.runs,
        "weights": weights,
        "rrf_k": args.rrf_k,
        "depth": args.depth,
        "top_k": args.top_k,
    }
    save_result(args.name, config, metrics, METRICS_DIR / f"{args.name}.json")
    print(args.name, json.dumps(metrics["metrics"]["ndcg@10"]))


def cmd_compare(args: argparse.Namespace) -> None:
    qrels = load_test_qrels()
    a = load_run(RUNS_DIR / f"{args.a}.jsonl")
    b = load_run(RUNS_DIR / f"{args.b}.jsonl")
    out_path = Path(args.out)
    records = []
    for metric in args.metrics.split(","):
        res = compare_runs(a, b, qrels, metric=metric, n_boot=args.n_boot)
        res["run_a"], res["run_b"] = args.a, args.b
        res["date"] = __import__("datetime").date.today().isoformat()
        records.append(res)
        ci = f"[{res['ci_lo']:+.4f}, {res['ci_hi']:+.4f}]"
        print(
            f"{metric}: {args.a} {res['mean_a']:.4f} vs {args.b} {res['mean_b']:.4f} "
            f"diff {res['mean_diff']:+.4f} CI {ci} p={res['p_value']:.4f}"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cmd_segment(args: argparse.Namespace) -> None:
    """Word-segment the whole corpus + test queries and write to data/processed (for dense BKAI)."""
    from vnlegal.data import load_corpus, load_test_queries

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus()
    with open(out_dir / "corpus_segmented.txt", "w", encoding="utf-8") as f:
        for title, text in zip(corpus.title, corpus.text, strict=True):
            f.write(word_segment(f"{title}. {text}").replace("\n", " ") + "\n")
    tq = load_test_queries().drop_duplicates("query_id")
    with open(out_dir / "queries_test_segmented.txt", "w", encoding="utf-8") as f:
        for qid, text in zip(tq.query_id, tq.text, strict=True):
            f.write(
                json.dumps({"query_id": qid, "text": word_segment(text)}, ensure_ascii=False) + "\n"
            )
    print(f"segmented {len(corpus)} docs + {len(tq)} queries -> {out_dir}")


def cmd_bm25_tune(args: argparse.Namespace) -> None:
    """Grid search k1, b on TRAIN qrels (excluding the 24 test-overlapping queries); never test."""
    from vnlegal.data import load_queries
    from vnlegal.metrics import per_query_scores

    test_ids = set(load_test_queries().query_id)
    train_q = load_queries()
    train_q = train_q[~train_q.query_id.isin(test_ids)]
    train_qrels_df = load_qrels("train")
    train_qrels_df = train_qrels_df[~train_qrels_df.query_id.isin(test_ids)]
    train_qrels: dict[str, set[str]] = {}
    for qid, cid in zip(train_qrels_df.query_id, train_qrels_df.corpus_id, strict=True):
        train_qrels.setdefault(qid, set()).add(cid)
    train_q = train_q[train_q.query_id.isin(train_qrels)]

    ngrams = tuple(int(n) for n in args.ngrams.split(","))
    idx0, corpus_ids = _build_bm25(ngrams, 1.5, 0.75, args.expand_abbrev)
    # reuse the tf matrix (weights_ divided by the k1,b factor) — simply refit from the raw counts
    from sklearn.feature_extraction.text import CountVectorizer

    corpus = load_corpus()
    texts = [doc_text(t, x) for t, x in zip(corpus.title, corpus.text, strict=True)]
    docs_tokens = [tokenize(_prepare(t, ngrams, args.expand_abbrev), ngrams) for t in texts]
    del idx0
    vec = CountVectorizer(analyzer=lambda toks: toks, dtype=np.float32)
    counts = vec.fit_transform(docs_tokens).tocsr()
    vocab = vec.vocabulary_
    n_docs = counts.shape[0]
    df = np.asarray((counts > 0).sum(axis=0)).ravel().astype(np.float64)
    idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
    dl_tok = np.asarray(counts.sum(axis=1)).ravel().astype(np.float64)
    avgdl = float(dl_tok.mean())
    rows = np.repeat(np.arange(n_docs), np.diff(counts.indptr))
    tf = counts.data.astype(np.float64)
    q_tokens = [tokenize(_prepare(t, ngrams, args.expand_abbrev), ngrams) for t in train_q.text]

    results = []
    for k1 in args.k1_grid:
        for b in args.b_grid:
            idx = BM25Index(k1=k1, b=b)
            idx.vocab_, idx.n_docs_ = vocab, n_docs
            w = counts.copy()
            w.data = (
                tf
                * (k1 + 1.0)
                / (tf + k1 * (1.0 - b + b * dl_tok[rows] / avgdl))
                * idf[counts.indices]
            ).astype(np.float32)
            idx.weights_ = w
            run = {}
            for qid, toks in zip(train_q.query_id, q_tokens, strict=True):
                top, _ = idx.search(toks, k=100)
                run[qid] = [corpus_ids[i] for i in top]
            pq = per_query_scores(run, train_qrels, ks=(10,))
            results.append(
                {
                    "k1": k1,
                    "b": b,
                    "ndcg@10": round(float(pq["ndcg@10"].mean()), 4),
                    "mrr@10": round(float(pq["mrr@10"].mean()), 4),
                    "recall@10": round(float(pq["recall@10"].mean()), 4),
                }
            )
            print(results[-1])
    best = max(results, key=lambda r: (r["ndcg@10"], r["mrr@10"]))
    out = Path("results/bm25_tuning_train.json")
    out.write_text(
        json.dumps(
            {
                "n_train_queries": len(train_qrels),
                "ngrams": ngrams,
                "expand_abbrev": args.expand_abbrev,
                "grid": results,
                "best": best,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("BEST", best)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vnlegal")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download", help="Download the raw dataset from Hugging Face")
    d.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    d.set_defaults(func=cmd_download)

    b = sub.add_parser("bm25", help="Build a BM25 index and evaluate on test")
    b.add_argument("--name", default="bm25")
    b.add_argument("--ngrams", default="1,2")
    b.add_argument("--k1", type=float, default=1.5)
    b.add_argument("--b", type=float, default=0.75)
    b.add_argument("--expand-abbrev", action="store_true")
    b.add_argument("--depth", type=int, default=100)
    b.add_argument("--n-boot", type=int, default=1000)
    b.set_defaults(func=cmd_bm25)

    t = sub.add_parser("bm25-tune", help="Grid search k1,b on train qrels")
    t.add_argument("--ngrams", default="1,2")
    t.add_argument("--expand-abbrev", action="store_true")
    # default grid = the exact grid that was run (results/bm25_tuning_train.json), 9 combos
    t.add_argument("--k1-grid", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    t.add_argument("--b-grid", type=float, nargs="+", default=[0.75, 0.85, 0.9])
    t.set_defaults(func=cmd_bm25_tune)

    sg = sub.add_parser("segment", help="Word-segment corpus + test queries with pyvi")
    sg.add_argument("--out", default="data/processed")
    sg.set_defaults(func=cmd_segment)

    dn = sub.add_parser("dense", help="Dense retrieval with sentence-transformers")
    dn.add_argument("--model", required=True)
    dn.add_argument("--name", required=True)
    dn.add_argument("--max-length", type=int, default=256)
    dn.add_argument("--batch", type=int, default=64)
    dn.add_argument("--depth", type=int, default=100)
    dn.add_argument("--device", default=None)
    dn.add_argument("--segment", choices=[None, "pyvi"], default=None)
    dn.add_argument("--dtype", choices=[None, "float16"], default=None)
    dn.add_argument("--n-boot", type=int, default=1000)
    dn.set_defaults(func=cmd_dense)

    f = sub.add_parser("fuse", help="RRF-fuse saved runs")
    f.add_argument("--runs", nargs="+", required=True)
    f.add_argument("--weights", type=float, nargs="+", default=None)
    f.add_argument("--rrf-k", type=int, default=60)
    f.add_argument("--depth", type=int, default=100)
    f.add_argument("--top-k", type=int, default=100)
    f.add_argument("--name", required=True)
    f.add_argument("--n-boot", type=int, default=1000)
    f.set_defaults(func=cmd_fuse)

    c = sub.add_parser("compare", help="Paired bootstrap between two runs")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--metrics", default="ndcg@10,mrr@10,recall@10")
    c.add_argument("--n-boot", type=int, default=1000)
    c.add_argument("--out", default="results/comparisons.jsonl")
    c.set_defaults(func=cmd_compare)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
