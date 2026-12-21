# PLAN — vn-legal-retrieval

Goal: a portfolio-ready Vietnamese legal passage retrieval project where every number can be
regenerated from code and public data, at zero cost.

## Done (2026-12-21)

- [x] Downloaded and audited `GreenNode/zalo-ai-legal-text-retrieval-vn` (MIT per dataset card):
      61,425 passages, 788 test queries with qrels (818 parquet rows, 30 duplicate rows),
      2,432 train queries, 24 `query_id`s overlapping train/test.
- [x] Evaluation pipeline: Recall/Hit/MRR/nDCG/MAP @1,5,10,20 + 95% bootstrap CI (1000 resamples,
      seed 42) + paired bootstrap.
- [x] Hand-written BM25 on scipy: unigram, unigram+bigram, legal abbreviation expansion, k1/b tuned
      on train (24 test-overlapping ids excluded). Best: k1=0.5, b=0.75, nDCG@10 0.7519.
- [x] Dense: `bkai-foundation-models/vietnamese-bi-encoder` (Apache-2.0), with and without pyvi word
      segmentation. Segmentation raises nDCG@10 from 0.6167 to 0.8434 (paired +0.2267, p=0.002).
- [x] Dense: `AITeamVN/Vietnamese_Embedding` (BGE-M3 1024-d, Apache-2.0, max_length 256, no
      segmentation) reaches nDCG@10 0.8002 [0.7760, 0.8232]; encoding 61,425 passages took 3597.5 s
      on an RTX 3050 Ti.
- [x] Hybrid RRF (rrf_k=60, depth=100): tuned BM25 + BKAI segmented reaches nDCG@10 **0.8757**
      [0.8573, 0.8919], Recall@10 0.9784. Hybrid BM25 + AITeamVN: 0.8217. Three-way (adds AITeamVN):
      0.8726 — no gain over two-way (p=0.593).
- [x] Manual error analysis of 30 samples -> [docs/error_analysis.md](docs/error_analysis.md).
- [x] Streamlit demo with 3 modes + headless smoke test.
- [x] 37 unit tests, clean ruff, GitHub Actions CI (`uv sync --frozen`).

## Not done yet

- [ ] RRF weight / rrf_k sweep on **train** (currently defaults 1:1, k=60).
- [ ] Try AITeamVN with `max_length` 512/1024 (currently 256, truncating long articles; re-encoding
      costs ~1–2 h of GPU).
- [ ] Cross-encoder reranker (`AITeamVN/Vietnamese_Reranker` exists on Hugging Face — licence not
      checked and not run yet).
- [ ] Fine-tune an embedding model on train (excluding the 24 test-overlapping ids) — needs hours of
      GPU; not prioritised because the hybrid score is already high and contamination risk remains.
- [ ] Have a legal-domain reviewer re-label the near-miss cases (labels come from a single annotator;
      no inter-annotator agreement).

## Principles

- No fabricated numbers: every figure in the README/docs must have a matching `results/metrics/*.json`.
- Tune/fine-tune on train only, always excluding the 24 `query_id`s that overlap test.
- State the contamination risk whenever reporting dense scores (see [DATA_LICENSES.md](DATA_LICENSES.md)).
