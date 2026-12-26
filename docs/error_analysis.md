# Error analysis

Date: 2026-12-21 (revised 2026-12-26). The data lives in `results/error_analysis_manual.csv` (30 manually
labelled samples, `error_type` + `note` columns), `results/error_analysis_pool_bm25.csv` (pool of 40
failures@20 of `bm25_bi_tuned`) and `results/error_analysis_pool_hybrid.csv` (the 9 failures@20 of
`hybrid_bm25tuned_bkaiseg`).

## 1. Sampling

| Source | Pool | Errors sampled | How |
|---|---|---|---|
| `bm25_bi_tuned` (BM25 syllables + bigram, k1=0.5, b=0.75) | 55/788 queries with gold outside top-20 (**7.0%**) | 3 (gold rank 50, >20, >20) | The first 3 failures@20 inspected when surveying the pool |
| `hybrid_bm25tuned_bkaiseg` (best) | 9/788 queries with gold outside top-20 (**1.1%**) | 9 (all; gold rank 24, 26, 36, 52 and 5 beyond the stored top-100) | Every failure@20 case |
| `hybrid_bm25tuned_bkaiseg` | gold at rank 4–17 | 10 | Ad-hoc random draw (seed 42) made during the working session, after dropping the first 8 rank-1 cases. This is **not** what `scripts/error_analysis.py` implements (see section 5) |
| `hybrid_bm25tuned_bkaiseg` | gold at rank 1 | 8 | The first 8 rank-1 cases (the "success" control) |

Total: **30 samples** (22 wrong / near-miss + 8 rank-1 successes). Labelling was done by one labeller:
the **AI assistant in this working session**, by reading the query, the gold title + text and the
top-1/top-3 titles. There was no human labeller, no legal-domain reviewer and no inter-annotator
agreement, so the labels are subjective and the sample is small. One of the 30 queries is among the 24
query_ids shared between train and test (see `DATA_LICENSES.md`).

Baseline numbers for reading the table: `bm25_bi_tuned` Recall@10 0.9004 / Recall@20 0.9289;
`hybrid_bm25tuned_bkaiseg` Recall@10 0.9784 / Recall@20 0.9873 / nDCG@10 0.8757.

## 2. Taxonomy of the 22 wrong / near-miss cases

| Error group (`error_type`) | Cases | Description |
|---|---|---|
| Gold is a generic article whose title lacks the keywords (`generic_definition_article` 5, `generic_article_title` 2, `generic_procedure_article` 1) | 8 | The gold is "Điều 3/4. Giải thích từ ngữ", an untitled "Điều 2.", or "Điều 4. Hồ sơ, trình tự, thủ tục thực hiện". The system returns the article with the right keyword in its title (e.g. "Điều 109. Ban đại diện quỹ đại chúng") instead of the article holding the definition. |
| Near-duplicate articles across documents / adjacent articles (`near_duplicate_article`) | 5 | Same topic, same phrasing, different document or article: "Điều 5. Nguồn kinh phí thực hiện quyết định" vs "Điều 2. Nguồn kinh phí thực hiện Chương trình"; "Điều 5. Các loại báo cáo" vs "Điều 6. Nội dung của báo cáo…"; penalties for the toll operator (Điều 15) vs penalties for the driver (Điều 5). |
| Paraphrase / vocabulary mismatch (`paraphrase_mismatch`) | 4 | 3 of 4 are pure BM25 (everyday queries like "Ở tù thì có được đá bóng không?", "gà, vịt đi lạc", "giữ bằng lái khi đã nộp phạt"); 1 is hybrid ("vé dự thưởng" vs "chương trình khuyến mại mang tính may rủi"). All three BM25 cases are fixed by the hybrid, which puts the gold in the top 10 (ranks 10, 10, 2). |
| The answer sits in a different article than the one literally asked about (4 labels: `gold_in_amendment_reference`, `answer_hidden_in_definition`, `answer_in_effective_date_article`, `answer_in_implementation_article`) | 4 | The question asks about X, but the answer is in the effective-date article, the implementation article, the definition article, or an amendment article that cross-references another ("Điều 12 sửa đổi…"). |
| Multi-step legal reasoning (`legal_reasoning`) | 1 | "Công ty làm HĐ mua xe và cho thuê lại nhằm cho vay với lãi cao có vi phạm?" -> gold is "Điều 124. Giao dịch dân sự vô hiệu do giả tạo"; the system returns articles on financial leasing / debt instruments. |

Total: 8 + 5 + 4 + 4 + 1 = 22.

## 3. Representative examples (from `results/error_analysis_manual.csv`)

| Query | Gold | System top-1 | Label |
|---|---|---|---|
| "Khái niệm quỹ đại chúng" | Điều 4. Giải thích từ ngữ | Điều 109. Ban đại diện quỹ đại chúng | `generic_definition_article` |
| "Mục đích của việc đánh giá, xếp loại thể lực học sinh, sinh viên…" | Điều 2. (no title) | Điều 3. | `generic_article_title` |
| "Mức phạt khi không thực hiện đúng quy trình để số lượng xe ô tô xếp hàng chờ lớn hơn 150 xe…" | Điều 15. Xử phạt… kết cấu hạ tầng giao thông | Điều 23. Xử phạt người điều khiển xe ô tô chở hành khách… | `near_duplicate_article` |
| "Ngày buộc dùng hóa đơn điện tử được quy định như thế nào?" | Điều 35. Hiệu lực thi hành | Điều 4. Thời điểm lập hóa đơn điện tử | `answer_in_effective_date_article` |
| "Người cao tuổi có được bổ nhiệm Thừa phát lại hay không?" | Điều 2. Người cao tuổi (definition, >= 60 years old) | Điều 14. Bổ nhiệm lại Thừa phát lại | `answer_hidden_in_definition` |
| "Ở tù thì có được đá bóng không?" (pure BM25) | Điều 50. Chế độ hoạt động thể dục, thể thao… của phạm nhân | Điều 3. Cơ sở vật chất… sân tập Golf | `paraphrase_mismatch` |

## 4. Observations and next steps (not done in this project)

1. **The biggest limitation is the gold data structure, not the retrieval algorithm.** Most remaining
   errors of the best system are "gold is a generic article" or "near-duplicate articles": the gold
   title does not contain the query keywords (the definition lives under "Giải thích từ ngữ"), or
   several articles are near-identical. With 1 binary gold per query, two near-duplicate articles are
   scored 0/1 even though their content is almost equivalent — so this analysis may *understate* the
   real quality of the system. Confirming this needs a legal-domain reviewer to re-read the near-miss cases.
2. **Everyday abbreviations** (MSLD, "HĐ" = contract) still cause errors; the current
   `LEGAL_ABBREVIATIONS` dictionary does not cover them, and expanding the dictionary did not improve
   BM25 on test (0.7089 -> 0.7074).
3. **Reasoning questions** ("có được… không?", "có vi phạm không?") need a reading-comprehension
   step beyond pure retrieval. A cross-encoder reranker (e.g. `AITeamVN/Vietnamese_Reranker`, publicly
   available on Hugging Face) is the logical next step but has not been run in this project.
4. **Quantifying the headroom:** the 9 failure@20 cases of the hybrid out of 788 queries (1.1%) are
   the upper bound of gains from fixing only the ranking without changing the labels; most of the
   remaining upside sits in the near-miss cases (gold at ranks 2–10), i.e. a reranking / list
   pruning problem rather than a recall problem.
5. **Verbatim duplicate passages inflate the miss count.** Checked on 2026-12-26 with an ad-hoc script
   (not committed): 1,429 corpus passages belong to a group with identical title + text. The gold of
   24 test queries is in such a group, and for **17** of them the hybrid's top-1 has a different
   `corpus_id` than the gold but is an exact copy of it, so it is scored as a miss at rank 1. Recall@1
   is therefore understated by up to 17/788 ≈ 2.2 points. This is one concrete instance of the
   "1 binary gold per query" problem in point 1, and it was not corrected for in any reported metric.

## 5. Reproduction

```powershell
uv run python scripts/error_analysis.py --run hybrid_bm25tuned_bkaiseg --out results/err_pool.csv --n-fail 9 --n-near 2 --n-success 8
uv run python scripts/error_analysis.py --run bm25_bi_tuned --out results/err_pool_bm25.csv --n-fail 40
```

These commands rebuild **a similar stratified pool, not the identical 30 rows**. The script defines a
near-miss as gold at rank 11–20 (`--n-near`), while the labelled sample contains 10 near-misses at rank
4–17 drawn ad hoc (section 1). It also needs `results/runs/*.jsonl`, which are git-ignored and must be
regenerated first (see the README). `results/error_analysis_manual.csv` is the record of the 30 labelled
samples, with `query_id` and the `gold_rank` computed from the named run (re-checked against the run
files on 2026-12-26: 30/30 consistent).
