# Data, model licences and citations

Last checked: **2026-12-21** (Vietnam time); the arXiv references, the dataset card and the two model
cards were re-read on **2026-12-26**. Everything below comes from the official pages (Hugging Face API /
dataset card / model card) at the time of checking; licences can change.

## 1. Dataset: Zalo AI Legal Text Retrieval (GreenNode mirror)

| Item | Info |
|---|---|
| Name | `GreenNode/zalo-ai-legal-text-retrieval-vn` |
| Link | https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn |
| Licence per dataset card | MIT (`license: mit` in the card YAML) |
| Origin | Zalo AI Challenge — Legal Text Retrieval (https://challenge.zalo.ai/) |
| Size | `corpus.jsonl`: 61,425 passages (~113 MB of text); `queries/test-*.parquet`: 818 rows = 788 distinct query_ids (30 exact duplicate rows); `qrels/test.jsonl`: 793 pairs; `qrels/train.jsonl`: 2,505 pairs / 2,432 queries |
| Labels | Binary qrels (score = 1.0), 1 gold per query (5 test queries have 2 gold passages) |
| Last modified on HF | 2026-01-08 (per API `lastModified`) |
| Format | JSONL + parquet; MTEB task `ZacLegalTextRetrieval` |
| Papers / references | The dataset card describes the data as part of MTEB (https://github.com/embeddings-benchmark/mteb) and carries the tag `arxiv:2502.13595`. That is the **MMTEB** paper (the multilingual extension of MTEB); arXiv:2210.07316 is the original **MTEB** paper. Neither abstract page mentions Zalo or a Zalo/VLSP shared task, so they are references for the benchmark suite, **not** a write-up of the Zalo legal retrieval task. No paper describing the Zalo task itself was verified here; the primary source is the Zalo AI Challenge page above. |

**Honest licence note:** the mirror says MIT, but the data originates from the Zalo AI Challenge.
For commercial use, check the original competition rules / contact the authors yourself.
This project is for learning and research only and does not redistribute the data (the data is not
committed to git; it is downloaded with `python -m vnlegal.cli download`).

**Train/test overlap note:** 24 `query_id`s appear in both `qrels/train.jsonl` and `qrels/test.jsonl`.
In the dataset's query table each of these ids maps to a single query text, so the same question is
present in train and test, but with **different** gold passages (no shared gold in any of the 24 cases).
BM25 tuning uses only the train queries without these 24 (2,408 of 2,432). The 24 stay in the test
evaluation. They are harder than average (best hybrid: hit@1 0.375 on these 24 vs 0.774 on the other
764 test queries), so keeping them does not inflate the headline numbers. It does mean that a model
trained on the Zalo train split has seen the query text of these 24 paired with a different gold.

## 2. Candidate embedding models

| Model | Link | Licence (per HF API, 2026-12-21) | Architecture | Notes |
|---|---|---|---|---|
| BKAI Vietnamese bi-encoder | https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder | apache-2.0 | RoBERTa-base (PhoBERT-base-v2), 768-d, 12 layers, max_position_embeddings 258 | Model card requires PhoBERT-style pre-word-segmented input (e.g. `vui_tính`); trained with MNRL on MS MARCO + translated SQuAD v2 + 80% of the Zalo 2021 train split (the card does not say how the 80% was selected). The card reports Acc@1 73.28 / Acc@10 93.59 / MRR@10 80.73 on the held-out 20% of train. This project runs it both ways: unsegmented and pyvi-segmented |
| AITeamVN Vietnamese_Embedding | https://huggingface.co/AITeamVN/Vietnamese_Embedding | apache-2.0 | BGE-M3 fine-tune, 1024-d, max 2048 tokens | The model card reports Acc@10 0.9568 / MRR@10 0.8181 on the entire Legal Zalo 2021 train set (the authors say the model was not trained on it); in the same table BKAI scores MRR@10 0.7951. This project ran it only at `max_length=256` |
| keepitreal/vietnamese-sbert | https://huggingface.co/keepitreal/vietnamese-sbert | **not stated in API/card** | SBERT | Not used because the licence is unclear |
| GreenNode-Embedding-Large-VN-V1 | https://huggingface.co/GreenNode/GreenNode-Embedding-Large-VN-V1 | cc-by-4.0 | sentence-transformers | Backup candidate, not run |

**Contamination risk to state plainly:** BKAI was trained on 80% of the Zalo 2021 train split, and it
is not possible to tell from its card whether the test queries of this mirror fall inside that 80%
(the test split of this mirror may itself be drawn from the original Zalo train data). AITeamVN says it
was not trained on Zalo legal data, but that claim is the authors' own. Dense scores on the test split
should therefore be read as "how a pretrained model performs on Zalo legal data", not as proof that
the model never saw the test set. Because BKAI is the stronger-looking candidate **and** the one with
known Zalo training data, differences between BKAI and AITeamVN are not a clean model comparison.
The two cards also rank them the opposite way (AITeamVN above BKAI), so the order measured here is
not explained by model quality alone; sequence length (256 vs 2048) and word segmentation are two
confounders that were not isolated.

## 3. Libraries

| Library | Licence |
|---|---|
| numpy, pandas, scipy, scikit-learn, pyarrow | BSD-3-Clause |
| huggingface-hub | Apache-2.0 |
| rank-bm25 (declared in pyproject; the project's BM25 is hand-written on scipy) | Apache-2.0 |
| sentence-transformers | Apache-2.0 |
| PyTorch | BSD-3-Clause |
| pyvi (Vietnamese word segmentation, used for BKAI) | MIT |
| streamlit (demo) | Apache-2.0 |

## 4. Citation

No official citation for this dataset was found. If you use it, cite the dataset page and the Zalo AI
Challenge, and check with the original organisers how they want it cited:

```bibtex
@misc{zalo_legal_text_retrieval_greennode_mirror,
  title        = {Zalo AI Legal Text Retrieval (ZacLegalTextRetrieval), GreenNode mirror},
  howpublished = {\url{https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn}},
  note         = {Original source: Zalo AI Challenge, \url{https://challenge.zalo.ai/}. No official citation located; author field intentionally omitted.}
}
```

The MTEB / MMTEB papers (arXiv:2210.07316, arXiv:2502.13595) are the right references if you cite the
benchmark suite that packages this task, not the Zalo task itself.
