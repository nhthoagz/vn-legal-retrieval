# Data, model licences and citations

Last checked: **2026-12-21** (Vietnam time). Everything below comes from the official pages
(Hugging Face API / dataset card / model card) at the time of checking; licences can change.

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
| Paper / description | The dataset card links to MTEB (https://github.com/embeddings-benchmark/mteb); write-ups on Zalo AI Legal Text Retrieval: arXiv:2210.07316 (VLSP/Zalo shared task) and arXiv:2502.13595 (noted during scoping — **not re-read in full during this session**) |

**Honest licence note:** the mirror says MIT, but the data originates from the Zalo AI Challenge.
For commercial use, check the original competition rules / contact the authors yourself.
This project is for learning and research only and does not redistribute the data (the data is not
committed to git; it is downloaded with `python -m vnlegal.cli download`).

**Train/test overlap note:** 24 `query_id`s appear in both `qrels/train.jsonl` and `qrels/test.jsonl`.
Every BM25 tuning step and any fine-tuning excludes those 24 queries from the training set.

## 2. Candidate embedding models

| Model | Link | Licence (per HF API, 2026-12-21) | Architecture | Notes |
|---|---|---|---|---|
| BKAI Vietnamese bi-encoder | https://huggingface.co/bkai-foundation-models/vietnamese-bi-encoder | apache-2.0 | RoBERTa-base (PhoBERT-base-v2), 768-d, 12 layers, max_position_embeddings 258 | Model card requires PhoBERT-style pre-word-segmented input (e.g. `vui_tính`); trained with MNRL on MS MARCO + translated SQuAD v2 + 80% of the Zalo 2021 train split. The card reports Acc@1 73.28 / Acc@10 93.59 / MRR@10 80.73 on the held-out 20% of train. This project runs it both ways: unsegmented and pyvi-segmented |
| AITeamVN Vietnamese_Embedding | https://huggingface.co/AITeamVN/Vietnamese_Embedding | apache-2.0 | BGE-M3 fine-tune, 1024-d, max 2048 tokens | The model card reports Acc@10 0.9568 / MRR@10 0.8181 on the Legal Zalo 2021 train set (the authors say the model was not trained on it) |
| keepitreal/vietnamese-sbert | https://huggingface.co/keepitreal/vietnamese-sbert | **not stated in API/card** | SBERT | Not used because the licence is unclear |
| GreenNode-Embedding-Large-VN-V1 | https://huggingface.co/GreenNode/GreenNode-Embedding-Large-VN-V1 | cc-by-4.0 | sentence-transformers | Backup candidate, not run |

**Contamination risk to state plainly:** both AITeamVN and BKAI were evaluated/reported on
"Legal Zalo 2021" data — which may share a source with this dataset. Dense scores on the test split
should therefore be read as "how a pretrained model performs on Zalo legal data", not as proof that
the model never saw the test set.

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

```bibtex
@misc{greenode_zalo_legal_retrieval,
  title  = {Zalo AI Legal Text Retrieval (ZacLegalTextRetrieval)},
  author = {GreenNode and Zalo AI Challenge},
  howpublished = {\url{https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn}}
}
```
