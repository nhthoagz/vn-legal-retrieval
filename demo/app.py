"""Streamlit demo: search Vietnamese legal texts.

Run: uv run streamlit run demo/app.py
Requires built indexes (see README): data/index/bm25_bi_tuned and the dense embeddings (if any).
"""

from __future__ import annotations

import sys
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import streamlit as st  # noqa: E402

from vnlegal.search import Searcher  # noqa: E402

st.set_page_config(page_title="Vietnamese legal text search", layout="wide")
st.title("Vietnamese Legal Text Search")
st.caption(
    "Retrieves legal passages relevant to a question — returns excerpts and citations only, "
    "it does not generate answers. Data: Zalo AI Legal Text Retrieval (61,425 passages, MIT "
    "licence per the GreenNode dataset card). A study tool, not legal advice."
)

MODES = {
    "BM25 (keyword)": "bm25",
    "Dense (semantic)": "dense",
    "Hybrid (BM25 + Dense, RRF)": "hybrid",
}


# Best configuration measured on test: BM25 (unigram+bigram, tuned) + BKAI bi-encoder
# with pyvi word segmentation, RRF fusion (rrf_k=60, depth=100) -> nDCG@10 0.8757.
@cache
def get_searcher(mode_key: str) -> Searcher:
    return Searcher.from_disk(
        bm25_name="bm25_bi_tuned",
        model_name="bkai-foundation-models/vietnamese-bi-encoder" if mode_key != "bm25" else None,
        max_length=256,
        segment="pyvi",
        device="cpu",
    )


with st.sidebar:
    st.header("Settings")
    mode_label = st.radio("Search mode", list(MODES))
    k = st.slider("Number of results", 1, 20, 10)
    st.markdown(
        "Example questions (Vietnamese):\n\n"
        "- Người lao động nghỉ việc không báo trước bị xử lý thế nào?\n"
        "- Điều kiện hưởng bảo hiểm thất nghiệp là gì?\n"
        "- Thủ tục đăng ký xe máy mới quy định như thế nào?"
    )

query = st.text_input(
    "Legal question (Vietnamese)", placeholder="e.g. điều kiện hưởng bảo hiểm thất nghiệp"
)
if query:
    mode = MODES[mode_label]
    searcher = get_searcher("dense" if mode != "bm25" else "bm25")
    results = searcher.search(query, k=k, mode=mode)
    if not results:
        st.warning("No results found.")
    for r in results:
        st.markdown(
            f"**{r['rank']}. {r['title']}**  \n"
            f"`{r['corpus_id']}` · score {r['score']}"
            + (f" · BM25 rank {r['bm25_rank']}" if r["bm25_rank"] else "")
            + (f" · Dense rank {r['dense_rank']}" if r["dense_rank"] else "")
        )
        st.markdown(r["snippet"])
        st.divider()
