"""Download and load the Zalo AI Legal Text Retrieval dataset (GreenNode mirror on Hugging Face).

Source: https://huggingface.co/datasets/GreenNode/zalo-ai-legal-text-retrieval-vn
Licence per dataset card: MIT. The data is NOT committed to git; download it with this script.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ID = "GreenNode/zalo-ai-legal-text-retrieval-vn"
REPO_TYPE = "dataset"
RAW_FILES = {
    "corpus": "corpus.jsonl",
    "queries": "queries.jsonl",
    "queries_test": "queries/test-00000-of-00001.parquet",
    "qrels_test": "qrels/test.jsonl",
    "qrels_train": "qrels/train.jsonl",
    "readme": "README.md",
}
DEFAULT_RAW_DIR = Path("data/raw")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_raw(raw_dir: Path = DEFAULT_RAW_DIR, repo_id: str = REPO_ID) -> dict[str, Path]:
    """Download the raw files from the HF Hub into raw_dir. Returns dict name -> path."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, remote in RAW_FILES.items():
        local = hf_hub_download(repo_id=repo_id, repo_type=REPO_TYPE, filename=remote)
        dst = raw_dir / Path(remote).name
        if not dst.exists() or dst.stat().st_size != Path(local).stat().st_size:
            dst.write_bytes(Path(local).read_bytes())
        paths[key] = dst
    checksums = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in paths.values()}
    (raw_dir / "checksums.json").write_text(
        json.dumps(checksums, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return paths


def _read_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def load_corpus(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Return a DataFrame with columns: corpus_id, title, text."""
    df = _read_jsonl(Path(raw_dir) / "corpus.jsonl")
    df = df.rename(columns={"_id": "corpus_id"})
    if "corpus_id" not in df.columns:  # in case the schema changes
        df = df.rename(columns={df.columns[0]: "corpus_id"})
    for col in ("title", "text"):
        if col not in df.columns:
            raise ValueError(
                f"corpus.jsonl is missing column {col!r}; columns found: {list(df.columns)}"
            )
        df[col] = df[col].fillna("").astype(str)
    return df[["corpus_id", "title", "text"]]


def load_queries(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Return a DataFrame with columns: query_id, text."""
    df = _read_jsonl(Path(raw_dir) / "queries.jsonl")
    df = df.rename(columns={"_id": "query_id"})
    if "query_id" not in df.columns:
        df = df.rename(columns={df.columns[0]: "query_id"})
    if "text" not in df.columns:
        raise ValueError(
            f"queries.jsonl is missing column 'text'; columns found: {list(df.columns)}"
        )
    df["text"] = df["text"].fillna("").astype(str)
    return df[["query_id", "text"]]


def load_test_queries(raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """The 818 queries of the official test split (parquet file queries/test-*)."""
    path = Path(raw_dir) / Path(RAW_FILES["queries_test"]).name
    df = pd.read_parquet(path)
    df = df.rename(columns={"id": "query_id", "_id": "query_id"})
    df["query_id"] = df["query_id"].astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    return df[["query_id", "text"]]


def load_qrels(split: str = "test", raw_dir: Path = DEFAULT_RAW_DIR) -> pd.DataFrame:
    """Return a DataFrame with columns: query_id, corpus_id, score (binary)."""
    name = "test.jsonl" if split == "test" else "train.jsonl"
    df = _read_jsonl(Path(raw_dir) / name)
    df = df.rename(columns={"query-id": "query_id", "corpus-id": "corpus_id"})
    df["query_id"] = df["query_id"].astype(str)
    df["corpus_id"] = df["corpus_id"].astype(str)
    df["score"] = df["score"].astype(float)
    return df[["query_id", "corpus_id", "score"]]
