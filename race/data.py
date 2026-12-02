"""Data loading helpers that preserve the original training order semantics."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Tuple


def _require_pandas():
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required for RACE data loading that matches the original "
            "training script. Install dependencies with `pip install -r requirements.txt`."
        ) from exc
    return pd


def _is_papersearchqa_task(task: Any) -> bool:
    clean = str(task or "").strip().lower()
    return clean == "papersearchqa" or clean.startswith("papersearchqa_")


def _normalize_pmid_columns(df: Any) -> Any:
    pd = _require_pandas()
    pmid_column = None
    if "PMID" in df.columns:
        pmid_column = "PMID"
    else:
        for column in df.columns:
            if "pmid" in str(column).lower():
                pmid_column = column
                break
    if pmid_column is None:
        return df

    def _normalize(value: Any) -> str:
        if pd.notna(value):
            match = re.search(r"(\d+)", str(value))
            if match:
                return match.group(1)
        return str(value)

    if pmid_column != "PMID":
        df["PMID"] = df[pmid_column].apply(_normalize)
    else:
        df["PMID"] = df["PMID"].apply(_normalize)
    return df


def _load_jsonl_dataframe(path: str) -> Any:
    pd = _require_pandas()
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return pd.DataFrame(rows)


def load_dataframe(path: str, *, task: str = "") -> Any:
    """Load CSV or JSONL data while preserving file order."""
    pd = _require_pandas()
    suffix = os.path.splitext(str(path))[1].lower()
    if suffix in {".jsonl", ".json"}:
        if suffix == ".jsonl":
            df = _load_jsonl_dataframe(path)
        else:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            rows = payload if isinstance(payload, list) else payload.get("data", [])
            df = pd.DataFrame(rows)
    else:
        df = pd.read_csv(path)
    if not _is_papersearchqa_task(task):
        df = _normalize_pmid_columns(df)
    return df


def _dedup_columns(df: Any, *, task: str) -> List[str]:
    if _is_papersearchqa_task(task):
        return [column for column in ["sample_id"] if column in df.columns]
    return [column for column in ["Gene", "Disease", "PMID", "MOI"] if column in df.columns]


def prepare_training_dataframe(
    df: Any,
    *,
    task: str = "",
    num_train: int = -1,
) -> Tuple[Any, Any]:
    """Apply the original dedup and num_train ordering policy."""
    df_full = df.copy()
    dedup_cols = _dedup_columns(df, task=task)
    if dedup_cols:
        df = df.drop_duplicates(subset=dedup_cols, keep="first")

    limit = int(num_train or -1)
    if limit > 0 and limit < len(df):
        df = df.sample(n=limit, random_state=42)
    elif limit > 0:
        df = df.head(limit)
    return df, df_full


def prepare_validation_dataframe(
    df: Any,
    *,
    task: str = "",
    val_size: int = -1,
) -> Tuple[Any, Any]:
    """Apply the original validation dedup and head(val_size) policy."""
    df_full = df.copy()
    dedup_cols = _dedup_columns(df, task=task)
    if dedup_cols:
        df = df.drop_duplicates(subset=dedup_cols, keep="first")

    limit = int(val_size or -1)
    if limit > 0 and len(df) > limit:
        df = df.head(limit)
    return df, df_full


def load_training_records(
    path: str,
    *,
    task: str = "",
    num_train: int = -1,
) -> List[Dict[str, Any]]:
    df = load_dataframe(path, task=task)
    train_df, _ = prepare_training_dataframe(df, task=task, num_train=num_train)
    return train_df.to_dict("records")


def load_validation_records(
    path: str,
    *,
    task: str = "",
    val_size: int = -1,
) -> List[Dict[str, Any]]:
    df = load_dataframe(path, task=task)
    val_df, _ = prepare_validation_dataframe(df, task=task, val_size=val_size)
    return val_df.to_dict("records")
