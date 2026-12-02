import ast
import json
import os
import re
import string
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


PAPERSEARCHQA_TASK_NAME = "papersearchqa"
PAPERSEARCHQA_DATASET_VARIANT = "papersearchqa"
BIOASQ_FACTOID_VARIANT = "bioasq_factoid"

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_REASONING_CLOSE_TAG_RE = re.compile(r"</(?:think|reason)>", re.IGNORECASE)
_XML_TAG_RE = re.compile(r"</?[A-Za-z][^>]*>")


def is_papersearchqa_task(task: Any) -> bool:
    return str(task or "").strip().lower() == PAPERSEARCHQA_TASK_NAME


def _looks_like_sequence(value: Any) -> bool:
    return hasattr(value, "tolist") or isinstance(value, (list, tuple, set))


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if _looks_like_sequence(value) and not isinstance(value, str):
        cleaned = [_coerce_text(item) for item in list(value)]
        cleaned = [item for item in cleaned if item]
        return " ".join(cleaned)
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _strip_xml_like_tags(text: Any) -> str:
    source = _coerce_text(text)
    if not source:
        return ""
    source = _XML_TAG_RE.sub(" ", source)
    return " ".join(source.split())


def extract_answer_span_text(value: Any) -> str:
    """Best-effort extraction of the final answer span from tagged model output."""
    source = _coerce_text(value)
    if not source:
        return ""

    matches = _ANSWER_TAG_RE.findall(source)
    if matches:
        return _coerce_text(matches[-1])

    lower_source = source.lower()
    answer_open_idx = lower_source.rfind("<answer>")
    if answer_open_idx != -1:
        prefix = source[:answer_open_idx]
        prefix_has_reasoning_close = bool(_REASONING_CLOSE_TAG_RE.search(prefix))
        prefix_is_empty = not prefix.strip()
        if prefix_has_reasoning_close or prefix_is_empty:
            tail = source[answer_open_idx + len("<answer>"):].strip()
            if tail:
                return tail

    if _REASONING_CLOSE_TAG_RE.search(source):
        tail = _REASONING_CLOSE_TAG_RE.split(source)[-1].strip()
        if tail:
            nested_matches = _ANSWER_TAG_RE.findall(tail)
            if nested_matches:
                return _coerce_text(nested_matches[-1])

            nested_open_idx = tail.lower().rfind("<answer>")
            if nested_open_idx != -1:
                nested_tail = tail[nested_open_idx + len("<answer>"):].strip()
                if nested_tail:
                    return nested_tail

            cleaned_tail = _strip_xml_like_tags(tail)
            if cleaned_tail:
                return cleaned_tail

    return _strip_xml_like_tags(source)


def _is_punctuation(ch: str) -> bool:
    return unicodedata.category(ch).startswith("P")


def _safe_literal_eval(value: str) -> Any:
    text = str(value or "").strip()
    if not text:
        return text
    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return value


def _normalize_answer_value(value: Any) -> Any:
    if value is None:
        return ""
    if _looks_like_sequence(value):
        cleaned = [_coerce_text(item) for item in list(value)]
        cleaned = [item for item in cleaned if item]
        if not cleaned:
            return ""
        return cleaned if len(cleaned) > 1 else cleaned[0]
    if isinstance(value, str):
        parsed = _safe_literal_eval(value)
        if parsed is not value:
            return _normalize_answer_value(parsed)
        return value.strip()
    return _coerce_text(value)


def _normalize_golden_answers(value: Any) -> List[str]:
    if value is None:
        return []
    if _looks_like_sequence(value):
        cleaned = [_coerce_text(item) for item in list(value)]
        return [item for item in cleaned if item]
    if isinstance(value, str):
        parsed = _safe_literal_eval(value)
        if parsed is not value:
            return _normalize_golden_answers(parsed)
        text = value.strip()
        return [text] if text else []
    text = _coerce_text(value)
    return [text] if text else []


def _normalize_json_dataframe(payload: Any) -> pd.DataFrame:
    if isinstance(payload, dict):
        payload = payload.get("data", [payload])
    if not isinstance(payload, list):
        raise ValueError("JSON payload must be a list or a dict containing `data`.")
    return pd.DataFrame(payload)


def _load_dataframe(path: str) -> pd.DataFrame:
    suffix = os.path.splitext(str(path))[1].lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    if suffix == ".json":
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return _normalize_json_dataframe(payload)
    raise ValueError(
        f"Unsupported PaperSearchQA dataset format for `{path}`. "
        "Expected .json, .jsonl, or .parquet."
    )


def infer_dataset_variant(path: str = "", df: Optional[pd.DataFrame] = None) -> str:
    text = str(path or "").lower()
    if "bioasq" in text:
        return BIOASQ_FACTOID_VARIANT

    if df is not None:
        columns = {str(col) for col in df.columns}
        if {"documents", "snippets", "ideal_answer"} & columns:
            return BIOASQ_FACTOID_VARIANT

    return PAPERSEARCHQA_DATASET_VARIANT


def is_papersearchqa_sample(sample: Dict[str, Any], task: Any = "") -> bool:
    if is_papersearchqa_task(task):
        return True
    task_family = str(sample.get("task_family", "") or "").strip().lower()
    if is_papersearchqa_task(task_family):
        return True
    dataset_variant = str(sample.get("dataset_variant", "") or "").strip().lower()
    if dataset_variant in {PAPERSEARCHQA_DATASET_VARIANT, BIOASQ_FACTOID_VARIANT}:
        return True
    if "golden_answers" in sample and "question" in sample:
        return True
    return False


def normalize_ground_truth_value(field: str, value: Any) -> Any:
    if field == "golden_answers":
        return _normalize_golden_answers(value)
    if field == "answer":
        return _normalize_answer_value(value)
    if field == "documents":
        return _normalize_golden_answers(value)
    return _coerce_text(value)


def normalize_papersearchqa_dataframe(
    df: pd.DataFrame,
    *,
    dataset_variant: str = "",
) -> pd.DataFrame:
    normalized = df.copy()
    resolved_variant = dataset_variant or infer_dataset_variant(df=normalized)

    if "question" not in normalized.columns:
        raise ValueError("PaperSearchQA data must include a `question` column.")

    if "golden_answers" not in normalized.columns and "answer" not in normalized.columns:
        raise ValueError(
            "PaperSearchQA data must include at least one of `golden_answers` or `answer`."
        )

    normalized["dataset_variant"] = resolved_variant

    if "sample_id" not in normalized.columns:
        if "id" in normalized.columns:
            normalized["sample_id"] = normalized["id"]
        else:
            normalized["sample_id"] = [str(i) for i in range(1, len(normalized) + 1)]
    normalized["sample_id"] = normalized["sample_id"].map(_coerce_text)
    normalized.loc[normalized["sample_id"] == "", "sample_id"] = [
        str(i) for i in range(1, len(normalized) + 1)
    ]

    normalized["question"] = normalized["question"].map(_coerce_text)
    normalized = normalized[normalized["question"] != ""].copy()

    if "answer" not in normalized.columns:
        normalized["answer"] = ""
    normalized["answer"] = normalized["answer"].map(_normalize_answer_value)

    if "golden_answers" not in normalized.columns:
        normalized["golden_answers"] = normalized["answer"].map(_normalize_golden_answers)
    else:
        normalized["golden_answers"] = normalized["golden_answers"].map(_normalize_golden_answers)

    if "documents" in normalized.columns:
        normalized["documents"] = normalized["documents"].map(_normalize_golden_answers)

    normalized["task_family"] = PAPERSEARCHQA_TASK_NAME
    normalized["SOP"] = PAPERSEARCHQA_TASK_NAME
    normalized["Disease"] = resolved_variant
    normalized["Gene"] = "papersearchqa"
    if "pmid" in normalized.columns:
        normalized["PMID"] = normalized["pmid"].map(_coerce_text)
    else:
        normalized["PMID"] = normalized["sample_id"]

    optional_text_fields = [
        "pmid",
        "paper_title",
        "cat",
        "cat_num",
        "question_original",
        "ideal_answer",
        "folder_name",
        "type",
    ]
    for field in optional_text_fields:
        if field in normalized.columns:
            normalized[field] = normalized[field].map(_coerce_text)

    if "is_paraphrased" in normalized.columns:
        normalized["is_paraphrased"] = normalized["is_paraphrased"].fillna(False).astype(bool)

    normalized.reset_index(drop=True, inplace=True)
    return normalized


def load_papersearchqa_data(path: str) -> pd.DataFrame:
    dataframe = _load_dataframe(path)
    return normalize_papersearchqa_dataframe(
        dataframe,
        dataset_variant=infer_dataset_variant(path=path, df=dataframe),
    )


def sample_doc_id(sample: Dict[str, Any], task: Any) -> str:
    if is_papersearchqa_task(task) or is_papersearchqa_sample(sample):
        return str(sample.get("sample_id", "") or "")
    return str(sample.get("PMID", "") or "")


def sample_match_mask(df: pd.DataFrame, sample: Dict[str, Any], task: Any) -> pd.Series:
    if is_papersearchqa_task(task) or is_papersearchqa_sample(sample):
        sample_id = str(sample.get("sample_id", "") or "")
        if "sample_id" in df.columns and sample_id:
            return df["sample_id"].astype(str) == sample_id

        mask = pd.Series(True, index=df.index)
        if "question" in df.columns:
            mask &= df["question"].fillna("").astype(str) == str(sample.get("question", "") or "")
        if "dataset_variant" in df.columns:
            mask &= df["dataset_variant"].fillna("").astype(str) == str(sample.get("dataset_variant", "") or "")
        return mask

    return pd.Series(True, index=df.index)


def sample_log_identity(sample: Dict[str, Any], task: Any) -> Dict[str, Any]:
    if is_papersearchqa_task(task) or is_papersearchqa_sample(sample):
        return {
            "dataset_variant": str(sample.get("dataset_variant", "") or PAPERSEARCHQA_DATASET_VARIANT),
            "sample_id": str(sample.get("sample_id", "") or ""),
            "question": str(sample.get("question", "") or ""),
        }

    return {
        "pmid": str(sample.get("PMID", "") or ""),
    }


def format_sample_log_label(sample: Dict[str, Any], task: Any) -> str:
    identity = sample_log_identity(sample, task)
    if is_papersearchqa_task(task) or is_papersearchqa_sample(sample):
        return (
            f"dataset_variant={identity.get('dataset_variant', '')}, "
            f"sample_id={identity.get('sample_id', '')}"
        )
    return f"PMID={identity.get('pmid', '')}"


def normalize_answer_text(text: Any) -> str:
    source = extract_answer_span_text(text).lower()
    source = "".join(
        ch for ch in source
        if ch not in string.punctuation and not _is_punctuation(ch)
    )
    source = _ARTICLES_RE.sub(" ", source)
    return " ".join(source.split())


def parse_prediction_with_scorer(scorer, predicted: Any):
    if is_papersearchqa_task(getattr(scorer, "task", None)):
        text = extract_answer_span_text(predicted)
        return text or None
    return predicted


def _extract_targets(gt_data: Any) -> List[str]:
    if isinstance(gt_data, list):
        targets: List[str] = []
        for item in gt_data:
            if isinstance(item, dict):
                golden_answers = item.get("golden_answers")
                if golden_answers:
                    targets.extend(_normalize_golden_answers(golden_answers))
                    continue
                answer_value = item.get("answer")
                targets.extend(_normalize_golden_answers(answer_value))
            else:
                targets.extend(_normalize_golden_answers(item))
        return targets

    if isinstance(gt_data, dict):
        golden_answers = gt_data.get("golden_answers")
        if golden_answers:
            return _normalize_golden_answers(golden_answers)
        return _normalize_golden_answers(gt_data.get("answer"))

    return _normalize_golden_answers(gt_data)


def evaluate_papersearchqa_prediction(prediction: Any, gt_data: Any) -> Tuple[bool, float, Dict[str, Any]]:
    predicted_answer = extract_answer_span_text(prediction)
    targets = _extract_targets(gt_data)
    if not predicted_answer or not targets:
        return False, 0.0, {
            "Exact Match": 0.0,
            "Normalized Prediction": normalize_answer_text(predicted_answer),
            "Targets": targets,
        }

    normalized_prediction = normalize_answer_text(predicted_answer)
    normalized_targets = [normalize_answer_text(target) for target in targets if target]
    exact_match = normalized_prediction in normalized_targets
    return exact_match, 1.0 if exact_match else 0.0, {
        "Exact Match": 1.0 if exact_match else 0.0,
        "Normalized Prediction": normalized_prediction,
        "Normalized Targets": normalized_targets,
        "Targets": targets,
    }


def primary_metric_label(task: Any) -> str:
    return "Exact Match" if is_papersearchqa_task(task) else "Score"


def val_metric_key(task: Any) -> str:
    return "val_avg_exact_match" if is_papersearchqa_task(task) else "val_avg_score"


@dataclass
class PaperSearchQAScorer:
    task: str = PAPERSEARCHQA_TASK_NAME

    def __post_init__(self) -> None:
        self.task = str(self.task or PAPERSEARCHQA_TASK_NAME).strip().lower()
