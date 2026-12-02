import json
import os
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


MATH_TASK_NAME = "math_reasoning"

DATASET_TASK_MAP = {
    "AIME24": MATH_TASK_NAME,
    "AIME25": MATH_TASK_NAME,
    "DAPO-Math-17k": MATH_TASK_NAME,
    "APEX2025": MATH_TASK_NAME,
    "APEXShortlist": MATH_TASK_NAME,
}

DATASET_NAME_LOOKUP = {name.lower(): name for name in DATASET_TASK_MAP}
MATH_DATASET_PRESETS = tuple(
    dataset_name
    for dataset_name, task_family in DATASET_TASK_MAP.items()
    if task_family == MATH_TASK_NAME
)
REPO_LOCAL_DATASET_PATHS = {
    "APEX2025": os.path.join("mathreasoning", "apex_2025.json"),
    "APEXShortlist": os.path.join("mathreasoning", "apex-shortlist.json"),
}

BOXED_PATTERN = re.compile(r"\\boxed\s*\{")


def normalize_dataset_name(name: Any) -> str:
    text = str(name or "").strip()
    if not text:
        return ""
    return DATASET_NAME_LOOKUP.get(text.lower(), text)


def is_math_task(task: Any) -> bool:
    return str(task or "").strip().lower() == MATH_TASK_NAME


def is_practice_task(task: Any) -> bool:
    return is_math_task(task)


def dataset_family(dataset_name: Any) -> str:
    return DATASET_TASK_MAP.get(normalize_dataset_name(dataset_name), "")


def infer_sample_task_family(sample: Dict[str, Any], default_task: str = "") -> str:
    explicit = str(sample.get("task_family", "") or "").strip().lower()
    if explicit:
        return explicit

    dataset_name = normalize_dataset_name(sample.get("dataset"))
    family = dataset_family(dataset_name)
    if family:
        return family

    sop = str(sample.get("SOP", "") or sample.get("sop_version", "") or "").strip().lower()
    if is_math_task(sop):
        return MATH_TASK_NAME

    if is_practice_task(default_task):
        return str(default_task).strip().lower()
    return ""


def normalize_answer_text(answer: Any) -> str:
    return re.sub(r"\s+", " ", _normalize_text_value(answer)).strip()


def validate_dataset_for_task(task: Any, dataset_name: Any) -> None:
    normalized_dataset = normalize_dataset_name(dataset_name)
    if not normalized_dataset:
        return

    family = dataset_family(normalized_dataset)
    if not family:
        valid_names = ", ".join(sorted(DATASET_TASK_MAP))
        raise ValueError(
            f"Unknown dataset preset `{dataset_name}`. Supported values: {valid_names}."
        )

    task_name = str(task or "").strip().lower()
    if family and task_name and family != task_name:
        raise ValueError(
            f"Dataset preset `{normalized_dataset}` belongs to task family `{family}`, "
            f"but received task `{task}`."
        )


def repo_local_dataset_path(dataset_name: Any, base_dir: str) -> str:
    normalized_dataset = normalize_dataset_name(dataset_name)
    relative_path = REPO_LOCAL_DATASET_PATHS.get(normalized_dataset, "")
    if not relative_path:
        return ""
    return os.path.join(base_dir, relative_path)


def default_dataset_path(dataset_name: Any, base_dir: str) -> str:
    normalized_dataset = normalize_dataset_name(dataset_name)
    if not normalized_dataset:
        raise ValueError("dataset_name must not be empty")

    candidate_paths = [
        os.path.join(base_dir, "data", "practice", f"{normalized_dataset}.{extension}")
        for extension in ["jsonl", "csv", "json"]
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            return path

    local_repo_path = repo_local_dataset_path(normalized_dataset, base_dir)
    if local_repo_path and os.path.exists(local_repo_path):
        return local_repo_path

    return candidate_paths[0]


def resolve_dataset_preset_path(task: Any, dataset_name: Any, base_dir: str) -> str:
    validate_dataset_for_task(task, dataset_name)
    dataset_path = default_dataset_path(dataset_name, base_dir)
    if not os.path.exists(dataset_path):
        normalized_dataset = normalize_dataset_name(dataset_name)
        local_repo_path = repo_local_dataset_path(normalized_dataset, base_dir)
        if local_repo_path:
            raise FileNotFoundError(
                f"Dataset preset `{normalized_dataset}` was not found. Checked prepared files under "
                f"`{os.path.join(base_dir, 'data', 'practice')}` and repo-local fallback `{local_repo_path}`."
            )
        raise FileNotFoundError(
            f"Dataset preset `{normalized_dataset}` is not prepared yet: {dataset_path}. "
            "Run scripts/prepare_practice_datasets.py first."
        )
    return dataset_path


def _rename_first_available(df: pd.DataFrame, target: str, candidates: List[str]) -> pd.DataFrame:
    if target in df.columns:
        return df
    for source in candidates:
        if source in df.columns:
            return df.rename(columns={source: target})
    return df


def _normalize_text_value(value: Any) -> str:
    """Normalize scalar values without treating numeric zero as missing."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except TypeError:
        pass
    return str(value).strip()


def normalize_practice_dataframe(
    df: pd.DataFrame,
    *,
    dataset_name: str = "",
    task: str = "",
) -> pd.DataFrame:
    normalized = df.copy()
    normalized = _rename_first_available(normalized, "question", ["problem", "Question", "prompt"])
    normalized = _rename_first_available(
        normalized,
        "answer",
        ["groundtruth", "ground_truth", "Answer", "target", "correct_answer"],
    )

    required_columns = ["question", "answer"]
    missing = [col for col in required_columns if col not in normalized.columns]
    if missing:
        raise ValueError(
            f"Practice CSV is missing required columns: {missing}. "
            "Expected at least `question` and `answer`."
        )

    resolved_dataset = normalize_dataset_name(dataset_name)
    if not resolved_dataset and "dataset" in normalized.columns and len(normalized) > 0:
        resolved_dataset = normalize_dataset_name(normalized["dataset"].iloc[0])

    resolved_task = str(task or "").strip().lower()
    if not is_practice_task(resolved_task):
        resolved_task = dataset_family(resolved_dataset)

    if "dataset" not in normalized.columns:
        normalized["dataset"] = resolved_dataset or "custom_practice"
    else:
        normalized["dataset"] = normalized["dataset"].fillna("").map(normalize_dataset_name)
        if resolved_dataset:
            normalized.loc[normalized["dataset"] == "", "dataset"] = resolved_dataset
        normalized.loc[normalized["dataset"] == "", "dataset"] = "custom_practice"

    if "sample_id" not in normalized.columns:
        normalized["sample_id"] = list(range(1, len(normalized) + 1))
    normalized["sample_id"] = normalized["sample_id"].astype(str)

    if "source_id" not in normalized.columns:
        normalized["source_id"] = normalized["sample_id"]
    normalized["source_id"] = normalized["source_id"].astype(str)

    if "task_family" not in normalized.columns:
        normalized["task_family"] = normalized["dataset"].map(dataset_family)
    normalized["task_family"] = normalized["task_family"].fillna("").astype(str).str.strip().str.lower()
    if resolved_task:
        normalized.loc[normalized["task_family"] == "", "task_family"] = resolved_task

    if "meta_json" not in normalized.columns:
        normalized["meta_json"] = ""
    normalized["meta_json"] = normalized["meta_json"].fillna("").astype(str)

    normalized["question"] = normalized["question"].map(_normalize_text_value)
    normalized["answer"] = normalized["answer"].map(_normalize_text_value)
    normalized = normalized[normalized["question"] != ""].copy()
    normalized = normalized[normalized["answer"] != ""].copy()
    normalized.reset_index(drop=True, inplace=True)
    return normalized


def load_practice_csv(path: str, *, dataset_name: str = "", task: str = "") -> pd.DataFrame:
    suffix = os.path.splitext(str(path))[1].lower()

    if suffix == ".csv":
        dataframe = pd.read_csv(path)
    elif suffix == ".jsonl":
        dataframe = pd.read_json(path, lines=True)
    elif suffix == ".json":
        dataframe = None
        try:
            dataframe = pd.read_json(path, lines=True)
        except ValueError:
            pass

        should_reload_from_json = dataframe is None
        if dataframe is not None and list(dataframe.columns) == [0]:
            column_values = dataframe.iloc[:, 0]
            should_reload_from_json = bool(column_values.map(lambda value: isinstance(value, dict)).all())

        if should_reload_from_json:
            with open(path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            if isinstance(payload, dict):
                payload = payload.get("data", [payload])
            dataframe = pd.DataFrame(payload)
    else:
        raise ValueError(
            f"Unsupported practice dataset format for `{path}`. "
            "Expected a .csv, .jsonl, or .json file."
        )

    return normalize_practice_dataframe(dataframe, dataset_name=dataset_name, task=task)


def sample_doc_id(sample: Dict[str, Any], task: Any) -> str:
    if is_practice_task(task):
        return str(sample.get("sample_id", "") or sample.get("source_id", "") or "")
    return str(sample.get("PMID", "") or "")


def sample_match_mask(df: pd.DataFrame, sample: Dict[str, Any], task: Any) -> pd.Series:
    if is_practice_task(task):
        if "sample_id" in df.columns:
            return df["sample_id"].astype(str) == str(sample.get("sample_id", "") or "")
        mask = pd.Series(True, index=df.index)
        if "dataset" in df.columns:
            mask &= df["dataset"].fillna("").astype(str) == str(sample.get("dataset", "") or "")
        if "question" in df.columns:
            mask &= df["question"].fillna("").astype(str) == str(sample.get("question", "") or "")
        return mask
    return pd.Series(True, index=df.index)


def sample_log_identity(sample: Dict[str, Any], task: Any) -> Dict[str, Any]:
    if is_practice_task(task):
        return {
            "dataset": normalize_dataset_name(sample.get("dataset")),
            "sample_id": str(sample.get("sample_id", "") or sample.get("source_id", "") or ""),
        }
    return {
        "pmid": str(sample.get("PMID", "") or ""),
        "gene": str(sample.get("Gene", "") or ""),
    }


def format_sample_log_label(sample: Dict[str, Any], task: Any) -> str:
    identity = sample_log_identity(sample, task)
    if is_practice_task(task):
        return f"dataset={identity.get('dataset', '')}, sample_id={identity.get('sample_id', '')}"
    return f"PMID={identity.get('pmid', '')}, Gene={identity.get('gene', '')}"


def primary_metric_label(task: Any) -> str:
    if is_math_task(task):
        return "Math Reward"
    return "Score"


def val_metric_key(task: Any) -> str:
    if is_math_task(task):
        return "val_avg_math_reward"
    return "val_avg_score"


def parse_prediction_with_scorer(scorer, predicted: Any):
    task = getattr(scorer, "task", "")
    if is_math_task(task):
        normalized = extract_math_answer(predicted)
        return normalized or None
    return predicted


@dataclass
class PracticeScorer:
    task: str
    judge_model_name: str = "deepseek-chat"

    def __post_init__(self) -> None:
        self.task = str(self.task or "").strip().lower()


def evaluate_practice_prediction(
    scorer: PracticeScorer,
    prediction: Any,
    gt_data: Any,
) -> Tuple[bool, float, Dict[str, Any]]:
    if is_math_task(getattr(scorer, "task", "")):
        return evaluate_math_prediction(prediction, gt_data)
    return False, 0.0, {}


def _extract_ground_truth_answer(gt_data: Any) -> str:
    if isinstance(gt_data, list) and gt_data:
        for item in gt_data:
            if isinstance(item, dict):
                answer_text = _normalize_text_value(item.get("answer", ""))
                if answer_text:
                    return answer_text
        first = gt_data[0]
        if isinstance(first, dict):
            return _normalize_text_value(first.get("answer", ""))
        return _normalize_text_value(first)
    if isinstance(gt_data, dict):
        return _normalize_text_value(gt_data.get("answer", ""))
    return _normalize_text_value(gt_data)


def _coerce_numeric(text: str) -> Optional[Fraction]:
    normalized = _normalize_text_value(text)
    if not normalized:
        return None

    cleaned = normalized.replace(",", "")
    if re.fullmatch(r"-?\d+", cleaned):
        return Fraction(int(cleaned), 1)
    if re.fullmatch(r"-?\d+/\d+", cleaned):
        numerator, denominator = cleaned.split("/", 1)
        if denominator == "0":
            return None
        return Fraction(int(numerator), int(denominator))

    try:
        decimal_value = Decimal(cleaned)
    except InvalidOperation:
        return None

    return Fraction(decimal_value)


def _convert_simple_latex(expr: str) -> str:
    text = _normalize_text_value(expr)
    text = text.replace("$", "")
    text = text.replace("\\left", "")
    text = text.replace("\\right", "")
    text = text.replace("\\cdot", "*")
    text = text.replace("\\times", "*")
    text = text.replace("\\,", "")
    text = text.replace("\\!", "")
    text = text.replace("^", "**")

    while True:
        match = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", text)
        if not match:
            break
        text = text[: match.start()] + f"(({match.group(1)})/({match.group(2)}))" + text[match.end() :]

    while True:
        match = re.search(r"\\sqrt\{([^{}]+)\}", text)
        if not match:
            break
        text = text[: match.start()] + f"sqrt({match.group(1)})" + text[match.end() :]

    return text.strip()


def extract_boxed_answer(text: Any) -> str:
    raw = str(text or "")
    matches = list(BOXED_PATTERN.finditer(raw))
    if not matches:
        return ""

    start_match = matches[-1]
    brace_start = raw.find("{", start_match.start())
    if brace_start == -1:
        return ""

    depth = 0
    result_chars: List[str] = []
    for char in raw[brace_start + 1 :]:
        if char == "{":
            depth += 1
            result_chars.append(char)
            continue
        if char == "}":
            if depth == 0:
                return "".join(result_chars).strip()
            depth -= 1
            result_chars.append(char)
            continue
        result_chars.append(char)
    return ""


def extract_answer_tag_content(text: Any) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""

    matches = re.findall(r"<answer>(.*?)</answer>", raw, re.DOTALL)
    if matches:
        return matches[-1].strip()

    if "<answer>" in raw:
        tail = raw.rsplit("<answer>", 1)[-1]
        tail = re.sub(r"</answer>\s*$", "", tail, flags=re.DOTALL).strip()
        if tail:
            return tail

    return ""


def extract_math_answer(text: Any) -> str:
    raw = _normalize_text_value(text)
    if not raw:
        return ""

    answer_tag_content = extract_answer_tag_content(raw)
    if answer_tag_content:
        boxed_in_answer = extract_boxed_answer(answer_tag_content)
        if boxed_in_answer:
            boxed_expr = f"\\boxed{{{boxed_in_answer}}}"
            if normalize_answer_text(answer_tag_content) == normalize_answer_text(boxed_expr):
                return normalize_answer_text(boxed_in_answer)
        return normalize_answer_text(answer_tag_content)

    boxed = extract_boxed_answer(raw)
    if boxed:
        return normalize_answer_text(boxed)

    answer_lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not answer_lines:
        return ""

    last_line = answer_lines[-1]
    answer_suffix = re.search(r"answer\s*[:=]\s*(.+)$", last_line, re.IGNORECASE)
    if answer_suffix:
        return normalize_answer_text(answer_suffix.group(1))
    return normalize_answer_text(last_line)


def _sympy_equivalent(prediction: str, target: str) -> bool:
    try:
        from sympy import simplify, sympify
    except Exception:
        return False

    try:
        pred_expr = sympify(_convert_simple_latex(prediction))
        target_expr = sympify(_convert_simple_latex(target))
    except Exception:
        return False

    try:
        return bool(simplify(pred_expr - target_expr) == 0)
    except Exception:
        return False


def evaluate_math_prediction(prediction: Any, gt_data: Any) -> Tuple[bool, float, Dict[str, Any]]:
    predicted_answer = extract_math_answer(prediction)
    target_answer = extract_math_answer(_extract_ground_truth_answer(gt_data))

    if not predicted_answer or not target_answer:
        return False, 0.0, {
            "Exact Match": 0.0,
            "Prediction": predicted_answer,
            "Ground Truth": target_answer,
            "Method": "missing_answer",
        }

    if normalize_answer_text(predicted_answer) == normalize_answer_text(target_answer):
        return True, 1.0, {
            "Exact Match": 1.0,
            "Prediction": predicted_answer,
            "Ground Truth": target_answer,
            "Method": "string_match",
        }

    pred_numeric = _coerce_numeric(_convert_simple_latex(predicted_answer))
    target_numeric = _coerce_numeric(_convert_simple_latex(target_answer))
    if pred_numeric is not None and target_numeric is not None and pred_numeric == target_numeric:
        return True, 1.0, {
            "Exact Match": 1.0,
            "Prediction": predicted_answer,
            "Ground Truth": target_answer,
            "Method": "numeric_match",
        }

    if _sympy_equivalent(predicted_answer, target_answer):
        return True, 1.0, {
            "Exact Match": 1.0,
            "Prediction": predicted_answer,
            "Ground Truth": target_answer,
            "Method": "sympy_equivalent",
        }

    return False, 0.0, {
        "Exact Match": 0.0,
        "Prediction": predicted_answer,
        "Ground Truth": target_answer,
        "Method": "mismatch",
    }


def build_task_description(sample: Dict[str, Any], default_task: str = "") -> str:
    task_family = infer_sample_task_family(sample, default_task=default_task)
    dataset_name = normalize_dataset_name(sample.get("dataset"))
    question = normalize_answer_text(sample.get("question"))

    if is_math_task(task_family):
        lines = ["Math reasoning task"]
        if dataset_name:
            lines.append(f"Dataset: {dataset_name}")
        if question:
            lines.append(f"Question: {question}")
        return "\n".join(lines)

    return ""


def augment_question_for_sample(question_text: str, sample: Dict[str, Any], default_task: str = "") -> str:
    return str(question_text or "").strip()
