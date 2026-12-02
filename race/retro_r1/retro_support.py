"""
retro_support.py – Task support utilities for the Retro-R1 retrosynthesis task.

Covers:
  - Task detection
  - Data loading (PKL route files, parquet, or JSONL)
  - Sample identity / matching helpers
  - Evaluation (binary correctness: did the agent find a complete pathway?)
  - Metric labels
"""

import json
import os
import pickle
import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


# ═══════════════════════════════════════════════════════════════════════════════
# Task detection
# ═══════════════════════════════════════════════════════════════════════════════

def is_retro_task(task: Any) -> bool:
    """Check whether `task` is the retro-synthesis task."""
    return str(task or "").strip().lower() in ("retro", "retro_pathway", "reaction_pathway_search")


def _json_safe(value: Any) -> Any:
    """Convert nested values to JSON-compatible structures for logs/prompts."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _ensure_target_in_question(question_text: str, target_molecule: str) -> str:
    """Append an explicit target marker when the prompt text omits it."""
    question = str(question_text or "").strip()
    target = str(target_molecule or "").strip()
    if not target:
        return question

    lowered = question.lower()
    if "the target molecule is" in lowered or "target_molecule=" in lowered or "target_molecule:" in lowered:
        return question

    if not question:
        return f"The target molecule is {target}.\n\ntarget_molecule={target}"

    return f"{question}\n\ntarget_molecule={target}"


def _canonicalize_smiles_clear_map(smiles: Any) -> str:
    """Canonicalize a SMILES string when RDKit is available."""
    raw = str(smiles or "").strip()
    if not raw:
        return ""

    try:
        from rdkit import Chem
    except ImportError:
        return raw

    try:
        mol = Chem.MolFromSmiles(raw, sanitize=True)
    except Exception:
        mol = None
    if mol is None:
        return raw

    for atom in mol.GetAtoms():
        if atom.HasProp("molAtomMapNumber"):
            atom.ClearProp("molAtomMapNumber")

    try:
        canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:
        return raw
    return canonical or raw


def _extract_target_from_route(route: Any) -> str:
    """Extract the target molecule from one Retro* route item."""
    if not isinstance(route, (list, tuple)) or not route:
        return ""
    first_step = str(route[0] or "").strip()
    if not first_step:
        return ""
    return first_step.split(">")[0].strip()


def _infer_route_level(route: Any) -> str:
    """Infer a coarse difficulty label from route length."""
    try:
        route_len = len(route)
    except TypeError:
        return ""
    if route_len <= 4:
        return "easy"
    if route_len <= 10:
        return "middel"
    return "hard"


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_retro_jsonl(path: str) -> pd.DataFrame:
    """Load a JSONL file produced by prepare_retro_data.py.

    Each line is a JSON object with at least:
        { "sample_id": int, "question": str, "target": str }
    """
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            rows.append({
                "sample_id": record.get("sample_id", idx),
                "PMID": str(record.get("sample_id", idx)),
                "Gene": "retro",
                "Disease": "retrosynthesis",
                "MOI": "",
                "SOP": "retro",
                "question": _ensure_target_in_question(
                    record.get("question", ""),
                    record.get("target_molecule", "") or record.get("target", ""),
                ),
                "target": str(record.get("target", "")).strip(),
                "target_molecule": str(record.get("target_molecule", "")).strip(),
                "level": str(record.get("level", "")).strip(),
            })
    return pd.DataFrame(rows)


def load_retro_parquet(path: str) -> pd.DataFrame:
    """Load directly from a Retro-R1 format parquet file."""
    df_raw = pd.read_parquet(path)
    rows: List[Dict[str, Any]] = []
    for idx, row in df_raw.iterrows():
        # The parquet has: prompt (list of dicts), target (str), reward_model (dict), extra_info (dict)
        target_molecule = str(row.get("target", "")).strip()
        extra = row.get("extra_info", {})
        if isinstance(extra, str):
            try:
                extra = json.loads(extra)
            except Exception:
                extra = {}
        answer = str(extra.get("answer", row.get("reward_model", {}).get("ground_truth", ""))).strip()
        question_raw = str(extra.get("question", target_molecule)).strip()
        level = str(extra.get("level", "")).strip()

        # Build the question text from prompt if available
        prompt = row.get("prompt", [])
        if isinstance(prompt, list) and prompt:
            question_text = ""
            for msg in prompt:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    question_text = str(msg.get("content", "")).strip()
                    break
            if not question_text:
                question_text = question_raw
        else:
            question_text = question_raw

        rows.append({
            "sample_id": int(extra.get("index", idx)) + 1,
            "PMID": str(int(extra.get("index", idx)) + 1),
            "Gene": "retro",
            "Disease": "retrosynthesis",
            "MOI": "",
            "SOP": "retro",
            "question": _ensure_target_in_question(question_text, target_molecule),
            "target": answer,
            "target_molecule": target_molecule,
            "level": level,
        })
    return pd.DataFrame(rows)


def load_retro_pkl(path: str) -> pd.DataFrame:
    """Load Retro*/Retro-R1 route PKL files directly.

    Expected inputs include `routes_train.pkl`,
    `routes_possible_test_hard.pkl`, and `chembl_1000.pkl`.
    Each item is treated as one synthesis route whose first reaction string
    contains the target product before the first `>` separator.
    """
    with open(path, "rb") as f:
        routes = pickle.load(f)

    rows: List[Dict[str, Any]] = []
    for idx, route in enumerate(routes, start=1):
        target_raw = _extract_target_from_route(route)
        target_molecule = _canonicalize_smiles_clear_map(target_raw)
        if not target_molecule:
            continue

        try:
            target_route = json.dumps(route, ensure_ascii=False)
        except TypeError:
            target_route = json.dumps([str(item) for item in route], ensure_ascii=False)

        question = f"The target molecule is {target_molecule}.\n\ntarget_molecule={target_molecule}"
        rows.append({
            "sample_id": idx,
            "PMID": str(idx),
            "Gene": "retro",
            "Disease": "retrosynthesis",
            "MOI": "",
            "SOP": "retro",
            "question": question,
            "target": target_route,
            "target_molecule": target_molecule,
            "level": _infer_route_level(route),
        })

    return pd.DataFrame(rows)


def load_retro_data(path: str) -> pd.DataFrame:
    """Auto-detect format and load retro data."""
    lower_path = str(path or "").lower()
    if lower_path.endswith(".parquet"):
        return load_retro_parquet(path)
    if lower_path.endswith((".pkl", ".pickle")):
        return load_retro_pkl(path)
    return load_retro_jsonl(path)


# ═══════════════════════════════════════════════════════════════════════════════
# Sample identity / matching
# ═══════════════════════════════════════════════════════════════════════════════

def retro_sample_doc_id(sample: Dict[str, Any], task: Any) -> str:
    if is_retro_task(task):
        return str(sample.get("sample_id", sample.get("PMID", "")))
    return str(sample.get("PMID", ""))


def retro_sample_match_mask(df: pd.DataFrame, sample: Dict[str, Any], task: Any) -> pd.Series:
    if is_retro_task(task):
        sid = sample.get("sample_id", "")
        if "sample_id" in df.columns and str(sid).strip():
            return df["sample_id"].astype(str) == str(sid)
    pmid = str(sample.get("PMID", ""))
    mask = pd.Series(True, index=df.index)
    if "PMID" in df.columns:
        mask &= df["PMID"].fillna("").astype(str) == pmid
    return mask


def retro_sample_log_identity(sample: Dict[str, Any], task: Any) -> Dict[str, Any]:
    if is_retro_task(task):
        return {
            "sample_id": str(sample.get("sample_id", "")),
            "target_molecule": str(sample.get("target_molecule", "")).strip(),
            "level": str(sample.get("level", "")),
        }
    return {
        "pmid": str(sample.get("PMID", "")),
        "gene": str(sample.get("Gene", "")),
    }


def format_retro_sample_log_label(sample: Dict[str, Any], task: Any) -> str:
    identity = retro_sample_log_identity(sample, task)
    if is_retro_task(task):
        mol = identity.get("target_molecule", "")
        if len(mol) > 40:
            mol = mol[:37] + "..."
        return f"sample_id={identity.get('sample_id', '')}, mol={mol}"
    return f"PMID={identity.get('pmid', '')}, Gene={identity.get('gene', '')}"


# ═══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def _summarize_retro_env(env: Any, success: bool) -> Dict[str, Any]:
    """Extract scalar scoring diagnostics from a Retro-R1 environment."""
    if env is None:
        return {
            "pathway_found": bool(success),
            "steps": 0,
            "total_env_steps": 0,
            "onestep_calls": 0,
            "target_molecule": "",
            "scoring_basis": "environment_success_for_target_molecule",
            "gold_route_used": False,
        }

    best_steps = None
    if success:
        for key, value in getattr(env, "unsolved_dict", {}).items():
            if not value:
                steps = getattr(env, "step_dict", {}).get(key, 999)
                if best_steps is None or steps < best_steps:
                    best_steps = steps

    steps_taken = getattr(env, "steps_taken", 0)
    return {
        "pathway_found": bool(success),
        "steps": best_steps if best_steps is not None else steps_taken,
        "total_env_steps": steps_taken,
        "onestep_calls": getattr(env, "count_onestep", 0),
        "target_molecule": str(getattr(env, "target", "") or ""),
        "scoring_basis": "environment_success_for_target_molecule",
        "gold_route_used": False,
    }


def summarize_retro_run_output(run_output: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build a JSON-safe prediction payload from RetroAgent.run().

    The raw run output contains the live ToolEnvRetro object under `_env`, which
    is needed only to compute success details and must not be sent to JSON logs
    or reflector prompts.
    """
    if not isinstance(run_output, dict):
        return {}

    success = bool(run_output.get("_success", False))
    env_summary = run_output.get("_env_summary")
    if not isinstance(env_summary, dict):
        env_summary = _summarize_retro_env(run_output.get("_env"), success)

    return {
        "response": str(run_output.get("response", "") or ""),
        "trajectory": _json_safe(run_output.get("trajectory", []) or []),
        "num_turns": int(run_output.get("num_turns", 0) or 0),
        "token_usage": _json_safe(run_output.get("token_usage", {}) or {}),
        "_success": success,
        "_env_summary": _json_safe(env_summary),
    }


def evaluate_retro_prediction(
    run_output: Dict[str, Any],
    gt_data: Any = None,
) -> Tuple[bool, float, Dict[str, Any]]:
    """
    Evaluate a retro-synthesis prediction.

    The primary metric is **binary correctness** for the requested target
    molecule: did the agent find at least one complete synthesis pathway from
    available starting molecules?  This is determined by checking whether the
    ToolEnvRetro environment has an entry in unsolved_dict with an empty list.
    The gold route stored in the `target` field is not used for scoring.

    Args:
        run_output: The dict returned by RetroAgent.run(), or the JSON-safe
                    summary returned by summarize_retro_run_output().
        gt_data:    Ground-truth data kept for interface compatibility and
                    diagnostics. Only target_molecule is relevant to the task;
                    the gold route is not an exact-match target.

    Returns:
        (is_correct, primary_score, detail_dict)
    """
    if not isinstance(run_output, dict):
        return False, 0.0, {"pathway_found": False, "steps": 0}

    success = bool(run_output.get("_success", False))
    env = run_output.get("_env")
    if env is not None:
        details = _summarize_retro_env(env, success)
    elif isinstance(run_output.get("_env_summary"), dict):
        details = dict(run_output["_env_summary"])
        details["pathway_found"] = success
        details.setdefault("scoring_basis", "environment_success_for_target_molecule")
        details.setdefault("gold_route_used", False)
    else:
        details = _summarize_retro_env(None, success)

    return success, 1.0 if success else 0.0, details


def parse_retro_prediction(scorer, predicted: Any):
    """Parse prediction for retro task (pass-through)."""
    if is_retro_task(getattr(scorer, "task", None)):
        if isinstance(predicted, dict):
            return predicted
        return str(predicted or "").strip() or None
    return scorer.extract_structure(predicted)


# ═══════════════════════════════════════════════════════════════════════════════
# Metric labels
# ═══════════════════════════════════════════════════════════════════════════════

def retro_primary_metric_label(task: Any) -> str:
    return "Success Rate" if is_retro_task(task) else "IoU"


def retro_val_metric_key(task: Any) -> str:
    return "val_avg_success_rate" if is_retro_task(task) else "val_avg_iou"
