"""
RACE Training Script

training loop with switchable batch generation:

  _train_single_sample  (per sample)
                ├─ STEP 1  Batch Generation
  │          Either shared-prefix tree branching or K independent grouped samples
    ├─ STEP 2  Single Reflector Insight Extraction
    │  ├─ Single reflector over either a trajectory tree or a flat candidate group
    │  └─ Optional --reflector_retry self-correction loop when no trajectory is correct
    ├─ STEP 3  Curator: evolve playbook from reflector insight
    └─ STEP 4  Post-Train Generation  — 1 deterministic trajectory for evaluation/logging

Agent-only mode:
    multi-turn CurationAgent (ReAct, uses tools)

Usage:
        python -m race.train --task experimental_evidence
"""

import os
import json
import time
import re
import copy
import importlib
import math
import argparse
import pandas as pd
from numbers import Real
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple

from .reflector import Reflector
from .curator import Curator
from .playbook_utils import (
    get_playbook_stats,
    count_tokens_approx,
    get_next_global_id,
    get_empty_playbook,
)
from .rule_store import (
    CURATOR_SCORE_MODES,
    DEFAULT_RULE_CONFIDENCE_BETA,
    RULE_SELECTION_POLICIES,
    RuleStore,
)
from .utils import (
    serialize_reason_tool_trace,
    build_task_description,
    extract_agent_answer,
    format_ground_truth,
    normalize_reflection_text,
    summarize_reflection_text,
)
from .prompts import (
    ACE_AGENT_USER_PROMPT,
    ACE_AGENT_USER_PROMPT_WITH_REFLECTION,
    ACE_MATH_AGENT_USER_PROMPT,
    ACE_MATH_AGENT_USER_PROMPT_WITH_REFLECTION,
    ACE_PAPERSEARCHQA_AGENT_USER_PROMPT,
    ACE_PAPERSEARCHQA_AGENT_USER_PROMPT_WITH_REFLECTION,
    ACE_RETRO_AGENT_USER_PROMPT,
)
from .branching import (
    compact_anchor_state,
    replay_prefix_to_anchor,
    continue_from_branch,
    run_tree_branching,
)
from .practice_support import (
    PracticeScorer,
    MATH_DATASET_PRESETS,
    augment_question_for_sample,
    evaluate_practice_prediction,
    format_sample_log_label as practice_format_sample_log_label,
    infer_sample_task_family,
    is_math_task,
    is_practice_task,
    load_practice_csv,
    normalize_dataset_name,
    parse_prediction_with_scorer as practice_parse_prediction_with_scorer,
    primary_metric_label as practice_primary_metric_label,
    resolve_dataset_preset_path,
    sample_doc_id as practice_sample_doc_id,
    sample_log_identity as practice_sample_log_identity,
    sample_match_mask as practice_sample_match_mask,
    validate_dataset_for_task,
    val_metric_key as practice_val_metric_key,
)
try:
    from .retro_r1.retro_support import (
        is_retro_task, load_retro_data, retro_sample_doc_id,
        retro_sample_match_mask, retro_sample_log_identity,
        format_retro_sample_log_label, evaluate_retro_prediction,
        parse_retro_prediction, retro_primary_metric_label,
        retro_val_metric_key, summarize_retro_run_output,
    )
except ImportError:
    def is_retro_task(task):
        return str(task or "").strip().lower() in (
            "retro",
            "retro_pathway",
            "reaction_pathway_search",
        )

    def load_retro_data(path):
        raise ImportError("retro_r1 adapter is not available")

    def retro_sample_doc_id(sample, task):
        return str(sample.get("PMID", "") or "")

    def retro_sample_match_mask(df, sample, task):
        return pd.Series(True, index=df.index)

    def retro_sample_log_identity(sample, task):
        return {"pmid": str(sample.get("PMID", "") or "")}

    def format_retro_sample_log_label(sample, task):
        return f"PMID={sample.get('PMID', '')}"

    def evaluate_retro_prediction(run_output, gt_data=None):
        return False, 0.0, {}

    def parse_retro_prediction(scorer, predicted):
        return predicted

    def retro_primary_metric_label(task):
        return "Pathway Success"

    def retro_val_metric_key(task):
        return "val_avg_pathway_success"

    def summarize_retro_run_output(run_output):
        return run_output

from .papersearchqa_support import (
    PaperSearchQAScorer,
    evaluate_papersearchqa_prediction,
    format_sample_log_label as papersearchqa_format_sample_log_label,
    is_papersearchqa_sample,
    is_papersearchqa_task,
    load_papersearchqa_data,
    normalize_ground_truth_value as papersearchqa_normalize_ground_truth_value,
    parse_prediction_with_scorer as papersearchqa_parse_prediction_with_scorer,
    primary_metric_label as papersearchqa_primary_metric_label,
    sample_doc_id as papersearchqa_sample_doc_id,
    sample_log_identity as papersearchqa_sample_log_identity,
    sample_match_mask as papersearchqa_sample_match_mask,
    val_metric_key as papersearchqa_val_metric_key,
)


# Backward-compatible legacy tag name. Retry exhaustion now skips the final
# failed curator attempt by default, so this tag is accepted and ignored.
EXPERIMENT_SKIP_PERFECT_PRETRAIN_AND_FAILED_CURATOR = (
    "skip-perfect-pretrain-and-failed-curator"
)
LEGACY_IGNORED_EXPERIMENTS = frozenset({
    EXPERIMENT_SKIP_PERFECT_PRETRAIN_AND_FAILED_CURATOR,
})
SUPPORTED_EXPERIMENTS = frozenset()
ACCEPTED_EXPERIMENTS = SUPPORTED_EXPERIMENTS | LEGACY_IGNORED_EXPERIMENTS
DEFAULT_COMMIT_LAST_FAILED_CURATOR_ATTEMPT = False
DEFAULT_REFLECTOR_RETRY_ROUNDS = 3
SKIP_REASON_MAX_RETRY_EXHAUSTED_SKIP_LAST_EXPERIMENT = (
    "max_retry_exhausted_skip_last_experiment"
)
REFLECTOR_RETRY_SKIP_CURATOR_POST_CHECK_REASON = (
    "reflector_retry_skip_post_gt_pre"
)

def _default_sample_doc_id(sample: Dict[str, Any]) -> str:
    return str(sample.get("PMID", "") or "")


def _default_sample_log_identity(sample: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "pmid": str(sample.get("PMID", "") or ""),
        "gene": str(sample.get("Gene", "") or ""),
    }


def _default_format_sample_log_label(sample: Dict[str, Any]) -> str:
    identity = _default_sample_log_identity(sample)
    return f"PMID={identity.get('pmid', '')}, Gene={identity.get('gene', '')}"


def _default_sample_match_mask(df: pd.DataFrame, sample: Dict[str, Any]) -> pd.Series:
    pmid = str(sample.get("PMID", "") or "")
    gene = str(sample.get("Gene", "") or "")
    disease = str(sample.get("Disease", "") or "")
    mask = pd.Series(True, index=df.index)

    if "Gene" in df.columns:
        mask &= df["Gene"].fillna("").astype(str) == gene
    if "Disease" in df.columns:
        mask &= df["Disease"].fillna("").astype(str) == disease
    if "PMID" in df.columns:
        mask &= df["PMID"].fillna("").astype(str) == pmid
    return mask


def format_sample_log_label(sample, task):
    if is_practice_task(task):
        return practice_format_sample_log_label(sample, task)
    if is_papersearchqa_task(task):
        return papersearchqa_format_sample_log_label(sample, task)
    if is_retro_task(task):
        return format_retro_sample_log_label(sample, task)
    return _default_format_sample_log_label(sample)

def parse_prediction_with_scorer(scorer, predicted):
    if is_practice_task(getattr(scorer, "task", None)):
        return practice_parse_prediction_with_scorer(scorer, predicted)
    if is_papersearchqa_task(getattr(scorer, "task", None)):
        return papersearchqa_parse_prediction_with_scorer(scorer, predicted)
    if is_retro_task(getattr(scorer, "task", None)):
        return parse_retro_prediction(scorer, predicted)
    return scorer.extract_structure(predicted)

def primary_metric_label(task):
    if is_practice_task(task):
        return practice_primary_metric_label(task)
    if is_papersearchqa_task(task):
        return papersearchqa_primary_metric_label(task)
    if is_retro_task(task):
        return retro_primary_metric_label(task)
    return "IoU"

def sample_doc_id(sample, task):
    if is_practice_task(task):
        return practice_sample_doc_id(sample, task)
    if is_papersearchqa_task(task):
        return papersearchqa_sample_doc_id(sample, task)
    if is_retro_task(task):
        return retro_sample_doc_id(sample, task)
    return _default_sample_doc_id(sample)

def sample_log_identity(sample, task):
    if is_practice_task(task):
        return practice_sample_log_identity(sample, task)
    if is_papersearchqa_task(task):
        return papersearchqa_sample_log_identity(sample, task)
    if is_retro_task(task):
        return retro_sample_log_identity(sample, task)
    return _default_sample_log_identity(sample)

def sample_match_mask(df, sample, task):
    if is_practice_task(task):
        return practice_sample_match_mask(df, sample, task)
    if is_papersearchqa_task(task):
        return papersearchqa_sample_match_mask(df, sample, task)
    if is_retro_task(task):
        return retro_sample_match_mask(df, sample, task)
    return _default_sample_match_mask(df, sample)

def val_metric_key(task):
    if is_practice_task(task):
        return practice_val_metric_key(task)
    if is_papersearchqa_task(task):
        return papersearchqa_val_metric_key(task)
    if is_retro_task(task):
        return retro_val_metric_key(task)
    return "val_avg_iou"


def _resolve_rule_sampling_budget(
    *,
    pool_size: int,
) -> Dict[str, Optional[int]]:
    """Resolve the per-step UCB sampling budget as floor(sqrt(N))."""
    clean_pool_size = max(0, int(pool_size or 0))
    sqrt_floor_k = (
        0
        if clean_pool_size <= 0
        else int(math.floor(math.sqrt(clean_pool_size)))
    )
    resolved_k = 0
    if clean_pool_size > 0:
        resolved_k = max(1, sqrt_floor_k)
        resolved_k = min(clean_pool_size, resolved_k)
    return {
        "pool_size": clean_pool_size,
        "sqrt_floor_k": sqrt_floor_k,
        "sample_k": resolved_k,
        "resolved_k": resolved_k,
    }


def _normalize_experiments(experiments: Optional[List[str]]) -> List[str]:
    """Normalize repeated/comma-separated experiment flags.

    Legacy no-op experiment tags are accepted for backward compatibility and
    dropped from the active experiment list.
    """
    normalized: List[str] = []
    seen = set()

    for raw_value in experiments or []:
        for item in str(raw_value or "").split(","):
            clean_item = str(item or "").strip().lower()
            if not clean_item:
                continue
            if clean_item not in ACCEPTED_EXPERIMENTS:
                supported = ", ".join(sorted(ACCEPTED_EXPERIMENTS)) or "(none)"
                raise ValueError(
                    f"Unknown experiment '{clean_item}'. Accepted tags: {supported}"
                )
            if clean_item in LEGACY_IGNORED_EXPERIMENTS:
                continue
            if clean_item in seen:
                continue
            seen.add(clean_item)
            normalized.append(clean_item)
    return normalized


def _compute_rule_bootstrap_score(
    *,
    pre_score: float,
    post_score: float,
) -> Dict[str, float]:
    """Seed a new rule from the deterministic post-vs-pre seed delta."""
    clean_pre = min(1.0, max(0.0, float(pre_score or 0.0)))
    clean_post = min(1.0, max(0.0, float(post_score or 0.0)))
    raw_delta = clean_post - clean_pre
    bootstrap_score = 0.5 + 0.5 * raw_delta
    bootstrap_score = min(1.0, max(0.0, float(bootstrap_score)))
    return {
        "bootstrap_score": bootstrap_score,
        "pre_score": clean_pre,
        "post_score": clean_post,
        "raw_delta": raw_delta,
    }


def _compute_rule_sampling_reward(
    *,
    full_seed_score: float,
    sub_score: float,
) -> Dict[str, float]:
    """Score sampled rules via deterministic leave-k-out ablation."""
    clean_full = min(1.0, max(0.0, float(full_seed_score or 0.0)))
    clean_sub = min(1.0, max(0.0, float(sub_score or 0.0)))
    raw_delta = clean_full - clean_sub
    reward = 0.5 + 0.5 * raw_delta
    reward = min(1.0, max(0.0, float(reward)))
    return {
        "reward": reward,
        "full_seed_score": clean_full,
        "sub_score": clean_sub,
        "raw_delta": raw_delta,
    }


def _reflector_retry_acceptance_reason(
    *,
    reference_avg_score: float,
    retry_avg_score: float,
) -> str:
    """Accept retry batches that improve their pre-insight average score."""
    clean_reference = float(reference_avg_score or 0.0)
    clean_retry = float(retry_avg_score or 0.0)
    if clean_retry >= 1.0 - 1e-9:
        return "retry_avg_eq_one"
    if clean_retry > clean_reference + 1e-9:
        return "retry_avg_gt_prev"
    return ""


def _resolve_post_train_finalization(
    *,
    curator_ran: bool,
    accepted: bool,
    acceptance_reason: str,
    attempts_executed: int,
    max_attempts: int,
    commit_last_failed_attempt: bool = DEFAULT_COMMIT_LAST_FAILED_CURATOR_ATTEMPT,
) -> Dict[str, Any]:
    """Resolve the final commit/label semantics for post-train retries."""
    if not curator_ran:
        return {
            "acceptance_reason": "curator_not_due",
            "committed": True,
        }
    if accepted:
        return {
            "acceptance_reason": str(acceptance_reason or ""),
            "committed": True,
        }
    if int(attempts_executed or 0) >= int(max_attempts or 0):
        if not commit_last_failed_attempt:
            return {
                "acceptance_reason": SKIP_REASON_MAX_RETRY_EXHAUSTED_SKIP_LAST_EXPERIMENT,
                "committed": False,
            }
        return {
            "acceptance_reason": "max_retry_exhausted_commit_last",
            "committed": True,
        }
    return {
        "acceptance_reason": str(acceptance_reason or ""),
        "committed": False,
    }


def _resolve_curator_commit_state(
    *,
    committed: bool,
    playbook_before_curator: str,
    base_rule_store_before_curator: Optional[RuleStore],
    base_next_global_id_before_curator: int,
    last_attempt_playbook: str,
    last_attempt_rule_store: Optional[RuleStore],
    last_attempt_next_global_id: int,
    last_attempt_operations: List[Dict[str, Any]],
    last_attempt_rule_operation_results: List[Dict[str, Any]],
    last_attempt_created_rule_ids: List[str],
    last_attempt_curator_playbook_updated: bool,
) -> Dict[str, Any]:
    """Resolve which curator state becomes the committed training state."""
    if committed:
        return {
            "playbook": last_attempt_playbook,
            "rule_store": (
                last_attempt_rule_store.clone()
                if last_attempt_rule_store is not None
                else None
            ),
            "next_global_id": int(last_attempt_next_global_id),
            "operations": list(last_attempt_operations),
            "rule_operation_results": list(last_attempt_rule_operation_results),
            "created_rule_ids": list(last_attempt_created_rule_ids),
            "playbook_updated": bool(last_attempt_curator_playbook_updated),
        }

    return {
        "playbook": playbook_before_curator,
        "rule_store": (
            base_rule_store_before_curator.clone()
            if base_rule_store_before_curator is not None
            else None
        ),
        "next_global_id": int(base_next_global_id_before_curator),
        "operations": [],
        "rule_operation_results": [],
        "created_rule_ids": [],
        "playbook_updated": False,
    }


def _resolve_post_train_playbook_rule_ids(
    *,
    rule_store: RuleStore,
    sampled_rule_ids: List[str],
    rule_operation_results: List[Dict[str, Any]],
) -> List[str]:
    """Build the attribution playbook for post-train evaluation.

    The post-train agent should see the sampled subset that drove this round,
    plus any newly added or modified rules created by the curator. If a sampled
    rule was modified this round, use the current active family head rather than
    the retired pre-curation draft.
    """
    resolved_ids: List[str] = []
    seen_ids = set()

    def _append_active_rule(rule_id: Any, *, prefer_current_family_head: bool) -> None:
        clean_rule_id = str(rule_id or "").strip().strip("[]")
        if not clean_rule_id:
            return
        candidate_rule = rule_store.get(clean_rule_id)
        if prefer_current_family_head or not candidate_rule or candidate_rule.state != "active":
            family_head = rule_store.family_current_head(
                rule_store.family_root_id(clean_rule_id)
            )
            if family_head is not None:
                candidate_rule = family_head
        if not candidate_rule or candidate_rule.state != "active" or not str(candidate_rule.text or "").strip():
            return
        if candidate_rule.id in seen_ids:
            return
        seen_ids.add(candidate_rule.id)
        resolved_ids.append(candidate_rule.id)

    for sampled_rule_id in sampled_rule_ids or []:
        _append_active_rule(
            sampled_rule_id,
            prefer_current_family_head=True,
        )

    for item in rule_operation_results or []:
        status = str((item or {}).get("status", "") or "").strip()
        if status not in {"created_rule", "created_rule_version"}:
            continue
        _append_active_rule(
            (item or {}).get("rule_id"),
            prefer_current_family_head=False,
        )

    return resolved_ids


def _normalize_gt_value_for_task(field: str, value: Any, task: Any) -> Any:
    if is_papersearchqa_task(task):
        return papersearchqa_normalize_ground_truth_value(field, value)
    return str(value)


def _gt_value_present(value: Any) -> bool:
    if value is None:
        return False
    try:
        missing = pd.isna(value)
        if hasattr(missing, "all"):
            return not bool(missing.all())
        return not bool(missing)
    except (TypeError, ValueError):
        return True


def _build_gt_items_from_rows(gt_rows: pd.DataFrame, available_gt_fields: List[str], task: Any) -> List[Dict[str, Any]]:
    gt_items: List[Dict[str, Any]] = []
    for _, gt_row in gt_rows.iterrows():
        gt_item: Dict[str, Any] = {}
        for field in available_gt_fields:
            val = gt_row.get(field, '')
            if _gt_value_present(val):
                gt_item[field] = _normalize_gt_value_for_task(field, val, task)
        if 'Experimental_Category' in gt_item:
            gt_item['Experimental_Category'] = normalize_experiment_category(
                gt_item['Experimental_Category']
            )
        gt_items.append(gt_item)
    return gt_items


def sample_domain_label(sample, task):
    if is_practice_task(task):
        return infer_sample_task_family(sample, default_task=str(task or "")) or str(task or "")
    if is_papersearchqa_task(task):
        return str(sample.get("dataset_variant", "") or "papersearchqa")
    if is_retro_task(task):
        return "retro"
    return str(sample.get("Disease", "") or "")


def _sample_debug_metadata(sample: Dict[str, Any]) -> Dict[str, Any]:
    task_family = infer_sample_task_family(sample)
    if is_math_task(task_family):
        dataset = normalize_dataset_name(sample.get("dataset")) or "custom_practice"
        sample_id = str(sample.get("sample_id", "") or sample.get("source_id", "") or "unknown")
        return {
            "filename_token": (
                f"dataset_{_safe_debug_slug(dataset, default='custom_practice')}_"
                f"sample_{_safe_debug_slug(sample_id)}"
            ),
            "header_lines": [
                f"dataset: {dataset}",
                f"sample_id: {sample_id}",
                f"task_family: {task_family or 'math_reasoning'}",
            ],
        }

    if is_papersearchqa_sample(sample):
        dataset_variant = str(sample.get("dataset_variant", "") or "papersearchqa").strip()
        sample_id = str(sample.get("sample_id", "") or "unknown").strip()
        return {
            "filename_token": (
                f"dataset_{_safe_debug_slug(dataset_variant, default='papersearchqa')}_"
                f"sample_{_safe_debug_slug(sample_id)}"
            ),
            "header_lines": [
                f"dataset_variant: {dataset_variant}",
                f"sample_id: {sample_id}",
                f"task_family: papersearchqa",
            ],
        }

    target_molecule = str(sample.get("target_molecule", "") or sample.get("target", "") or "").strip()
    if target_molecule:
        level = str(sample.get("level", "") or "").strip()
        header_lines = [f"target_molecule: {target_molecule}"]
        if level:
            header_lines.append(f"level: {level}")
        return {
            "filename_token": f"target_{_safe_debug_slug(target_molecule)}",
            "header_lines": header_lines,
        }

    product_smiles = str(sample.get("product_smiles", "") or "").strip()
    reaction_type = str(sample.get("reaction_type", "") or "").strip()
    if product_smiles or reaction_type:
        header_lines = []
        if reaction_type:
            header_lines.append(f"reaction_type: {reaction_type}")
        if product_smiles:
            header_lines.append(f"product_smiles: {product_smiles}")
        token_parts = []
        if reaction_type:
            token_parts.append(f"reaction_{_safe_debug_slug(reaction_type)}")
        if product_smiles:
            token_parts.append(f"product_{_safe_debug_slug(product_smiles)}")
        return {
            "filename_token": "_".join(token_parts) or "question_sample",
            "header_lines": header_lines,
        }

    pmid = str(sample.get("PMID", "") or "").strip()
    gene = str(sample.get("Gene", "") or "").strip()
    disease = str(sample.get("Disease", "") or "").strip()
    return {
        "filename_token": (
            f"pmid_{_safe_debug_slug(pmid)}_"
            f"gene_{_safe_debug_slug(gene)}"
        ),
        "header_lines": [
            f"pmid: {pmid}",
            f"gene: {gene}",
            f"disease: {disease}",
        ],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# GT CATEGORY NORMALIZATION (from score.py logic)
# ═══════════════════════════════════════════════════════════════════════════════

def normalize_experiment_category(cat: str) -> str:
    """Normalize Experimental Category (13→11 classes).

    Merge rules (same as GDVScorer):
    - Protein interactions xxx (MI:xxxx) → Protein Interaction
    - Expression A / Expression B → Expression
    - Biochemical Function A / Biochemical Function B → Biochemical Function
    """
    if not cat:
        return cat
    cat_lower = str(cat).lower().strip()
    if cat_lower.startswith('protein interactions'):
        return 'Protein Interaction'
    if cat_lower in ('expression a', 'expression b'):
        return 'Expression'
    if cat_lower in ('biochemical function a', 'biochemical function b'):
        return 'Biochemical Function'
    return cat


def resolve_initial_playbook(
    task: str,
    initial_playbook_path: Optional[str] = None,
) -> Tuple[str, Optional[str]]:
    """Load an optional starting playbook for a fresh training run."""
    if isinstance(initial_playbook_path, str):
        normalized = initial_playbook_path.strip()
        if normalized.lower() in {"", "none", "null"}:
            initial_playbook_path = None
        else:
            initial_playbook_path = normalized

    if not initial_playbook_path:
        return get_empty_playbook(task), None

    resolved_path = os.path.abspath(initial_playbook_path)
    if not os.path.isfile(resolved_path):
        raise FileNotFoundError(f"Initial playbook not found: {resolved_path}")

    with open(resolved_path, "r", encoding="utf-8") as f:
        playbook = f.read().strip()

    if not playbook:
        print(f"Warning: initial playbook is empty, falling back to the default template: {resolved_path}")
        return get_empty_playbook(task), resolved_path

    return playbook, resolved_path


def _ensure_retro_target_in_question(question_text: str, sample: Dict[str, Any]) -> str:
    """Append an explicit target marker for Retro-R1 prompts when missing."""
    question = str(question_text or "").strip()
    is_retro_sample = (
        "target_molecule" in sample
        or str(sample.get("SOP", "") or sample.get("sop_version", "") or "").strip().lower() == "retro"
    )
    if not is_retro_sample:
        return question

    target = str(sample.get("target_molecule", "") or sample.get("target", "") or "").strip()
    if not target:
        return question

    lowered = question.lower()
    if "the target molecule is" in lowered or "target_molecule=" in lowered or "target_molecule:" in lowered:
        return question

    if not question:
        return f"The target molecule is {target}.\n\ntarget_molecule={target}"
    return f"{question}\n\ntarget_molecule={target}"



def build_messages_with_playbook(
    construct_prompt_fn,
    sample: Dict,
    sop_dir: str,
    playbook: str,
    reflection: str,
    include_reflection: bool = False,
) -> List[Dict]:
    """Wrap the task prompt in the agent-facing ACE prompt template."""
    raw_question = str(sample.get("question", "") or "").strip()
    sample_task_family = infer_sample_task_family(sample)
    if raw_question:
        raw_question = augment_question_for_sample(raw_question, sample, default_task=sample_task_family)
        messages = construct_prompt_fn(
            question=raw_question,
            context="",
            config_dir=sop_dir,
        )
    else:
        gene = sample.get('Gene', sample.get('gene', ''))
        disease = sample.get('Disease', sample.get('disease', ''))
        moi = sample.get('MOI', sample.get('moi', ''))
        sop = sample.get('SOP', sample.get('sop_version', ''))

        messages = construct_prompt_fn(
            gene=gene,
            disease=disease,
            moi=moi,
            sop_version=sop,
            context="",  # Agent mode: no pre-loaded text, uses tools
            config_dir=sop_dir,
        )

    # Build question text from original prompt constructor output
    if raw_question:
        question_text = raw_question
    else:
        question_parts = [m.get('content', '') for m in messages if m.get('role') == 'user']
        if not question_parts:
            question_parts = [m.get('content', '') for m in messages if m.get('role') != 'system']
        question_text = "\n\n".join([p for p in question_parts if p]).strip()
    question_text = _ensure_retro_target_in_question(question_text, sample)

    is_retro = (
        "target_molecule" in sample
        or str(sample.get("SOP", "") or sample.get("sop_version", "") or "").strip().lower() == "retro"
    )
    if is_retro and ACE_RETRO_AGENT_USER_PROMPT:
        ace_user_prompt = ACE_RETRO_AGENT_USER_PROMPT
    elif is_math_task(sample_task_family):
        ace_user_prompt = (
            ACE_MATH_AGENT_USER_PROMPT_WITH_REFLECTION
            if include_reflection
            else ACE_MATH_AGENT_USER_PROMPT
        )
    elif is_papersearchqa_sample(sample):
        ace_user_prompt = (
            ACE_PAPERSEARCHQA_AGENT_USER_PROMPT_WITH_REFLECTION
            if include_reflection
            else ACE_PAPERSEARCHQA_AGENT_USER_PROMPT
        )
    else:
        ace_user_prompt = (
            ACE_AGENT_USER_PROMPT_WITH_REFLECTION
            if include_reflection
            else ACE_AGENT_USER_PROMPT
        )

    ace_user_content = ace_user_prompt.format(
        playbook=playbook,
        reflection=reflection,
        question=question_text,
    )

    # Replace the first user message with ACE structured prompt. If no user
    # message exists, append one.
    user_replaced = False
    for msg in messages:
        if msg.get('role') == 'user':
            msg['content'] = ace_user_content
            user_replaced = True
            break
    if not user_replaced:
        messages.append({'role': 'user', 'content': ace_user_content})

    return messages


# ═══════════════════════════════════════════════════════════════════════════════
# BINARY CORRECTNESS EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_is_correct(
    scorer,
    pred_parsed,
    gt_data_for_scorer: List[Dict],
    task: str,
) -> Tuple[bool, float, Dict]:
    """
    Score one parsed prediction.

    The training loop compares batch averages of ``primary_score`` and records
    ``is_correct`` in logs, reflector metadata, and summaries.

    Returns:
        (is_correct, primary_score, component_scores)
    """
    if is_practice_task(task):
        return evaluate_practice_prediction(scorer, pred_parsed, gt_data_for_scorer)
    if is_papersearchqa_task(task):
        return evaluate_papersearchqa_prediction(pred_parsed, gt_data_for_scorer)
    if is_retro_task(task):
        return evaluate_retro_prediction(pred_parsed, gt_data_for_scorer)

    if not pred_parsed or not gt_data_for_scorer:
        return False, 0.0, {}

    if isinstance(pred_parsed, list):
        if any(not isinstance(item, dict) for item in pred_parsed):
            print("  ⚠ Scoring skipped: parsed prediction must be a dict or list of dicts.")
            return False, 0.0, {}
    elif not isinstance(pred_parsed, dict):
        print("  ⚠ Scoring skipped: parsed prediction must be a dict or list of dicts.")
        return False, 0.0, {}

    try:
        # Normalize pred categories
        if isinstance(pred_parsed, list):
            for item in pred_parsed:
                if 'Experimental Category' in item:
                    item['Experimental Category'] = normalize_experiment_category(
                        item['Experimental Category']
                    )
        elif isinstance(pred_parsed, dict):
            if 'Experimental Category' in pred_parsed:
                pred_parsed['Experimental Category'] = normalize_experiment_category(
                    pred_parsed['Experimental Category']
                )

        result = scorer.score_experiment(pred_parsed, gt_data_for_scorer)
        overall_score = result.get('score', 0.0)
        component_scores = result.get('component_scores', {})

        # Binary threshold: IoU must be exactly 1.0 for "correct"
        if task == 'experimental_evidence':
            iou = component_scores.get('Experimental Category IoU', 0.0)
            is_correct = (iou == 1.0)
            primary_score = iou
        else:
            is_correct = (overall_score == 1.0)
            primary_score = overall_score

        return is_correct, primary_score, component_scores

    except Exception as e:
        print(f"  ⚠ Scoring error: {e}")
        return False, 0.0, {}


def _format_component_scores_for_logging(component_scores: Dict[str, Any]) -> Dict[str, Any]:
    """Round numeric component scores while preserving string diagnostics."""
    formatted = {}
    for key, value in (component_scores or {}).items():
        if isinstance(value, Real) and not isinstance(value, bool):
            formatted[key] = round(float(value), 4)
        else:
            formatted[key] = value
    return formatted


def _build_agent_instance(
    *,
    agent_cls,
    agent_model_cls,
    model_name,
    vlm_model_name,
    content_base_dir,
):
    """Instantiate a fresh agent (and optional VLM) for one rollout."""
    vlm_model = None
    if vlm_model_name and str(vlm_model_name).lower() not in ("none", "null", ""):
        vlm_model = agent_model_cls(model_name=vlm_model_name)

    model = agent_model_cls(model_name=model_name)
    
    # RetroAgent has a slightly different constructor due to Retro-R1 integration
    if agent_cls.__name__ == "RetroAgent":
        return agent_cls(
            model=model,
            content_base_dir=content_base_dir,
            system_prompt_ext=None,
            vlm_model=vlm_model,
            topk=10,
        )
        
    return agent_cls(
        model=model,
        content_base_dir=content_base_dir,
        vlm_model=vlm_model,
    )


def _prewarm_shared_agent_resources(
    *,
    agent_cls,
    content_base_dir: str,
) -> None:
    """Warm shared heavy resources once on the main thread before parallel rollouts."""
    if getattr(agent_cls, "__name__", "") != "RetroAgent":
        return

    warm_agent = agent_cls(
        model=object(),
        content_base_dir=content_base_dir,
        system_prompt_ext=None,
        vlm_model=None,
    )
    warm_agent._ensure_tools()


def _collect_generation_outputs(
    agent_result: Dict[str, Any],
    scorer,
) -> Dict[str, Any]:
    """Extract prediction, parsed structure, bullets, and raw traces from one rollout."""
    predicted = extract_agent_answer(agent_result)
    all_responses = agent_result.get("all_responses", []) or []
    raw_trajectory = agent_result.get("trajectory", []) or []
    reasoning_trace = serialize_reason_tool_trace(all_responses)

    bullet_ids = sorted(set(re.findall(r"\[rule-\d+\]", reasoning_trace)))

    pred_parsed = None
    try:
        task = getattr(scorer, "task", None)
        if hasattr(scorer, "task") and is_retro_task(task):
            pred_parsed = summarize_retro_run_output(agent_result)
        else:
            pred_parsed = parse_prediction_with_scorer(scorer, predicted)
    except Exception:
        pass

    return {
        "predicted": predicted,
        "pred_parsed": pred_parsed,
        "raw_trajectory": raw_trajectory,
        "all_responses": all_responses,
        "token_usage": agent_result.get("token_usage", {}),
        "num_turns": agent_result.get("num_turns", 0),
        "bullet_ids": bullet_ids,
    }


def _normalize_anchor_turn(anchor_turn: Any) -> int:
    """Best-effort conversion of anchor turns to an integer."""
    try:
        if anchor_turn is None:
            return -1
        return int(anchor_turn)
    except (TypeError, ValueError):
        return -1


def _compact_debug_text(value: Any, *, max_len: int = 400) -> str:
    """Normalize whitespace and truncate long values for readable text logs."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    if not text:
        return "(empty)"
    if len(text) <= max_len:
        return text
    return f"{text[:max_len - 3]}..."


def _safe_debug_slug(value: Any, *, default: str = "unknown") -> str:
    """Convert arbitrary metadata to a filename-safe token."""
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "")).strip("._-")
    if not text:
        return default
    return text[:80]


def _format_debug_action(action: Any) -> str:
    """Render one action dict as compact debug text."""
    if not isinstance(action, dict):
        return "(none)"

    name = str(action.get("name") or "").strip() or "(unnamed)"
    parameters = action.get("parameters", {})
    if not parameters:
        return name

    try:
        params_text = json.dumps(parameters, ensure_ascii=False, sort_keys=True)
    except TypeError:
        params_text = str(parameters)
    return f"{name} {params_text}"


def _format_candidate_debug_block(candidate: Dict[str, Any]) -> str:
    """Format one candidate trajectory in a readable step-by-step text block."""
    lines = [
        f"candidate_id: {candidate.get('candidate_id')}",
        f"branch_role: {candidate.get('branch_role', 'unknown')}",
        f"parent_id: {_normalize_anchor_turn(candidate.get('parent_id'))}",
        f"anchor_turn: {_normalize_anchor_turn(candidate.get('anchor_turn'))}",
        f"selection_reason: {candidate.get('branch_selection_reason', '(empty)')}",
        f"selection_score: {candidate.get('branch_selection_score', 0.0)}",
        f"num_turns: {candidate.get('num_turns', 0)}",
        f"primary_score: {round(float(candidate.get('primary_score', 0.0) or 0.0), 4)}",
        f"is_correct: {bool(candidate.get('is_correct', False))}",
        f"bullet_ids: {candidate.get('bullet_ids', [])}",
        f"anchor_state: {_compact_debug_text(candidate.get('anchor_state'), max_len=600)}",
        "",
        "[final_answer]",
        _compact_debug_text(candidate.get("predicted", ""), max_len=4000),
        "",
        "[trajectory]",
    ]

    trajectory = candidate.get("raw_trajectory", [])
    if not trajectory:
        lines.append("(no trajectory steps captured)")
        return "\n".join(lines)

    for idx, step in enumerate(trajectory):
        turn = _normalize_anchor_turn(step.get("turn", idx))
        lines.append(f"[step {turn}] thought: {_compact_debug_text(step.get('thought', ''))}")
        lines.append(f"[step {turn}] action: {_format_debug_action(step.get('action'))}")
        lines.append(
            f"[step {turn}] observation: "
            f"{_compact_debug_text(step.get('observation', ''), max_len=3000)}"
        )
        if str(step.get("answer", "") or "").strip():
            lines.append(
                f"[step {turn}] answer: "
                f"{_compact_debug_text(step.get('answer', ''), max_len=1000)}"
            )

    raw_responses = candidate.get("all_responses", [])
    if raw_responses:
        lines.append("")
        lines.append("[raw_responses]")
        for idx, response in enumerate(raw_responses):
            lines.append(f"[response {idx}] {_compact_debug_text(response, max_len=5000)}")

    return "\n".join(lines)


def _write_candidate_batch_debug_log(
    *,
    log_dir: Optional[str],
    global_step: int,
    stage_name: str,
    generation_mode: str,
    sample: Dict[str, Any],
    requested_num_candidates: int,
    candidates: List[Dict[str, Any]],
) -> Optional[str]:
    """Write one human-readable candidate batch log and return its path."""
    if not log_dir:
        return None

    os.makedirs(log_dir, exist_ok=True)
    debug_meta = _sample_debug_metadata(sample)
    filename = (
        f"step_{int(global_step):04d}_"
        f"{_safe_debug_slug(stage_name)}_"
        f"{debug_meta['filename_token']}.log"
    )
    path = os.path.join(log_dir, filename)

    lines = [
        f"step: {global_step}",
        f"stage: {stage_name}",
        f"generation_mode: {generation_mode}",
        f"requested_num_candidates: {int(requested_num_candidates)}",
        f"generated_num_candidates: {len(candidates)}",
        *debug_meta["header_lines"],
        "",
    ]

    if len(candidates) != int(requested_num_candidates):
        lines.append(
            "note: generated_num_candidates differs from requested_num_candidates. "
            "This can happen if all active trajectories terminate early."
        )
        lines.append("")

    sorted_candidates = sorted(
        candidates,
        key=lambda cand: _normalize_anchor_turn(cand.get("candidate_id")),
    )
    for idx, candidate in enumerate(sorted_candidates, start=1):
        lines.append(f"===== Candidate {idx}/{len(sorted_candidates)} =====")
        lines.append(_format_candidate_debug_block(candidate))
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")

    return path


def _write_reflector_job_debug_log(
    *,
    log_dir: Optional[str],
    global_step: int,
    round_num: int,
    sample: Dict[str, Any],
    result: Dict[str, Any],
) -> Optional[str]:
    """Write one reflector prompt/response pair for debugging."""
    if not log_dir:
        return None

    os.makedirs(log_dir, exist_ok=True)
    debug_meta = _sample_debug_metadata(sample)
    mode = _safe_debug_slug(result.get("mode", "reflector"))
    order = _normalize_anchor_turn(result.get("order"))
    label = _safe_debug_slug(result.get("label", mode))
    filename = (
        f"step_{int(global_step):04d}_"
        f"round_{int(round_num):02d}_"
        f"{mode}_{int(order):02d}_"
        f"{label}_"
        f"{debug_meta['filename_token']}.reflector.log"
    )
    path = os.path.join(log_dir, filename)

    call_info = result.get("call_info") if isinstance(result.get("call_info"), dict) else {}
    prompt_text = str(call_info.get("prompt_text", "") or "").strip()
    response_text = str(result.get("reflection_text", "") or "").strip()

    lines = [
        f"step: {global_step}",
        f"round: {round_num}",
        f"mode: {result.get('mode', '')}",
        f"label: {result.get('label', '')}",
        *debug_meta["header_lines"],
        f"prompt_name: {str(call_info.get('prompt_name', '') or '').strip() or '(unknown)'}",
        f"call_time: {round(float(call_info.get('call_time', 0.0) or 0.0), 4)}",
        f"prompt_tokens: {int(call_info.get('prompt_tokens', 0) or 0)}",
        f"completion_tokens: {int(call_info.get('completion_tokens', 0) or 0)}",
        "",
        "===== Reflector Prompt =====",
        prompt_text or "(empty)",
        "",
        "===== Reflector Raw Response =====",
        response_text or "(empty)",
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")

    return path


def _write_curator_debug_log(
    *,
    log_dir: Optional[str],
    global_step: int,
    sample: Dict[str, Any],
    call_info: Dict[str, Any],
    operations: List[Dict[str, Any]],
    attempt_label: str = "",
) -> Optional[str]:
    """Write one curator prompt/response pair for debugging."""
    if not log_dir:
        return None

    os.makedirs(log_dir, exist_ok=True)
    debug_meta = _sample_debug_metadata(sample)
    attempt_token = _safe_debug_slug(attempt_label)
    filename = (
        f"step_{int(global_step):04d}_"
        + (f"{attempt_token}_" if attempt_token else "")
        + f"{debug_meta['filename_token']}.curator.log"
    )
    path = os.path.join(log_dir, filename)

    prompt_text = str((call_info or {}).get("prompt_text", "") or "").strip()
    response_text = str((call_info or {}).get("response_text", "") or "").strip()

    lines = [
        f"step: {global_step}",
        f"attempt_label: {attempt_label or '(default)'}",
        *debug_meta["header_lines"],
        f"prompt_name: {str((call_info or {}).get('prompt_name', '') or '').strip() or '(unknown)'}",
        f"call_time: {round(float((call_info or {}).get('call_time', 0.0) or 0.0), 4)}",
        f"prompt_tokens: {int((call_info or {}).get('prompt_tokens', 0) or 0)}",
        f"completion_tokens: {int((call_info or {}).get('completion_tokens', 0) or 0)}",
        f"parse_success: {(call_info or {}).get('parse_success', None)}",
        f"parse_error: {str((call_info or {}).get('parse_error', '') or '').strip() or '(none)'}",
        f"operation_error: {str((call_info or {}).get('operation_error', '') or '').strip() or '(none)'}",
        "",
        "===== Curator Prompt =====",
        prompt_text or "(empty)",
        "",
        "===== Curator Raw Response =====",
        response_text or "(empty)",
        "",
        "===== Applied Operations =====",
        json.dumps(operations or [], indent=2, ensure_ascii=False),
    ]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")

    return path

def _build_reflector_candidate_view(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Build the compact reflector-facing view of one candidate trajectory."""
    pred_parsed = candidate.get("pred_parsed")
    predicted = candidate.get("predicted", "")
    predicted_answer = format_ground_truth(pred_parsed) if pred_parsed else predicted

    return {
        "candidate_id": candidate.get("candidate_id"),
        "parent_id": candidate.get("parent_id", -1),
        "is_correct": candidate.get("is_correct", False),
        "primary_score": round(float(candidate.get("primary_score", 0.0) or 0.0), 4),
        "predicted_answer": predicted_answer,
        "trajectory": copy.deepcopy(candidate.get("raw_trajectory", [])),
        "bullet_ids": list(candidate.get("bullet_ids", [])),
        "branch_role": candidate.get("branch_role"),
        "anchor_turn": candidate.get("anchor_turn"),
        "anchor_state": copy.deepcopy(candidate.get("anchor_state")),
        "branch_selection_reason": candidate.get("branch_selection_reason"),
        "branch_selection_score": candidate.get("branch_selection_score"),
        "num_turns": candidate.get("num_turns", 0),
    }


def _is_seed_candidate(node: Dict[str, Any]) -> bool:
    """Whether one candidate/root corresponds to the original seed trajectory."""
    return (
        str(node.get("branch_role") or "").strip().lower() == "seed"
        or _normalize_anchor_turn(node.get("parent_id")) == -1
    )


def _trajectory_root_label(node: Dict[str, Any]) -> str:
    """Stable label for the root of one trajectory tree."""
    candidate_id = _normalize_anchor_turn(node.get("candidate_id"))
    if _is_seed_candidate(node):
        return "Seed branch"
    if candidate_id >= 0:
        return f"Root branch {candidate_id}"
    return "Root branch"


def _trajectory_mainline_label(node: Dict[str, Any]) -> str:
    """Stable label for continuing along one existing branch after a split."""
    candidate_id = _normalize_anchor_turn(node.get("candidate_id"))
    if _is_seed_candidate(node):
        return "Continue seed branch"
    if candidate_id >= 0:
        return f"Continue Branch {candidate_id}"
    return "Continue branch"


def _trajectory_child_label(node: Dict[str, Any]) -> str:
    """Stable label for a newly spawned child branch."""
    candidate_id = _normalize_anchor_turn(node.get("candidate_id"))
    if candidate_id >= 0:
        return f"Branch {candidate_id}"
    return "Branch"


def _sort_candidate_children(children: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Sort child trajectories by branch turn, then creation order."""
    return sorted(
        children,
        key=lambda child: (
            _normalize_anchor_turn(child.get("anchor_turn")),
            _normalize_anchor_turn(child.get("candidate_id")),
        ),
    )


def _build_candidate_forest(
    candidates: List[Dict[str, Any]],
) -> Tuple[Dict[Any, Dict[str, Any]], List[Dict[str, Any]]]:
    """Build a candidate forest with direct-child links for branch-event traversal."""
    nodes: Dict[Any, Dict[str, Any]] = {}
    roots: List[Dict[str, Any]] = []

    for cand in candidates:
        node = copy.deepcopy(cand)
        node["children"] = []
        nodes[node.get("candidate_id")] = node

    for node in nodes.values():
        parent_id = _normalize_anchor_turn(node.get("parent_id"))
        if parent_id != -1 and parent_id in nodes:
            nodes[parent_id]["children"].append(node)
        else:
            roots.append(node)

    for node in nodes.values():
        node["children"] = _sort_candidate_children(node.get("children", []))

    roots.sort(key=lambda node: _normalize_anchor_turn(node.get("candidate_id")))
    return nodes, roots


def _steps_after_turn(
    trajectory: Any,
    exclusive_turn: int,
    *,
    end_turn: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Return copied steps strictly after one turn, optionally capped at end_turn."""
    if not isinstance(trajectory, list):
        return []

    steps: List[Dict[str, Any]] = []
    for step in trajectory:
        if not isinstance(step, dict):
            continue
        turn = _normalize_anchor_turn(step.get("turn"))
        if turn <= exclusive_turn:
            continue
        if end_turn is not None and turn > end_turn:
            continue
        steps.append(copy.deepcopy(step))
    return steps


def _child_groups_by_anchor_turn(node: Dict[str, Any]) -> List[Tuple[int, List[Dict[str, Any]]]]:
    """Group one node's direct children by the branch turn on the parent path."""
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for child in node.get("children", []):
        anchor_turn = _normalize_anchor_turn(child.get("anchor_turn"))
        grouped.setdefault(anchor_turn, []).append(child)

    groups: List[Tuple[int, List[Dict[str, Any]]]] = []
    for anchor_turn in sorted(grouped):
        groups.append((anchor_turn, _sort_candidate_children(grouped[anchor_turn])))
    return groups


def _next_child_group_after_turn(
    node: Dict[str, Any],
    start_turn: int,
) -> Tuple[Optional[int], List[Dict[str, Any]]]:
    """Return the next branch event that happens after start_turn on one candidate path."""
    for anchor_turn, children in _child_groups_by_anchor_turn(node):
        if anchor_turn > start_turn:
            return anchor_turn, children
    return None, []


def _steps_to_answer(node: Dict[str, Any], start_turn: int) -> int:
    """Approximate how many turns remain from this node until <answer> is emitted."""
    try:
        num_turns = int(node.get("num_turns", 0) or 0)
    except (TypeError, ValueError):
        num_turns = 0

    if num_turns > 0:
        return max(1, num_turns - max(start_turn + 1, 0))

    remaining_steps = len(_steps_after_turn(node.get("trajectory", []), start_turn))
    return max(1, remaining_steps)


def _collect_leaf_outcomes_for_continuation(
    node: Dict[str, Any],
    start_turn: int,
    branch_path: Tuple[str, ...],
) -> List[Dict[str, Any]]:
    """Collect final answers reachable from one continuation after a branch point."""
    next_turn, branch_children = _next_child_group_after_turn(node, start_turn)
    if next_turn is None:
        predicted_answer = str(node.get("predicted_answer", "") or "").strip() or "(empty)"
        return [{
            "path": list(branch_path),
            "candidate_id": node.get("candidate_id"),
            "predicted_answer": predicted_answer,
            "primary_score": round(float(node.get("primary_score", 0.0) or 0.0), 4),
            "is_correct": bool(node.get("is_correct", False)),
            "steps_to_answer": _steps_to_answer(node, start_turn),
        }]

    outcomes = _collect_leaf_outcomes_for_continuation(
        node,
        next_turn,
        branch_path + (_trajectory_mainline_label(node),),
    )
    for child in branch_children:
        outcomes.extend(
            _collect_leaf_outcomes_for_continuation(
                child,
                next_turn,
                branch_path + (_trajectory_child_label(child),),
            )
        )
    return outcomes


def _format_leaf_outcome_text(outcomes: List[Dict[str, Any]]) -> str:
    """Format leaf answers reachable from one branch tree."""
    if not outcomes:
        return "(empty)"

    parts = []
    for outcome in outcomes:
        path = " -> ".join(outcome.get("path", [])) or "Trajectory"
        predicted_answer = str(outcome.get("predicted_answer", "") or "").strip() or "(empty)"
        parts.append(f"{path}:\n{predicted_answer}")
    return "\n\n".join(parts)


def _build_branch_continuation_view(
    node: Dict[str, Any],
    start_turn: int,
) -> Dict[str, Any]:
    """Build a shared-trajectory / nested-branch view for one continuation path."""
    next_turn, branch_children = _next_child_group_after_turn(node, start_turn)
    segment_steps = _steps_after_turn(
        node.get("trajectory", []),
        start_turn,
        end_turn=next_turn,
    )

    view = {
        "view_type": "trajectory_continuation",
        "candidate_id": node.get("candidate_id"),
        "branch_role": node.get("branch_role"),
        "parent_id": node.get("parent_id"),
        "branch_label": _trajectory_root_label(node) if start_turn < 0 else None,
        "segment_steps": segment_steps,
        "branches": [],
        "final_answer": "",
    }

    if next_turn is not None:
        branches = [{
            "branch_id": 1,
            "branch_kind": "mainline",
            "candidate_id": node.get("candidate_id"),
            "branch_label": _trajectory_mainline_label(node),
            "continuation": _build_branch_continuation_view(node, next_turn),
        }]
        for idx, child in enumerate(branch_children, start=2):
            branches.append({
                "branch_id": idx,
                "branch_kind": "child",
                "candidate_id": child.get("candidate_id"),
                "branch_label": _trajectory_child_label(child),
                "continuation": _build_branch_continuation_view(child, next_turn),
            })
        view["branches"] = branches
    else:
        has_explicit_answer_step = any(
            isinstance(step, dict) and str(step.get("answer", "") or "").strip()
            for step in segment_steps
        )
        if not has_explicit_answer_step:
            view["final_answer"] = str(node.get("predicted_answer", "") or "").strip()

    return view


def _collect_tree_leaf_outcomes(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Collect leaf answers from the whole candidate forest."""
    _, roots = _build_candidate_forest(candidates)
    outcomes: List[Dict[str, Any]] = []

    for root in roots:
        prefix: Tuple[str, ...] = (_trajectory_root_label(root),)
        outcomes.extend(_collect_leaf_outcomes_for_continuation(root, -1, prefix))

    return outcomes


def _build_trajectory_reflection_tree(
    candidates: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build one nested branch tree with shared prefixes collapsed."""
    _, roots = _build_candidate_forest(candidates)
    root_views = [
        _build_branch_continuation_view(root, -1)
        for root in roots
    ]
    return {
        "tree_type": "trajectory_tree",
        "roots": root_views,
    }


def _format_trajectory_tree_predictions(candidates: List[Dict[str, Any]]) -> str:
    """Format leaf answers from the whole tree for trajectory reflection."""
    return _format_leaf_outcome_text(_collect_tree_leaf_outcomes(candidates))


def _format_trajectory_tree_evaluation(
    candidates: List[Dict[str, Any]],
    *,
    task: str,
) -> str:
    """Format per-path scores so the reflector knows which answers are correct."""
    outcomes = _collect_tree_leaf_outcomes(candidates)
    if not outcomes:
        return "(No evaluation captured)"

    metric_label = primary_metric_label(task)
    scores = [float(outcome.get("primary_score", 0.0) or 0.0) for outcome in outcomes]
    num_correct = sum(1 for outcome in outcomes if outcome.get("is_correct"))

    lines = [
        f"Average {metric_label}: {sum(scores) / len(scores):.4f}",
        f"Correct trajectories: {num_correct}/{len(outcomes)}",
        f"Any correct trajectory: {bool(num_correct)}",
        "Leaf trajectory results:",
    ]
    for outcome in outcomes:
        path = " -> ".join(outcome.get("path", [])) or "Trajectory"
        lines.append(
            f"- {path}: {metric_label}={float(outcome.get('primary_score', 0.0) or 0.0):.4f} | "
            f"is_correct={bool(outcome.get('is_correct', False))}"
        )
    return "\n".join(lines)


def _format_group_candidate_predictions(candidates: List[Dict[str, Any]]) -> str:
    """Format grouped candidate answers for flat independent-sample batches."""
    if not candidates:
        return "(No predictions captured)"

    parts = []
    for cand in sorted(
        candidates,
        key=lambda item: _normalize_anchor_turn(item.get("candidate_id")),
    ):
        predicted_answer = str(cand.get("predicted_answer", "") or "").strip() or "(empty)"
        parts.append(
            f"Candidate {cand.get('candidate_id', '?')} | "
            f"score={float(cand.get('primary_score', 0.0) or 0.0):.4f} | "
            f"is_correct={bool(cand.get('is_correct', False))}\n"
            f"{predicted_answer}"
        )
    return "\n\n".join(parts)


def _format_group_candidate_evaluation(
    candidates: List[Dict[str, Any]],
    *,
    task: str,
) -> str:
    """Format per-candidate scores for grouped independent-sample reflection."""
    if not candidates:
        return "(No evaluation captured)"

    metric_label = primary_metric_label(task)
    scores = [float(cand.get("primary_score", 0.0) or 0.0) for cand in candidates]
    num_correct = sum(1 for cand in candidates if cand.get("is_correct"))

    lines = [
        f"Average {metric_label}: {sum(scores) / len(scores):.4f}",
        f"Correct trajectories: {num_correct}/{len(candidates)}",
        f"Any correct trajectory: {bool(num_correct)}",
        "Candidate trajectory results:",
    ]
    for cand in sorted(
        candidates,
        key=lambda item: _normalize_anchor_turn(item.get("candidate_id")),
    ):
        lines.append(
            f"- Candidate {cand.get('candidate_id', '?')}: "
            f"{metric_label}={float(cand.get('primary_score', 0.0) or 0.0):.4f} | "
            f"is_correct={bool(cand.get('is_correct', False))}"
        )
    return "\n".join(lines)

# ═══════════════════════════════════════════════════════════════════════════════
# _train_single_sample  (core 4-step loop for agent-only training)
# ═══════════════════════════════════════════════════════════════════════════════

def _train_single_sample(
    *,
    # Agent generator
    agent_cls,  # CurationAgent class (or None)
    agent_model_cls,  # APIModel class (or None)
    model_name: str,
    vlm_model_name: Optional[str],
    content_base_dir: str,
    # Prompt construction
    construct_prompt_fn,
    sample: Dict,
    sop_dir: str,
    img_dir: str,
    # Playbook state
    playbook: str,
    next_global_id: int,
    # Reflector / Curator
    reflector: Reflector,
    curator: Curator,
    # Scoring
    scorer,
    gt_data_for_scorer: List[Dict],
    task: str,
    # Config
    num_candidates: int,
    gen_temperature: float,
    max_turns: int,
    curator_frequency: int,
    max_retry: int,
    reflector_retry: bool,
    global_step: int,
    verbose: bool,
    trajectory_debug_log_dir: Optional[str] = None,
    reflector_debug_log_dir: Optional[str] = None,
    curator_debug_log_dir: Optional[str] = None,
    branch_rate: float = 0.5,  # Distance-based branching rate
    branch_prob_cap: float = 0.8,
    seed_temperature: Optional[float] = None,
    branch_temperature: Optional[float] = None,
    trajectory_batch_mode: str = "tree",
    rule_store: Optional[RuleStore] = None,
    rule_score_alpha: float = 0.2,
    ucb_exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
    rule_selection_policy: str = "ucb",
    curator_score_mode: str = "lcb",
    ablation_seed: int = 42,
    experiments: Optional[List[str]] = None,
) -> Tuple[str, str, Dict[str, Any], str, int, Optional[RuleStore]]:
    """
    Train on a single sample with the full 4-step ACE loop.

    Returns:
        (pre_train_answer, post_train_answer, tracking_dict,
         updated_playbook, updated_next_global_id, updated_rule_store)
    """
    tracking = {}
    sample_pmid = str(sample.get("PMID", ""))
    trajectory_batch_mode = str(trajectory_batch_mode or "tree").strip().lower()
    if trajectory_batch_mode != "tree":
        raise ValueError(
            "training only supports trajectory_batch_mode='tree' after the "
            "full-playbook rule-valuation refactor"
        )
    max_retry = min(3, max(1, int(max_retry or 1)))
    reflector_retry_enabled = bool(reflector_retry)
    resolved_seed_temperature = float(
        gen_temperature if seed_temperature is None else seed_temperature
    )
    resolved_branch_temperature = float(
        gen_temperature if branch_temperature is None else branch_temperature
    )
    generation_mode = "online_tree_branching"
    resolved_rule_sample_k = 0
    num_rules_in_sampling_pool = 0
    sqrt_floor_rule_sample_k = 0
    sampled_rules = []
    sampled_rule_ids: List[str] = []
    experiments = _normalize_experiments(experiments)
    base_rule_store_before_step = rule_store.clone() if rule_store is not None else None
    if base_rule_store_before_step is not None:
        base_rule_store_before_step.refresh_rule_confidence_scores(
            exploration=float(ucb_exploration)
        )
        num_rules_in_sampling_pool = len(base_rule_store_before_step.sampling_pool_rules())
        budget = _resolve_rule_sampling_budget(
            pool_size=num_rules_in_sampling_pool,
        )
        sqrt_floor_rule_sample_k = int(budget.get("sqrt_floor_k") or 0)
        resolved_rule_sample_k = int(budget["resolved_k"] or 0)
        sampled_rules = base_rule_store_before_step.select_rules_for_step(
            k=resolved_rule_sample_k,
            exploration=float(ucb_exploration),
            policy=rule_selection_policy,
            step=global_step,
            random_seed=int(ablation_seed),
        )
        sampled_rule_ids = [rule.id for rule in sampled_rules]
        playbook = base_rule_store_before_step.render_active_playbook()
        print(
            "  Rule sampling budget: "
            f"pool_size={num_rules_in_sampling_pool} | "
            f"sqrt_floor_k={sqrt_floor_rule_sample_k} | "
            f"resolved_k={resolved_rule_sample_k}"
        )
        if sampled_rule_ids:
            print(
                "  Parallel rule sampling: "
                f"{len(sampled_rule_ids)} rules via "
                f"{str(rule_selection_policy).upper()} "
                f"({', '.join(sampled_rule_ids[:8])}"
                f"{'...' if len(sampled_rule_ids) > 8 else ''})"
            )
        else:
            print("  Parallel rule sampling: no active rules available; skipping ablation.")

    def _empty_run_output() -> Dict[str, Any]:
        return {
            "bullet_ids": [],
            "predicted": "",
            "pred_parsed": None,
            "raw_trajectory": [],
            "all_responses": [],
            "token_usage": {},
            "num_turns": 0,
        }

    def _make_agent():
        return _build_agent_instance(
            agent_cls=agent_cls,
            agent_model_cls=agent_model_cls,
            model_name=model_name,
            vlm_model_name=vlm_model_name,
            content_base_dir=content_base_dir,
        )

    def _candidate_from_run_output(
        run_output: Dict[str, Any],
        *,
        candidate_idx: int,
        branch_role: str,
        parent_id: int = -1,
        anchor_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        pred_parsed = run_output.get("pred_parsed")
        is_correct, primary_score, component_scores = evaluate_is_correct(
            scorer, pred_parsed, gt_data_for_scorer, task,
        )
        stored_pred_parsed = None if is_retro_task(task) else pred_parsed
        candidate = {
            "candidate_id": candidate_idx,
            "bullet_ids": run_output.get("bullet_ids", []),
            "predicted": run_output.get("predicted", ""),
            "pred_parsed": stored_pred_parsed,
            "raw_trajectory": run_output.get("raw_trajectory", []),
            "all_responses": run_output.get("all_responses", []),
            "token_usage": run_output.get("token_usage", {}),
            "num_turns": run_output.get("num_turns", 0),
            "is_correct": is_correct,
            "primary_score": primary_score,
            "component_scores": component_scores,
            "branch_role": branch_role,
            "parent_id": parent_id,
            "anchor_turn": None,
            "anchor_state": None,
            "branch_selection_reason": None,
            "branch_selection_score": None,
        }
        if anchor_meta:
            candidate.update({
                "anchor_turn": anchor_meta.get("anchor_turn"),
                "anchor_state": copy.deepcopy(anchor_meta.get("anchor_state")),
                "branch_selection_reason": anchor_meta.get("selection_reason"),
                "branch_selection_score": anchor_meta.get("selection_score"),
            })
        return candidate

    def _run_branch_rollout(
        *,
        reflection_text: str,
        temperature: float,
        call_tag: str,
        candidate_idx: int,
        seed_output: Dict[str, Any],
        anchor_meta: Dict[str, Any],
    ) -> Dict[str, Any]:
        try:
            agent = _make_agent()
            base_messages = build_messages_with_playbook(
                construct_prompt_fn=construct_prompt_fn,
                sample=sample,
                sop_dir=sop_dir,
                playbook=playbook,
                reflection=reflection_text,
                include_reflection=reflector_retry_enabled,
            )
            replayed_messages, prefix_responses, prefix_trajectory = replay_prefix_to_anchor(
                agent,
                base_messages,
                seed_output.get("all_responses", []),
                seed_output.get("raw_trajectory", []),
                int(anchor_meta.get("anchor_turn", -1)),
            )
            branch_result = continue_from_branch(
                agent,
                replayed_messages,
                sample_pmid,
                max_turns=max_turns,
                start_turn=max(0, int(anchor_meta.get("anchor_turn", -1)) + 1),
                temperature=temperature,
                verbose=verbose,
                prefix_responses=prefix_responses,
                prefix_trajectory=prefix_trajectory,
            )
            branch_output = _collect_generation_outputs(branch_result, scorer)
        except Exception as e:
            print(f"    Branch error [{call_tag}_k{candidate_idx}]: {e}")
            branch_output = _empty_run_output()

        return _candidate_from_run_output(
            branch_output,
            candidate_idx=candidate_idx,
            branch_role="branch",
            parent_id=_normalize_anchor_turn(seed_output.get("candidate_id")),
            anchor_meta=anchor_meta,
        )

    def _run_generation_batch(
        reflection_text: str,
        call_tag: str,
        num_runs: int,
        *,
        temperature: Optional[float] = None,
        seed_temperature: Optional[float] = None,
        branch_temperature: Optional[float] = None,
        playbook_override: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Run one generation batch using the configured batch mode."""
        k = max(1, int(num_runs))
        if trajectory_batch_mode == "group":
            batch_temperature = float(
                gen_temperature if temperature is None else temperature
            )
            return _run_group_generation_batch(
                reflection_text=reflection_text,
                call_tag=call_tag,
                num_runs=k,
                temperature=batch_temperature,
                playbook_override=playbook_override,
            )

        return _run_tree_generation_batch(
            reflection_text=reflection_text,
            call_tag=call_tag,
            num_runs=k,
            seed_temperature=float(
                resolved_seed_temperature if seed_temperature is None else seed_temperature
            ),
            branch_temperature=float(
                resolved_branch_temperature if branch_temperature is None else branch_temperature
            ),
            playbook_override=playbook_override,
        )

    def _run_group_generation_batch(
        reflection_text: str,
        call_tag: str,
        num_runs: int,
        temperature: float,
        playbook_override: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Run N independent generator samples for one batch."""
        k = max(1, int(num_runs))
        resolved_playbook = playbook if playbook_override is None else playbook_override

        def _run_one(candidate_idx: int) -> Dict[str, Any]:
            run_output = _run_agent_generator(
                agent_cls=agent_cls,
                agent_model_cls=agent_model_cls,
                model_name=model_name,
                vlm_model_name=vlm_model_name,
                content_base_dir=content_base_dir,
                construct_prompt_fn=construct_prompt_fn,
                sample=sample,
                sop_dir=sop_dir,
                img_dir=img_dir,
                playbook=resolved_playbook,
                reflection=reflection_text,
                scorer=scorer,
                max_turns=max_turns,
                verbose=verbose,
                temperature=temperature,
                call_tag=f"{call_tag}_k{candidate_idx}",
                include_reflection=reflector_retry_enabled,
            )
            return _candidate_from_run_output(
                run_output,
                candidate_idx=candidate_idx,
                branch_role="independent_sample",
                parent_id=-1,
                anchor_meta=None,
            )

        if k == 1:
            return [_run_one(0)]

        batch: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=k) as ex:
            futures = [ex.submit(_run_one, idx) for idx in range(k)]
            for fut in as_completed(futures):
                batch.append(fut.result())

        return sorted(batch, key=lambda item: item["candidate_id"])

    def _run_tree_generation_batch(
        reflection_text: str,
        call_tag: str,
        num_runs: int,
        seed_temperature: float,
        branch_temperature: float,
        playbook_override: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Run trajectory generation with online tree-based random branching.

        Uses run_tree_branching to generate K trajectories where:
        - Each step uses per-trajectory, distance-based branch scheduling
        - Branches can also branch further (tree structure)
        - Stops when K trajectories are collected
        """
        k = max(1, int(num_runs))
        resolved_playbook = playbook if playbook_override is None else playbook_override

        # Build messages with playbook and reflection
        messages = build_messages_with_playbook(
            construct_prompt_fn=construct_prompt_fn,
            sample=sample,
            sop_dir=sop_dir,
            playbook=resolved_playbook,
            reflection=reflection_text,
            include_reflection=reflector_retry_enabled,
        )

        try:
            agent = _make_agent()
            tree_results = run_tree_branching(
                agent=agent,
                base_messages=messages,
                sample_pmid=sample_pmid,
                k=k,
                branch_rate=branch_rate,
                branch_prob_cap=branch_prob_cap,
                max_turns=max_turns,
                seed_temperature=seed_temperature,
                branch_temperature=branch_temperature,
                verbose=verbose,
            )
        except Exception as e:
            print(f"    Tree branching error [{call_tag}]: {e}")
            return [{
                "candidate_id": 0,
                "bullet_ids": [],
                "predicted": "",
                "pred_parsed": None,
                "raw_trajectory": [],
                "all_responses": [],
                "token_usage": {},
                "num_turns": 0,
                "is_correct": False,
                "primary_score": 0.0,
                "component_scores": {},
                "branch_role": "seed",
                "anchor_turn": -1,
                "anchor_state": None,
            }]

        # Convert tree results to candidate format
        candidates = []
        for result in tree_results:
            run_output = _collect_generation_outputs(result, scorer)
            candidate = _candidate_from_run_output(
                run_output,
                candidate_idx=result.get("candidate_id", 0),
                branch_role="seed" if result.get("is_seed") else "branch",
                parent_id=_normalize_anchor_turn(result.get("parent_id")),
                anchor_meta={
                    "anchor_turn": result.get("parent_turn", -1),
                    "anchor_state": compact_anchor_state(
                        result.get("trajectory", [{}])[result.get("parent_turn", 0)] if result.get("trajectory") else None,
                        fallback_turn=result.get("parent_turn", -1),
                    ),
                    "selection_reason": "tree_branching" if not result.get("is_seed") else "seed",
                    "selection_score": 0.0,
                } if not result.get("is_seed") else {
                    "anchor_turn": -1,
                    "anchor_state": compact_anchor_state(None),
                    "selection_reason": "seed",
                    "selection_score": 0.0,
                },
            )
            candidates.append(candidate)

        return sorted(candidates, key=lambda x: x["candidate_id"])

    def _pick_best(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Pick best candidate by score, then by shorter trajectory."""
        return max(
            candidates,
            key=lambda x: (x.get("primary_score", 0.0), -len(x.get("raw_trajectory") or [])),
        )

    def _mean_primary_score(candidates: List[Dict[str, Any]]) -> float:
        """Compute average primary score for a candidate batch."""
        if not candidates:
            return 0.0
        return sum(float(c.get("primary_score", 0.0) or 0.0) for c in candidates) / len(candidates)

    def _num_correct(candidates: List[Dict[str, Any]]) -> int:
        """Count correct candidates in a batch."""
        return int(sum(1 for c in candidates if c.get("is_correct")))

    def _resolve_post_train_playbook(
        *,
        active_playbook: str,
        active_rule_store: Optional[RuleStore],
        active_rule_operation_results: List[Dict[str, Any]],
    ) -> Tuple[str, str, List[str]]:
        _ = active_rule_operation_results
        post_scope = "full_updated_playbook"
        post_rule_ids: List[str] = []
        post_playbook = active_playbook
        if active_rule_store is not None:
            post_playbook = active_rule_store.render_active_playbook()
        return post_playbook, post_scope, post_rule_ids

    def _post_train_acceptance_reason(post_score: float, pre_score: float) -> str:
        clean_post = float(post_score or 0.0)
        clean_pre = float(pre_score or 0.0)
        if clean_post >= 1.0 - 1e-9:
            return "post_eq_one"
        if clean_post > clean_pre:
            return "post_gt_pre"
        return ""

    def _evaluate_post_train_attempt(
        *,
        active_playbook: str,
        active_rule_store: Optional[RuleStore],
        active_rule_operation_results: List[Dict[str, Any]],
        stage_name: str,
    ) -> Dict[str, Any]:
        post_train_playbook, post_train_playbook_scope, post_train_playbook_rule_ids = (
            _resolve_post_train_playbook(
                active_playbook=active_playbook,
                active_rule_store=active_rule_store,
                active_rule_operation_results=active_rule_operation_results,
            )
        )
        if active_rule_store is not None:
            print(
                "  Post-Train playbook: "
                f"scope={post_train_playbook_scope} | "
                f"rules={len(post_train_playbook_rule_ids) if post_train_playbook_rule_ids else get_playbook_stats(post_train_playbook).get('total_bullets', 0)} | "
                f"tokens={count_tokens_approx(post_train_playbook)}"
            )
        print(
            "  [Step 4] Post-Train Generation "
            f"(stage={stage_name}, k=1, temp=0.0, logging only)..."
        )
        post_candidates = _run_generation_batch(
            empty_reflection,
            stage_name,
            num_runs=1,
            temperature=deterministic_temp,
            seed_temperature=deterministic_temp,
            branch_temperature=deterministic_temp,
            playbook_override=post_train_playbook,
        )
        post_train_debug_log = _write_candidate_batch_debug_log(
            log_dir=trajectory_debug_log_dir,
            global_step=global_step,
            stage_name=stage_name,
            generation_mode=generation_mode,
            sample=sample,
            requested_num_candidates=1,
            candidates=post_candidates,
        )
        best_post = _pick_best(post_candidates)
        post_correct = any(c["is_correct"] for c in post_candidates)
        post_score = float(best_post.get("primary_score", 0.0) or 0.0)
        post_tracking = {
            "answer": best_post["predicted"],
            "is_correct": post_correct,
            "primary_score": post_score,
            "seed_score": post_score,
            "avg_score": round(_mean_primary_score(post_candidates), 4),
            "requested_num_candidates": 1,
            "num_candidates": len(post_candidates),
            "num_correct": int(sum(c["is_correct"] for c in post_candidates)),
            "candidate_scores": [round(c["primary_score"], 4) for c in post_candidates],
            "trajectory_batch_mode": trajectory_batch_mode,
            "trajectory_debug_log": post_train_debug_log,
            "stage_name": stage_name,
            "playbook_scope": post_train_playbook_scope,
            "playbook_rule_ids": post_train_playbook_rule_ids,
            "playbook_bullets": int(get_playbook_stats(post_train_playbook).get("total_bullets", 0) or 0),
            "playbook_tokens": int(count_tokens_approx(post_train_playbook)),
            "component_scores": _format_component_scores_for_logging(
                best_post.get("component_scores", {})
            ),
            "branching": {
                "anchor_turn": best_post.get("anchor_turn"),
                "anchor_state": best_post.get("anchor_state"),
                "selection_reason": best_post.get("branch_selection_reason"),
                "selection_score": best_post.get("branch_selection_score"),
            },
        }
        print(
            f"  Post-Train Best Score={post_score:.3f} | "
            f"any_correct={post_correct} ({sum(c['is_correct'] for c in post_candidates)}/{len(post_candidates)})"
        )
        return {
            "tracking": post_tracking,
            "playbook": post_train_playbook,
        }

    def _seed_candidate(candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        for candidate in candidates or []:
            if str(candidate.get("branch_role") or "").strip().lower() == "seed":
                return candidate
        return None

    def _build_effective_post_train_tracking_from_seed(
        *,
        reason: str,
        committed: bool,
        attempt_index: int,
        skipped: bool,
    ) -> Dict[str, Any]:
        seed_candidate = pre_train_seed_candidate or {}
        seed_is_correct = bool(seed_candidate.get("is_correct", False))
        seed_component_scores = _format_component_scores_for_logging(
            seed_candidate.get("component_scores", {})
        )
        return {
            "answer": str(seed_candidate.get("predicted", "") or ""),
            "is_correct": seed_is_correct,
            "primary_score": float(pre_train_seed_score or 0.0),
            "seed_score": float(pre_train_seed_score or 0.0),
            "avg_score": round(float(pre_train_seed_score or 0.0), 4),
            "requested_num_candidates": 0,
            "num_candidates": 0,
            "num_correct": int(seed_is_correct),
            "candidate_scores": [],
            "trajectory_batch_mode": trajectory_batch_mode,
            "trajectory_debug_log": None,
            "stage_name": "post_train",
            "playbook_scope": "committed_pre_train_seed_baseline",
            "playbook_rule_ids": [],
            "playbook_bullets": int(get_playbook_stats(playbook).get("total_bullets", 0) or 0),
            "playbook_tokens": int(count_tokens_approx(playbook)),
            "component_scores": seed_component_scores,
            "branching": {
                "anchor_turn": seed_candidate.get("anchor_turn"),
                "anchor_state": seed_candidate.get("anchor_state"),
                "selection_reason": seed_candidate.get("branch_selection_reason"),
                "selection_score": seed_candidate.get("branch_selection_score"),
            },
            "attempt_index": int(attempt_index or 0),
            "acceptance_baseline_pre_seed_score": round(
                float(pre_train_seed_score or 0.0),
                4,
            ),
            "acceptance_baseline_pre_score": round(
                float(pre_train_seed_score or 0.0),
                4,
            ),
            "acceptance_reason": str(reason or ""),
            "committed": bool(committed),
            "skipped": bool(skipped),
            "skip_reason": str(reason or "") if skipped else "",
        }

    def _evaluate_parallel_rule_sampling_flow() -> Dict[str, Any]:
        sampling_stage_name = "rule_sampling_sub_playbook"
        if base_rule_store_before_step is None or not sampled_rule_ids:
            return {
                "sampled_rule_ids": list(sampled_rule_ids),
                "num_rules_in_sampling_pool": int(num_rules_in_sampling_pool),
                "sample_k": int(resolved_rule_sample_k),
                "sub_playbook": playbook,
                "sub_playbook_scope": "skipped_no_rules",
                "sub_playbook_bullets": int(get_playbook_stats(playbook).get("total_bullets", 0) or 0),
                "sub_playbook_tokens": int(count_tokens_approx(playbook)),
                "sub_score": None,
                "sub_candidate": None,
                "sub_debug_log": None,
            }

        sub_playbook = base_rule_store_before_step.render_playbook(
            include_all_active=True,
            exclude_rule_ids=sampled_rule_ids,
        )
        sub_candidates = _run_generation_batch(
            empty_reflection,
            sampling_stage_name,
            num_runs=1,
            temperature=deterministic_temp,
            seed_temperature=deterministic_temp,
            branch_temperature=deterministic_temp,
            playbook_override=sub_playbook,
        )
        sub_debug_log = _write_candidate_batch_debug_log(
            log_dir=trajectory_debug_log_dir,
            global_step=global_step,
            stage_name=sampling_stage_name,
            generation_mode=generation_mode,
            sample=sample,
            requested_num_candidates=1,
            candidates=sub_candidates,
        )
        best_sub = _pick_best(sub_candidates)
        return {
            "sampled_rule_ids": list(sampled_rule_ids),
            "num_rules_in_sampling_pool": int(num_rules_in_sampling_pool),
            "sample_k": int(resolved_rule_sample_k),
            "sub_playbook": sub_playbook,
            "sub_playbook_scope": "full_active_minus_sampled_rules",
            "sub_playbook_bullets": int(get_playbook_stats(sub_playbook).get("total_bullets", 0) or 0),
            "sub_playbook_tokens": int(count_tokens_approx(sub_playbook)),
            "sub_score": float(best_sub.get("primary_score", 0.0) or 0.0),
            "sub_candidate": best_sub,
            "sub_debug_log": sub_debug_log,
        }

    def _candidate_prediction_text(candidate: Dict[str, Any]) -> str:
        """Format a candidate answer for reflector input/logging."""
        pred_parsed = candidate.get("pred_parsed")
        predicted = candidate.get("predicted", "")
        return format_ground_truth(pred_parsed) if pred_parsed else predicted

    def _call_info_summary(call_info: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "call_time": round(float((call_info or {}).get("call_time", 0.0) or 0.0), 4),
            "prompt_name": str((call_info or {}).get("prompt_name", "") or ""),
            "prompt_tokens": int((call_info or {}).get("prompt_tokens", 0) or 0),
            "completion_tokens": int((call_info or {}).get("completion_tokens", 0) or 0),
        }

    def _aggregate_call_info(*call_infos: Dict[str, Any]) -> Dict[str, Any]:
        total_time = 0.0
        prompt_tokens = 0
        completion_tokens = 0
        for info in call_infos:
            total_time += float((info or {}).get("call_time", 0.0) or 0.0)
            prompt_tokens += int((info or {}).get("prompt_tokens", 0) or 0)
            completion_tokens += int((info or {}).get("completion_tokens", 0) or 0)
        return {
            "call_time": round(total_time, 4),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    def _format_curator_retry_feedback(*, attempt_curate_info: Dict[str, Any]) -> str:
        """Pass the previous curator raw output directly into the next retry."""
        return str((attempt_curate_info or {}).get("response_text", "") or "").strip()

    # ──────────────────────────────────────────────────────────────────────
    # STEP 1: Pre-Train Generation Batch  (reflection = "(empty)")
    # ──────────────────────────────────────────────────────────────────────
    pre_k = max(1, int(num_candidates))
    deterministic_temp = 0.0
    pre_train_seed_temperature = (
        deterministic_temp
        if trajectory_batch_mode == "tree"
        else resolved_seed_temperature
    )
    empty_reflection = "(empty)"
    print(
        "  [Step 1] Pre-Train Generation "
        f"(full_playbook, k={pre_k}, seed_temp={pre_train_seed_temperature}, "
        f"branch_temp={resolved_branch_temperature})..."
    )
    if sampled_rule_ids:
        print(
            "  [Parallel] Rule Sampling Ablation "
            f"(sample_k={resolved_rule_sample_k}, seed_only, temp=0.0)..."
        )

    sampling_result: Dict[str, Any]
    if sampled_rule_ids:
        with ThreadPoolExecutor(max_workers=2) as ex:
            pre_future = ex.submit(
                _run_generation_batch,
                empty_reflection,
                "pre_train",
                pre_k,
                temperature=gen_temperature,
                seed_temperature=pre_train_seed_temperature,
                branch_temperature=resolved_branch_temperature,
            )
            sampling_future = ex.submit(_evaluate_parallel_rule_sampling_flow)
            current_candidates = pre_future.result()
            sampling_result = sampling_future.result()
    else:
        current_candidates = _run_generation_batch(
            empty_reflection,
            "pre_train",
            num_runs=pre_k,
            temperature=gen_temperature,
            seed_temperature=pre_train_seed_temperature,
            branch_temperature=resolved_branch_temperature,
        )
        sampling_result = _evaluate_parallel_rule_sampling_flow()

    pre_train_debug_log = _write_candidate_batch_debug_log(
        log_dir=trajectory_debug_log_dir,
        global_step=global_step,
        stage_name="pre_train",
        generation_mode=generation_mode,
        sample=sample,
        requested_num_candidates=pre_k,
        candidates=current_candidates,
    )
    best_candidate = _pick_best(current_candidates)
    current_avg_score = _mean_primary_score(current_candidates)
    pre_train_seed_candidate = _seed_candidate(current_candidates)
    pre_train_seed_mode = "seed_branch_temp0"
    if pre_train_seed_candidate is None:
        reference_candidates = _run_generation_batch(
            empty_reflection,
            "pre_train_reference",
            num_runs=1,
            temperature=deterministic_temp,
            seed_temperature=deterministic_temp,
            branch_temperature=deterministic_temp,
        )
        pre_train_seed_candidate = _pick_best(reference_candidates)
        pre_train_seed_mode = "deterministic_single_rollout"
    pre_train_seed_score = float(
        pre_train_seed_candidate.get("primary_score", 0.0) or 0.0
    )
    pre_train_answer = best_candidate["predicted"]
    any_correct = any(c["is_correct"] for c in current_candidates)
    num_correct = _num_correct(current_candidates)

    print(
        f"  Pre-Train Avg Score={current_avg_score:.3f} | "
        f"Seed Score={pre_train_seed_score:.3f} ({pre_train_seed_mode}) | "
        f"Best Score={best_candidate['primary_score']:.3f} | "
        f"any_correct={any_correct} ({num_correct}/{len(current_candidates)})"
    )

    tracking["pre_train"] = {
        "answer": best_candidate["predicted"],
        "is_correct": any_correct,
        "primary_score": best_candidate["primary_score"],
        "avg_score": round(current_avg_score, 4),
        "seed_score": round(pre_train_seed_score, 4),
        "seed_mode": pre_train_seed_mode,
        "reference_score": round(pre_train_seed_score, 4),
        "reference_mode": pre_train_seed_mode,
        "reference_branch_role": str(
            pre_train_seed_candidate.get("branch_role", "") or ""
        ),
        "requested_num_candidates": pre_k,
        "num_candidates": len(current_candidates),
        "num_correct": num_correct,
        "candidate_scores": [round(c["primary_score"], 4) for c in current_candidates],
        "trajectory_batch_mode": trajectory_batch_mode,
        "batch_seed_temperature": float(pre_train_seed_temperature),
        "trajectory_debug_log": pre_train_debug_log,
        "component_scores": _format_component_scores_for_logging(
            best_candidate.get("component_scores", {})
        ),
        "branching": {
            "anchor_turn": best_candidate.get("anchor_turn"),
            "anchor_state": best_candidate.get("anchor_state"),
            "selection_reason": best_candidate.get("branch_selection_reason"),
            "selection_score": best_candidate.get("branch_selection_score"),
        },
    }
    sampled_rule_scores_before = [
        round(float(rule.score_ema or 0.0), 6) for rule in sampled_rules
    ]
    sampled_rule_ucb_before = [
        round(float(rule.ucb_score or 0.0), 6) for rule in sampled_rules
    ]
    sampled_rule_lcb_before = [
        round(float(rule.lcb_score or 0.0), 6) for rule in sampled_rules
    ]
    sampling_reward_info = None
    rule_score_update: Dict[str, Any] = {
        "reward": None,
        "sampled_rule_ids": sampled_rule_ids,
        "updated_rule_ids": [],
        "mean_ema_delta": 0.0,
        "num_updated": 0,
    }
    if base_rule_store_before_step is not None:
        rule_store = base_rule_store_before_step.clone()
    if rule_store is not None and sampled_rule_ids and sampling_result.get("sub_score") is not None:
        sampling_reward_info = _compute_rule_sampling_reward(
            full_seed_score=pre_train_seed_score,
            sub_score=float(sampling_result.get("sub_score", 0.0) or 0.0),
        )
        rule_score_update = rule_store.update_sampled_rule_scores(
            sampled_rule_ids,
            reward=float(sampling_reward_info["reward"]),
            alpha=rule_score_alpha,
            exploration=float(ucb_exploration),
            step=global_step,
        )
        print(
            "  Rule EMA update: "
            f"reward={float(rule_score_update.get('reward', 0.0)):.4f} | "
            f"updated={int(rule_score_update.get('num_updated', 0))} | "
            f"mean_delta={float(rule_score_update.get('mean_ema_delta', 0.0)):.4f}"
        )
    if sampling_result.get("sub_score") is not None:
        if sampling_reward_info is None:
            sampling_reward_info = _compute_rule_sampling_reward(
                full_seed_score=pre_train_seed_score,
                sub_score=float(sampling_result.get("sub_score", 0.0) or 0.0),
            )
        print(
            "  Parallel rule sampling: "
            f"sub_score={float(sampling_result.get('sub_score', 0.0) or 0.0):.3f} | "
            f"reward={float(sampling_reward_info['reward']):.3f}"
        )
    if rule_store is not None:
        playbook = rule_store.render_active_playbook()
    tracking["rule_sampling"] = {
        "sample_k": int(resolved_rule_sample_k),
        "sqrt_floor_rule_sample_k": int(sqrt_floor_rule_sample_k),
        "resolved_rule_sample_k": int(resolved_rule_sample_k),
        "num_rules_in_sampling_pool": int(num_rules_in_sampling_pool),
        "ucb_exploration": float(ucb_exploration),
        "rule_score_alpha": float(rule_score_alpha),
        "selection_policy": str(rule_selection_policy),
        "selection_seed": int(ablation_seed),
        "sampled_rule_ids": sampled_rule_ids,
        "sampled_rule_scores_before": sampled_rule_scores_before,
        "sampled_rule_ucb_before": sampled_rule_ucb_before,
        "sampled_rule_lcb_before": sampled_rule_lcb_before,
        "sub_playbook_scope": str(sampling_result.get("sub_playbook_scope", "") or ""),
        "sub_playbook_bullets": int(sampling_result.get("sub_playbook_bullets", 0) or 0),
        "sub_playbook_tokens": int(sampling_result.get("sub_playbook_tokens", 0) or 0),
        "sub_score": (
            None
            if sampling_result.get("sub_score") is None
            else round(float(sampling_result.get("sub_score", 0.0) or 0.0), 4)
        ),
        "reward": (
            None
            if sampling_reward_info is None
            else round(float(sampling_reward_info.get("reward", 0.0) or 0.0), 6)
        ),
        "full_seed_score": round(pre_train_seed_score, 4),
        "score_delta": (
            None
            if sampling_reward_info is None
            else round(float(sampling_reward_info.get("raw_delta", 0.0) or 0.0), 6)
        ),
        "trajectory_debug_log": sampling_result.get("sub_debug_log"),
        "sub_candidate_score": (
            None
            if not isinstance(sampling_result.get("sub_candidate"), dict)
            else round(float(sampling_result["sub_candidate"].get("primary_score", 0.0) or 0.0), 4)
        ),
        "score_update": rule_score_update,
    }

    # Helpers for Reflector
    task_description = build_task_description(
        sample,
        infer_sample_task_family(sample, default_task=task),
    )
    gt_str = format_ground_truth(gt_data_for_scorer) if gt_data_for_scorer else "(No GT)"

    def _reflect_on_candidate_batch(
        candidates: List[Dict[str, Any]],
        *,
        round_num: int,
        previous_reflection: str,
        stage_label: str = "",
    ) -> Dict[str, Any]:
        trajectory_grouped_traj = [
            _build_reflector_candidate_view(cand)
            for cand in (candidates or [])
        ]
        if trajectory_batch_mode == "tree":
            trajectory_payload: Any = _build_trajectory_reflection_tree(
                trajectory_grouped_traj
            )
            trajectory_predictions = _format_trajectory_tree_predictions(
                trajectory_grouped_traj
            )
            trajectory_evaluation_feedback = _format_trajectory_tree_evaluation(
                trajectory_grouped_traj,
                task=task,
            )
            base_label = "Trajectory Tree"
        else:
            trajectory_payload = trajectory_grouped_traj
            trajectory_predictions = _format_group_candidate_predictions(
                trajectory_grouped_traj
            )
            trajectory_evaluation_feedback = _format_group_candidate_evaluation(
                trajectory_grouped_traj,
                task=task,
            )
            base_label = "Trajectory Group"
        reflection_label = (
            f"{base_label} ({stage_label})" if stage_label else base_label
        )

        reflection_text, reflect_info = reflector.reflect(
            task_description=task_description,
            predicted_answer=trajectory_predictions,
            ground_truth=gt_str,
            environment_feedback=trajectory_evaluation_feedback,
            trajectory=trajectory_payload,
            previous_reflection=previous_reflection or "(empty)",
            task=task,
        )
        clean_reflect_info = reflect_info if isinstance(reflect_info, dict) else {}
        reflection_result = {
            "mode": "trajectory",
            "label": reflection_label,
            "reflection_text": reflection_text,
            "call_info": clean_reflect_info,
        }
        reflector_debug_log = _write_reflector_job_debug_log(
            log_dir=reflector_debug_log_dir,
            global_step=global_step,
            round_num=round_num,
            sample=sample,
            result=reflection_result,
        )
        reflection_raw = normalize_reflection_text(reflection_text)
        reflection_compact = summarize_reflection_text(
            reflection_text,
            mode="trajectory",
        )
        batch_best = _pick_best(candidates)
        return {
            "label": reflection_label,
            "reflection_text": reflection_text,
            "reflection_raw": reflection_raw,
            "reflection_compact": reflection_compact,
            "reflect_info": clean_reflect_info,
            "reflector_debug_logs": [reflector_debug_log] if reflector_debug_log else [],
            "best_candidate": batch_best,
            "avg_score": _mean_primary_score(candidates),
            "num_correct": _num_correct(candidates),
            "any_correct": any(c.get("is_correct") for c in candidates),
        }

    # ──────────────────────────────────────────────────────────────────────
    # STEP 2: Single Reflector Insight Extraction
    # ──────────────────────────────────────────────────────────────────────
    best_candidates = current_candidates
    best_reflection_for_curator = "(empty)"
    reflection_effective = False
    effective_round_num: Optional[int] = None
    last_reflect_info: Dict[str, Any] = {}
    reflector_retry_max_rounds = DEFAULT_REFLECTOR_RETRY_ROUNDS
    reflector_retry_triggered = False
    reflector_retry_rounds_executed = 0
    reflector_retry_success = False
    reflector_retry_success_round: Optional[int] = None
    reflector_retry_skip_reason = ""
    reflector_retry_history: List[Dict[str, Any]] = []
    reflector_retry_baseline_seed_score = float(pre_train_seed_score or 0.0)
    reflector_retry_baseline_avg_score = float(current_avg_score or 0.0)
    reflector_retry_best_avg_score = reflector_retry_baseline_avg_score
    reflector_retry_best_acceptance_reason = ""

    print("  [Step 2] Extracting reflector insight from current batch...")

    initial_reflection = _reflect_on_candidate_batch(
        current_candidates,
        round_num=0,
        previous_reflection="(empty)",
    )
    last_reflect_info = initial_reflection["reflect_info"]
    reflector_debug_logs = list(initial_reflection["reflector_debug_logs"])
    trajectory_reflection_raw = initial_reflection["reflection_raw"]
    trajectory_reflection_compact = initial_reflection["reflection_compact"]
    best_reflection_for_curator = initial_reflection["reflection_text"]

    reflection_effective = bool(
        trajectory_reflection_raw
        and trajectory_reflection_raw != "(empty)"
        and not (last_reflect_info or {}).get("error")
    )
    if reflection_effective:
        effective_round_num = 1

    print(
        f"    → Insight ready={reflection_effective} | "
        f"has_error={bool((last_reflect_info or {}).get('error'))}"
    )
    tracking["reflect_round_0"] = {
        "label": initial_reflection["label"],
        "answer": best_candidate["predicted"],
        "is_correct": any_correct,
        "primary_score": best_candidate["primary_score"],
        "avg_score": round(current_avg_score, 4),
        "improved_over_best": False,
        "trajectory_batch_mode": trajectory_batch_mode,
        "trajectory_debug_log": None,
        "previous_reflection": "(empty)",
        "reflection_raw": best_reflection_for_curator,
        "reflection": trajectory_reflection_raw,
        "reflection_compact": trajectory_reflection_compact,
        "reflector_call": _call_info_summary(last_reflect_info),
        "reflector_debug_logs": reflector_debug_logs,
        "num_correct": num_correct,
        "branching": {
            "anchor_turn": best_candidate.get("anchor_turn"),
            "anchor_state": best_candidate.get("anchor_state"),
            "selection_reason": best_candidate.get("branch_selection_reason"),
            "selection_score": best_candidate.get("branch_selection_score"),
        },
        "skipped": False,
        "skip_reason": "",
    }
    if reflector_retry_enabled:
        tracking["reflect_round_0"].update({
            "seed_baseline_score": round(reflector_retry_baseline_seed_score, 4),
            "avg_baseline_score": round(reflector_retry_baseline_avg_score, 4),
        })

    if reflector_retry_enabled and not any_correct:
        reflector_retry_triggered = True
        if not reflection_effective:
            reflector_retry_skip_reason = "initial_reflector_unavailable"
            print(
                "  [Step 2] Reflector retry requested but skipped: "
                f"{reflector_retry_skip_reason}"
            )
        else:
            active_reflection_text = best_reflection_for_curator
            retry_reference_avg_score = float(current_avg_score or 0.0)
            print(
                "  [Step 2] Reflector retry enabled; "
                f"running up to {reflector_retry_max_rounds} tree retry round(s)..."
            )
            for retry_round in range(1, reflector_retry_max_rounds + 1):
                reflector_retry_rounds_executed = retry_round
                retry_stage_name = f"reflector_retry_{retry_round:02d}"
                print(
                    f"  [Step 2] Reflector retry round "
                    f"{retry_round}/{reflector_retry_max_rounds}..."
                )
                retry_candidates = _run_generation_batch(
                    active_reflection_text,
                    retry_stage_name,
                    num_runs=pre_k,
                    temperature=gen_temperature,
                    seed_temperature=pre_train_seed_temperature,
                    branch_temperature=resolved_branch_temperature,
                )
                retry_debug_log = _write_candidate_batch_debug_log(
                    log_dir=trajectory_debug_log_dir,
                    global_step=global_step,
                    stage_name=retry_stage_name,
                    generation_mode=generation_mode,
                    sample=sample,
                    requested_num_candidates=pre_k,
                    candidates=retry_candidates,
                )
                retry_best = _pick_best(retry_candidates)
                retry_avg_score = _mean_primary_score(retry_candidates)
                retry_num_correct = _num_correct(retry_candidates)
                retry_success = bool(retry_num_correct)
                retry_best_score = float(retry_best.get("primary_score", 0.0) or 0.0)
                retry_acceptance_reason = _reflector_retry_acceptance_reason(
                    reference_avg_score=retry_reference_avg_score,
                    retry_avg_score=retry_avg_score,
                )
                improved_over_prev_avg = retry_avg_score > retry_reference_avg_score + 1e-9
                retry_accepted = bool(retry_acceptance_reason)
                if retry_avg_score > reflector_retry_best_avg_score:
                    reflector_retry_best_avg_score = retry_avg_score
                    reflector_retry_best_acceptance_reason = retry_acceptance_reason
                retry_history_item = {
                    "round": int(retry_round),
                    "stage_name": retry_stage_name,
                    "best_score": round(retry_best_score, 4),
                    "seed_baseline_score": round(reflector_retry_baseline_seed_score, 4),
                    "reference_avg_score": round(retry_reference_avg_score, 4),
                    "avg_score": round(retry_avg_score, 4),
                    "is_correct": retry_success,
                    "num_correct": int(retry_num_correct),
                    "candidate_scores": [
                        round(float(c.get("primary_score", 0.0) or 0.0), 4)
                        for c in retry_candidates
                    ],
                    "accepted": bool(retry_accepted),
                    "acceptance_reason": retry_acceptance_reason,
                    "improved_over_prev_avg": bool(improved_over_prev_avg),
                    "trajectory_debug_log": retry_debug_log,
                    "reflection_used": active_reflection_text,
                }
                reflector_retry_history.append(retry_history_item)
                tracking[retry_stage_name] = {
                    "answer": retry_best["predicted"],
                    "is_correct": retry_success,
                    "primary_score": retry_best_score,
                    "seed_baseline_score": round(reflector_retry_baseline_seed_score, 4),
                    "reference_avg_score": round(retry_reference_avg_score, 4),
                    "avg_score": round(retry_avg_score, 4),
                    "accepted": bool(retry_accepted),
                    "acceptance_reason": retry_acceptance_reason,
                    "improved_over_prev_avg": bool(improved_over_prev_avg),
                    "trajectory_batch_mode": trajectory_batch_mode,
                    "trajectory_debug_log": retry_debug_log,
                    "reflection_used": active_reflection_text,
                    "requested_num_candidates": pre_k,
                    "num_candidates": len(retry_candidates),
                    "num_correct": int(retry_num_correct),
                    "candidate_scores": [
                        round(float(c.get("primary_score", 0.0) or 0.0), 4)
                        for c in retry_candidates
                    ],
                    "branching": {
                        "anchor_turn": retry_best.get("anchor_turn"),
                        "anchor_state": retry_best.get("anchor_state"),
                        "selection_reason": retry_best.get("branch_selection_reason"),
                        "selection_score": retry_best.get("branch_selection_score"),
                    },
                    "skipped": False,
                    "skip_reason": "",
                }
                print(
                    f"    → Retry round {retry_round} Avg={retry_avg_score:.3f} | "
                    f"Best={retry_best_score:.3f} | "
                    f"is_correct={retry_success} | "
                    f"prev_avg={retry_reference_avg_score:.3f} | "
                    f"acceptance={retry_acceptance_reason or 'not_improved'}"
                )

                if retry_accepted:
                    best_candidates = retry_candidates
                    best_candidate = retry_best
                    best_reflection_for_curator = active_reflection_text
                    reflector_retry_success = True
                    reflector_retry_success_round = retry_round
                    effective_round_num = retry_round
                    print(
                        "  ✓ Accepted reflector retry round "
                        f"{retry_round} via {retry_acceptance_reason}!"
                    )
                    break

                if retry_round >= reflector_retry_max_rounds:
                    reflector_retry_skip_reason = "max_reflector_retry_exhausted"
                    print(
                        "  ! Reflector retry exhausted "
                        f"({retry_round}/{reflector_retry_max_rounds}) without avg improvement."
                    )
                    break

                previous_reflection_text = active_reflection_text
                previous_reflection_raw = normalize_reflection_text(previous_reflection_text)
                next_reflection = _reflect_on_candidate_batch(
                    retry_candidates,
                    round_num=retry_round,
                    previous_reflection=previous_reflection_text,
                    stage_label=f"retry_{retry_round:02d}",
                )
                last_reflect_info = next_reflection["reflect_info"]
                reflector_debug_logs = list(next_reflection["reflector_debug_logs"])
                next_reflection_text = next_reflection["reflection_text"]
                next_reflection_raw = next_reflection["reflection_raw"]
                next_reflection_effective = bool(
                    next_reflection_raw
                    and next_reflection_raw != "(empty)"
                    and not (last_reflect_info or {}).get("error")
                )
                next_reflection_changed = bool(
                    next_reflection_effective
                    and next_reflection_raw != previous_reflection_raw
                )
                reflection_effective = bool(reflection_effective or next_reflection_effective)
                if next_reflection_effective:
                    effective_round_num = retry_round + 1
                tracking[f"reflect_round_{retry_round}"] = {
                    "label": next_reflection["label"],
                    "answer": retry_best["predicted"],
                    "is_correct": retry_success,
                    "primary_score": retry_best_score,
                    "seed_baseline_score": round(reflector_retry_baseline_seed_score, 4),
                    "reference_avg_score": round(retry_reference_avg_score, 4),
                    "avg_score": round(retry_avg_score, 4),
                    "accepted": bool(retry_accepted),
                    "acceptance_reason": retry_acceptance_reason,
                    "improved_over_prev_avg": bool(improved_over_prev_avg),
                    "trajectory_batch_mode": trajectory_batch_mode,
                    "trajectory_debug_log": retry_debug_log,
                    "previous_reflection": previous_reflection_text,
                    "reflection_raw": next_reflection_text,
                    "reflection": next_reflection_raw,
                    "reflection_compact": next_reflection["reflection_compact"],
                    "reflector_call": _call_info_summary(last_reflect_info),
                    "reflector_debug_logs": reflector_debug_logs,
                    "num_correct": int(retry_num_correct),
                    "next_reflection_effective": bool(next_reflection_effective),
                    "next_reflection_changed": bool(next_reflection_changed),
                    "branching": {
                        "anchor_turn": retry_best.get("anchor_turn"),
                        "anchor_state": retry_best.get("anchor_state"),
                        "selection_reason": retry_best.get("branch_selection_reason"),
                        "selection_score": retry_best.get("branch_selection_score"),
                    },
                    "skipped": False,
                    "skip_reason": "",
                }
                retry_history_item["next_reflection_effective"] = bool(
                    next_reflection_effective
                )
                retry_history_item["next_reflection_changed"] = bool(
                    next_reflection_changed
                )
                retry_history_item["reflector_debug_logs"] = reflector_debug_logs
                if not next_reflection_effective:
                    reflector_retry_skip_reason = "retry_reflector_unavailable"
                    print(
                        "  ! Reflector retry stopped because the next insight "
                        "was unavailable."
                    )
                    break
                if not next_reflection_changed:
                    reflector_retry_skip_reason = "retry_reflector_repeated_insight"
                    print(
                        "  ! Reflector retry stopped because the reflector "
                        "did not produce a new insight."
                    )
                    break
                active_reflection_text = next_reflection_text
                best_reflection_for_curator = active_reflection_text
                retry_reference_avg_score = retry_avg_score

    if reflector_retry_enabled:
        tracking["reflector_retry"] = {
            "enabled": bool(reflector_retry_enabled),
            "triggered": bool(reflector_retry_triggered),
            "max_rounds": int(reflector_retry_max_rounds),
            "rounds_executed": int(reflector_retry_rounds_executed),
            "baseline_seed_score": round(reflector_retry_baseline_seed_score, 4),
            "baseline_avg_score": round(reflector_retry_baseline_avg_score, 4),
            "best_avg_score": round(reflector_retry_best_avg_score, 4),
            "best_acceptance_reason": str(reflector_retry_best_acceptance_reason or ""),
            "accepted": bool(reflector_retry_success),
            "accepted_round": (
                int(reflector_retry_success_round)
                if reflector_retry_success_round is not None
                else None
            ),
            "success": bool(reflector_retry_success),
            "success_round": (
                int(reflector_retry_success_round)
                if reflector_retry_success_round is not None
                else None
            ),
            "skip_reason": str(reflector_retry_skip_reason or ""),
            "history": reflector_retry_history,
        }

    final_best_candidate = _pick_best(best_candidates)
    # Keep a correctness summary for logging/compatibility.
    final_success = any(c["is_correct"] for c in best_candidates)
    best_num_correct = _num_correct(best_candidates)

    # ──────────────────────────────────────────────────────────────────────
    # STEP 3: Curator  (evolve playbook)
    # ──────────────────────────────────────────────────────────────────────
    operations = []
    rule_operation_results: List[Dict[str, Any]] = []
    created_rule_ids_this_step: List[str] = []
    curate_info: Dict[str, Any] = {}
    curator_debug_log = None
    curator_due = (global_step % curator_frequency == 0)
    curator_ran = bool(curator_due)
    playbook_before_curator = playbook
    base_rule_store_before_curator = rule_store.clone() if rule_store is not None else None
    base_next_global_id_before_curator = int(next_global_id)
    rule_state_before_curator = (
        base_rule_store_before_curator.to_dict()
        if base_rule_store_before_curator is not None
        else None
    )
    curator_playbook_updated = False
    curator_cited_rule_ids = sorted({
        str(rule_id).strip().strip("[]")
        for cand in best_candidates
        for rule_id in (cand.get("bullet_ids", []) or [])
        if str(rule_id or "").strip()
    })
    curator_input_bullets = get_playbook_stats(playbook).get("total_bullets", 0)
    curator_input_tokens = count_tokens_approx(playbook)
    acceptance_baseline_pre_seed_score = float(pre_train_seed_score or 0.0)
    curator_post_check_skipped = bool(reflector_retry_enabled and curator_ran)
    post_train_retry_history: List[Dict[str, Any]] = []
    post_train_retry_attempts_executed = 0
    post_train_retry_accepted = False
    post_train_retry_accepted_attempt: Optional[int] = None
    final_post_train_result: Optional[Dict[str, Any]] = None
    final_post_train_attempt_index = 0
    final_post_train_acceptance_reason = ""
    final_post_train_committed = not curator_ran
    max_post_train_attempts = int(max_retry)
    retry_feedback_for_curator = ""
    last_rejected_retry_feedback = ""
    if curator_ran:
        last_attempt_curate_info: Dict[str, Any] = {}
        last_attempt_curator_debug_log = None
        last_attempt_operations: List[Dict[str, Any]] = []
        last_attempt_rule_operation_results: List[Dict[str, Any]] = []
        last_attempt_created_rule_ids: List[str] = []
        last_attempt_playbook = playbook_before_curator
        last_attempt_rule_store = (
            base_rule_store_before_curator.clone()
            if base_rule_store_before_curator is not None
            else None
        )
        last_attempt_next_global_id = int(base_next_global_id_before_curator)
        last_attempt_curator_playbook_updated = False
        for attempt_idx in range(1, max_post_train_attempts + 1):
            post_train_retry_attempts_executed = attempt_idx
            attempt_playbook = playbook_before_curator
            attempt_rule_store = (
                base_rule_store_before_curator.clone()
                if base_rule_store_before_curator is not None
                else None
            )
            attempt_next_global_id = int(base_next_global_id_before_curator)

            print(
                "  [Step 3] Running Curator "
                f"attempt {attempt_idx}/{max_post_train_attempts} "
                f"(step {global_step})..."
            )
            curator_prompt_playbook = attempt_playbook
            curator_ops_playbook = attempt_playbook
            if attempt_rule_store is not None:
                curator_ops_playbook = attempt_rule_store.render_active_playbook()
                curator_prompt_playbook = attempt_rule_store.render_curator_playbook(
                    sampled_rule_ids=sampled_rule_ids,
                    exploration=float(ucb_exploration),
                    score_mode=curator_score_mode,
                    shuffle_seed=int(ablation_seed) + int(global_step),
                )
            stats = get_playbook_stats(curator_ops_playbook)
            curator_input_bullets = int(stats.get("total_bullets", 0) or 0)
            curator_input_tokens = count_tokens_approx(curator_prompt_playbook)

            attempt_playbook, attempt_operations, attempt_curate_info, attempt_next_global_id = curator.curate(
                current_playbook=curator_prompt_playbook,
                recent_reflection=best_reflection_for_curator,
                question_context=task_description,
                playbook_stats=stats,
                next_global_id=attempt_next_global_id,
                playbook_for_ops=curator_ops_playbook,
                retry_feedback=retry_feedback_for_curator,
                task=task,
                score_mode=curator_score_mode,
            )
            attempt_rule_operation_results: List[Dict[str, Any]] = []
            attempt_created_rule_ids = []
            if attempt_rule_store is not None:
                attempt_rule_operation_results = attempt_rule_store.apply_curator_operations(
                    attempt_operations,
                    step=global_step,
                )
                attempt_created_rule_ids = sorted({
                    str(item.get("rule_id", "") or "").strip()
                    for item in attempt_rule_operation_results
                    if str(item.get("status", "") or "").strip()
                    in {"created_rule", "created_rule_version"}
                    and str(item.get("rule_id", "") or "").strip()
                })
                attempt_playbook = attempt_rule_store.render_active_playbook()
                attempt_next_global_id = attempt_rule_store.next_rule_index
            attempt_label = f"attempt_{attempt_idx:02d}"
            attempt_curator_debug_log = _write_curator_debug_log(
                log_dir=curator_debug_log_dir,
                global_step=global_step,
                sample=sample,
                call_info=attempt_curate_info,
                operations=attempt_operations,
                attempt_label=attempt_label,
            )
            if attempt_rule_store is not None:
                attempt_curator_playbook_updated = (
                    attempt_rule_store.to_dict() != rule_state_before_curator
                )
            else:
                attempt_curator_playbook_updated = attempt_playbook != playbook_before_curator
            print(
                f"  Playbook: {count_tokens_approx(attempt_playbook)} tokens, "
                f"{get_playbook_stats(attempt_playbook)['total_bullets']} bullets"
            )

            post_stage_name = "post_train" if attempt_idx == 1 else f"post_train_retry_{attempt_idx:02d}"
            attempt_post_train_result = _evaluate_post_train_attempt(
                active_playbook=attempt_playbook,
                active_rule_store=attempt_rule_store,
                active_rule_operation_results=attempt_rule_operation_results,
                stage_name=post_stage_name,
            )
            attempt_post_tracking = attempt_post_train_result["tracking"]
            # Post-train accept/reject is based on deterministic seed scores,
            # not batch-average scores.
            attempt_post_score = float(
                attempt_post_tracking.get(
                    "seed_score",
                    attempt_post_tracking.get("primary_score", 0.0),
                ) or 0.0
            )
            attempt_acceptance_reason = _post_train_acceptance_reason(
                attempt_post_score,
                acceptance_baseline_pre_seed_score,
            )
            attempt_accepted = bool(attempt_acceptance_reason)
            if curator_post_check_skipped:
                attempt_acceptance_reason = (
                    REFLECTOR_RETRY_SKIP_CURATOR_POST_CHECK_REASON
                )
                attempt_accepted = True
            retry_history_entry = {
                "attempt": int(attempt_idx),
                "accepted": attempt_accepted,
                "acceptance_reason": attempt_acceptance_reason,
                "pre_seed_score": round(acceptance_baseline_pre_seed_score, 4),
                "post_seed_score": round(attempt_post_score, 4),
                "pre_score": round(acceptance_baseline_pre_seed_score, 4),
                "post_score": round(attempt_post_score, 4),
                "post_avg_score": round(float(attempt_post_tracking.get("avg_score", 0.0) or 0.0), 4),
                "post_is_correct": bool(attempt_post_tracking.get("is_correct", False)),
                "operations_count": len(attempt_operations),
                "created_rule_ids": list(attempt_created_rule_ids),
                "playbook_updated": bool(attempt_curator_playbook_updated),
                "playbook_scope": str(attempt_post_tracking.get("playbook_scope", "") or ""),
                "playbook_tokens": int(attempt_post_tracking.get("playbook_tokens", 0) or 0),
                "playbook_bullets": int(attempt_post_tracking.get("playbook_bullets", 0) or 0),
                "curator_debug_log": attempt_curator_debug_log,
                "post_train_debug_log": attempt_post_tracking.get("trajectory_debug_log"),
                "parse_success": bool((attempt_curate_info or {}).get("parse_success", False)),
                "retry_feedback_used": str(retry_feedback_for_curator or ""),
            }
            if reflector_retry_enabled:
                retry_history_entry["post_check_skipped"] = bool(curator_post_check_skipped)
            post_train_retry_history.append(retry_history_entry)

            last_attempt_curate_info = attempt_curate_info
            last_attempt_curator_debug_log = attempt_curator_debug_log
            last_attempt_operations = list(attempt_operations)
            last_attempt_rule_operation_results = list(attempt_rule_operation_results)
            last_attempt_created_rule_ids = list(attempt_created_rule_ids)
            last_attempt_playbook = attempt_playbook
            last_attempt_rule_store = attempt_rule_store.clone() if attempt_rule_store is not None else None
            last_attempt_next_global_id = int(attempt_next_global_id)
            last_attempt_curator_playbook_updated = bool(attempt_curator_playbook_updated)
            final_post_train_result = attempt_post_train_result
            final_post_train_attempt_index = attempt_idx
            final_post_train_acceptance_reason = attempt_acceptance_reason

            if attempt_accepted:
                post_train_retry_accepted = True
                post_train_retry_accepted_attempt = attempt_idx
                final_post_train_committed = True
                operations = attempt_operations
                rule_operation_results = attempt_rule_operation_results
                created_rule_ids_this_step = attempt_created_rule_ids
                curate_info = attempt_curate_info
                curator_debug_log = attempt_curator_debug_log
                curator_playbook_updated = bool(attempt_curator_playbook_updated)
                playbook = attempt_playbook
                next_global_id = int(attempt_next_global_id)
                if attempt_rule_store is not None:
                    rule_store = attempt_rule_store
                    playbook = rule_store.render_active_playbook()
                    next_global_id = rule_store.next_rule_index
                if curator_post_check_skipped:
                    print(
                        "  ✓ Committed curator attempt "
                        f"{attempt_idx}/{max_post_train_attempts} "
                        "without post>pre gating because "
                        "--reflector_retry is enabled "
                        f"(post_seed={attempt_post_score:.3f}, "
                        f"pre_seed={acceptance_baseline_pre_seed_score:.3f})"
                    )
                else:
                    print(
                        "  ✓ Accepted curator attempt "
                        f"{attempt_idx}/{max_post_train_attempts} "
                        f"via {attempt_acceptance_reason} "
                        f"(post_seed={attempt_post_score:.3f}, "
                        f"pre_seed={acceptance_baseline_pre_seed_score:.3f})"
                    )
                break

            if attempt_idx < max_post_train_attempts:
                print(
                    "  ↺ Rejected curator attempt "
                    f"{attempt_idx}/{max_post_train_attempts} "
                    f"(post_seed={attempt_post_score:.3f}, pre_seed={acceptance_baseline_pre_seed_score:.3f}); "
                    "retrying with a fresh curator proposal."
                )
                retry_feedback_for_curator = _format_curator_retry_feedback(
                    attempt_curate_info=attempt_curate_info,
                )
                last_rejected_retry_feedback = retry_feedback_for_curator
            else:
                print(
                    "  ! Curator retries exhausted "
                    f"({attempt_idx}/{max_post_train_attempts}); "
                    + (
                        "skipping the last failed curator attempt by default."
                        if not DEFAULT_COMMIT_LAST_FAILED_CURATOR_ATTEMPT
                        else "committing the last curator attempt by default."
                    )
                )

        if not post_train_retry_accepted:
            finalization = _resolve_post_train_finalization(
                curator_ran=True,
                accepted=False,
                acceptance_reason=final_post_train_acceptance_reason,
                attempts_executed=post_train_retry_attempts_executed,
                max_attempts=max_post_train_attempts,
            )
            curate_info = last_attempt_curate_info
            curator_debug_log = last_attempt_curator_debug_log
            final_post_train_attempt_index = post_train_retry_attempts_executed
            final_post_train_acceptance_reason = str(
                finalization["acceptance_reason"]
            )
            final_post_train_committed = bool(finalization["committed"])
            committed_curator_state = _resolve_curator_commit_state(
                committed=final_post_train_committed,
                playbook_before_curator=playbook_before_curator,
                base_rule_store_before_curator=base_rule_store_before_curator,
                base_next_global_id_before_curator=base_next_global_id_before_curator,
                last_attempt_playbook=last_attempt_playbook,
                last_attempt_rule_store=last_attempt_rule_store,
                last_attempt_next_global_id=last_attempt_next_global_id,
                last_attempt_operations=last_attempt_operations,
                last_attempt_rule_operation_results=last_attempt_rule_operation_results,
                last_attempt_created_rule_ids=last_attempt_created_rule_ids,
                last_attempt_curator_playbook_updated=last_attempt_curator_playbook_updated,
            )
            curator_playbook_updated = bool(
                committed_curator_state["playbook_updated"]
            )
            operations = list(committed_curator_state["operations"])
            rule_operation_results = list(
                committed_curator_state["rule_operation_results"]
            )
            created_rule_ids_this_step = list(
                committed_curator_state["created_rule_ids"]
            )
            playbook = str(committed_curator_state["playbook"] or "")
            next_global_id = int(committed_curator_state["next_global_id"])
            rule_store = committed_curator_state["rule_store"]
            if rule_store is not None:
                playbook = rule_store.render_active_playbook()
                next_global_id = rule_store.next_rule_index
            if not final_post_train_committed:
                final_post_train_result = {
                    "tracking": _build_effective_post_train_tracking_from_seed(
                        reason=final_post_train_acceptance_reason,
                        committed=False,
                        attempt_index=final_post_train_attempt_index,
                        skipped=False,
                    ),
                    "playbook": playbook,
                }
            print(
                (
                    "  ✓ Committed final curator attempt after exhausting retry budget "
                    f"(max_retry={max_post_train_attempts})."
                )
                if final_post_train_committed
                else (
                    "  ↷ Skipped committing the final failed curator attempt after exhausting retry budget "
                    f"(max_retry={max_post_train_attempts})."
                )
            )
    else:
        print("  [Step 3] Skip Curator (step frequency gate).")
        final_post_train_result = _evaluate_post_train_attempt(
            active_playbook=playbook,
            active_rule_store=rule_store,
            active_rule_operation_results=rule_operation_results,
            stage_name="post_train",
        )
        final_post_train_attempt_index = 1
        finalization = _resolve_post_train_finalization(
            curator_ran=False,
            accepted=False,
            acceptance_reason="",
            attempts_executed=1,
            max_attempts=max_post_train_attempts,
        )
        final_post_train_acceptance_reason = str(finalization["acceptance_reason"])
        final_post_train_committed = bool(finalization["committed"])

    curator_parse_success = None
    curator_parse_error = None
    curator_operation_error = None
    curator_raw_output = ""
    if curator_ran:
        curator_parse_success = bool((curate_info or {}).get("parse_success", False))
        curator_parse_error = (curate_info or {}).get("parse_error")
        curator_operation_error = (curate_info or {}).get("operation_error")
        curator_raw_output = str((curate_info or {}).get("response_text", "") or "")

    if final_post_train_result is None:
        raise RuntimeError("Post-train evaluation did not produce a result.")

    tracking["post_train"] = dict(final_post_train_result["tracking"])
    tracking["post_train"].setdefault("skipped", False)
    tracking["post_train"].setdefault("skip_reason", "")
    tracking["post_train"]["attempt_index"] = int(final_post_train_attempt_index or 0)
    tracking["post_train"]["acceptance_baseline_pre_seed_score"] = round(
        acceptance_baseline_pre_seed_score,
        4,
    )
    tracking["post_train"]["acceptance_baseline_pre_score"] = round(
        acceptance_baseline_pre_seed_score,
        4,
    )
    tracking["post_train"]["acceptance_reason"] = final_post_train_acceptance_reason
    tracking["post_train"]["committed"] = bool(final_post_train_committed)
    if reflector_retry_enabled:
        tracking["post_train"]["post_check_skipped"] = bool(curator_post_check_skipped)
    post_train_answer = str(tracking["post_train"].get("answer", "") or "")
    tracking["post_train_retry"] = {
        "max_retry": int(max_retry),
        "post_train_retry_limit_legacy": max(0, int(max_retry) - 1),
        "max_attempts": int(max_post_train_attempts),
        "attempts_executed": int(post_train_retry_attempts_executed),
        "accepted": bool(post_train_retry_accepted),
        "accepted_attempt": (
            int(post_train_retry_accepted_attempt)
            if post_train_retry_accepted_attempt is not None
            else None
        ),
        "final_committed": bool(final_post_train_committed),
        "last_rejected_feedback": str(last_rejected_retry_feedback or ""),
        "history": post_train_retry_history,
        "skipped": False,
        "skip_reason": "",
    }
    if reflector_retry_enabled:
        tracking["post_train_retry"]["post_check_skipped"] = bool(curator_post_check_skipped)
    tracking["curator_step"] = {
        "due": bool(curator_due),
        "ran": bool(curator_ran),
        "committed": bool(curator_ran and final_post_train_committed),
        "frequency": int(curator_frequency),
        "score_mode": str(curator_score_mode),
        "score_shuffle_seed": int(ablation_seed) + int(global_step),
        "input_bullets": int(curator_input_bullets or 0),
        "input_tokens": int(curator_input_tokens or 0),
        "cited_rule_ids": list(curator_cited_rule_ids),
        "operations": operations,
        "operation_results": rule_operation_results,
        "created_rule_ids": list(created_rule_ids_this_step),
        "playbook_updated": bool(curator_playbook_updated),
        "debug_log": curator_debug_log,
        "parse_success": curator_parse_success,
        "parse_error": curator_parse_error,
        "operation_error": curator_operation_error,
        "raw_output": curator_raw_output,
        "skipped": False,
        "skip_reason": "",
    }
    if reflector_retry_enabled:
        tracking["curator_step"]["post_check_skipped"] = bool(curator_post_check_skipped)

    rule_bootstrap_update: Dict[str, Any] = {
        "initial_score": 0.0,
        "bootstrap_score": 0.0,
        "pseudo_pulls": 0,
        "bootstrapped_rule_ids": [],
        "num_bootstrapped": 0,
        "reason": "",
        "reference_pre_score": round(float(tracking.get("pre_train", {}).get("seed_score", 0.0) or 0.0), 6),
        "reference_post_score": round(float(tracking.get("post_train", {}).get("seed_score", 0.0) or 0.0), 6),
        "reference_delta": 0.0,
        "reference_pre_mode": str(tracking.get("pre_train", {}).get("seed_mode", "") or ""),
    }
    if rule_store is not None and created_rule_ids_this_step:
        reference_pre_score = float(
            tracking.get("pre_train", {}).get(
                "seed_score",
                tracking.get("pre_train", {}).get("reference_score", 0.0),
            ) or 0.0
        )
        reference_post_score = float(
            tracking.get("post_train", {}).get("seed_score", 0.0) or 0.0
        )
        bootstrap_components = _compute_rule_bootstrap_score(
            pre_score=reference_pre_score,
            post_score=reference_post_score,
        )
        rule_bootstrap_update = rule_store.bootstrap_rule_scores(
            created_rule_ids_this_step,
            initial_score=float(bootstrap_components["bootstrap_score"]),
            pseudo_pulls=1,
            exploration=float(ucb_exploration),
            step=global_step,
            reason="seed_delta_bootstrap",
        )
        rule_bootstrap_update.update({
            "bootstrap_score": round(float(bootstrap_components["bootstrap_score"]), 6),
            "reference_pre_score": round(reference_pre_score, 6),
            "reference_post_score": round(reference_post_score, 6),
            "reference_delta": round(float(bootstrap_components["raw_delta"]), 6),
            "reference_pre_mode": str(tracking.get("pre_train", {}).get("seed_mode", "") or ""),
        })
        if int(rule_bootstrap_update.get("num_bootstrapped", 0) or 0) > 0:
            print(
                "  Rule bootstrap: "
                f"pre={reference_pre_score:.4f} | "
                f"post={reference_post_score:.4f} | "
                f"score={float(bootstrap_components['bootstrap_score']):.4f} "
                f"(0.5 + 0.5*(post-pre)) | "
                f"bootstrapped={rule_bootstrap_update.get('bootstrapped_rule_ids', [])}"
            )
            playbook = rule_store.render_active_playbook()
            next_global_id = rule_store.next_rule_index
    tracking["rule_bootstrap"] = rule_bootstrap_update
    tracking["summary"] = {
        "final_success": bool(final_success),
        "best_num_correct": int(best_num_correct),
        "reflection_effective": bool(reflection_effective),
        "effective_round_num": effective_round_num,
        "curator_ran": bool(curator_ran),
        "curator_committed": bool(final_post_train_committed),
        "post_train_attempt_index": int(final_post_train_attempt_index or 0),
        "post_train_acceptance_reason": str(final_post_train_acceptance_reason or ""),
        "skip_reason": (
            str(final_post_train_acceptance_reason or "")
            if final_post_train_acceptance_reason
            in {
                SKIP_REASON_MAX_RETRY_EXHAUSTED_SKIP_LAST_EXPERIMENT,
            }
            else ""
        ),
    }
    if reflector_retry_enabled:
        tracking["summary"].update({
            "reflector_retry_enabled": bool(reflector_retry_enabled),
            "reflector_retry_triggered": bool(reflector_retry_triggered),
            "reflector_retry_success": bool(reflector_retry_success),
            "reflector_retry_accepted": bool(reflector_retry_success),
            "reflector_retry_rounds": int(reflector_retry_rounds_executed),
            "reflector_retry_baseline_seed_score": round(
                reflector_retry_baseline_seed_score,
                4,
            ),
            "reflector_retry_baseline_avg_score": round(
                reflector_retry_baseline_avg_score,
                4,
            ),
            "reflector_retry_best_avg_score": round(
                reflector_retry_best_avg_score,
                4,
            ),
            "reflector_retry_success_round": (
                int(reflector_retry_success_round)
                if reflector_retry_success_round is not None
                else None
            ),
            "reflector_retry_accepted_round": (
                int(reflector_retry_success_round)
                if reflector_retry_success_round is not None
                else None
            ),
            "curator_post_check_skipped": bool(curator_post_check_skipped),
        })

    if rule_store is not None:
        playbook = rule_store.render_active_playbook()
        next_global_id = rule_store.next_rule_index

    return (
        pre_train_answer,
        post_train_answer,
        tracking,
        playbook,
        next_global_id,
        rule_store,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# GENERATOR DISPATCH (Agent only)
# ═══════════════════════════════════════════════════════════════════════════════


def _run_agent_generator(
    *,
    agent_cls,
    agent_model_cls,
    model_name,
    vlm_model_name,
    content_base_dir,
    construct_prompt_fn,
    sample,
    sop_dir,
    img_dir,
    playbook,
    reflection,
    scorer,
    max_turns,
    verbose,
    temperature: float = 0.0,
    call_tag: str = "",
    include_reflection: bool = False,
):
    """Run the multi-turn CurationAgent."""
    doc_id = sample_doc_id(sample, getattr(scorer, "task", None))

    messages = build_messages_with_playbook(
        construct_prompt_fn=construct_prompt_fn,
        sample=sample,
        sop_dir=sop_dir,
        playbook=playbook,
        reflection=reflection,
        include_reflection=include_reflection,
    )

    try:
        agent = _build_agent_instance(
            agent_cls=agent_cls,
            agent_model_cls=agent_model_cls,
            model_name=model_name,
            vlm_model_name=vlm_model_name,
            content_base_dir=content_base_dir,
        )
        agent_result = agent.run(
            messages=messages,
            doc_id=doc_id,
            max_turns=max_turns,
            verbose=verbose,
            temperature=temperature,
        )
    except Exception as e:
        print(f"    Agent error [{call_tag}]: {e}")
        return {
            "bullet_ids": [],
            "predicted": "",
            "pred_parsed": None,
            "raw_trajectory": [],
            "all_responses": [],
            "token_usage": {},
            "num_turns": 0,
        }

    return _collect_generation_outputs(agent_result, scorer)


# ═══════════════════════════════════════════════════════════════════════════════
# VALIDATION (evaluate current playbook on held-out samples)
# ═══════════════════════════════════════════════════════════════════════════════

def _dump_json_log(path: str, payload: Any, *, pretty: bool) -> None:
    """Write one JSON log file in either compact or human-readable form."""
    dump_kwargs: Dict[str, Any] = {"ensure_ascii": False}
    if pretty:
        dump_kwargs["indent"] = 2
    else:
        dump_kwargs["separators"] = (",", ":")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, **dump_kwargs)


def _build_val_detail(item: Dict[str, Any], *, include_full_details: bool) -> Dict[str, Any]:
    """Keep validation logs lightweight unless debug logging is enabled."""
    val_detail = dict(item["sample_identity"])
    val_detail.update({
        "score": item["score"],
        "is_correct": item["is_correct"],
        "num_turns": int(item.get("num_turns", 0) or 0),
    })
    if include_full_details:
        val_detail.update({
            "ground_truth": item["ground_truth"],
            "predicted_answer": item["predicted_answer"],
        })
    return val_detail


def _count_training_step_trajectories(tracking: Dict[str, Any]) -> int:
    """Count how many trajectories/generations were produced in one training step."""
    total = 0
    if not isinstance(tracking, dict):
        return total

    for key, block in tracking.items():
        if key in {"curator_step", "summary"} or not isinstance(block, dict):
            continue
        try:
            total += int(block.get("num_candidates", 0) or 0)
        except (TypeError, ValueError):
            continue
    return total


def _build_training_log_entry(
    *,
    global_step: int,
    sample_identity: Dict[str, Any],
    disease: str,
    pre_score: float,
    post_score: float,
    running_pre: float,
    running_post: float,
    playbook: str,
    gt_data_for_scorer: List[Dict[str, Any]],
    step_time: float,
    tracking: Dict[str, Any],
    task: str,
    include_full_details: bool,
) -> Dict[str, Any]:
    """Build either a minimal or full per-step training log entry."""
    candidate_scores = {
        stage_name: list(stage_data.get("candidate_scores", []))
        for stage_name, stage_data in tracking.items()
        if isinstance(stage_data, dict) and "candidate_scores" in stage_data
    }
    entry: Dict[str, Any] = {
        "step": global_step,
        "pre_train_score": round(pre_score, 4),
        "pre_train_seed_score": round(
            float(tracking.get("pre_train", {}).get("seed_score", pre_score) or pre_score),
            4,
        ),
        "pre_train_reference_score": round(
            float(tracking.get("pre_train", {}).get("reference_score", pre_score) or pre_score),
            4,
        ),
        "post_train_score": round(post_score, 4),
        "post_train_seed_score": round(
            float(tracking.get("post_train", {}).get("seed_score", post_score) or post_score),
            4,
        ),
        "post_train_committed": bool(
            tracking.get("post_train", {}).get("committed", True)
        ),
        "post_train_attempt_index": int(
            tracking.get("post_train", {}).get("attempt_index", 0) or 0
        ),
        "post_train_acceptance_reason": str(
            tracking.get("post_train", {}).get("acceptance_reason", "") or ""
        ),
        "post_train_retry_attempts": int(
            tracking.get("post_train_retry", {}).get("attempts_executed", 0) or 0
        ),
        "candidate_scores": candidate_scores,
    }
    if "reflector_retry" in tracking:
        entry.update({
            "reflector_retry_enabled": bool(
                tracking.get("reflector_retry", {}).get("enabled", False)
            ),
            "reflector_retry_triggered": bool(
                tracking.get("reflector_retry", {}).get("triggered", False)
            ),
            "reflector_retry_rounds": int(
                tracking.get("reflector_retry", {}).get("rounds_executed", 0) or 0
            ),
            "reflector_retry_success": bool(
                tracking.get("reflector_retry", {}).get("success", False)
            ),
            "reflector_retry_success_round": (
                tracking.get("reflector_retry", {}).get("success_round")
            ),
        })

    if include_full_details:
        entry.update({
            **{k: v for k, v in sample_identity.items() if k != "question"},
            "pre_train_is_correct": tracking.get("pre_train", {}).get("is_correct", False),
            "post_train_is_correct": tracking.get("post_train", {}).get("is_correct", False),
            "running_avg_pre": round(running_pre, 4),
            "running_avg_post": round(running_post, 4),
            "playbook_tokens": count_tokens_approx(playbook),
            "playbook_bullets": get_playbook_stats(playbook)["total_bullets"],
            "gt_items": len(gt_data_for_scorer),
            "step_time": round(step_time, 1),
            "post_train_retry": tracking.get("post_train_retry", {}),
            "curator_step": tracking.get("curator_step", {}),
            "rule_sampling": tracking.get("rule_sampling", {}),
            "rule_bootstrap": tracking.get("rule_bootstrap", {}),
            "summary": tracking.get("summary", {}),
        })
        if "reflector_retry" in tracking:
            entry["reflector_retry"] = tracking.get("reflector_retry", {})
        entry["disease"] = disease
        return entry

    return entry

def _evaluate_on_val(
    *,
    val_samples: List[Dict],
    val_df_full: pd.DataFrame,
    available_gt_fields: List[str],
    playbook: str,
    task: str,
    agent_cls,
    agent_model_cls,
    model_name: str,
    vlm_model_name: Optional[str],
    construct_prompt_fn,
    sop_dir: str,
    content_base_dir: str,
    img_dir: str,
    scorer,
    max_turns: int,
    verbose: bool,
    global_step: int,
    val_batch_size: int = 1,
    val_temperature: float = 0.0,
    log_full_val_details: bool = False,
) -> Dict[str, Any]:
    """Run the current playbook on validation samples (generation only, no training).

        For each val sample:
            1. Run current generator (Agent mode) with an empty reflection
            2. Score against GT

    Returns dict with val_iou, val_scores list, per-sample details.
    """
    print(f"\n{'─'*60}")
    print(f"VALIDATION @ step {global_step} — {len(val_samples)} samples (temp={val_temperature})")
    print(f"{'─'*60}")
    metric_label = primary_metric_label(task)
    metric_key = val_metric_key(task)

    _prewarm_shared_agent_resources(
        agent_cls=agent_cls,
        content_base_dir=content_base_dir,
    )

    val_scores = []
    val_details = []
    val_num_turns = []

    def _eval_one(i: int, sample: Dict[str, Any]) -> Dict[str, Any]:
        sample_identity = sample_log_identity(sample, task)
        sample_label = format_sample_log_label(sample, task)

        # Build GT
        gt_rows = val_df_full[sample_match_mask(val_df_full, sample, task)]
        gt_data = _build_gt_items_from_rows(gt_rows, available_gt_fields, task)

        run_output = _run_agent_generator(
            agent_cls=agent_cls,
            agent_model_cls=agent_model_cls,
            model_name=model_name,
            vlm_model_name=vlm_model_name,
            content_base_dir=content_base_dir,
            construct_prompt_fn=construct_prompt_fn,
            sample=sample,
            sop_dir=sop_dir,
            img_dir=img_dir,
            playbook=playbook,
            reflection="(empty)",
            scorer=scorer,
            max_turns=max_turns,
            verbose=verbose,
            temperature=val_temperature,
            call_tag=f"val_{i}",
        )
        predicted = run_output.get("predicted", "")
        pred_parsed = run_output.get("pred_parsed")

        is_correct, primary_score, comp = evaluate_is_correct(
            scorer, pred_parsed, gt_data, task,
        )
        return {
            "idx": i,
            "sample_identity": sample_identity,
            "sample_label": sample_label,
            "ground_truth": gt_data,
            "predicted_answer": predicted,
            "score": round(primary_score, 4),
            "is_correct": is_correct,
            "primary_score": primary_score,
            "num_turns": int(run_output.get("num_turns", 0) or 0),
        }

    val_batch_size = max(1, int(val_batch_size or 1))
    total = len(val_samples)

    for start in range(0, total, val_batch_size):
        batch = val_samples[start:start + val_batch_size]
        indexed_batch = list(enumerate(batch, start=start + 1))

        # Parallel semantics follow benchmark style: batch size controls
        # how many samples are inferred simultaneously.
        if len(indexed_batch) > 1:
            effective_workers = min(val_batch_size, len(indexed_batch))

            futures = {}
            with ThreadPoolExecutor(max_workers=effective_workers) as ex:
                for i, sample in indexed_batch:
                    fut = ex.submit(_eval_one, i, sample)
                    futures[fut] = i

                batch_results = []
                for fut in as_completed(futures):
                    i = futures[fut]
                    try:
                        batch_results.append(fut.result())
                    except Exception as e:
                        sample = val_samples[i - 1]
                        sample_identity = sample_log_identity(sample, task)
                        sample_label = format_sample_log_label(sample, task)
                        batch_results.append({
                            "idx": i,
                            "sample_identity": sample_identity,
                            "sample_label": sample_label,
                            "ground_truth": [],
                            "predicted_answer": "",
                            "score": 0.0,
                            "is_correct": False,
                            "primary_score": 0.0,
                            "num_turns": 0,
                        })
                        print(f"  ⚠ Val sample {i} failed: {e}")
        else:
            for i, sample in indexed_batch:
                try:
                    item = _eval_one(i, sample)
                except Exception as e:
                    sample_identity = sample_log_identity(sample, task)
                    sample_label = format_sample_log_label(sample, task)
                    item = {
                        "idx": i,
                        "sample_identity": sample_identity,
                        "sample_label": sample_label,
                        "ground_truth": [],
                        "predicted_answer": "",
                        "score": 0.0,
                        "is_correct": False,
                        "primary_score": 0.0,
                        "num_turns": 0,
                    }
                    print(f"  ⚠ Val sample {i} failed: {e}")

                val_scores.append(item["primary_score"])
                val_num_turns.append(int(item.get("num_turns", 0) or 0))
                val_detail = _build_val_detail(
                    item,
                    include_full_details=log_full_val_details,
                )
                val_details.append(val_detail)
                status = "✓" if item["is_correct"] else "✗"
                print(
                    f"  [{item['idx']}/{total}] {item['sample_label']} "
                    f"→ {metric_label}={item['primary_score']:.3f} {status} | "
                    f"steps={int(item.get('num_turns', 0) or 0)}"
                )
            continue

        for item in sorted(batch_results, key=lambda x: x["idx"]):
            val_scores.append(item["primary_score"])
            val_num_turns.append(int(item.get("num_turns", 0) or 0))
            val_detail = _build_val_detail(
                item,
                include_full_details=log_full_val_details,
            )
            val_details.append(val_detail)
            status = "✓" if item["is_correct"] else "✗"
            print(
                f"  [{item['idx']}/{total}] {item['sample_label']} "
                f"→ {metric_label}={item['primary_score']:.3f} {status} | "
                f"steps={int(item.get('num_turns', 0) or 0)}"
            )

    avg_score = sum(val_scores) / len(val_scores) if val_scores else 0.0
    avg_num_turns = sum(val_num_turns) / len(val_num_turns) if val_num_turns else 0.0
    print(f"  ── Val Avg {metric_label} = {avg_score:.4f} ({len(val_scores)} samples)")
    print(f"  ── Val Avg Agent Steps = {avg_num_turns:.2f}")
    print(f"{'─'*60}\n")

    return {
        "step": global_step,
        metric_key: round(avg_score, 4),
        "val_scores": [round(float(score), 4) for score in val_scores],
        "val_num_turns": [int(turns) for turns in val_num_turns],
        "val_avg_num_turns": round(float(avg_num_turns), 4),
        "val_details": val_details,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN TRAINING FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════

def train(
    task: str,
    model_name: str,
    vlm_model_name: str,
    train_csv: str,
    sop_dir: str,
    reflector_model: str = "deepseek-chat",
    curator_model: str = "deepseek-chat",
    num_train: int = -1,
    num_candidates: int = 4,
    gen_temperature: float = 0.5,
    seed_temperature: Optional[float] = None,
    branch_temperature: Optional[float] = None,
    max_turns: int = 20,
    curator_frequency: int = 1,
    max_retry: Optional[int] = None,
    post_train_retry_limit: Optional[int] = None,
    reflector_retry: bool = False,
    playbook_token_budget: int = 30000,
    initial_playbook_path: Optional[str] = None,
    save_dir: Optional[str] = None,
    content_base_dir: str = "./GDVbench/documents/content",
    img_dir: str = "./GDVbench/documents/img",
    wandb_project: Optional[str] = "race",
    wandb_run_name: str = None,
    verbose: bool = True,
    val_csv: str = None,
    val_size: int = -1,
    eval_steps: int = 0,
    val_batch_size: int = 1,
    run_init_val: bool = True,
    num_epochs: int = 1,
    debug_log_trajectories: bool = False,
    branch_rate: float = 0.5,
    branch_prob_cap: float = 0.8,
    trajectory_batch_mode: str = "tree",
    rule_score_alpha: float = 0.2,
    ucb_exploration: float = DEFAULT_RULE_CONFIDENCE_BETA,
    rule_selection_policy: str = "ucb",
    curator_score_mode: str = "lcb",
    ablation_seed: int = 42,
    wandb_rule_top_k: int = 20,
    wandb_rule_table_every: Optional[int] = None,
    initial_playbook_state_path: Optional[str] = None,
    experiments: Optional[List[str]] = None,
):
    """
    Main RACE training loop for GDVBench.

        Current agent-only flow:
            Step 1: Full-playbook tree pre-generation (seed + branches)
            Step 2: Parallel rule-sampling ablation on full-minus-sampled playbook
            Step 3: Single reflector pass over the tree batch
            Step 4: Curator playbook evolution from reflector insight
            Step 5: Full updated playbook deterministic post-seed evaluation
    """
    trajectory_batch_mode = str(trajectory_batch_mode or "tree").strip().lower()
    if trajectory_batch_mode != "tree":
        raise ValueError(
            "training only supports trajectory_batch_mode='tree'; "
            f"got {trajectory_batch_mode!r}"
        )
    experiments = _normalize_experiments(experiments)
    rule_selection_policy = (
        str(rule_selection_policy or "ucb").strip().lower().replace("-", "_")
    )
    curator_score_mode = (
        str(curator_score_mode or "lcb").strip().lower().replace("-", "_")
    )
    if rule_selection_policy not in RULE_SELECTION_POLICIES:
        raise ValueError(
            f"Unknown rule selection policy {rule_selection_policy!r}; "
            f"expected one of: {', '.join(RULE_SELECTION_POLICIES)}"
        )
    if curator_score_mode not in CURATOR_SCORE_MODES:
        raise ValueError(
            f"Unknown curator score mode {curator_score_mode!r}; "
            f"expected one of: {', '.join(CURATOR_SCORE_MODES)}"
        )
    ablation_seed = int(ablation_seed)

    resolved_seed_temperature = float(
        gen_temperature if seed_temperature is None else seed_temperature
    )
    resolved_branch_temperature = float(
        gen_temperature if branch_temperature is None else branch_temperature
    )
    max_retry_source = "--max_retry"
    if max_retry is not None:
        resolved_max_retry = int(max_retry)
    elif post_train_retry_limit is not None:
        max_retry_source = "--post_train_retry_limit"
        resolved_max_retry = int(post_train_retry_limit) + 1
    else:
        max_retry_source = "default"
        resolved_max_retry = 3
    resolved_max_retry = min(3, max(1, int(resolved_max_retry)))
    legacy_retry_limit = max(0, resolved_max_retry - 1)

    # ── Setup ──────────────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_tag = "agent"
    if not save_dir:
        save_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "results",
        )
    run_dir = os.path.join(save_dir, f"race_{task}_{mode_tag}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    playbook_dir = os.path.join(run_dir, "playbooks")
    os.makedirs(playbook_dir, exist_ok=True)
    rule_state_snapshot_dir = os.path.join(run_dir, "rule_state_snapshots")
    os.makedirs(rule_state_snapshot_dir, exist_ok=True)
    log_dir = os.path.join(run_dir, "logs") if debug_log_trajectories else None
    trajectory_debug_log_dir = None
    reflector_debug_log_dir = None
    curator_debug_log_dir = None
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        trajectory_debug_log_dir = os.path.join(log_dir, "trajectory_batches")
        reflector_debug_log_dir = os.path.join(log_dir, "reflector_jobs")
        curator_debug_log_dir = os.path.join(log_dir, "curator_jobs")
        os.makedirs(trajectory_debug_log_dir, exist_ok=True)
        os.makedirs(reflector_debug_log_dir, exist_ok=True)
        os.makedirs(curator_debug_log_dir, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────────
    import re as _re
    if is_practice_task(task):
        df = load_practice_csv(train_csv, task=task)
    elif is_papersearchqa_task(task):
        df = load_papersearchqa_data(train_csv)
    elif is_retro_task(task):
        df = load_retro_data(train_csv)
    else:
        df = pd.read_csv(train_csv)
        if 'PMID' not in df.columns:
            for col in df.columns:
                if 'pmid' in col.lower():
                    df['PMID'] = df[col].apply(
                        lambda x: _re.search(r'(\d+)', str(x)).group(1) if pd.notna(x) and _re.search(r'(\d+)', str(x)) else str(x)
                    )
                    print(f"Normalized PMID from column '{col}'")
                    break
        else:
            df['PMID'] = df['PMID'].apply(
                lambda x: _re.search(r'(\d+)', str(x)).group(1) if pd.notna(x) and _re.search(r'(\d+)', str(x)) else str(x)
            )

    df_full = df.copy()

    dedup_cols = (
        [c for c in ["sample_id"] if c in df.columns]
        if is_papersearchqa_task(task)
        else [c for c in ['Gene', 'Disease', 'PMID', 'MOI'] if c in df.columns]
    )
    if dedup_cols:
        before = len(df)
        df = df.drop_duplicates(subset=dedup_cols, keep='first')
        print(f"Dedup: {before} -> {len(df)} unique samples (full GT rows: {len(df_full)})")

    if num_train > 0 and num_train < len(df):
        df = df.sample(n=num_train, random_state=42)
        print(f"Sampled {num_train} samples (seed=42)")
    elif num_train > 0:
        df = df.head(num_train)

    train_samples = df.to_dict('records')

    print(f"\n{'='*60}")
    print("RACE TRAINING")
    print(f"{'='*60}")
    print(f"Task: {task}")
    agent_mode_label = (
        "RetroAgent"
        if is_retro_task(task)
        else "PaperSearchQAAgent"
        if is_papersearchqa_task(task)
        else "MathPracticeAgent"
        if is_math_task(task)
        else "CurationAgent"
    )
    print(f"Mode: Agent ({agent_mode_label})")
    print(f"Generator: {model_name}")
    print(f"Agent VLM (get_page): {vlm_model_name}")
    print(f"Reflector/Curator: {reflector_model}")
    print(f"Train samples: {len(train_samples)}")
    print(f"Epochs: {num_epochs} (total steps: {len(train_samples) * num_epochs})")
    print(f"Candidates per sample (k): {max(1, int(num_candidates))}")
    print("Trajectory batch mode: tree (training-only)")
    print(f"Distance-based branch rate: {branch_rate}")
    print(f"Branch probability cap: {branch_prob_cap}")
    print("Pre-train seed generation temperature: 0.0 (deterministic seed baseline)")
    print(f"Configured seed generation temperature: {resolved_seed_temperature}")
    print(f"Branch generation temperature: {resolved_branch_temperature}")
    print(f"Legacy generation temperature fallback: {gen_temperature}")
    print("Post-train generation: fixed temp=0.0, k=1, full updated playbook")
    if reflector_retry:
        print("Post-train comparison baseline: deterministic pre-train seed score")
        print(
            "Post-train retry policy: "
            "curator commits skip the post_seed>pre_seed gate when "
            "--reflector_retry is enabled; post-train still runs for logging."
        )
    else:
        print("Post-train comparison baseline: deterministic pre-train seed score")
        print(
            "Post-train retry policy: "
            f"accept curator update if post_seed>pre_seed or post_seed=1.0; "
            f"allow up to {int(resolved_max_retry)} curator attempt(s) per sample "
            f"(source={max_retry_source}, capped at 3), then "
            + (
                "commit the last failed attempt"
                if DEFAULT_COMMIT_LAST_FAILED_CURATOR_ATTEMPT
                else "skip committing the last failed attempt"
            )
        )
    print(
        "Reflector insight pass: "
        + (
            "single pass + tree-batch retry "
            f"up to {DEFAULT_REFLECTOR_RETRY_ROUNDS} round(s)"
            if reflector_retry
            else "single pass"
        )
    )
    print(f"Curator frequency: every {curator_frequency} steps")
    print(
        "Experiments: "
        + (
            ", ".join(experiments)
            if experiments
            else "(none active)"
        )
    )
    print(f"Playbook token budget setting: {playbook_token_budget} (informational only; not enforced)")
    sampling_budget_desc = (
        "Rule sampling budget: "
        "sample_k=max(1, floor(sqrt(num_active_rules))) when the active pool is non-empty"
    )
    sampling_budget_desc += (
        f"; EMA alpha={float(rule_score_alpha)}, "
        f"UCB/LCB beta={float(ucb_exploration)}"
    )
    print(sampling_budget_desc)
    print(
        "Valuation ablation controls: "
        f"selection_policy={rule_selection_policy} | "
        f"curator_score_mode={curator_score_mode} | "
        f"seed={ablation_seed}"
    )
    print("Rule pool semantics: single active sampling pool; rule deletion remains curator-only")
    if reflector_retry:
        print(
            "Reflector retry: "
            f"enabled (max {DEFAULT_REFLECTOR_RETRY_ROUNDS} tree-batch validation round(s); "
            "accept if retry avg improves or reaches 1.0)"
        )
    _ = (wandb_rule_top_k, wandb_rule_table_every)
    if eval_steps > 0:
        print(f"Val batching: batch_size={val_batch_size}")
        print(f"Initial val at step 0: {run_init_val}")

    # ── Load validation data (optional) ────────────────────────────────────
    val_samples = None
    val_df_full = None
    val_log = []
    if val_csv and eval_steps > 0:
        if is_practice_task(task):
            val_df = load_practice_csv(val_csv, task=task)
        elif is_papersearchqa_task(task):
            val_df = load_papersearchqa_data(val_csv)
        elif is_retro_task(task):
            val_df = load_retro_data(val_csv)
        else:
            val_df = pd.read_csv(val_csv)
            # Normalize PMID
            if 'PMID' not in val_df.columns:
                for col in val_df.columns:
                    if 'pmid' in col.lower():
                        val_df['PMID'] = val_df[col].apply(
                            lambda x: _re.search(r'(\d+)', str(x)).group(1) if pd.notna(x) and _re.search(r'(\d+)', str(x)) else str(x)
                        )
                        break
            else:
                val_df['PMID'] = val_df['PMID'].apply(
                    lambda x: _re.search(r'(\d+)', str(x)).group(1) if pd.notna(x) and _re.search(r'(\d+)', str(x)) else str(x)
                )
        val_df_full = val_df.copy()
        val_dedup_cols = (
            [c for c in ["sample_id"] if c in val_df.columns]
            if is_papersearchqa_task(task)
            else [c for c in ['Gene', 'Disease', 'PMID', 'MOI'] if c in val_df.columns]
        )
        if val_dedup_cols:
            val_df = val_df.drop_duplicates(subset=val_dedup_cols, keep='first')
        # Limit validation set size if specified
        if val_size > 0 and len(val_df) > val_size:
            val_df = val_df.head(val_size)
            print(f"Val samples limited to {val_size}")
        val_samples = val_df.to_dict('records')
        print(f"Val samples: {len(val_samples)} (eval every {eval_steps} steps)")
    else:
        print("Val: disabled")

    print(f"{'='*60}\n")

    # ── Load prompt constructor ────────────────────────────────────────────
    prompt_module_name = "retro_prompt" if is_retro_task(task) else f"{task}_prompt"
    prompt_module = importlib.import_module(f".prompt.{prompt_module_name}", package=__package__)
    construct_prompt_fn = prompt_module.construct_prompt

    # ── Initialize models ──────────────────────────────────────────────────
    from .agent.model import APIModel
    if is_retro_task(task):
        from .retro_r1.retro_agent import RetroAgent
        agent_cls = RetroAgent
    elif is_papersearchqa_task(task):
        from .agent.PaperSearchQAAgent import PaperSearchQAAgent
        agent_cls = PaperSearchQAAgent
    elif is_math_task(task):
        from .agent.PracticeAgent import MathPracticeAgent
        agent_cls = MathPracticeAgent
    else:
        from .agent.CurationAgent import CurationAgent
        agent_cls = CurationAgent
    agent_model_cls = APIModel

    _prewarm_shared_agent_resources(
        agent_cls=agent_cls,
        content_base_dir=content_base_dir,
    )

    reflector = Reflector(
        model=reflector_model,
        temperature=0.0
    )
    curator = Curator(model=curator_model, temperature=0.0)

    # ── Initialize playbook / structured rule store ───────────────────────
    resolved_initial_playbook_state_path = None
    if initial_playbook_state_path:
        resolved_initial_playbook_state_path = os.path.abspath(initial_playbook_state_path)
        if not os.path.isfile(resolved_initial_playbook_state_path):
            raise FileNotFoundError(
                f"Initial playbook state not found: {resolved_initial_playbook_state_path}"
            )
        rule_store = RuleStore.load(resolved_initial_playbook_state_path)
        if not rule_store.task:
            rule_store.task = task
        playbook = rule_store.render_active_playbook()
        resolved_initial_playbook_path = None
    else:
        playbook, resolved_initial_playbook_path = resolve_initial_playbook(
            task=task,
            initial_playbook_path=initial_playbook_path,
        )
        rule_store = RuleStore.from_playbook(playbook, task=task)
        playbook = rule_store.render_active_playbook()
    next_global_id = rule_store.next_rule_index
    rule_store.refresh_rule_confidence_scores(exploration=float(ucb_exploration))
    initial_playbook_stats = get_playbook_stats(playbook)
    initial_playbook_tokens = count_tokens_approx(playbook)
    print(
        "Initial playbook: "
        + (
            f"loaded from structured state {resolved_initial_playbook_state_path}"
            if resolved_initial_playbook_state_path
            else f"loaded from {resolved_initial_playbook_path}"
            if resolved_initial_playbook_path
            else "default empty template"
        )
    )
    print(
        f"Initial playbook stats: {initial_playbook_stats['total_bullets']} bullets | "
        f"~{initial_playbook_tokens} tokens | next_global_id={next_global_id}"
    )

    # ── GT field detection ─────────────────────────────────────────────────
    gt_columns_map = {
        "experimental_evidence": ['Label', 'Experimental_Category', 'Explanation',
                                   'Points', 'Default_Points', 'Reason_Changed'],
        "case_level_variants": ['Label', 'Variant', 'Variant_Type',
                                 'Points', 'Default_Points', 'Explanation'],
        "case_level_segregation": ['Label', 'LOD_Score', 'Sequencing_Method',
                                    'Num_Affected'],
        "math_reasoning": ["answer", "question", "dataset"],
        "papersearchqa": ["golden_answers", "answer"],
        "retro": ["target", "target_molecule", "level"],
        "retro_pathway": ["target", "target_molecule", "level"],
        "reaction_pathway_search": ["target", "target_molecule", "level"],
    }
    gt_fields = gt_columns_map.get(task, [])
    available_gt_fields = [f for f in gt_fields if f in df.columns]
    print(f"GT fields available in CSV: {available_gt_fields}")

    # ── Initialize GDVScorer ──────────────────────────────────────────────
    if is_retro_task(task):
        from .retro_r1.retro_scorer import RetroScorer
        scorer = RetroScorer(task="retro")
    elif is_practice_task(task):
        scorer = PracticeScorer(task=task, judge_model_name=reflector_model)
    elif is_papersearchqa_task(task):
        scorer = PaperSearchQAScorer(task=task)
    else:
        from .score import GDVScorer
        scorer = GDVScorer.__new__(GDVScorer)
        scorer.task = 'experiment' if task == 'experimental_evidence' else task.replace('case_level_', '')
        scorer.use_llm_judge = False
        scorer.judge = None
        scorer.global_stats = None

    # ── WandB ──────────────────────────────────────────────────────────────
    use_wandb = bool(wandb_project)
    if use_wandb:
        try:
            import wandb
            wandb.init(
                project=wandb_project,
                name=wandb_run_name or f"race_{task}_{mode_tag}_{timestamp}",
                config={
                    "task": task,
                    "mode": mode_tag,
                    "generator_model": model_name,
                    "vlm_model_name": vlm_model_name,
                    "reflector_model": reflector_model,
                    "curator_model": curator_model,
                    "train_csv": os.path.abspath(train_csv),
                    "val_csv": os.path.abspath(val_csv) if val_csv else None,
                    "num_train": len(train_samples),
                    "num_epochs": int(num_epochs),
                    "num_candidates": max(1, int(num_candidates)),
                    "trajectory_batch_mode": trajectory_batch_mode,
                    "trajectory_batch_mode_effective": "tree",
                    "gen_temperature": gen_temperature,
                    "seed_temperature": resolved_seed_temperature,
                    "branch_temperature": resolved_branch_temperature,
                    "rule_score_alpha": float(rule_score_alpha),
                    "ucb_exploration": float(ucb_exploration),
                    "rule_selection_policy": rule_selection_policy,
                    "curator_score_mode": curator_score_mode,
                    "ablation_seed": ablation_seed,
                    "max_retry": int(resolved_max_retry),
                    "max_retry_source": max_retry_source,
                    **({
                        "reflector_retry": bool(reflector_retry),
                        "reflector_retry_max_rounds": int(DEFAULT_REFLECTOR_RETRY_ROUNDS),
                        "curator_post_check_skipped_when_reflector_retry": bool(reflector_retry),
                    } if reflector_retry else {}),
                    "curator_frequency": curator_frequency,
                    "eval_steps": int(eval_steps),
                    "val_size": int(val_size),
                    "val_batch_size": int(val_batch_size),
                    "experiments": list(experiments),
                    "post_train_retry_exhaustion_policy": (
                        "commit_last_failed_attempt"
                        if DEFAULT_COMMIT_LAST_FAILED_CURATOR_ATTEMPT
                        else "skip_last_failed_attempt"
                    ),
                    "post_train_retry_limit_legacy": int(legacy_retry_limit),
                    "playbook_token_budget": playbook_token_budget,
                    "max_turns": max_turns,
                    "initialized_from_existing_playbook": bool(resolved_initial_playbook_path),
                    "initial_playbook_bullets": initial_playbook_stats["total_bullets"],
                },
            )
            wandb.define_metric("global_step")
            print("✓ WandB initialized\n")
        except ImportError:
            print("Warning: wandb not installed, skipping")
            use_wandb = False
        except Exception as e:
            print(f"Warning: wandb init failed, skipping ({e})")
            use_wandb = False

    wandb_pending_step: Optional[int] = None
    wandb_pending_metrics: Dict[str, Any] = {}

    def _wandb_log(metrics: Dict[str, Any], *, step: Optional[int] = None, flush: bool = False) -> None:
        """Buffer WandB metrics so train/val logs can share the same training step."""
        nonlocal wandb_pending_step, wandb_pending_metrics
        if not use_wandb:
            return

        import wandb

        if step is None:
            wandb.log(dict(metrics))
            return

        step = int(step)
        if wandb_pending_step is not None and step != wandb_pending_step:
            payload = dict(wandb_pending_metrics)
            payload["global_step"] = wandb_pending_step
            wandb.log(payload, step=wandb_pending_step)
            wandb_pending_step = None
            wandb_pending_metrics = {}

        if wandb_pending_step is None:
            wandb_pending_step = step
            wandb_pending_metrics = {}

        wandb_pending_metrics.update(dict(metrics))

        if flush:
            payload = dict(wandb_pending_metrics)
            payload["global_step"] = wandb_pending_step
            wandb.log(payload, step=wandb_pending_step)
            wandb_pending_step = None
            wandb_pending_metrics = {}

    def _save_rule_state_snapshot(step: int, label: str = "step") -> str:
        rule_store.refresh_rule_confidence_scores(exploration=float(ucb_exploration))
        path = os.path.join(
            rule_state_snapshot_dir,
            f"{label}_{int(step):04d}_playbook_state.json",
        )
        rule_store.save(path)
        rule_store.save(os.path.join(run_dir, "playbook_state.json"))
        return path

    # ── Save config ───────────────────────────────────────────────────────
    config = {
        "task": task,
        "mode": mode_tag,
        "generator_model": model_name,
        "vlm_model_name": vlm_model_name,
        "reflector_model": reflector_model,
        "curator_model": curator_model,
        "train_csv": os.path.abspath(train_csv),
        "val_csv": os.path.abspath(val_csv) if val_csv else None,
        "num_train": len(train_samples),
        "num_epochs": int(num_epochs),
        "num_candidates": max(1, int(num_candidates)),
        "trajectory_batch_mode": trajectory_batch_mode,
        "trajectory_batch_mode_effective": "tree",
        "gen_temperature": gen_temperature,
        "seed_temperature": resolved_seed_temperature,
        "branch_temperature": resolved_branch_temperature,
        "rule_score_alpha": float(rule_score_alpha),
        "ucb_exploration": float(ucb_exploration),
        "rule_selection_policy": rule_selection_policy,
        "curator_score_mode": curator_score_mode,
        "ablation_seed": ablation_seed,
        "max_retry": int(resolved_max_retry),
        "max_retry_source": max_retry_source,
        **({
            "reflector_retry": bool(reflector_retry),
            "reflector_retry_max_rounds": int(DEFAULT_REFLECTOR_RETRY_ROUNDS),
            "curator_post_check_skipped_when_reflector_retry": bool(reflector_retry),
        } if reflector_retry else {}),
        "curator_frequency": curator_frequency,
        "eval_steps": int(eval_steps),
        "val_size": int(val_size),
        "val_batch_size": int(val_batch_size),
        "experiments": list(experiments),
        "post_train_retry_exhaustion_policy": (
            "commit_last_failed_attempt"
            if DEFAULT_COMMIT_LAST_FAILED_CURATOR_ATTEMPT
            else "skip_last_failed_attempt"
        ),
        "post_train_retry_limit_legacy": int(legacy_retry_limit),
        "playbook_token_budget": playbook_token_budget,
        "max_turns": max_turns,
        "run_init_val": run_init_val,
        "initial_playbook_path": resolved_initial_playbook_path,
        "initial_playbook_state_path": resolved_initial_playbook_state_path,
        "initialized_from_existing_playbook": bool(resolved_initial_playbook_path),
        "initialized_from_existing_playbook_state": bool(resolved_initial_playbook_state_path),
        "initial_playbook_bullets": initial_playbook_stats["total_bullets"],
        "initial_playbook_tokens": initial_playbook_tokens,
        "debug_log_trajectories": bool(debug_log_trajectories),
        "branch_rate": float(branch_rate),
        "branch_prob_cap": float(branch_prob_cap),
        "timestamp": timestamp,
    }
    initial_playbook_snapshot_path = os.path.join(run_dir, "initial_playbook.md")
    with open(initial_playbook_snapshot_path, "w", encoding="utf-8") as f:
        f.write(playbook)
    initial_playbook_state_snapshot_path = os.path.join(run_dir, "initial_playbook_state.json")
    rule_store.save(initial_playbook_state_snapshot_path)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # ═══════════════════════════════════════════════════════════════════════
    # TRAINING LOOP
    # ═══════════════════════════════════════════════════════════════════════
    training_log = []
    pre_score_history = []
    post_score_history = []
    global_step = 0
    total_steps = len(train_samples) * num_epochs
    best_val_score: Optional[float] = None
    best_val_step: Optional[int] = None
    best_playbook = playbook
    best_rule_store = rule_store.clone()

    def _maybe_update_best_checkpoint(val_result: Dict[str, Any]) -> None:
        nonlocal best_val_score, best_val_step, best_playbook, best_rule_store
        metric_key = val_metric_key(task)
        if metric_key not in val_result:
            return
        score = float(val_result.get(metric_key, 0.0) or 0.0)
        if best_val_score is None or score > best_val_score:
            best_val_score = score
            best_val_step = int(val_result.get("step", 0) or 0)
            rule_store.refresh_rule_confidence_scores(exploration=float(ucb_exploration))
            best_playbook = playbook
            best_rule_store = rule_store.clone()
            with open(os.path.join(run_dir, "best_playbook.md"), "w", encoding="utf-8") as f:
                f.write(best_playbook)
            best_rule_store.save(os.path.join(run_dir, "best_playbook_state.json"))

    # ── Initial validation before training (step 0) ───────────────────────
    if run_init_val and eval_steps > 0 and val_samples is not None:
        val_log_metric_key = val_metric_key(task)
        init_val = _evaluate_on_val(
            val_samples=val_samples,
            val_df_full=val_df_full,
            available_gt_fields=available_gt_fields,
            playbook=playbook,
            task=task,
            agent_cls=agent_cls,
            agent_model_cls=agent_model_cls,
            model_name=model_name,
            vlm_model_name=vlm_model_name,
            construct_prompt_fn=construct_prompt_fn,
            sop_dir=sop_dir,
            content_base_dir=content_base_dir,
            img_dir=img_dir,
            scorer=scorer,
            max_turns=max_turns,
            verbose=verbose,
            global_step=0,
            val_batch_size=val_batch_size,
            val_temperature=0.0,
            log_full_val_details=debug_log_trajectories,
        )
        init_val["epoch"] = 0
        val_log.append(init_val)
        _maybe_update_best_checkpoint(init_val)
        _dump_json_log(
            os.path.join(run_dir, "val_log.json"),
            val_log,
            pretty=debug_log_trajectories,
        )

        if use_wandb:
            _wandb_log({
                val_log_metric_key: init_val[val_log_metric_key],
            }, step=0, flush=True)
    elif eval_steps > 0 and val_samples is not None:
        print("Skip initial validation (step 0): run_init_val=False")

    for epoch in range(1, num_epochs + 1):
      # Shuffle sample order each epoch (deterministic, different per epoch)
      if epoch > 1:
          import random
          epoch_samples = list(train_samples)  # copy
          random.Random(42 + epoch).shuffle(epoch_samples)
      else:
          epoch_samples = train_samples

      print(f"\n{'#'*60}")
      print(f"EPOCH {epoch}/{num_epochs}")
      print(f"{'#'*60}")

      for step_in_epoch, sample in enumerate(epoch_samples, 1):
        global_step += 1
        sample_identity = sample_log_identity(sample, task)
        sample_label = format_sample_log_label(sample, task)
        disease = sample_domain_label(sample, task)

        print(f"\n{'='*60}")
        print(
            f"STEP {global_step}/{total_steps} "
            f"(Epoch {epoch}/{num_epochs}, {step_in_epoch}/{len(epoch_samples)}) — {sample_label}"
        )
        print(f"{'='*60}")

        step_start = time.time()

        # ── Build GT data for this sample ─────────────────────────────
        gt_rows = df_full[sample_match_mask(df_full, sample, task)]
        gt_data_for_scorer = _build_gt_items_from_rows(gt_rows, available_gt_fields, task)

        # ── _train_single_sample ──────────────────────────────────────
        try:
            (
                pre_answer, post_answer, tracking,
                playbook, next_global_id, rule_store,
            ) = _train_single_sample(
                agent_cls=agent_cls,
                agent_model_cls=agent_model_cls,
                model_name=model_name,
                vlm_model_name=vlm_model_name,
                content_base_dir=content_base_dir,
                construct_prompt_fn=construct_prompt_fn,
                sample=sample,
                sop_dir=sop_dir,
                img_dir=img_dir,
                playbook=playbook,
                next_global_id=next_global_id,
                rule_store=rule_store,
                reflector=reflector,
                curator=curator,
                scorer=scorer,
                gt_data_for_scorer=gt_data_for_scorer,
                task=task,
                num_candidates=num_candidates,
                gen_temperature=gen_temperature,
                seed_temperature=resolved_seed_temperature,
                branch_temperature=resolved_branch_temperature,
                max_turns=max_turns,
                curator_frequency=curator_frequency,
                max_retry=resolved_max_retry,
                reflector_retry=reflector_retry,
                global_step=global_step,
                verbose=verbose,
                trajectory_debug_log_dir=trajectory_debug_log_dir,
                reflector_debug_log_dir=reflector_debug_log_dir,
                curator_debug_log_dir=curator_debug_log_dir,
                branch_rate=branch_rate,
                branch_prob_cap=branch_prob_cap,
                trajectory_batch_mode=trajectory_batch_mode,
                rule_score_alpha=rule_score_alpha,
                ucb_exploration=ucb_exploration,
                rule_selection_policy=rule_selection_policy,
                curator_score_mode=curator_score_mode,
                ablation_seed=ablation_seed,
                experiments=experiments,
            )
        except Exception as e:
            print(f"  ❌ Step {global_step} error: {e}")
            import traceback; traceback.print_exc()
            error_log = {"step": global_step, "error": str(e)}
            if debug_log_trajectories:
                error_log.update(sample_identity)
            training_log.append(error_log)
            continue

        step_time = time.time() - step_start

        pre_batch_avg_score = float(tracking.get("pre_train", {}).get("avg_score", 0.0) or 0.0)
        pre_score = float(
            tracking.get("pre_train", {}).get(
                "seed_score",
                tracking.get("pre_train", {}).get("reference_score", pre_batch_avg_score),
            ) or 0.0
        )
        pre_reference_score = float(
            tracking.get("pre_train", {}).get("reference_score", pre_score) or pre_score
        )
        post_score = float(
            tracking.get("post_train", {}).get(
                "seed_score",
                tracking.get("post_train", {}).get("primary_score", 0.0),
            ) or 0.0
        )
        pre_score_history.append(pre_score)
        post_score_history.append(post_score)

        running_pre = sum(pre_score_history) / len(pre_score_history)
        running_post = sum(post_score_history) / len(post_score_history)
        playbook_tokens = count_tokens_approx(playbook)
        playbook_bullets = get_playbook_stats(playbook)["total_bullets"]

        # ── Logging ───────────────────────────────────────────────────
        step_log = _build_training_log_entry(
            global_step=global_step,
            sample_identity=sample_identity,
            disease=disease,
            pre_score=pre_score,
            post_score=post_score,
            running_pre=running_pre,
            running_post=running_post,
            playbook=playbook,
            gt_data_for_scorer=gt_data_for_scorer,
            step_time=step_time,
            tracking=tracking,
            task=task,
            include_full_details=debug_log_trajectories,
        )
        training_log.append(step_log)

        if use_wandb:
            wandb_step_metrics = {
                "running_avg_pre": running_pre,
                "running_avg_post": running_post,
                "playbook_tokens": playbook_tokens,
                "playbook_bullets": playbook_bullets,
            }
            if "reflector_retry" in tracking:
                wandb_step_metrics.update({
                    "reflector_retry/triggered": int(
                        bool(tracking.get("reflector_retry", {}).get("triggered", False))
                    ),
                    "reflector_retry/rounds": int(
                        tracking.get("reflector_retry", {}).get("rounds_executed", 0) or 0
                    ),
                    "reflector_retry/success": int(
                        bool(tracking.get("reflector_retry", {}).get("success", False))
                    ),
                })
            _wandb_log(wandb_step_metrics, step=global_step)

        # Save playbook snapshot
        pb_path = os.path.join(playbook_dir, f"step_{global_step:04d}_playbook.md")
        with open(pb_path, "w") as f:
            f.write(playbook)
        rule_state_snapshot_path = _save_rule_state_snapshot(global_step)
        if training_log and isinstance(training_log[-1], dict):
            training_log[-1]["rule_state_snapshot"] = rule_state_snapshot_path

        _dump_json_log(
            os.path.join(run_dir, "training_log.json"),
            training_log,
            pretty=debug_log_trajectories,
        )

        print(f"  ✓ Step {global_step} done — Pre(seed)={pre_score:.3f} | "
              f"Pre(avg)={pre_batch_avg_score:.3f} | "
              f"Pre(ref)={pre_reference_score:.3f} | "
              f"Post(seed)={post_score:.3f} | "
              f"Playbook: {playbook_bullets} bullets | "
              f"Running avg: Pre={running_pre:.3f} Post={running_post:.3f}")

        # ── Periodic validation ───────────────────────────────────────
        should_run_periodic_val = (
            eval_steps > 0
            and val_samples is not None
            and global_step % eval_steps == 0
        )
        if should_run_periodic_val:
            val_log_metric_key = val_metric_key(task)
            val_result = _evaluate_on_val(
                val_samples=val_samples,
                val_df_full=val_df_full,
                available_gt_fields=available_gt_fields,
                playbook=playbook,
                task=task,
                agent_cls=agent_cls,
                agent_model_cls=agent_model_cls,
                model_name=model_name,
                vlm_model_name=vlm_model_name,
                construct_prompt_fn=construct_prompt_fn,
                sop_dir=sop_dir,
                content_base_dir=content_base_dir,
                img_dir=img_dir,
                scorer=scorer,
                max_turns=max_turns,
                verbose=verbose,
                global_step=global_step,
                val_batch_size=val_batch_size,
                val_temperature=0.0,
                log_full_val_details=debug_log_trajectories,
            )
            val_result["epoch"] = epoch
            val_log.append(val_result)
            _maybe_update_best_checkpoint(val_result)

            # Save val log
            _dump_json_log(
                os.path.join(run_dir, "val_log.json"),
                val_log,
                pretty=debug_log_trajectories,
            )

            if use_wandb:
                _wandb_log({
                    val_log_metric_key: val_result[val_log_metric_key],
                }, step=global_step)

        if use_wandb:
            should_defer_final_flush = (
                global_step == total_steps
                and eval_steps > 0
                and val_samples is not None
                and total_steps % eval_steps != 0
            )
            if not should_defer_final_flush:
                _wandb_log({}, step=global_step, flush=True)

    # ── Final validation ──────────────────────────────────────────────
    if (
        eval_steps > 0
        and val_samples is not None
        and total_steps % eval_steps != 0  # skip if just ran
    ):
        val_log_metric_key = val_metric_key(task)
        val_result = _evaluate_on_val(
            val_samples=val_samples,
            val_df_full=val_df_full,
            available_gt_fields=available_gt_fields,
            playbook=playbook,
            task=task,
            agent_cls=agent_cls,
            agent_model_cls=agent_model_cls,
            model_name=model_name,
            vlm_model_name=vlm_model_name,
            construct_prompt_fn=construct_prompt_fn,
            sop_dir=sop_dir,
            content_base_dir=content_base_dir,
            img_dir=img_dir,
            scorer=scorer,
            max_turns=max_turns,
            verbose=verbose,
            global_step=total_steps,
            val_batch_size=val_batch_size,
            val_temperature=0.0,
            log_full_val_details=debug_log_trajectories,
        )
        val_result["epoch"] = num_epochs
        val_log.append(val_result)
        _maybe_update_best_checkpoint(val_result)
        _save_rule_state_snapshot(total_steps, label="final_val")
        _dump_json_log(
            os.path.join(run_dir, "val_log.json"),
            val_log,
            pretty=debug_log_trajectories,
        )

        if use_wandb:
            _wandb_log({
                val_log_metric_key: val_result[val_log_metric_key],
            }, step=total_steps, flush=True)

    # ═══════════════════════════════════════════════════════════════════════
    # FINAL SAVE
    # ═══════════════════════════════════════════════════════════════════════
    # Keep final_* artifacts aligned with the latest training step. Validation-
    # selected artifacts are stored separately under best_playbook*.
    final_output_playbook = playbook
    final_output_rule_store = rule_store.clone()
    final_output_rule_store.refresh_rule_confidence_scores(exploration=float(ucb_exploration))
    final_playbook_path = os.path.join(run_dir, "final_playbook.md")
    with open(final_playbook_path, "w") as f:
        f.write(final_output_playbook)
    final_playbook_state_path = os.path.join(run_dir, "final_playbook_state.json")
    final_output_rule_store.save(final_playbook_state_path)
    rule_store.refresh_rule_confidence_scores(exploration=float(ucb_exploration))
    rule_store.save(os.path.join(run_dir, "playbook_state.json"))

    _dump_json_log(
        os.path.join(run_dir, "training_log.json"),
        training_log,
        pretty=debug_log_trajectories,
    )

    if use_wandb:
        if wandb_pending_step is not None:
            _wandb_log({}, step=wandb_pending_step, flush=True)
        import wandb
        artifact = wandb.Artifact(f"playbook_{task}", type="playbook")
        artifact.add_file(final_playbook_path)
        artifact.add_file(final_playbook_state_path)
        wandb.log_artifact(artifact)
        wandb.finish()

    final_pre = sum(pre_score_history) / len(pre_score_history) if pre_score_history else 0.0
    final_post = sum(post_score_history) / len(post_score_history) if post_score_history else 0.0
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Pre-Train  Avg Seed Score: {final_pre:.4f}")
    print(f"Post-Train Avg Seed Score: {final_post:.4f}")
    print(f"Samples: {len(pre_score_history)}")
    if best_val_score is not None:
        print(f"Best val checkpoint: step {best_val_step} score={best_val_score:.4f}")
        print("Best-val playbook saved to: best_playbook.md")
    print(f"Final playbook: latest step {total_steps}")
    print(f"Playbook: {count_tokens_approx(final_output_playbook)} tokens, "
          f"{get_playbook_stats(final_output_playbook)['total_bullets']} bullets")
    print(f"Results saved to: {run_dir}")
    print(f"{'='*60}\n")

    return {
        "playbook": final_output_playbook,
        "playbook_state": final_output_rule_store.to_dict(),
        "best_playbook": best_playbook if best_val_score is not None else None,
        "best_playbook_state": (
            best_rule_store.to_dict()
            if best_val_score is not None
            else None
        ),
        "best_val_score": best_val_score,
        "best_val_step": best_val_step,
        "training_log": training_log,
        "run_dir": run_dir,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════

def build_arg_parser() -> argparse.ArgumentParser:
    practice_dataset_choices = list(MATH_DATASET_PRESETS)
    parser = argparse.ArgumentParser(
        description="RACE training for tool-using agents")

    # Task
    parser.add_argument("--task", type=str, default="experimental_evidence",
                        choices=["experimental_evidence", "case_level_variants",
                                 "case_level_segregation",
                                 "math_reasoning", "papersearchqa",
                                 "retro", "retro_pathway", "reaction_pathway_search"],
                        help="Task to train on")

    # Models
    parser.add_argument("--model_name", type=str, default="deepseek-chat",
                        help="Generator model for Agent mode")
    parser.add_argument("--vlm_model_name", type=str, default="qwen3-vl-plus",
                        help="Dedicated VLM model for get_page in Agent mode (set to 'none' to disable)")
    parser.add_argument("--reflector_model", type=str, default="deepseek-chat",
                        help="Reflector model")
    parser.add_argument("--curator_model", type=str, default="deepseek-chat",
                        help="Curator model")

    # Data
    parser.add_argument("--train_csv", "--train-data", "--train_data", dest="train_csv", type=str, default=None,
                        help="Training data path (CSV/JSONL/JSON for practice tasks; auto-detected if not set)")
    parser.add_argument("--sop_dir", type=str, default=None,
                        help="SOP directory path (auto-detected if not set)")
    parser.add_argument("--content_base_dir", type=str, default="./GDVbench/documents/content",
                        help="Content base dir for search tool / paper text")
    parser.add_argument("--img_dir", type=str, default="./GDVbench/documents/img",
                        help="Image dir for get_page tool")
    parser.add_argument("--papersearchqa_search_url", type=str, default="http://127.0.0.1:8000/retrieve",
                        help="Search-R1 retrieval endpoint for PaperSearchQA")
    parser.add_argument("--papersearchqa_search_topk", type=int, default=3,
                        help="Top-k documents requested from the PaperSearchQA retrieval server")

    # Training
    parser.add_argument("--num_train", type=int, default=-1,
                        help="Number of training samples (-1 for all)")
    parser.add_argument("--num_candidates", type=int, default=4,
                        help="Number of trajectories generated in the pre-train batch")
    parser.add_argument("--gen_temperature", type=float, default=0.5,
                        help="Legacy fallback temperature when seed/branch temperatures are not set")
    parser.add_argument("--seed_temperature", type=float, default=None,
                        help="Temperature for the root seed trajectory during tree generation")
    parser.add_argument("--branch_temperature", type=float, default=None,
                        help="Temperature for spawned branch trajectories during tree generation")
    parser.add_argument("--max_turns", type=int, default=20,
                        help="Max agent interaction turns per sample")
    parser.add_argument("--curator_frequency", type=int, default=1,
                        help="Run curator every N steps")
    parser.add_argument("--max_retry", type=int, default=None,
                        help="Curator retry budget: maximum curator attempts per sample, including the first proposal (default: 3, clamped to 1..3)")
    parser.add_argument("--post_train_retry_limit", type=int, default=None,
                        help="Deprecated compatibility alias: additional curator retries after the first failed attempt; converted to max_retry=min(3, limit+1) when --max_retry is unset")
    parser.add_argument("--reflector_retry", action="store_true", default=False,
                        help="Enable reflector insight validation: if the pre-train batch has no correct trajectory, feed each new insight back into tree-batch generation for up to 3 rounds and accept when the retry avg improves over the pre-insight avg or reaches 1.0; when enabled, curator commits skip the later post_seed>pre_seed gate")
    parser.add_argument("--playbook_token_budget", type=int, default=30000,
                        help="Reserved playbook token budget metadata (currently not enforced)")
    parser.add_argument("--initial_playbook_path", type=str, default=None,
                        help="Optional playbook file to load before starting a fresh training run")
    parser.add_argument("--initial_playbook_state_path", type=str, default=None,
                        help="Optional structured playbook state JSON to resume rule EMA/UCB metadata")
    parser.add_argument("--rule_score_alpha", type=float, default=0.2,
                        help="EMA alpha used when updating sampled rule scores")
    parser.add_argument("--ucb_exploration", type=float, default=DEFAULT_RULE_CONFIDENCE_BETA,
                        help="Beta coefficient used for the shared UCB/LCB confidence bonus during rule sampling")
    parser.add_argument(
        "--rule_selection_policy",
        type=str,
        default="ucb",
        choices=RULE_SELECTION_POLICIES,
        help=(
            "Rule leave-out selection policy: original UCB, seeded random, "
            "score-only greedy, or score-free round-robin"
        ),
    )
    parser.add_argument(
        "--curator_score_mode",
        type=str,
        default="lcb",
        choices=CURATOR_SCORE_MODES,
        help=(
            "Per-rule score shown to the curator: true LCB, no score, or a "
            "seeded permutation of the current LCB values"
        ),
    )
    parser.add_argument(
        "--ablation_seed",
        type=int,
        default=42,
        help="Seed for random selection and shuffled-LCB curator controls",
    )
    parser.add_argument("--wandb_rule_top_k", type=int, default=20,
                        help="Deprecated compatibility option; W&B rule logging is disabled")
    parser.add_argument("--wandb_rule_table_every", type=int, default=None,
                        help="Deprecated compatibility option; W&B rule logging is disabled")
    parser.add_argument("--branch_rate", type=float, default=0.5,
                        help="Distance-based branching rate during online tree branching")
    parser.add_argument("--branch_prob_cap", type=float, default=0.8,
                        help="Upper bound applied to the distance-based branching probability")
    parser.add_argument("--trajectory_batch_mode", type=str, default="tree",
                        choices=["tree", "group"],
                        help="Compatibility flag for historical configs. Training now requires 'tree' and will reject 'group' at runtime")
    parser.add_argument("--experiment", action="append", default=[],
                        help="Deprecated compatibility flag; legacy tags are accepted but ignored and may be repeated or passed as a comma-separated list")

    # Output
    parser.add_argument("--save_dir", type=str, default=None,
                        help="Directory to save results (default: RACE/results)")

    # WandB
    parser.add_argument("--wandb_project", type=str, default="gdv-ace",
                        help="WandB project name (default: gdv-ace)")
    parser.add_argument("--no-wandb", dest="wandb_project", action="store_const", const=None,
                        help="Disable WandB logging")
    parser.add_argument("--wandb_run_name", type=str, default=None,
                        help="WandB run name")

    # Verbosity & features
    parser.add_argument("--no-verbose", dest="verbose", action="store_false",
                        help="Disable verbose intermediate output")
    parser.set_defaults(verbose=True)
    parser.add_argument("--debug_log_trajectories", action="store_true", default=False,
                        help="Write optional debug logs under experiment/logs, including trajectory batches and reflector/curator I/O")

    # Validation
    parser.add_argument("--val_csv", "--val-data", "--val_data", dest="val_csv", type=str, default=None,
                        help="Validation data path (CSV/JSONL/JSON for practice tasks; auto-detected from task if not set)")
    parser.add_argument("--val_dataset", type=str, default=None,
                        choices=practice_dataset_choices,
                        help="Optional validation dataset preset used when val_csv is not set")
    parser.add_argument("--val_size", type=int, default=-1,
                        help="Number of validation samples to use (-1=all, default: -1)")
    parser.add_argument("--eval_steps", type=int, default=20,
                        help="Run validation every N training steps (0=disabled, default: 20)")
    parser.add_argument("--val_batch_size", type=int, default=30,
                        help="Validation parallel batch size (how many samples infer simultaneously, default: 30)")
    parser.add_argument("--no-init-val", dest="run_init_val", action="store_false",
                        help="Skip initial validation at step 0 and only run periodic/final validation")
    parser.set_defaults(run_init_val=True)
    parser.add_argument("--num_epochs", type=int, default=1,
                        help="Number of training epochs (default: 1)")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()
    args.experiment = _normalize_experiments(args.experiment)
    os.environ["PAPERSEARCHQA_SEARCH_URL"] = str(args.papersearchqa_search_url)
    os.environ["PAPERSEARCHQA_SEARCH_TOPK"] = str(max(1, int(args.papersearchqa_search_topk)))

    # Auto-detect paths
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    if args.val_dataset:
        validate_dataset_for_task(args.task, args.val_dataset)

    if args.val_csv is None and args.val_dataset:
        args.val_csv = resolve_dataset_preset_path(args.task, args.val_dataset, base_dir)

    if args.train_csv is None:
        if is_practice_task(args.task):
            practice_dataset_text = ", ".join(MATH_DATASET_PRESETS)
            raise ValueError(
                f"Task `{args.task}` requires --train-data/--train_csv. "
                f"Available validation presets remain: {practice_dataset_text}."
            )
        if is_papersearchqa_task(args.task):
            args.train_csv = os.path.join(base_dir, "data", "papersearchqa", "train.json")
        elif is_retro_task(args.task):
            args.train_csv = os.path.join(base_dir, "data", "retro", "train.jsonl")
        else:
            train_csv_map = {
                "experimental_evidence": "GDVbench/data/train.csv",
                "case_level_segregation": "data_splits/segregation_train.csv",
                "case_level_variants": "data_splits/variants_train.csv",
            }
            args.train_csv = os.path.join(base_dir, train_csv_map[args.task])

    if args.sop_dir is None:
        if is_practice_task(args.task):
            args.sop_dir = base_dir
        elif is_papersearchqa_task(args.task):
            args.sop_dir = base_dir
        elif is_retro_task(args.task):
            args.sop_dir = os.path.join(base_dir, "retro_r1")
        else:
            sop_dir_map = {
                "experimental_evidence": "GDVbench/sop",
                "case_level_segregation": "Genetic_Evidence/Case_Level_Segregation/SOP",
                "case_level_variants": "Genetic_Evidence/Case_Level_Variants/SOP",
            }
            if not is_papersearchqa_task(args.task):
                args.sop_dir = os.path.join(base_dir, sop_dir_map[args.task])

    if args.val_csv is None:
        if is_practice_task(args.task):
            val_candidate = None
        elif is_papersearchqa_task(args.task):
            val_candidate = os.path.join(base_dir, "data", "papersearchqa", "validation.json")
        elif is_retro_task(args.task):
            val_candidate = os.path.join(base_dir, "data", "retro", "validation.jsonl")
        else:
            val_csv_map = {
                "experimental_evidence": "GDVbench/data/validation.csv",
                "case_level_segregation": "data_splits/segregation_val.csv",
                "case_level_variants": "data_splits/variants_val.csv",
            }
            val_candidate = os.path.join(base_dir, val_csv_map[args.task])
        if val_candidate and os.path.exists(val_candidate):
            args.val_csv = val_candidate

    if args.eval_steps > 0 and not args.val_csv:
        print("Warning: eval_steps > 0 but val_csv is unavailable; disabling validation.")
        args.eval_steps = 0

    train(
        task=args.task,
        model_name=args.model_name,
        vlm_model_name=args.vlm_model_name,
        train_csv=args.train_csv,
        sop_dir=args.sop_dir,
        reflector_model=args.reflector_model,
        curator_model=args.curator_model,
        num_train=args.num_train,
        num_candidates=args.num_candidates,
        gen_temperature=args.gen_temperature,
        seed_temperature=args.seed_temperature,
        branch_temperature=args.branch_temperature,
        max_turns=args.max_turns,
        curator_frequency=args.curator_frequency,
        max_retry=args.max_retry,
        post_train_retry_limit=args.post_train_retry_limit,
        reflector_retry=args.reflector_retry,
        playbook_token_budget=args.playbook_token_budget,
        initial_playbook_path=args.initial_playbook_path,
        initial_playbook_state_path=args.initial_playbook_state_path,
        rule_score_alpha=args.rule_score_alpha,
        ucb_exploration=args.ucb_exploration,
        rule_selection_policy=args.rule_selection_policy,
        curator_score_mode=args.curator_score_mode,
        ablation_seed=args.ablation_seed,
        wandb_rule_top_k=args.wandb_rule_top_k,
        wandb_rule_table_every=args.wandb_rule_table_every,
        save_dir=args.save_dir,
        content_base_dir=args.content_base_dir,
        img_dir=args.img_dir,
        wandb_project=args.wandb_project,
        wandb_run_name=args.wandb_run_name,
        verbose=args.verbose,
        val_csv=args.val_csv,
        val_size=args.val_size,
        eval_steps=args.eval_steps,
        val_batch_size=args.val_batch_size,
        run_init_val=args.run_init_val,
        num_epochs=args.num_epochs,
        debug_log_trajectories=args.debug_log_trajectories,
        branch_rate=args.branch_rate,
        branch_prob_cap=args.branch_prob_cap,
        trajectory_batch_mode=args.trajectory_batch_mode,
        experiments=args.experiment,
    )


if __name__ == "__main__":
    main()
