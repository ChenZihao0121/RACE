"""
Curator agent for RACE training.
Manages playbook evolution by adding new insights based on reflections.
Uses an OpenAI-compatible text model as the underlying curator.
"""

import json
import time
from typing import Dict, List, Tuple, Optional, Any
from openai import OpenAI

from .agent.api_utils import resolve_api_config
from .prompts import (
    CURATOR_PROMPT,
    MATH_CURATOR_PROMPT,
    PAPERSEARCHQA_CURATOR_PROMPT,
    RETRO_CURATOR_PROMPT,
)
from .playbook_utils import extract_json_from_text, apply_curator_operations


LCB_SCORE_GUIDANCE = (
    "- `Value Score` is the rule's LCB-based value estimate, i.e. a conservative "
    "lower-bound estimate of its usefulness. It can be positive or negative. "
    "Higher values mean the rule has shown more reliable value; values near zero "
    "mean the rule is weak or uncertain; negative values mean the rule may be "
    "harmful, low-value, or not yet sufficiently supported by evidence. Use it "
    "as one signal when deciding whether a rule should be kept, revised, or "
    "removed, but do not rely on it as the only criterion."
)
NO_SCORE_GUIDANCE = (
    "- No per-rule `Value Score` is provided in this ablation. Decide whether a "
    "rule should be kept, revised, or removed using only its content and the "
    "reflection."
)


def _apply_curator_score_guidance(prompt: str, score_mode: str) -> str:
    """Keep the curator instructions consistent with the visible score signal."""
    normalized_mode = str(score_mode or "lcb").strip().lower().replace("-", "_")
    if normalized_mode == "none":
        return str(prompt or "").replace(
            LCB_SCORE_GUIDANCE,
            NO_SCORE_GUIDANCE,
            1,
        )
    return str(prompt or "")


def _normalize_curator_operation(op: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Validate and normalize curator operations from the model response."""
    if not isinstance(op, dict):
        return None

    op_type = str(op.get("type", "")).strip().upper()
    bullet_id = str(op.get("bullet_id") or op.get("id") or "").strip().strip("[]")
    content = str(op.get("content") or "").strip()

    if op_type == "ADD":
        if not content:
            return None
        return {
            "type": "ADD",
            "section": op.get("section", "others"),
            "content": content,
        }

    if op_type == "KEEP":
        normalized = {"type": "KEEP"}
        if bullet_id:
            normalized["bullet_id"] = bullet_id
        return normalized

    if op_type == "MODIFY":
        if not bullet_id or not content:
            return None
        return {
            "type": "MODIFY",
            "bullet_id": bullet_id,
            "content": content,
        }

    if op_type == "DELETE":
        if not bullet_id:
            return None
        return {
            "type": "DELETE",
            "bullet_id": bullet_id,
        }

    return None


def _normalize_retry_feedback_text(retry_feedback: Any) -> str:
    """Normalize optional retry feedback before injecting it into the prompt."""
    text = str(retry_feedback or "").strip()
    if text.lower() in {"", "(empty)", "(none)", "none", "null"}:
        return ""
    return text


def _format_retry_feedback_body(retry_feedback: Any) -> str:
    """Render retry feedback body text for the curator prompt."""
    normalized = _normalize_retry_feedback_text(retry_feedback)
    if not normalized:
        return "(empty)"
    return normalized


class Curator:
    """
    Curator agent that manages the playbook with MODIFY/DELETE/ADD
    based on reflection feedback from training iterations.

    Legacy KEEP outputs are still accepted for compatibility.
    """

    def __init__(
        self,
        model: str = "deepseek-chat",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 1.0,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        resolved_api = resolve_api_config(
            model_name=model,
            api_key=api_key,
            base_url=base_url,
        )
        self.api_key = resolved_api.api_key
        self.base_url = resolved_api.base_url
        self.request_model = resolved_api.request_model_name
        self.extra_body = dict(resolved_api.extra_body or {})
        self.client = OpenAI(
            api_key=self.api_key or "",
            base_url=self.base_url,
        )

    def curate(
        self,
        current_playbook: str,
        recent_reflection: str,
        question_context: str,
        playbook_stats: Dict[str, Any],
        next_global_id: int = 1,
        playbook_for_ops: Optional[str] = None,
        retry_feedback: str = "",
        task: str = "",
        score_mode: str = "lcb",
    ) -> Tuple[str, List[Dict[str, Any]], Dict[str, Any], int]:
        """
        Curate the playbook based on reflection feedback.

        Returns:
            Tuple of (updated_playbook, operations, call_info)
        """
        stats_str = json.dumps(playbook_stats, indent=2)

        if self._is_retro_context(question_context, task=task) and RETRO_CURATOR_PROMPT:
            prompt_template = RETRO_CURATOR_PROMPT
            prompt_name = "retro_curator"
        elif self._is_papersearchqa_context(question_context, task=task):
            prompt_template = PAPERSEARCHQA_CURATOR_PROMPT
            prompt_name = "papersearchqa_curator"
        elif self._is_math_context(question_context, task=task):
            prompt_template = MATH_CURATOR_PROMPT
            prompt_name = "math_curator"
        else:
            prompt_template = CURATOR_PROMPT
            prompt_name = "gdv_curator"
        prompt = prompt_template.format(
            playbook_stats=stats_str,
            recent_reflection=recent_reflection,
            retry_feedback_body=_format_retry_feedback_body(retry_feedback),
            retry_feedback_section="",
            current_playbook=current_playbook,
            question_context=question_context,
        )
        prompt = _apply_curator_score_guidance(prompt, score_mode)

        # Call LLM
        start_time = time.time()
        try:
            api_params = {
                "model": self.request_model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            }
            if self.extra_body:
                api_params["extra_body"] = dict(self.extra_body)
            response = self.client.chat.completions.create(**api_params)
            response_text = response.choices[0].message.content or ""
            call_time = time.time() - start_time

            call_info = {
                "role": "curator",
                "model": self.model,
                "request_model": self.request_model,
                "call_time": call_time,
                "prompt_name": prompt_name,
                "curator_score_mode": str(score_mode or "lcb"),
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "prompt_text": prompt,
                "response_text": response_text,
                "parse_success": False,
                "parse_error": None,
                "operation_error": None,
                "operations_count": 0,
                "operation_type_counts": {},
            }

        except Exception as e:
            print(f"[CURATOR] Error: {e}")
            return current_playbook, [], {
                "role": "curator",
                "model": self.model,
                "request_model": self.request_model,
                "error": str(e),
                "prompt_name": prompt_name,
                "curator_score_mode": str(score_mode or "lcb"),
                "prompt_text": prompt,
                "response_text": "",
                "parse_success": False,
                "parse_error": str(e),
                "operation_error": None,
                "operations_count": 0,
                "operation_type_counts": {},
            }, next_global_id

        # Extract and apply operations
        try:
            operations_info = extract_json_from_text(response_text)
            if not operations_info:
                raise ValueError("Failed to extract valid JSON from curator response")

            if "operations" not in operations_info:
                raise ValueError("JSON missing 'operations' field")

            operations = operations_info["operations"]
            if not isinstance(operations, list):
                raise ValueError("'operations' must be a list")

            valid_ops = []
            op_counts = {}
            for op in operations:
                normalized = _normalize_curator_operation(op)
                if not normalized:
                    continue
                valid_ops.append(normalized)
                op_type = normalized["type"]
                op_counts[op_type] = op_counts.get(op_type, 0) + 1

            call_info["parse_success"] = True
            call_info["operations_count"] = len(valid_ops)
            call_info["operation_type_counts"] = op_counts
            print(f"✅ Curator: {len(valid_ops)} operations to apply {op_counts}")

            # Apply operations
            updated_playbook, next_global_id = apply_curator_operations(
                playbook_for_ops if playbook_for_ops is not None else current_playbook,
                valid_ops,
                next_global_id=next_global_id
            )

            return updated_playbook, valid_ops, call_info, next_global_id

        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            call_info["parse_success"] = False
            call_info["parse_error"] = str(e)
            print(f"❌ Curator JSON parsing failed: {e}")
            print(f"📄 Raw response preview: {response_text[:300]}...")
            return current_playbook, [], call_info, next_global_id

        except Exception as e:
            call_info["operation_error"] = str(e)
            print(f"❌ Curator operation failed: {e}")
            return current_playbook, [], call_info, next_global_id

    def _is_retro_context(self, question_context: str, *, task: str = "") -> bool:
        task_name = str(task or "").strip().lower()
        if task_name in {"retro", "retro_pathway", "reaction_pathway_search"}:
            return True
        ctx = str(question_context or "").lower()
        direct_markers = (
            "retrosynthesis pathway",
            "retro_pathway",
            "reaction_pathway_search",
            "single_step_retro",
            "select_reaction",
            "back_state",
        )
        if any(marker in ctx for marker in direct_markers):
            return True
        return (
            "now start to search for the pathway" in ctx
            and "molecule state" in ctx
            and "unsolved molecule" in ctx
        )

    def _is_papersearchqa_context(self, question_context: str, *, task: str = "") -> bool:
        if str(task or "").strip().lower() == "papersearchqa":
            return True
        return "PaperSearchQA biomedical literature question answering task" in str(question_context or "")

    def _is_math_context(self, question_context: str, *, task: str = "") -> bool:
        if str(task or "").strip().lower() == "math_reasoning":
            return True
        return "Math reasoning task" in str(question_context or "")
