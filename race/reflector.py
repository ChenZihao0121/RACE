"""
Reflector agent for RACE training.
Analyzes CurationAgent outputs by comparing prediction vs ground truth.
Uses one unified branch-reflection prompt that combines action-level
and whole-trajectory lessons in a single response.
Uses an OpenAI-compatible text model as the underlying reflector.
"""

import json
import re
import time
from typing import Dict, List, Tuple, Optional, Any
from openai import OpenAI

from .agent.api_utils import resolve_api_config
from .prompts import (
    BRANCH_REFLECTION_PROMPT,
    MATH_BRANCH_REFLECTION_PROMPT,
    PAPERSEARCHQA_BRANCH_REFLECTION_PROMPT,
    RETRO_BRANCH_REFLECTION_PROMPT,
)


class Reflector:
    """
    Reflector agent that analyzes grouped generator trajectories with a
    unified trajectory tree view, then extracts actionable insights.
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

    def reflect(
        self,
        task_description: str,
        predicted_answer: str,
        ground_truth: str,
        environment_feedback: str = "(empty)",
        trajectory: Optional[List[Dict[str, Any]]] = None,
        previous_reflection: str = "(empty)",
        task: str = "",
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Analyze grouped trajectories against ground truth using a unified
        branch-reflection prompt.
        Returns: (reflection_content, call_info)
        """
        traj_str = self._format_trajectory_group_for_prompt(trajectory)
        if self._is_retro_context(task_description, task=task) and RETRO_BRANCH_REFLECTION_PROMPT:
            prompt_template = RETRO_BRANCH_REFLECTION_PROMPT
            prompt_name = "retro_branch_reflection"
        elif self._is_papersearchqa_context(task_description, task=task):
            prompt_template = PAPERSEARCHQA_BRANCH_REFLECTION_PROMPT
            prompt_name = "papersearchqa_branch_reflection"
        elif self._is_math_context(task_description, task=task):
            prompt_template = MATH_BRANCH_REFLECTION_PROMPT
            prompt_name = "math_branch_reflection"
        else:
            prompt_template = BRANCH_REFLECTION_PROMPT
            prompt_name = "gdv_branch_reflection"
        prompt = prompt_template.format(
            task_description=task_description,
            trajectory=traj_str,
            predicted_answer=predicted_answer,
            ground_truth=ground_truth,
            environment_feedback=environment_feedback or "(empty)",
            previous_reflection=previous_reflection or "(empty)",
        )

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
                "role": "reflector",
                "model": self.model,
                "request_model": self.request_model,
                "mode": "trajectory",
                "call_time": call_time,
                "prompt_name": prompt_name,
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "prompt_text": prompt,
                "response_text": response_text,
            }
        except Exception as e:
            print(f"[REFLECTOR] Error: {e}")
            return str(e), {
                "role": "reflector",
                "model": self.model,
                "request_model": self.request_model,
                "mode": "trajectory",
                "error": str(e),
                "prompt_name": prompt_name,
                "prompt_text": prompt,
                "response_text": "",
            }

        return response_text, call_info

    def _is_retro_context(self, task_description: str, *, task: str = "") -> bool:
        task_name = str(task or "").strip().lower()
        if task_name in {"retro", "retro_pathway", "reaction_pathway_search"}:
            return True
        ctx = str(task_description or "").lower()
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

    def _is_papersearchqa_context(self, task_description: str, *, task: str = "") -> bool:
        if str(task or "").strip().lower() == "papersearchqa":
            return True
        return "PaperSearchQA biomedical literature question answering task" in str(task_description or "")

    def _is_math_context(self, task_description: str, *, task: str = "") -> bool:
        if str(task or "").strip().lower() == "math_reasoning":
            return True
        return "Math reasoning task" in str(task_description or "")

    def _format_trajectory_group_for_prompt(self, trajectory_group: Any) -> str:
        """Format reflector input into trajectory-tree prompt text."""
        if not trajectory_group:
            return "(No trajectories captured)"

        if (
            isinstance(trajectory_group, dict)
            and trajectory_group.get("tree_type") == "trajectory_tree"
        ):
            return self._format_trajectory_tree_for_prompt(trajectory_group)

        if not isinstance(trajectory_group, list):
            return str(trajectory_group)

        return self._format_trajectory_candidates_for_prompt(trajectory_group)

    def _format_trajectory_candidates_for_prompt(
        self,
        trajectory_group: List[Dict[str, Any]],
    ) -> str:
        """Render full trajectories with observation-first summaries."""
        # Grouped candidate format from train.py
        if trajectory_group and isinstance(trajectory_group[0], dict) and "trajectory" in trajectory_group[0]:
            blocks = []
            shared_anchor = self._extract_shared_anchor_context(trajectory_group)
            if shared_anchor:
                blocks.append(shared_anchor)
            for cand in trajectory_group:
                steps_text = self._format_single_trajectory(cand.get("trajectory", []))
                observation_trace = self._format_observation_trace(cand.get("trajectory", []))
                predicted_answer = re.sub(r"\s+", " ", str(cand.get("predicted_answer", "") or "")).strip()
                header = (
                    f"Candidate {cand.get('candidate_id', '?')} | "
                    f"score={cand.get('primary_score', 0.0)} | "
                    f"is_correct={cand.get('is_correct', False)}"
                )
                branch_role = cand.get("branch_role")
                if branch_role:
                    header = f"{header} | branch_role={branch_role}"
                if predicted_answer:
                    header = f"{header}\nPredicted Answer: {predicted_answer}"
                blocks.append(
                    f"{header}\nObservation Trace:\n{observation_trace}\n"
                    f"Full Trajectory:\n{steps_text}"
                )
            return "\n\n".join(blocks)

        # Fallback: treat list as a single trajectory
        return self._format_single_trajectory(trajectory_group)

    def _format_trajectory_tree_for_prompt(self, trajectory_tree: Dict[str, Any]) -> str:
        """Render one tree job using stable branch labels from the tree view."""
        roots = trajectory_tree.get("roots", [])
        if not roots:
            return "(No trajectories captured)"

        blocks = []
        for root in roots:
            root_label = str(root.get("branch_label") or root.get("root_label") or "Seed branch").strip()
            prefix = f"{root_label}:"
            steps_text = self._format_trajectory_continuation_body(root)
            block = f"{prefix}\n{steps_text}"
            branch_text = self._format_trajectory_branch_blocks(
                root.get("branches", []),
                depth=1,
            )
            if branch_text:
                block = f"{block}\n{branch_text}"
            blocks.append(block)
        return "\n\n".join(blocks)

    def _format_trajectory_branch_blocks(
        self,
        branches: List[Dict[str, Any]],
        *,
        depth: int,
    ) -> str:
        """Render nested branch blocks for trajectory reflection."""
        blocks = []
        for branch in branches:
            label_text = str(
                branch.get("branch_label")
                or f"Branch {branch.get('branch_id', '?')}"
            ).strip()
            prefix = f"{self._dash_branch_label(depth)} {label_text}:"
            continuation = branch.get("continuation", {})
            steps_text = self._format_trajectory_continuation_body(continuation)
            child_prefix = "  " * depth
            block = f"{prefix}\n{self._indent_with_prefix(steps_text, child_prefix)}"

            child_text = self._format_trajectory_branch_blocks(
                continuation.get("branches", []),
                depth=depth + 1,
            )
            if child_text:
                block = f"{block}\n{child_text}"
            blocks.append(block)
        return "\n".join(blocks)

    def _format_trajectory_continuation_body(self, continuation: Dict[str, Any]) -> str:
        """Render one continuation block, including leaf final answers."""
        segment_steps = continuation.get("segment_steps", [])
        steps_text = self._format_single_trajectory(segment_steps)
        has_explicit_answer_step = any(
            isinstance(step, dict) and str(step.get("answer", "") or "").strip()
            for step in segment_steps
        )
        final_answer = re.sub(
            r"\s+",
            " ",
            str(continuation.get("final_answer", "") or ""),
        ).strip()

        if has_explicit_answer_step or not final_answer:
            return steps_text

        if steps_text == "(No steps)":
            return f"(No additional steps before answer)\n[final answer] {final_answer}"

        return f"{steps_text}\n[final answer] {final_answer}"

    def _format_single_trajectory(self, trajectory: Any, *, include_observations: bool = True) -> str:
        """Format one trajectory as single-line steps."""
        if not trajectory:
            return "(No steps)"
        if not isinstance(trajectory, list):
            return str(trajectory)

        lines: List[str] = []
        for step in trajectory:
            if not isinstance(step, dict):
                lines.append(str(step))
                continue

            turn = step.get("turn", "?")
            thought = (step.get("thought") or "").strip()
            action = step.get("action")
            observation = (step.get("observation") or "").strip()
            answer = (step.get("answer") or "").strip()

            step_parts: List[str] = [f"[step {turn}]"]
            if thought:
                compact_thought = re.sub(r"\s+", " ", thought).strip()
                step_parts.append(f"<think>{compact_thought}</think>")

            if isinstance(action, dict) and action.get("name"):
                action_payload = {
                    "name": action.get("name"),
                    "parameters": action.get("parameters", {}),
                }
                action_json = json.dumps(action_payload, ensure_ascii=False, separators=(",", ":"))
                step_parts.append(f"<tool_call>{action_json}</tool_call>")

            if include_observations and observation:
                if "<tool_call_result>" in observation or "<tool_call_results>" in observation:
                    compact_observation = observation.replace("\n", " ").strip()
                    step_parts.append(compact_observation)
                else:
                    compact_observation = self._normalize_observation_for_prompt(observation)
                    step_parts.append(f"<tool_call_results>{compact_observation}</tool_call_results>")

            if answer:
                compact_answer = re.sub(r"\s+", " ", answer).strip()
                step_parts.append(f"<answer>{compact_answer}</answer>")

            if not thought and not action and not observation and not answer:
                step_parts.append("(empty step)")

            lines.append(" ".join(step_parts))

        return "\n".join(lines) if lines else "(No steps)"

    def _normalize_observation_for_prompt(self, observation: str) -> str:
        """Collapse task-specific wrappers so reflector input uses one observation format."""
        compact_observation = str(observation or "").replace("\n", " ").strip()
        info_match = re.fullmatch(
            r"<information>\s*(.*?)\s*</information>",
            compact_observation,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if info_match:
            compact_observation = info_match.group(1)
        return re.sub(r"\s+", " ", compact_observation).strip()

    def _format_observation_trace(self, trajectory: Any) -> str:
        """Render only observations to focus trajectory reflection on evidence use."""
        if not trajectory or not isinstance(trajectory, list):
            return "(No observations)"

        lines: List[str] = []
        for step in trajectory:
            if not isinstance(step, dict):
                continue
            observation = (step.get("observation") or "").strip()
            if not observation:
                continue
            compact = observation.replace("\n", " ").strip()
            lines.append(f"[step {step.get('turn', '?')}] {compact}")
        return "\n".join(lines) if lines else "(No observations)"

    def _slice_steps_after_anchor(self, trajectory: Any, anchor_turn: int) -> List[Dict[str, Any]]:
        """Return only the steps after the shared branch point."""
        if not isinstance(trajectory, list):
            return []
        if anchor_turn < 0:
            return trajectory
        return [
            step for step in trajectory
            if isinstance(step, dict) and self._safe_int(step.get("turn"), default=-1) > anchor_turn
        ]

    def _safe_int(self, value: Any, default: Optional[int] = -1) -> Optional[int]:
        """Best-effort int conversion for prompt metadata."""
        try:
            if value is None:
                return default
            return int(value)
        except (TypeError, ValueError):
            return default

    def _indent_block(self, text: str, depth: int) -> str:
        """Indent multi-line text blocks for tree rendering."""
        prefix = "  " * depth
        return "\n".join(f"{prefix}{line}" for line in str(text or "").splitlines()) or prefix

    def _indent_with_prefix(self, text: str, prefix: str) -> str:
        """Indent each line of a block with one explicit tree prefix."""
        return "\n".join(f"{prefix}{line}" for line in str(text or "").splitlines()) or prefix

    def _dash_branch_label(self, depth: int) -> str:
        """Render branch depth with repeated dash markers."""
        return "-" * max(1, int(depth or 1))

    def _extract_shared_anchor_context(self, trajectory_group: List[Dict[str, Any]]) -> str:
        """Render shared branch metadata once when all candidates share an anchor."""
        if not trajectory_group:
            return ""

        first = trajectory_group[0]
        anchor_state = first.get("anchor_state")
        anchor_turn = first.get("anchor_turn")
        selection_reason = first.get("branch_selection_reason")
        if anchor_state is None and anchor_turn is None:
            return ""

        same_anchor = True
        for cand in trajectory_group[1:]:
            if cand.get("anchor_turn") != anchor_turn or cand.get("anchor_state") != anchor_state:
                same_anchor = False
                break

        if not same_anchor:
            return ""

        if isinstance(anchor_state, dict):
            anchor_summary = json.dumps(anchor_state, ensure_ascii=False, indent=2)
        else:
            anchor_summary = str(anchor_state or "(empty)")

        header = f"Shared Branch Context | anchor_turn={anchor_turn}"
        if selection_reason:
            header = f"{header} | selection_reason={selection_reason}"
        return f"{header}\nAnchor State:\n{anchor_summary}"
