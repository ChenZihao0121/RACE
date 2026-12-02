"""
Utility functions for RACE training.
Handles agent history serialization, answer extraction, and scoring bridge.
"""

import re
import json
from typing import List, Dict, Any, Optional

from .playbook_utils import extract_json_from_text
from .practice_support import build_task_description as build_practice_task_description
from .practice_support import infer_sample_task_family
from .practice_support import is_practice_task
from .papersearchqa_support import extract_answer_span_text, is_papersearchqa_sample


def serialize_agent_history(all_responses: List[str]) -> str:
    """
    Legacy helper for serializing the full agent history.

    This is not used by the current ``race/train.py`` training path, which
    now feeds structured grouped trajectories directly to the reflector.

    Serialize CurationAgent's multi-turn interaction history into pure text
    suitable for the Reflector (DeepSeek text model) to analyze.

    Extracts <think> (fallback <reason>), <tool_call>, and <answer> tags from each turn,
    discarding image data that the text-only Reflector cannot process.

    Args:
        all_responses: List of raw model responses from CurationAgent.run()

    Returns:
        Serialized text representation of the agent's reasoning trajectory
    """
    serialized_turns = []

    for i, response in enumerate(all_responses):
        turn_parts = [f"[Turn {i}]"]

        # Extract think (fallback to legacy reason)
        reason = _extract_tag(response, 'think') or _extract_tag(response, 'reason')
        if reason:
            turn_parts.append(f"  Reasoning: {reason}")

        # Extract tool call
        tool_call = _extract_tag(response, 'tool_call')
        if tool_call:
            turn_parts.append(f"  Tool Call: {tool_call}")

        # Extract answer (if this is the final turn)
        answer = _extract_tag(response, 'answer')
        if answer:
            turn_parts.append(f"  Final Answer: {answer}")

        # If none of the above, include raw response
        if len(turn_parts) == 1:
            turn_parts.append(f"  Raw: {response}")

        serialized_turns.append('\n'.join(turn_parts))

    return '\n---\n'.join(serialized_turns)


def serialize_reason_tool_trace(all_responses: List[str]) -> str:
    """Serialize agent responses as (<think> + <tool_call>) x n for reflector."""
    turns = []
    for i, response in enumerate(all_responses):
        reason = _extract_tag(response, 'think') or _extract_tag(response, 'reason')
        tool_call = _extract_tag(response, 'tool_call')
        search_query = _extract_tag(response, 'search')

        parts = [f"[Turn {i}]"]
        if reason:
            parts.append(f"<think>\n{reason}\n</think>")
        if search_query:
            parts.append(f"<search>\n{search_query}\n</search>")
        if tool_call:
            parts.append(f"<tool_call>\n{tool_call}\n</tool_call>")

        if len(parts) == 1:
            parts.append(f"Raw: {response}")

        turns.append('\n'.join(parts))

    return '\n---\n'.join(turns) if turns else "(No agent responses)"


def serialize_tool_results(messages: List[Dict]) -> str:
    """
    Legacy helper for extracting tool-result text from message history.

    This is not used by the current ``race/train.py`` training path.

    Extract tool results (search results, page references) from the
    CurationAgent's message history for inclusion in the reasoning trace.

    Args:
        messages: The full message list from CurationAgent

    Returns:
        Serialized text of tool results
    """
    results = []
    for msg in messages:
        if msg.get('role') == 'user':
            content = msg.get('content', '')
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get('type') == 'text':
                        text = item.get('text', '')
                        # Look for tool result patterns
                        if 'search results' in text.lower() or 'page image' in text.lower():
                            results.append(text)
            elif isinstance(content, str):
                if 'search results' in content.lower() or 'page image' in content.lower():
                    results.append(content)
    return '\n'.join(results) if results else "(No tool results captured)"


def build_task_description(sample: Dict[str, Any], sop_version: str = "") -> str:
    """
    Build a human-readable task description from a GDV sample.
    PMID is intentionally excluded — it is only for document retrieval,
    not meaningful information for the Reflector.

    Args:
        sample: Sample dict with Gene, Disease, MOI, etc.
        sop_version: SOP version string

    Returns:
        Formatted task description string
    """
    question = str(sample.get('question', '') or '').strip()
    target_molecule = str(sample.get('target_molecule', '') or '').strip()
    sample_sop = str(sop_version or sample.get('SOP', sample.get('sop_version', '')) or '').strip().lower()
    sample_task_family = infer_sample_task_family(sample)

    if sample_task_family and is_practice_task(sample_task_family):
        return build_practice_task_description(sample, default_task=sample_task_family)

    if is_papersearchqa_sample(sample, task=sop_version):
        lines = ["PaperSearchQA biomedical literature question answering task"]
        if question:
            lines.append(f"Question: {question}")
        return "\n".join(lines)

    if target_molecule or sample_sop == "retro":
        # Keep retro task_description aligned across training pipelines:
        # the reflector should see only the canonical question text.
        return question

    gene = sample.get('Gene', sample.get('gene', 'Unknown'))
    disease = sample.get('Disease', sample.get('disease', 'Unknown'))
    moi = sample.get('MOI', sample.get('moi', sample.get('mode_of_inheritance', 'Unknown')))
    sop = sop_version or sample.get('SOP', sample.get('sop_version', 'Unknown'))

    return (
        f"Gene: {gene}\n"
        f"Disease: {disease}\n"
        f"Mode of Inheritance: {moi}\n"
        f"SOP Version: {sop}"
    )


def extract_agent_answer(agent_result: Dict) -> str:
    """
    Extract the final answer from CurationAgent's run() result.

    Args:
        agent_result: Dict returned from CurationAgent.run()

    Returns:
        The extracted answer string
    """
    response = agent_result.get('response', '') or ''
    all_responses = agent_result.get('all_responses', []) or []
    candidates = []

    if response:
        candidates.append(response)
    if all_responses:
        candidates.append(all_responses[-1])

    for candidate in candidates:
        text = str(candidate or "")
        if not text:
            continue

        # Only trust explicit final-answer tags for agent outputs. If the model
        # never emitted <answer>, returning the raw response leaks reasoning or
        # unfinished tool calls into the scorer, which then tries to parse them
        # as task JSON.
        if "<answer>" not in text.lower():
            continue

        extracted = extract_answer_span_text(text)
        if extracted:
            return extracted

    return ""


def format_ground_truth(gt: Any) -> str:
    """Format ground truth for display in reflector prompt."""
    if isinstance(gt, list):
        return json.dumps(gt, indent=2, ensure_ascii=False)
    elif isinstance(gt, dict):
        return json.dumps(gt, indent=2, ensure_ascii=False)
    return str(gt)


def format_reflection_bundle(
    stepwise_reflection: str = "(empty)",
    trajectory_reflection: str = "(empty)",
) -> str:
    """Format categorized reflections for the generator-facing prompt."""
    stepwise_text = str(stepwise_reflection or "").strip() or "(empty)"
    trajectory_text = str(trajectory_reflection or "").strip() or "(empty)"

    return (
        "Step-wise Reflection:\n"
        f"{stepwise_text}\n\n"
        "Trajectory-wise Reflection:\n"
        f"{trajectory_text}"
    )


def normalize_reflection_text(reflection_text: Any) -> str:
    """Normalize a reflector response into plain pretty-printed JSON when possible."""
    text = str(reflection_text or "").strip()
    if not text:
        return ""
    if text == "(empty)":
        return text

    parsed = extract_json_from_text(text)
    if isinstance(parsed, (dict, list)):
        return json.dumps(parsed, indent=2, ensure_ascii=False)

    text = re.sub(r'^\s*```(?:json)?\s*', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s*```\s*$', '', text)
    return text.strip()


def summarize_reflection_text(
    reflection_text: Any,
    *,
    mode: Optional[str] = None,
) -> str:
    """Compress a unified reflector response into a short summary."""
    if isinstance(reflection_text, dict):
        parsed = reflection_text
        summary_mode = mode or _infer_reflection_mode(parsed)
        if summary_mode == "trajectory":
            return _summarize_trajectory_reflection(parsed)
        return _compact_reflection_fallback(json.dumps(parsed, ensure_ascii=False))

    text = str(reflection_text or "").strip()
    if not text:
        return ""
    if text == "(empty)":
        return text

    parsed = extract_json_from_text(text)
    if not isinstance(parsed, dict):
        normalized = normalize_reflection_text(text)
        return _compact_reflection_fallback(normalized)

    summary_mode = mode or _infer_reflection_mode(parsed)
    if summary_mode == "trajectory":
        return _summarize_trajectory_reflection(parsed)

    normalized = normalize_reflection_text(text)
    return _compact_reflection_fallback(normalized)


def _infer_reflection_mode(parsed: Dict[str, Any]) -> str:
    """Infer reflector mode from JSON keys."""
    if any(
        key in parsed
        for key in (
            "trajectory_summary",
            "error_identification",
            "root_cause_analysis",
            "correct_approach",
            "fatal_action",
            "corrected_action_plan",
            "fatal_step_turn_id",
            "knowledge_gap",
            "task_understanding_gap",
            "correct_conceptual_model",
        )
    ):
        return "trajectory"
    return ""


def _summarize_trajectory_reflection(parsed: Dict[str, Any]) -> str:
    """Summarize one unified reflector JSON into short actionable lessons."""
    lines = []

    reasoning = _compact_text(parsed.get("reasoning"), max_chars=220)
    error_identification = _compact_text(parsed.get("error_identification"), max_chars=220)
    root_cause_analysis = _compact_text(parsed.get("root_cause_analysis"), max_chars=220)
    correct_approach = _compact_text(parsed.get("correct_approach"), max_chars=320)
    trajectory_summary = _compact_text(parsed.get("trajectory_summary"), max_chars=220)
    fatal_step = parsed.get("fatal_step_turn_id")
    fatal_action = _compact_text(parsed.get("fatal_action"), max_chars=220)
    fatal_root_cause = _compact_text(parsed.get("fatal_root_cause"), max_chars=220)
    golden_step = parsed.get("golden_step_turn_id")
    golden_action = _compact_text(parsed.get("golden_action"), max_chars=180)
    corrected_plan = _compact_text(parsed.get("corrected_action_plan"), max_chars=320)
    knowledge_gap = _compact_text(parsed.get("knowledge_gap"), max_chars=220)
    task_gap = _compact_text(parsed.get("task_understanding_gap"), max_chars=220)
    evidence_gap = _compact_text(parsed.get("evidence_interpretation_gap"), max_chars=220)
    conceptual_model = _compact_text(parsed.get("correct_conceptual_model"), max_chars=240)
    key_insight = _compact_text(parsed.get("key_insight"), max_chars=220)
    bullet_tags = _format_bullet_tags(parsed.get("bullet_tags"))

    if reasoning:
        lines.append(f"- Rationale: {reasoning}")
    if trajectory_summary:
        lines.append(f"- Trajectory summary: {trajectory_summary}")

    fatal_label = _format_turn_label(fatal_step)
    if fatal_label and fatal_action:
        lines.append(f"- Fatal step: {fatal_label} | {fatal_action}")
    elif fatal_action:
        lines.append(f"- Fatal action: {fatal_action}")
    elif error_identification:
        lines.append(f"- Error: {error_identification}")

    if fatal_root_cause:
        lines.append(f"- Root cause: {fatal_root_cause}")
    elif root_cause_analysis:
        lines.append(f"- Root cause: {root_cause_analysis}")

    golden_label = _format_turn_label(golden_step)
    if golden_label and golden_action:
        lines.append(f"- Golden step: {golden_label} | {golden_action}")
    elif golden_action:
        lines.append(f"- Golden action: {golden_action}")

    if corrected_plan:
        lines.append(f"- Corrected plan: {corrected_plan}")
    elif correct_approach:
        lines.append(f"- Correct approach: {correct_approach}")
    if knowledge_gap:
        lines.append(f"- Knowledge gap: {knowledge_gap}")
    if task_gap:
        lines.append(f"- Task gap: {task_gap}")
    if evidence_gap:
        lines.append(f"- Evidence gap: {evidence_gap}")
    if conceptual_model:
        lines.append(f"- Correct model: {conceptual_model}")
    if key_insight:
        lines.append(f"- Key insight: {key_insight}")
    if bullet_tags:
        lines.append(f"- Tagged bullets: {bullet_tags}")

    return "\n".join(lines) if lines else "(empty)"


def _compact_reflection_fallback(text: str, max_chars: int = 800) -> str:
    """Fallback compaction for non-JSON reflector text."""
    compact = _compact_text(text, max_chars=max_chars)
    return compact or "(empty)"


def _compact_text(value: Any, *, max_chars: int = 220) -> str:
    """Normalize whitespace and cap one reflection field."""
    if value is None:
        return ""

    text = str(value).strip()
    if not text:
        return ""

    lowered = text.lower()
    if lowered in {"none", "null", "(empty)", "n/a"}:
        return ""

    text = re.sub(r'\s*\n+\s*', ' | ', text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return text
    return text[: max(0, max_chars - 3)].rstrip() + "..."


def _format_turn_label(value: Any) -> str:
    """Format fatal/golden turn ids for compact summaries."""
    if value in (None, "", "null"):
        return ""
    try:
        return f"Turn {int(value)}"
    except (TypeError, ValueError):
        return _compact_text(value, max_chars=40)


def _format_bullet_tags(tags: Any, *, max_items: int = 6) -> str:
    """Render bullet tag decisions as one compact comma-separated line."""
    if not isinstance(tags, list):
        return ""

    parts = []
    for tag in tags:
        if not isinstance(tag, dict):
            continue
        bullet_id = str(tag.get("id", "")).strip()
        label = str(tag.get("tag", "")).strip().lower()
        if not bullet_id or not label:
            continue
        parts.append(f"{bullet_id}={label}")

    if not parts:
        return ""

    clipped = parts[:max_items]
    suffix = ""
    if len(parts) > max_items:
        suffix = f", +{len(parts) - max_items} more"
    return ", ".join(clipped) + suffix


def _extract_tag(text: str, tag: str) -> str:
    """Extract content between XML-style tags."""
    pattern = r'<{TAG}>(.*?)</{TAG}>'.format(TAG=tag)
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ''
