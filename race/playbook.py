"""Markdown playbook parsing, rendering, and edit operations."""

import json
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple


DEFAULT_SECTIONS = [
    "problem_framing",
    "tool_use",
    "verification",
    "error_patterns",
    "answer_format",
    "other",
]

SECTION_HEADERS = {
    "problem_framing": "## PROBLEM FRAMING",
    "tool_use": "## TOOL USE",
    "verification": "## VERIFICATION",
    "error_patterns": "## ERROR PATTERNS",
    "answer_format": "## ANSWER FORMAT",
    "other": "## OTHER",
}

EMPTY_PLAYBOOK = "\n\n".join(SECTION_HEADERS[key] for key in DEFAULT_SECTIONS)

_CLEAN_BULLET_RE = re.compile(r"^\[([^\]]+)\]\s*(.*)$")
_VALUE_BULLET_RE = re.compile(
    r"^\[([^\]]+)\]\s+value[_ ]score\s*[:=]\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*::\s*(.*)$",
    re.IGNORECASE,
)
_VALUE_PREFIX_RE = re.compile(
    r"^value[_ ]score\s*[:=]\s*"
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\s*::\s*",
    re.IGNORECASE,
)


def normalize_section_name(section: Any) -> str:
    clean = str(section or "").strip().lower()
    clean = clean.replace(" ", "_").replace("-", "_").replace("&", "and").rstrip(":")
    aliases = {
        "search": "tool_use",
        "search_strategies": "tool_use",
        "tools": "tool_use",
        "mistakes": "error_patterns",
        "common_mistakes": "error_patterns",
        "format": "answer_format",
        "others": "other",
    }
    clean = aliases.get(clean, clean)
    if clean in DEFAULT_SECTIONS:
        return clean
    for section_name in DEFAULT_SECTIONS:
        if clean and (clean in section_name or section_name in clean):
            return section_name
    return "other"


def normalize_rule_id(rule_id: Any) -> str:
    return str(rule_id or "").strip().strip("[]")


def clean_rule_text(text: Any) -> str:
    clean = str(text or "").strip()
    clean = re.sub(r"^\[(rule-\d+)\]\s*", "", clean).strip()
    clean = _VALUE_PREFIX_RE.sub("", clean).strip()
    clean = re.sub(r"^helpful=\d+\s+harmful=\d+\s*::\s*", "", clean).strip()
    return clean


def parse_bullet(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return {
            "id": normalize_rule_id(raw.get("id")) or None,
            "text": clean_rule_text(raw.get("text")),
            "value_score": raw.get("value_score"),
        }

    text = str(raw or "").strip()
    value_match = _VALUE_BULLET_RE.match(text)
    if value_match:
        return {
            "id": normalize_rule_id(value_match.group(1)) or None,
            "value_score": float(value_match.group(2)),
            "text": clean_rule_text(value_match.group(3)),
        }
    clean_match = _CLEAN_BULLET_RE.match(text)
    if clean_match:
        return {
            "id": normalize_rule_id(clean_match.group(1)) or None,
            "value_score": None,
            "text": clean_rule_text(clean_match.group(2)),
        }
    return {"id": None, "value_score": None, "text": clean_rule_text(text)}


def parse_playbook(playbook_text: str) -> Dict[str, List[Dict[str, Any]]]:
    sections: Dict[str, List[Dict[str, Any]]] = {key: [] for key in DEFAULT_SECTIONS}
    current_section = "other"
    for raw_line in str(playbook_text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("##"):
            current_section = normalize_section_name(line.lstrip("#").strip())
            sections.setdefault(current_section, [])
            continue
        if line.startswith("- "):
            bullet = parse_bullet(line[2:].strip())
        elif line.startswith("#"):
            continue
        else:
            bullet = parse_bullet(line)
        if bullet.get("id") or bullet.get("text"):
            sections.setdefault(current_section, []).append(bullet)
    return sections


def format_playbook(
    sections: Dict[str, Iterable[Dict[str, Any]]],
    *,
    include_empty_sections: bool = True,
) -> str:
    lines: List[str] = []
    section_order = list(DEFAULT_SECTIONS)
    for section_name in sections:
        normalized = normalize_section_name(section_name)
        if normalized not in section_order:
            section_order.append(normalized)

    for section_name in section_order:
        bullets = list(sections.get(section_name, []) or [])
        if not include_empty_sections and not bullets:
            continue
        lines.append(SECTION_HEADERS.get(section_name, f"## {section_name.upper()}"))
        lines.append("")
        for bullet in bullets:
            info = parse_bullet(bullet)
            rule_id = info.get("id")
            text = clean_rule_text(info.get("text"))
            value_score = info.get("value_score")
            if not text:
                continue
            if rule_id and value_score is not None:
                lines.append(f"- [{rule_id}] Value Score={float(value_score):.6f} :: {text}")
            elif rule_id:
                lines.append(f"- [{rule_id}] {text}")
            else:
                lines.append(f"- {text}")
        lines.append("")
    return "\n".join(lines).rstrip()


def get_next_rule_index(playbook_text: str) -> int:
    max_id = 0
    for match in re.finditer(r"\[rule-(\d+)\]", str(playbook_text or "")):
        max_id = max(max_id, int(match.group(1)))
    return max_id + 1


def playbook_stats(playbook_text: str) -> Dict[str, Any]:
    sections = parse_playbook(playbook_text)
    counts = {key: len(value) for key, value in sections.items() if value}
    return {
        "total_rules": sum(counts.values()),
        "rules_by_section": counts,
    }


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    raw = str(text or "").strip()
    if not raw:
        return None
    try:
        value = json.loads(raw)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass

    fenced_blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL | re.IGNORECASE)
    for block in fenced_blocks:
        try:
            value = json.loads(block.strip())
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            continue

    start = raw.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(raw)):
        char = raw[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == "\"":
                in_string = False
            continue
        if char == "\"":
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                candidate = raw[start : index + 1]
                try:
                    value = json.loads(candidate)
                    return value if isinstance(value, dict) else None
                except json.JSONDecodeError:
                    return None
    return None


def normalize_operation(operation: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(operation, dict):
        return None
    op_type = str(operation.get("type", "")).strip().upper()
    rule_id = normalize_rule_id(operation.get("rule_id") or operation.get("bullet_id") or operation.get("id"))
    content = clean_rule_text(operation.get("content"))

    if op_type == "ADD":
        if not content:
            return None
        return {
            "type": "ADD",
            "section": normalize_section_name(operation.get("section", "other")),
            "content": content,
        }
    if op_type == "MODIFY":
        if not rule_id or not content:
            return None
        return {"type": "MODIFY", "rule_id": rule_id, "content": content}
    if op_type == "DELETE":
        if not rule_id:
            return None
        return {"type": "DELETE", "rule_id": rule_id}
    if op_type == "KEEP":
        normalized: Dict[str, Any] = {"type": "KEEP"}
        if rule_id:
            normalized["rule_id"] = rule_id
        return normalized
    return None


def apply_operations_to_playbook(
    playbook_text: str,
    operations: Iterable[Dict[str, Any]],
    *,
    next_rule_index: Optional[int] = None,
) -> Tuple[str, int, List[Dict[str, Any]]]:
    sections = parse_playbook(playbook_text)
    next_index = int(next_rule_index or get_next_rule_index(playbook_text))
    results: List[Dict[str, Any]] = []

    def find_rule(rule_id: str) -> Tuple[Optional[str], Optional[int]]:
        for section_name, bullets in sections.items():
            for index, bullet in enumerate(bullets):
                if normalize_rule_id(bullet.get("id")) == rule_id:
                    return section_name, index
        return None, None

    for raw_operation in operations or []:
        operation = normalize_operation(raw_operation)
        if not operation:
            continue
        op_type = operation["type"]
        if op_type == "ADD":
            rule_id = f"rule-{next_index:04d}"
            next_index += 1
            section_name = normalize_section_name(operation.get("section", "other"))
            sections.setdefault(section_name, []).append({
                "id": rule_id,
                "text": operation["content"],
                "value_score": None,
            })
            results.append({"type": "ADD", "status": "created", "rule_id": rule_id})
            continue
        if op_type == "KEEP":
            results.append({"type": "KEEP", "status": "kept", "rule_id": operation.get("rule_id")})
            continue
        rule_id = normalize_rule_id(operation.get("rule_id"))
        section_name, index = find_rule(rule_id)
        if section_name is None or index is None:
            results.append({"type": op_type, "status": "missing_rule", "rule_id": rule_id})
            continue
        if op_type == "DELETE":
            sections[section_name].pop(index)
            results.append({"type": "DELETE", "status": "deleted", "rule_id": rule_id})
        elif op_type == "MODIFY":
            sections[section_name][index]["text"] = operation["content"]
            sections[section_name][index]["value_score"] = None
            results.append({"type": "MODIFY", "status": "modified", "rule_id": rule_id})

    return format_playbook(sections), next_index, results
