"""
Playbook utilities for RACE training.
Supports both:
  - Clean format: - [rule-XXX] content
  - Value format: [rule-XXX] Value Score=0.123456 :: content
  - Counter format: [rule-XXX] helpful=N harmful=N :: content  (original ACE)

Each section has bullet points with actionable insights.
"""

import json
import re


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION CONFIGURATION (task-aware; GDV defaults preserved)
# ═══════════════════════════════════════════════════════════════════════════════

GDV_VALID_SECTIONS = [
    "sop_interpretation",
    "tool_call_strategies",
    "common_mistakes",
    "scoring_rules",
    "others",
]

GDV_SECTION_HEADERS = {
    "sop_interpretation": "## SOP INTERPRETATION",
    "tool_call_strategies": "## TOOL CALL STRATEGIES",
    "common_mistakes": "## COMMON MISTAKES",
    "scoring_rules": "## SCORING RULES",
    "others": "## OTHERS",
}

GDV_EMPTY_PLAYBOOK = """## SOP INTERPRETATION

## TOOL CALL STRATEGIES

## COMMON MISTAKES

## SCORING RULES

## OTHERS"""

APPWORLD_VALID_SECTIONS = [
    "strategies_and_hard_rules",
    "apis_to_use_for_specific_information",
    "useful_code_snippets_and_templates",
    "common_mistakes_and_correct_strategies",
    "problem_solving_heuristics_and_workflows",
    "verification_checklist",
    "troubleshooting_and_pitfalls",
    "others",
]

APPWORLD_SECTION_HEADERS = {
    "strategies_and_hard_rules": "## STRATEGIES AND HARD RULES",
    "apis_to_use_for_specific_information": "## APIs TO USE FOR SPECIFIC INFORMATION",
    "useful_code_snippets_and_templates": "## USEFUL CODE SNIPPETS AND TEMPLATES",
    "common_mistakes_and_correct_strategies": "## COMMON MISTAKES AND CORRECT STRATEGIES",
    "problem_solving_heuristics_and_workflows": "## PROBLEM-SOLVING HEURISTICS AND WORKFLOWS",
    "verification_checklist": "## VERIFICATION CHECKLIST",
    "troubleshooting_and_pitfalls": "## TROUBLESHOOTING AND PITFALLS",
    "others": "## OTHERS",
}

APPWORLD_EMPTY_PLAYBOOK = """## STRATEGIES AND HARD RULES

## APIs TO USE FOR SPECIFIC INFORMATION

## USEFUL CODE SNIPPETS AND TEMPLATES

## COMMON MISTAKES AND CORRECT STRATEGIES

## PROBLEM-SOLVING HEURISTICS AND WORKFLOWS

## VERIFICATION CHECKLIST

## TROUBLESHOOTING AND PITFALLS

## OTHERS"""

MATH_VALID_SECTIONS = [
    "reasoning_strategies",
    "python_tool_usage",
    "verification_and_answer_format",
    "common_mistakes",
    "others",
]

MATH_SECTION_HEADERS = {
    "reasoning_strategies": "## REASONING STRATEGIES",
    "python_tool_usage": "## PYTHON TOOL USAGE",
    "verification_and_answer_format": "## VERIFICATION AND ANSWER FORMAT",
    "common_mistakes": "## COMMON MISTAKES",
    "others": "## OTHERS",
}

MATH_EMPTY_PLAYBOOK = """## REASONING STRATEGIES

## PYTHON TOOL USAGE

## VERIFICATION AND ANSWER FORMAT

## COMMON MISTAKES

## OTHERS"""

PAPERSEARCHQA_VALID_SECTIONS = [
    "search_strategies",
    "evidence_synthesis",
    "domain_knowledge",
    "common_mistakes",
    "others",
]

PAPERSEARCHQA_SECTION_HEADERS = {
    "search_strategies": "## SEARCH STRATEGIES",
    "evidence_synthesis": "## EVIDENCE SYNTHESIS",
    "domain_knowledge": "## DOMAIN KNOWLEDGE",
    "common_mistakes": "## COMMON MISTAKES",
    "others": "## OTHERS",
}

PAPERSEARCHQA_EMPTY_PLAYBOOK = """## SEARCH STRATEGIES

## EVIDENCE SYNTHESIS

## DOMAIN KNOWLEDGE

## COMMON MISTAKES

## OTHERS"""

# Backward-compatible aliases used elsewhere in the codebase.
VALID_SECTIONS = GDV_VALID_SECTIONS
SECTION_HEADERS = GDV_SECTION_HEADERS
EMPTY_PLAYBOOK = GDV_EMPTY_PLAYBOOK

# Backward-compatible aliases for older playbooks/curator outputs.
GDV_SECTION_ALIASES = {
    "search_strategies": "tool_call_strategies",
    "evidence_patterns": "sop_interpretation",
}

APPWORLD_SECTION_ALIASES = {
    "strategies": "strategies_and_hard_rules",
    "hard_rules": "strategies_and_hard_rules",
    "api_specific_information": "apis_to_use_for_specific_information",
    "api_usage": "apis_to_use_for_specific_information",
    "useful_code_snippets": "useful_code_snippets_and_templates",
    "templates": "useful_code_snippets_and_templates",
    "common_mistakes": "common_mistakes_and_correct_strategies",
    "mistakes": "common_mistakes_and_correct_strategies",
    "problem_solving_workflows": "problem_solving_heuristics_and_workflows",
    "problem_solving_heuristics": "problem_solving_heuristics_and_workflows",
    "workflows": "problem_solving_heuristics_and_workflows",
    "verification": "verification_checklist",
    "troubleshooting": "troubleshooting_and_pitfalls",
    "pitfalls": "troubleshooting_and_pitfalls",
}

MATH_SECTION_ALIASES = {
    "reasoning": "reasoning_strategies",
    "tool_usage": "python_tool_usage",
    "python": "python_tool_usage",
    "verification": "verification_and_answer_format",
    "answer_format": "verification_and_answer_format",
}

PAPERSEARCHQA_SECTION_ALIASES = {
    "tool_call_strategies": "search_strategies",
    "retrieval_strategies": "search_strategies",
    "query_formulation": "search_strategies",
    "evidence": "evidence_synthesis",
    "evidence_selection": "evidence_synthesis",
    "biomedical_knowledge": "domain_knowledge",
    "terminology": "domain_knowledge",
}

def _is_appworld_task_name(task: str) -> bool:
    return str(task or "").strip().lower() == "appworld"


def _is_math_task_name(task: str) -> bool:
    return str(task or "").strip().lower() == "math_reasoning"


def _is_papersearchqa_task_name(task: str) -> bool:
    return str(task or "").strip().lower() == "papersearchqa"


def _looks_like_appworld_playbook(playbook_text: str) -> bool:
    text = str(playbook_text or "").upper()
    return "## STRATEGIES AND HARD RULES" in text


def _looks_like_math_playbook(playbook_text: str) -> bool:
    text = str(playbook_text or "").upper()
    return "## REASONING STRATEGIES" in text


def _looks_like_papersearchqa_playbook(playbook_text: str) -> bool:
    text = str(playbook_text or "").upper()
    return "## SEARCH STRATEGIES" in text and "## DOMAIN KNOWLEDGE" in text


def get_playbook_config(*, task: str = "", playbook_text: str = "") -> dict:
    if _is_papersearchqa_task_name(task) or _looks_like_papersearchqa_playbook(playbook_text):
        return {
            "valid_sections": PAPERSEARCHQA_VALID_SECTIONS,
            "section_headers": PAPERSEARCHQA_SECTION_HEADERS,
            "empty_playbook": PAPERSEARCHQA_EMPTY_PLAYBOOK,
            "section_aliases": PAPERSEARCHQA_SECTION_ALIASES,
        }
    if _is_math_task_name(task) or _looks_like_math_playbook(playbook_text):
        return {
            "valid_sections": MATH_VALID_SECTIONS,
            "section_headers": MATH_SECTION_HEADERS,
            "empty_playbook": MATH_EMPTY_PLAYBOOK,
            "section_aliases": MATH_SECTION_ALIASES,
        }
    if _is_appworld_task_name(task) or _looks_like_appworld_playbook(playbook_text):
        return {
            "valid_sections": APPWORLD_VALID_SECTIONS,
            "section_headers": APPWORLD_SECTION_HEADERS,
            "empty_playbook": APPWORLD_EMPTY_PLAYBOOK,
            "section_aliases": APPWORLD_SECTION_ALIASES,
        }
    return {
        "valid_sections": GDV_VALID_SECTIONS,
        "section_headers": GDV_SECTION_HEADERS,
        "empty_playbook": GDV_EMPTY_PLAYBOOK,
        "section_aliases": GDV_SECTION_ALIASES,
    }


def get_empty_playbook(task: str = "") -> str:
    return get_playbook_config(task=task)["empty_playbook"]


def is_effectively_empty_playbook(playbook_text: str) -> bool:
    stripped = str(playbook_text or "").strip()
    if not stripped:
        return True
    return stripped in {
        GDV_EMPTY_PLAYBOOK.strip(),
        APPWORLD_EMPTY_PLAYBOOK.strip(),
        MATH_EMPTY_PLAYBOOK.strip(),
        PAPERSEARCHQA_EMPTY_PLAYBOOK.strip(),
    }

COUNTER_BULLET_RE = re.compile(
    r'^\[([^\]]+)\]\s+helpful=(\d+)\s+harmful=(\d+)\s*::\s*(.*)$'
)
VALUE_SCORE_BULLET_RE = re.compile(
    r'^\[([^\]]+)\]\s+value[_ ]score\s*[:=]\s*'
    r'([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*::\s*(.*)$',
    re.IGNORECASE,
)
VALUE_SCORE_PREFIX_RE = re.compile(
    r'^value[_ ]score\s*[:=]\s*'
    r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?\s*::\s*',
    re.IGNORECASE,
)
CLEAN_BULLET_RE = re.compile(r'^\[([^\]]+)\]\s*(.*)$')


def normalize_section_name(section: str, *, playbook_text: str = "", task: str = "") -> str:
    """Normalize section name to match VALID_SECTIONS."""
    config = get_playbook_config(task=task, playbook_text=playbook_text)
    valid_sections = config["valid_sections"]
    section_aliases = config["section_aliases"]
    clean = section.lower().strip().replace(" ", "_").replace("-", "_").replace("&", "and").rstrip(":")

    # Backward compatibility: map legacy section names to new taxonomy.
    clean = section_aliases.get(clean, clean)

    if clean in valid_sections:
        return clean
    # Fuzzy match
    for vs in valid_sections:
        if clean in vs or vs in clean:
            return vs
    return "others"


def _normalize_bullet_id(bullet_id):
    """Normalise bullet IDs like [rule-0001] -> rule-0001."""
    return str(bullet_id or "").strip().strip("[]")


def _clean_operation_content(content):
    """Strip hallucinated IDs/counters from curator-provided content."""
    text = str(content or "").strip()
    text = re.sub(r'^\[(rule-\d+)\]\s*', '', text).strip()
    text = VALUE_SCORE_PREFIX_RE.sub('', text).strip()
    text = re.sub(r'^helpful=\d+\s+harmful=\d+\s*::\s*', '', text).strip()
    return text


def _coerce_optional_float(value):
    if value is None or value == "":
        return None
    return float(value)


def _parse_bullet_entry(bullet):
    """Parse a bullet entry into a uniform structure."""
    if isinstance(bullet, dict):
        entry = dict(bullet)
        entry['id'] = _normalize_bullet_id(entry.get('id')) or None
        entry['text'] = str(entry.get('text') or '').strip()
        helpful = entry.get('helpful')
        harmful = entry.get('harmful')
        value_score = entry.get('value_score')
        entry['helpful'] = int(helpful) if helpful is not None else None
        entry['harmful'] = int(harmful) if harmful is not None else None
        entry['value_score'] = _coerce_optional_float(value_score)
        return entry

    raw = str(bullet).strip()
    value_score_match = VALUE_SCORE_BULLET_RE.match(raw)
    if value_score_match:
        return {
            'id': _normalize_bullet_id(value_score_match.group(1)) or None,
            'text': value_score_match.group(3).strip(),
            'helpful': None,
            'harmful': None,
            'value_score': float(value_score_match.group(2)),
        }

    counter_match = COUNTER_BULLET_RE.match(raw)
    if counter_match:
        return {
            'id': _normalize_bullet_id(counter_match.group(1)) or None,
            'text': counter_match.group(4).strip(),
            'helpful': int(counter_match.group(2)),
            'harmful': int(counter_match.group(3)),
            'value_score': None,
        }

    clean_match = CLEAN_BULLET_RE.match(raw)
    if clean_match:
        return {
            'id': _normalize_bullet_id(clean_match.group(1)) or None,
            'text': clean_match.group(2).strip(),
            'helpful': None,
            'harmful': None,
            'value_score': None,
        }

    return {
        'id': None,
        'text': raw,
        'helpful': None,
        'harmful': None,
        'value_score': None,
    }


def _make_bullet_entry(template, bullet_id, text, helpful=None, harmful=None, value_score=None):
    """Render a bullet back to the same general shape it already used."""
    clean_id = _normalize_bullet_id(bullet_id) or None
    clean_text = str(text or "").strip()

    if isinstance(template, dict):
        updated = dict(template)
        updated['id'] = clean_id
        updated['text'] = clean_text
        if helpful is None or harmful is None:
            updated.pop('helpful', None)
            updated.pop('harmful', None)
        else:
            updated['helpful'] = int(helpful)
            updated['harmful'] = int(harmful)
        if value_score is None:
            updated.pop('value_score', None)
        else:
            updated['value_score'] = float(value_score)
        return updated

    if clean_id and value_score is not None:
        return f"[{clean_id}] Value Score={float(value_score):.6f} :: {clean_text}"
    if clean_id:
        return f"[{clean_id}] {clean_text}"
    return clean_text


def _collect_existing_texts(sections: dict) -> set:
    """Collect normalised bullet texts for duplicate detection."""
    existing_texts = set()
    for sec_bullets in sections.values():
        for bullet in sec_bullets:
            text = _parse_bullet_entry(bullet).get('text', '').strip().lower()
            if text:
                existing_texts.add(text)
    return existing_texts


def _find_bullet_location(sections: dict, bullet_id: str):
    """Find a bullet by ID and return (section, index, bullet)."""
    target_id = _normalize_bullet_id(bullet_id)
    if not target_id:
        return None, None, None

    for section, bullets in sections.items():
        for idx, bullet in enumerate(bullets):
            if _parse_bullet_entry(bullet).get('id') == target_id:
                return section, idx, bullet
    return None, None, None


# ═══════════════════════════════════════════════════════════════════════════════
# PLAYBOOK PARSING
# ═══════════════════════════════════════════════════════════════════════════════

def parse_playbook(playbook_text: str, *, task: str = "") -> dict:
    """
    Parse playbook into a dict: {section_name: [bullet_text, ...]}
    Clean format: each bullet is a `- ` prefixed line.
    """
    sections = {}
    current_section = "others"
    for line in playbook_text.strip().split('\n'):
        stripped = line.strip()
        if stripped.startswith('##'):
            header = stripped[2:].strip().lower().replace(' ', '_').replace('-', '_').rstrip(':')
            current_section = normalize_section_name(
                header,
                playbook_text=playbook_text,
                task=task,
            )
            if current_section not in sections:
                sections[current_section] = []
        elif stripped.startswith('- '):
            if current_section not in sections:
                sections[current_section] = []
            bullet = _parse_bullet_entry(stripped[2:].strip())
            if bullet.get('text') or bullet.get('id'):
                sections[current_section].append(bullet)
        elif stripped and not stripped.startswith('#'):
            # Legacy format or plain text line — treat as bullet
            bullet = _parse_bullet_entry(stripped)
            if bullet.get('text') or bullet.get('id'):
                if current_section not in sections:
                    sections[current_section] = []
                sections[current_section].append(bullet)
    return sections


def format_playbook(sections: dict, *, task: str = "", playbook_text: str = "") -> str:
    """
    Format a sections dict back into clean playbook markdown.
    """
    config = get_playbook_config(task=task, playbook_text=playbook_text)
    valid_sections = config["valid_sections"]
    section_headers = config["section_headers"]
    lines = []
    for section_key in valid_sections:
        header = section_headers.get(section_key, f"## {section_key.upper()}")
        lines.append(header)
        lines.append("")
        bullets = sections.get(section_key, [])
        for bullet in bullets:
            if isinstance(bullet, dict):
                bullet_id = bullet.get('id')
                bullet_text = bullet.get('text', '')
                value_score = bullet.get('value_score')
                if bullet_id:
                    if value_score is not None:
                        lines.append(
                            f"- [{bullet_id}] Value Score={float(value_score):.6f} :: {bullet_text}"
                        )
                    else:
                        lines.append(f"- [{bullet_id}] {bullet_text}")
                else:
                    lines.append(f"- {bullet_text}")
            else:
                lines.append(f"- {bullet}")
        if not bullets:
            pass  # Empty section, just the header
        lines.append("")  # blank line between sections
    return '\n'.join(lines).rstrip()


# ═══════════════════════════════════════════════════════════════════════════════
# PLAYBOOK OPERATIONS
# ═══════════════════════════════════════════════════════════════════════════════

def apply_curator_operations(playbook_text: str, operations: list, next_global_id: int = 1) -> tuple[str, int]:
    """
    Apply curator KEEP/MODIFY/DELETE/ADD operations to the playbook.
    Returns (updated_playbook_text, next_global_id).
    """
    sections = parse_playbook(playbook_text)
    added_count = 0
    kept_count = 0
    modified_count = 0
    deleted_count = 0
    existing_texts = _collect_existing_texts(sections)

    for op in operations:
        if not isinstance(op, dict):
            continue

        op_type = str(op.get('type', '')).strip().upper()

        if op_type == 'ADD':
            section = normalize_section_name(
                op.get('section', 'others'),
                playbook_text=playbook_text,
            )
            content = _clean_operation_content(op.get('content', ''))
            if not content:
                continue

            if section not in sections:
                sections[section] = []

            # Avoid exact duplicates
            if content.lower() not in existing_texts:
                new_id = f"rule-{next_global_id:04d}"
                sections[section].append({
                    'id': new_id,
                    'text': content
                })
                existing_texts = _collect_existing_texts(sections)
                next_global_id += 1
                added_count += 1
                print(f"  + Added [{new_id}] to [{section}]: {content[:80]}...")

        elif op_type in {'KEEP', 'MODIFY', 'DELETE'}:
            if op_type == 'KEEP' and not (op.get('bullet_id') or op.get('id')):
                kept_count += 1
                print("  = KEEP (no playbook changes requested)")
                continue

            bullet_id = _normalize_bullet_id(op.get('bullet_id') or op.get('id'))
            if not bullet_id:
                continue

            section, index, bullet = _find_bullet_location(sections, bullet_id)
            if section is None:
                print(f"  ! Skipped {op_type} for missing [{bullet_id}]")
                continue

            bullet_info = _parse_bullet_entry(bullet)

            if op_type == 'KEEP':
                kept_count += 1
                print(f"  = Kept [{bullet_id}] in [{section}]")
                continue

            if op_type == 'DELETE':
                sections[section].pop(index)
                existing_texts = _collect_existing_texts(sections)
                deleted_count += 1
                print(f"  - Deleted [{bullet_id}] from [{section}]")
                continue

            content = _clean_operation_content(op.get('content', ''))
            if not content:
                continue
            original_text = bullet_info.get('text', '').strip()
            if content.lower() == original_text.lower():
                kept_count += 1
                print(f"  = Kept [{bullet_id}] unchanged in [{section}]")
                continue

            sections[section][index] = _make_bullet_entry(
                bullet,
                bullet_id=bullet_info.get('id') or bullet_id,
                text=content,
                helpful=bullet_info.get('helpful'),
                harmful=bullet_info.get('harmful'),
                value_score=bullet_info.get('value_score'),
            )
            existing_texts = _collect_existing_texts(sections)
            modified_count += 1
            print(f"  ~ Modified [{bullet_id}] in [{section}]: {content[:80]}...")

    if added_count == 0 and modified_count == 0 and deleted_count == 0 and kept_count > 0:
        return playbook_text, next_global_id

    if added_count == 0 and modified_count == 0 and deleted_count == 0 and kept_count == 0:
        print("  (No changes applied)")

    return format_playbook(sections, playbook_text=playbook_text), next_global_id


def get_playbook_stats(playbook_text: str) -> dict:
    """Generate statistics about the playbook."""
    sections = parse_playbook(playbook_text)
    total = sum(len(v) for v in sections.values())
    by_section = {k: len(v) for k, v in sections.items() if v}
    return {
        'total_bullets': total,
        'by_section': by_section,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# JSON EXTRACTION
# ═══════════════════════════════════════════════════════════════════════════════

def extract_json_from_text(text: str) -> dict:
    """Extract JSON object from text, handling various formats."""
    try:
        # Direct parse
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass

        # ```json blocks
        matches = re.findall(r'```json\s*(.*?)\s*```', text, re.DOTALL | re.IGNORECASE)
        for match in matches:
            try:
                return json.loads(match.strip())
            except json.JSONDecodeError:
                continue

        # Balanced brace extraction
        i = 0
        while i < len(text):
            if text[i] == '{':
                brace_count = 1
                start = i
                i += 1
                while i < len(text) and brace_count > 0:
                    if text[i] == '{':
                        brace_count += 1
                    elif text[i] == '}':
                        brace_count -= 1
                    elif text[i] == '"':
                        i += 1
                        while i < len(text) and text[i] != '"':
                            if text[i] == '\\':
                                i += 1
                            i += 1
                    i += 1
                if brace_count == 0:
                    try:
                        return json.loads(text[start:i])
                    except json.JSONDecodeError:
                        continue
            else:
                i += 1
    except Exception as e:
        print(f"Failed to extract JSON: {e}")
    return None


def count_tokens_approx(text: str) -> int:
    """Approximate token count (4 chars ≈ 1 token). Use tiktoken if available."""
    try:
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except ImportError:
        return len(text) // 4


# Keep for backward compat in train.py
def get_next_global_id(playbook_text: str) -> int:
    """Find the highest current rule ID and return next available."""
    max_id = 0
    pattern = r'\[rule-(\d+)\]'
    for match in re.finditer(pattern, playbook_text):
        try:
            val = int(match.group(1))
            if val > max_id:
                max_id = val
        except ValueError:
            pass
    return max_id + 1

def extract_playbook_bullets(playbook_text: str, bullet_ids: list) -> str:
    """
    Legacy helper for older reflector flows.

    The current ``race/train.py`` path no longer calls this because grouped
    trajectories and merged bullet IDs are passed directly to the reflector.

    Extract specific bullets from the playbook that the generator referenced.

    Args:
        playbook_text: Full playbook text
        bullet_ids: List of bullet ID strings (e.g. ["[rule-0001]", "rule-0002"])

    Returns:
        Formatted text of extracted bullets (for the Reflector to review).
    """
    if not bullet_ids:
        return "(No bullets used by generator)"

    # Normalise IDs to bare form (without brackets)
    normalised = set()
    for bid in bullet_ids:
        normalised.add(bid.strip("[]").strip())

    found = []
    for line in playbook_text.split('\n'):
        stripped = line.strip()
        # Match counter format
        m = re.match(r'\[([^\]]+)\]\s+helpful=(\d+)\s+harmful=(\d+)\s*::\s*(.*)', stripped)
        if m and m.group(1) in normalised:
            found.append(stripped)
            continue
        # Match clean format: - [rule-XXX] content
        m2 = re.match(r'-\s*\[(rule-\d+)\]\s+(.*)', stripped)
        if m2 and m2.group(1) in normalised:
            found.append(f"[{m2.group(1)}] {m2.group(2)}")

    if not found:
        return "(Generator referenced bullet IDs but none were found in playbook)"
    return '\n'.join(found)
