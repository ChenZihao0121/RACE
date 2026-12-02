import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

from .CurationAgent import (
    CurationAgent,
    colorize_text,
    extract_tags,
    normalize_response_tags,
    parse_tool_call_payload,
)


def _clone_model_like(model):
    if model is None:
        return None

    model_cls = model.__class__
    known_attrs = ("api_key", "base_url", "model_name")

    try:
        kwargs = {
            attr: getattr(model, attr)
            for attr in known_attrs
            if hasattr(model, attr) and getattr(model, attr) is not None
        }
        if kwargs:
            return model_cls(**kwargs)
        return copy.deepcopy(model)
    except Exception:
        try:
            return copy.deepcopy(model)
        except Exception:
            return model


def _append_text_item(messages: List[Dict[str, Any]], text: str) -> None:
    for msg in messages:
        if msg.get("role") != "user":
            continue
        if isinstance(msg.get("content"), str):
            msg["content"] = [{"type": "text", "text": msg["content"]}]
        if not isinstance(msg.get("content"), list):
            msg["content"] = [{"type": "text", "text": str(msg.get("content", ""))}]
        msg["content"].append({"type": "text", "text": text})
        break


def _append_tool_result(messages: List[Dict[str, Any]], text: str) -> None:
    payload = f"\n<tool_call_result>\n{text.strip()}\n</tool_call_result>\n"
    _append_text_item(messages, payload)


def _append_tool_call_error(messages: List[Dict[str, Any]], detail: str, example: str) -> None:
    detail_text = str(detail or "Invalid tool call.").strip()
    _append_tool_result(
        messages,
        "\n".join(
            [
                f"Error: {detail_text}",
                "Use JSON inside <tool_call> tags.",
                f"Example: {example}",
            ]
        ),
    )


def _append_missing_action_message(messages: List[Dict[str, Any]], example: str) -> None:
    """Ask the model to continue when it produced neither a tool call nor a final answer."""
    _append_tool_result(
        messages,
        "\n".join(
            [
                "Error: Response ended without a valid <tool_call> or a final <answer>.",
                "Continue from your previous reasoning.",
                "If you need computation, emit a JSON tool call inside <tool_call> tags.",
                r"If you are done, emit the final answer as <answer>\boxed{...}</answer>.",
                f"Example: {example}",
            ]
        ),
    )


def _extract_tag_payload(text: str, tag_names: Tuple[str, ...]) -> str:
    """Extract the first matching XML-style tag payload from text."""
    source = str(text or "")
    for tag in tag_names:
        match = re.search(rf"<{tag}>(.*?)</{tag}>", source, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""


def _extract_loose_tag_payload(text: str, tag_names: Tuple[str, ...]) -> str:
    """Extract XML-style payload even when the closing tag is missing."""
    source = str(text or "")
    for tag in tag_names:
        match = re.search(
            rf"<{tag}>(.*?)(?:</{tag}>|$)",
            source,
            re.DOTALL | re.IGNORECASE,
        )
        if match:
            return match.group(1).strip()
    return ""


def _parse_xml_parameter_block(block_text: str) -> Dict[str, Any]:
    """Parse simple XML-style parameter blocks such as <code>...</code>."""
    payload = str(block_text or "").strip()
    if not payload:
        return {}

    parsed: Dict[str, Any] = {}
    for match in re.finditer(r"<(\w+)>(.*?)</\1>", payload, re.DOTALL | re.IGNORECASE):
        key = str(match.group(1) or "").strip().lower()
        value = match.group(2)
        parsed[key] = value.strip() if isinstance(value, str) else value
    return parsed


def parse_practice_tool_call_payload(tool_call_str: str) -> Tuple[Optional[str], Dict[str, Any], Optional[str]]:
    """Parse math-agent tool calls, including DeepSeek-style XML variants."""
    tool_name, tool_args, tool_error = parse_tool_call_payload(tool_call_str)
    raw = str(tool_call_str or "").strip()
    if tool_error is None:
        # Generic parsing already succeeded. Keep the result unless this looks
        # like an XML-style call whose parameters were dropped because tags were
        # left unclosed (common in long code blocks).
        if tool_args or not re.search(r"<(?:name|parameters|args|code|timeout)>", raw, re.IGNORECASE):
            return tool_name, tool_args, None

    if not raw:
        return tool_name, tool_args, tool_error

    xml_tool_name = _extract_tag_payload(raw, ("name",)) or _extract_loose_tag_payload(raw, ("name",))
    params_block = _extract_tag_payload(raw, ("parameters", "args")) or _extract_loose_tag_payload(
        raw,
        ("parameters", "args"),
    )
    xml_args = _parse_xml_parameter_block(params_block or raw)

    if "code" not in xml_args:
        loose_code = _extract_loose_tag_payload(params_block or raw, ("code",))
        if loose_code:
            xml_args["code"] = loose_code
    if "timeout" not in xml_args:
        loose_timeout = _extract_loose_tag_payload(params_block or raw, ("timeout",))
        if loose_timeout:
            xml_args["timeout"] = loose_timeout

    if not xml_args:
        return tool_name, tool_args, tool_error

    inferred_tool_name = xml_tool_name or "execute_python_code"
    normalized_args: Dict[str, Any] = {}
    if "code" in xml_args:
        normalized_args["code"] = xml_args["code"]
    if "timeout" in xml_args:
        normalized_args["timeout"] = xml_args["timeout"]

    if not normalized_args.get("code"):
        return tool_name, tool_args, tool_error

    return inferred_tool_name, normalized_args, None


class PracticeToolAgent(CurationAgent):
    """A thin tool-using agent compatible with CurationAgent branching helpers."""

    tool_error_example = ""

    def __init__(
        self,
        model,
        content_base_dir: str = "./pubmed/content",
        system_prompt_ext: Optional[str] = None,
        vlm_model=None,
    ):
        super().__init__(
            model=model,
            content_base_dir=content_base_dir,
            system_prompt_ext=system_prompt_ext,
            vlm_model=vlm_model,
        )
        if system_prompt_ext:
            self.system_prompt_ext = system_prompt_ext

    def clone_for_branching(self):
        """Create an independent tool agent instance for one branch worker."""
        return self.__class__(
            model=_clone_model_like(getattr(self, "model", None)),
            content_base_dir=getattr(self, "content_base_dir", "./pubmed/content"),
            system_prompt_ext=getattr(self, "system_prompt_ext", None),
            vlm_model=_clone_model_like(getattr(self, "vlm_model", None)),
        )

    def _validate_tool_call_arguments(
        self,
        tool_name: Optional[str],
        tool_args: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        raise NotImplementedError

    def _execute_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> str:
        raise NotImplementedError

    def _process_turn_response(
        self,
        *,
        messages: List[Dict],
        response: str,
        doc_id: str,
        turn: int,
        interaction_history: List[Dict[str, Any]],
        tool_call_history: Dict[str, List[Any]],
        seen_passages: set,
        fold_count: int,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        response = normalize_response_tags(response)
        interaction_history.append(
            {
                "turn": turn,
                "response": response,
                "tool_name": None,
                "tool_args": None,
            }
        )

        reason_text = extract_tags(response, "think") or extract_tags(response, "reason")
        answer_text = (extract_tags(response, "answer") or "").strip()
        if "</answer>" in response:
            return {
                "response": response,
                "done": True,
                "trajectory_step": {
                    "turn": turn,
                    "thought": reason_text,
                    "action": None,
                    "observation": None,
                    "answer": answer_text,
                },
                "interaction_history": interaction_history,
                "tool_call_history": tool_call_history,
                "seen_passages": seen_passages,
                "fold_count": fold_count,
            }

        self._preserve_previous_turn(messages, response, turn, verbose)
        tool_call_str = extract_tags(response, "tool_call")
        if not tool_call_str:
            _append_missing_action_message(messages, self.tool_error_example)
            if verbose:
                print(colorize_text("No tool call or final answer found; requesting continuation.", "r"))

            user_msg = next((m for m in messages if m["role"] == "user"), None)
            observation_text = ""
            if user_msg and isinstance(user_msg.get("content"), list):
                new_items = user_msg["content"][-1:]
                observation_text = "".join(
                    item.get("text", "")
                    for item in new_items
                    if isinstance(item, dict) and item.get("type") == "text"
                ).strip()

            return {
                "response": response,
                "done": False,
                "trajectory_step": {
                    "turn": turn,
                    "thought": reason_text,
                    "action": None,
                    "observation": observation_text,
                },
                "interaction_history": interaction_history,
                "tool_call_history": tool_call_history,
                "seen_passages": seen_passages,
                "fold_count": fold_count,
            }

        tool_name, tool_args, tool_error = parse_practice_tool_call_payload(tool_call_str)
        if tool_error is None:
            tool_args, tool_error = self._validate_tool_call_arguments(tool_name, tool_args)
        if interaction_history:
            interaction_history[-1]["tool_name"] = tool_name
            interaction_history[-1]["tool_args"] = tool_args

        user_msg = next((m for m in messages if m["role"] == "user"), None)
        content_before = len(user_msg["content"]) if user_msg and isinstance(user_msg.get("content"), list) else 0

        if tool_error is not None:
            _append_tool_call_error(messages, tool_error, self.tool_error_example)
            if verbose:
                print(colorize_text(f"Tool call rejected: {tool_error}", "r"))
        elif tool_name:
            try:
                result_text = self._execute_tool(tool_name, tool_args)
                _append_tool_result(messages, result_text)
                tool_call_history.setdefault("tool_calls", []).append(
                    {"name": tool_name, "parameters": dict(tool_args or {})}
                )
                if verbose:
                    print(colorize_text(f"Tool `{tool_name}` executed.", "y"))
                    print(colorize_text(result_text, "c"))
            except Exception as exc:
                tool_error_text = f"Tool execution failed for {tool_name}: {str(exc).strip() or 'unknown error'}"
                _append_tool_call_error(messages, tool_error_text, self.tool_error_example)
                if verbose:
                    print(colorize_text(tool_error_text, "r"))

        observation_text = ""
        user_msg = next((m for m in messages if m["role"] == "user"), None)
        if user_msg and isinstance(user_msg.get("content"), list):
            new_items = user_msg["content"][content_before:]
            observation_text = "".join(
                item.get("text", "")
                for item in new_items
                if isinstance(item, dict) and item.get("type") == "text"
            ).strip()

        return {
            "response": response,
            "done": False,
            "trajectory_step": {
                "turn": turn,
                "thought": reason_text,
                "action": {"name": tool_name, "parameters": tool_args} if tool_name else None,
                "observation": observation_text,
            },
            "interaction_history": interaction_history,
            "tool_call_history": tool_call_history,
            "seen_passages": seen_passages,
            "fold_count": fold_count,
        }


def create_math_tool_system_prompt() -> str:
    tool_def = [
        {
            "name": "execute_python_code",
            "description": (
                "Execute a complete Python script for calculation or verification. "
                "Use this only for computation, not for free-form reasoning."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "A complete Python script.",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Execution timeout in seconds (default 30).",
                    },
                },
                "required": ["code"],
            },
        }
    ]
    tool_json = json.dumps(tool_def, ensure_ascii=False)
    return r"""## Available tools:
{tool_json}

## Tool-use instructions:
- Use <tool_call> whenever you need exact arithmetic or a quick verification.
- Required format:
  <tool_call>{{"name":"execute_python_code","parameters":{{"code":"print(2+2)","timeout":30}}}}</tool_call>
- Output JSON only inside <tool_call> tags.
- If you omit the timeout, it defaults to 30.
- Every tool call must contain a complete Python script.
- Never dump your natural-language reasoning into the Python tool.
- After using the tool, interpret the result and continue reasoning in <think>.
- Put only one \boxed{{...}} final answer inside <answer>.
- Write the final answer directly, for example: <answer>\boxed{{42}}</answer>
""".format(tool_json=tool_json)


class MathPracticeAgent(PracticeToolAgent):
    tool_error_example = (
        '<tool_call>{"name":"execute_python_code","parameters":{"code":"print(2+2)","timeout":30}}</tool_call>'
    )

    def __init__(
        self,
        model,
        content_base_dir: str = "./pubmed/content",
        system_prompt_ext: Optional[str] = None,
        vlm_model=None,
    ):
        super().__init__(
            model=model,
            content_base_dir=content_base_dir,
            system_prompt_ext=system_prompt_ext or create_math_tool_system_prompt(),
            vlm_model=vlm_model,
        )
        self.system_prompt_ext = system_prompt_ext or create_math_tool_system_prompt()
        self.workspace_dir = tempfile.mkdtemp(prefix="gdv_math_agent_")

    def __del__(self):
        try:
            shutil.rmtree(self.workspace_dir, ignore_errors=True)
        except Exception:
            pass

    def _validate_tool_call_arguments(
        self,
        tool_name: Optional[str],
        tool_args: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        if str(tool_name or "").strip() != "execute_python_code":
            return {}, "Unsupported tool name. Use `execute_python_code`."

        normalized = dict(tool_args or {})
        code = str(normalized.get("code", "") or "").strip()
        if not code:
            return {}, "execute_python_code.parameters.code must be a non-empty string."

        timeout = normalized.get("timeout", 30)
        try:
            timeout = int(timeout)
        except (TypeError, ValueError):
            return {}, "execute_python_code.parameters.timeout must be an integer."
        if timeout <= 0 or timeout > 120:
            return {}, "execute_python_code.parameters.timeout must be between 1 and 120."

        normalized["code"] = code
        normalized["timeout"] = timeout
        return normalized, None

    def _execute_tool(self, tool_name: str, tool_args: Dict[str, Any]) -> str:
        result = subprocess.run(
            [sys.executable, "-c", tool_args["code"]],
            cwd=self.workspace_dir,
            capture_output=True,
            text=True,
            timeout=int(tool_args.get("timeout", 30)),
        )
        stdout = (result.stdout or "").strip()
        stderr = (result.stderr or "").strip()
        lines = [f"returncode: {result.returncode}"]
        if stdout:
            lines.append("stdout:")
            lines.append(stdout)
        if stderr:
            lines.append("stderr:")
            lines.append(stderr)
        if not stdout and not stderr:
            lines.append("(no output)")
        return "\n".join(lines)
