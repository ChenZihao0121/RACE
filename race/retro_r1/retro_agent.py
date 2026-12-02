"""
RetroAgent: Adapter that wraps Retro-R1's ToolEnvRetro + API-based LLM calls
into the CurationAgent-compatible interface expected by RACE.

Key design:
  - Uses the same APIModel as RACE for LLM generation (OpenAI-compatible API).
  - Imports and runs ToolEnvRetro from Retro-R1 locally for tool execution.
  - Parses <think>/<tool_call>/<tool_response> formatted responses.
  - Returns the same dict structure as CurationAgent.run().
"""

import json
import os
import re
import sys
import copy
import importlib
import importlib.util
from threading import Lock, RLock
from typing import Any, Dict, List, Optional

try:
    from .retro_prompts import DEFAULT_RETRO_MAX_STEPS, build_retro_system_prompt
except ImportError:
    DEFAULT_RETRO_MAX_STEPS = 30

    def build_retro_system_prompt(max_steps: int = DEFAULT_RETRO_MAX_STEPS) -> str:
        return (
            "You are a professional organic chemist, skilled at finding pathways "
            "to synthesize novel molecules. Given a target molecule, your task is "
            "to find a pathway where the target can be eventually synthesized "
            "using ingredient molecules, and each step of the pathway is a viable "
            f"chemical reaction. The maximum number of reaction steps you can use is {int(max_steps)}.\n"
            "You can use the tools provided to you to find the pathway. You can use the tool as many times as you want.\n"
            "You must first conduct reasoning inside <think>...</think>. Then use the tool call "
            "<tool_call>...</tool_call> to call the tool.\n\n"
            "Output format for tool call:\n"
            "<think>\n...\n</think>\n"
            "<tool_call>\n...\n</tool_call>\n"
        )

# ---------------------------------------------------------------------------
# Lazy import helpers – Retro-R1 dependencies are loaded on first use so that
# merely importing this module does not blow up when the Retro-R1 repo is
# not on sys.path yet.
# ---------------------------------------------------------------------------

_RETRO_R1_ROOT: Optional[str] = None
_tool_env_modules = None
_tools_module = None
_retro_import_lock = RLock()
_tool_bundle_cache: Dict[tuple, tuple] = {}
_tool_bundle_cache_lock = Lock()
RETRO_FORMAT_REPAIR_PROMPT = (
    "Your previous reply did not contain a valid Retro-R1 action. "
    "Respond now using exactly one of these formats only:\n"
    "1. <think>...</think> followed by one <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call>\n"
    "2. <answer>...</answer> only if a complete synthesis pathway has already been found.\n"
    "Do not output plain text outside these tags. Use the JSON key \"arguments\", not \"parameters\"."
)


def _discover_retro_data_root(retro_r1_root: Optional[str] = None) -> str:
    """Resolve the Retro-R1 data root containing dataset/ and one_step_model/."""
    env_root = os.environ.get("RETRO_R1_DATA_ROOT")
    candidates: List[str] = []
    if env_root:
        candidates.append(os.path.abspath(env_root))

    resolved_r1_root = _discover_retro_r1_root(retro_r1_root)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates.extend([
        os.path.join(resolved_r1_root, "..", "retro_data"),
        os.path.join(project_root, "retro_data"),
        resolved_r1_root,
        os.getcwd(),
    ])

    for candidate in candidates:
        candidate = os.path.abspath(candidate)
        if (
            os.path.isdir(os.path.join(candidate, "dataset"))
            and os.path.isdir(os.path.join(candidate, "one_step_model"))
        ):
            return candidate

    return os.path.abspath(env_root) if env_root else os.path.abspath(resolved_r1_root)


def _discover_retro_r1_root(retro_r1_root: Optional[str] = None) -> str:
    """Resolve the Retro-R1 repository root."""
    if retro_r1_root:
        return os.path.abspath(retro_r1_root)

    env_root = os.environ.get("RETRO_R1_ROOT")
    if env_root:
        return os.path.abspath(env_root)

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(project_root, "Retro-R1"),
        os.path.join(project_root, "..", "Retro-R1"),
    ]
    for candidate in candidates:
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)
    return os.path.abspath(candidates[0])


def _load_module_from_file(module_name: str, path: str):
    """Load a Python file without importing its parent package __init__."""
    with _retro_import_lock:
        if module_name in sys.modules:
            return sys.modules[module_name]

        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load module {module_name} from {path}")

        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            # Avoid leaving a half-initialized module behind for concurrent callers.
            sys.modules.pop(module_name, None)
            raise
        return module


def _ensure_retro_r1_imports(retro_r1_root: Optional[str] = None):
    """Ensure Retro-R1 packages are importable."""
    global _RETRO_R1_ROOT, _tool_env_modules, _tools_module

    with _retro_import_lock:
        if _tool_env_modules is not None and _tools_module is not None:
            return  # already loaded

        retro_r1_root = _discover_retro_r1_root(retro_r1_root)
        if not os.path.isdir(retro_r1_root):
            raise FileNotFoundError(f"Retro-R1 root not found: {retro_r1_root}")
        _RETRO_R1_ROOT = retro_r1_root

        if retro_r1_root not in sys.path:
            sys.path.insert(0, retro_r1_root)

        # Also ensure the mlp_retrosyn package is importable
        mlp_pkg = os.path.join(retro_r1_root, "packages", "mlp_retrosyn")
        if os.path.isdir(mlp_pkg) and mlp_pkg not in sys.path:
            sys.path.insert(0, mlp_pkg)
        rdchiral_pkg = os.path.join(retro_r1_root, "packages", "rdchiral")
        if os.path.isdir(rdchiral_pkg) and rdchiral_pkg not in sys.path:
            sys.path.insert(0, rdchiral_pkg)

        tool_env_retro = importlib.import_module("agent_r1.tool.tool_env_retro")
        tool_env_retro_noback = importlib.import_module("agent_r1.tool.tool_env_retro_noback")

        tools_dir = os.path.join(retro_r1_root, "agent_r1", "tool", "tools")
        single_step_module = _load_module_from_file(
            "_retro_r1_single_step_retro_tool",
            os.path.join(tools_dir, "single_step_retro_tool.py"),
        )
        select_reaction_module = _load_module_from_file(
            "_retro_r1_select_reaction_tool",
            os.path.join(tools_dir, "select_reaction_tool.py"),
        )
        back_state_module = _load_module_from_file(
            "_retro_r1_back_state_tool",
            os.path.join(tools_dir, "back_state_tool.py"),
        )

        _tool_env_modules = {
            "retro": tool_env_retro,
            "retro_noback": tool_env_retro_noback,
        }
        _tools_module = {
            "SingleStepRetroTool": single_step_module.SingleStepRetroTool,
            "SelectReactionTool": select_reaction_module.SelectReactionTool,
            "BackStateTool": back_state_module.BackStateTool,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_tags(text: str, tag: str) -> str:
    """Extract content between <tag>...</tag>."""
    pattern = rf"<{tag}>(.*?)</{tag}>"
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1).strip() if match else ""


def _normalize_tool_call_payload(payload: Any) -> Optional[Dict[str, Any]]:
    """Normalize loosely formatted tool-call payloads to Retro-R1 schema."""
    if not isinstance(payload, dict):
        return None

    tool_name = payload.get("name")
    if tool_name is None:
        tool_name = payload.get("tool")
    if not tool_name:
        return None

    tool_args = payload.get("arguments")
    if tool_args is None:
        tool_args = payload.get("parameters")
    if tool_args is None:
        tool_args = payload.get("args")
    if tool_args is None:
        tool_args = {}
    if not isinstance(tool_args, dict):
        return None

    return {
        "name": str(tool_name),
        "arguments": tool_args,
    }


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Best-effort JSON object extraction from free-form model text."""
    decoder = json.JSONDecoder()
    candidate_starts: List[int] = []

    tool_idx = text.find("<tool_call>")
    if tool_idx >= 0:
        brace_idx = text.find("{", tool_idx)
        if brace_idx >= 0:
            candidate_starts.append(brace_idx)

    candidate_starts.extend(
        idx for idx, char in enumerate(text)
        if char == "{"
    )

    seen = set()
    for start in candidate_starts:
        if start in seen:
            continue
        seen.add(start)
        try:
            payload, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        normalized = _normalize_tool_call_payload(payload)
        if normalized is not None:
            return normalized
    return None


def _extract_tool_call_json(text: str) -> Optional[Dict]:
    """Extract the JSON object from <tool_call>...</tool_call>."""
    raw = _extract_tags(text, "tool_call")
    if raw:
        try:
            normalized = _normalize_tool_call_payload(json.loads(raw))
            if normalized is not None:
                return normalized
        except json.JSONDecodeError:
            normalized = _extract_json_object(raw)
            if normalized is not None:
                return normalized

    open_match = re.search(r"<tool_call>(.*)", text, re.DOTALL)
    if open_match:
        normalized = _extract_json_object(open_match.group(1))
        if normalized is not None:
            return normalized

    return _extract_json_object(text)


def _extract_answer(text: str) -> str:
    """Extract content between <answer>...</answer>."""
    return _extract_tags(text, "answer")


def _render_tool_call(tool_call: Dict[str, Any]) -> str:
    """Render a normalized tool-call block that ToolEnvRetro can parse."""
    payload = {
        "name": tool_call.get("name", ""),
        "arguments": tool_call.get("arguments", {}) or {},
    }
    return "<tool_call>\n" + json.dumps(payload, ensure_ascii=False) + "\n</tool_call>"


def _print_debug_block(label: str, content: str) -> None:
    """Print a multi-line RetroAgent debug block."""
    text = str(content or "").strip()
    if not text:
        return
    print(f"  [RetroAgent] {label}:")
    print(text)


def _clone_model_for_branching(model: Any) -> Any:
    """Best-effort model clone for branch workers."""
    if model is None:
        return None

    model_cls = model.__class__
    kwargs: Dict[str, Any] = {}
    for attr in ("model_name", "api_key", "base_url", "max_retries", "timeout"):
        if hasattr(model, attr):
            value = getattr(model, attr)
            if value is not None:
                kwargs[attr] = value

    try:
        return model_cls(**kwargs)
    except TypeError:
        if "model_name" in kwargs:
            try:
                return model_cls(kwargs["model_name"])
            except TypeError:
                pass

    try:
        return copy.deepcopy(model)
    except Exception:
        return model


# ---------------------------------------------------------------------------
# RetroAgent
# ---------------------------------------------------------------------------

class RetroAgent:
    """
    Retro-R1 agent adapter for RACE.

    Wraps Retro-R1's ToolEnvRetro environment + an API-based LLM into the
    CurationAgent-compatible run() interface.

    Constructor args mirror CurationAgent so that _build_agent_instance in
    race/train.py can create it the same way.
    """

    def __init__(
        self,
        model,
        content_base_dir: str = ".",
        system_prompt_ext: str = None,
        vlm_model=None,
        retro_r1_root: str = None,
        mlp_model_dump: str = None,
        env_type: str = "retro_noback",
        max_env_steps: int = DEFAULT_RETRO_MAX_STEPS,
        topk: int = 5,
        shuffle: bool = False,
    ):
        """
        Args:
            model:            APIModel instance for LLM generation.
            content_base_dir: Unused (kept for interface compat).
            system_prompt_ext: Unused (kept for interface compat).
            vlm_model:        Unused (kept for interface compat).
            retro_r1_root:    Absolute path to the Retro-R1 repo root. If None,
                              auto-detected via RETRO_R1_ROOT env var or sister
                              directory layout.
            mlp_model_dump:   Path to the one-step retro MLP checkpoint.
                              Default = <retro_r1_root>/one_step_model/saved_rollout_state_1_2048.ckpt
            env_type:         One of 'retro', 'retro_noback', etc.
            max_env_steps:    Max allowed retro synthesis steps.
            topk:             Top-K reactions in single_step_retro.
            shuffle:          Whether to shuffle reaction candidates.
        """
        self.model = model
        self.retro_r1_root = retro_r1_root
        self.mlp_model_dump = mlp_model_dump
        self.env_type = env_type
        self.max_env_steps = max_env_steps
        self.topk = topk
        self.shuffle = shuffle
        self._tools = None   # lazily built on first run()
        self._env_proto = None  # prototype ToolEnvRetro
        self._env_module = None
        self.content_base_dir = content_base_dir
        self.system_prompt_ext = system_prompt_ext or ""
        self.vlm_model = vlm_model

    # ── Lazy tool init ─────────────────────────────────────────────────────

    def _resolve_env_kind(self) -> str:
        """Map configured env names to the full or no-back Retro environment."""
        env_type = str(self.env_type or "retro_noback").strip().lower()
        if env_type == "retro":
            return "retro"
        return "retro_noback"

    def _ensure_tools(self):
        """Build tools and prototype env on first call."""
        if self._tools is not None:
            return

        _ensure_retro_r1_imports(self.retro_r1_root)

        # Resolve MLP checkpoint. RETRO_R1_ROOT remains the code root; optional
        # RETRO_R1_DATA_ROOT can point at a separate directory containing
        # dataset/ and one_step_model/.
        data_root = _discover_retro_data_root(_RETRO_R1_ROOT)
        os.environ.setdefault("RETRO_R1_DATA_ROOT", data_root)
        mlp_path = self.mlp_model_dump
        if mlp_path is None:
            mlp_path = os.environ.get("RETRO_MLP_MODEL_DUMP")
        if mlp_path is None:
            mlp_path = os.path.join(data_root, "one_step_model", "saved_rollout_state_1_2048.ckpt")
        mlp_path = os.path.abspath(mlp_path)

        env_kind = self._resolve_env_kind()
        self._env_module = _tool_env_modules[env_kind]

        cache_key = (
            os.path.abspath(_RETRO_R1_ROOT or self.retro_r1_root or ""),
            os.path.abspath(data_root),
            mlp_path,
            env_kind,
        )

        cached_tools = _tool_bundle_cache.get(cache_key)
        if cached_tools is None:
            with _tool_bundle_cache_lock:
                cached_tools = _tool_bundle_cache.get(cache_key)
                if cached_tools is None:
                    # Save & restore cwd because SingleStepRetroTool reads relative paths
                    orig_cwd = os.getcwd()
                    try:
                        os.chdir(_RETRO_R1_ROOT)
                        SingleStepRetroTool = _tools_module["SingleStepRetroTool"]
                        SelectReactionTool = _tools_module["SelectReactionTool"]
                        BackStateTool = _tools_module["BackStateTool"]

                        if env_kind == "retro":
                            built_tools = (
                                SingleStepRetroTool(mlp_path),
                                SelectReactionTool(),
                                BackStateTool(),
                            )
                        else:
                            built_tools = (
                                SingleStepRetroTool(mlp_path),
                                SelectReactionTool(),
                            )
                        _tool_bundle_cache[cache_key] = built_tools
                        cached_tools = built_tools
                    finally:
                        os.chdir(orig_cwd)

        # Reuse the same heavy tool instances across per-sample RetroAgent
        # creation; env.copy() already shares tool objects within one rollout.
        self._tools = list(cached_tools)

        if env_kind == "retro":
            env_cls = self._env_module.ToolEnvRetro
            self._env_proto = env_cls(
                tools=self._tools,
                max_turns=200,  # generous max turns for API-based generation
                maxstep=self.max_env_steps,
                topk=self.topk,
                shuffle=self.shuffle,
            )
        else:
            env_cls = self._env_module.ToolEnvRetroNoBack
            self._env_proto = env_cls(
                tools=self._tools,
                max_turns=200,
                maxstep=self.max_env_steps,
                topk=self.topk,
                shuffle=self.shuffle,
            )

    # ── Build system prompt ────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        """Build the Retro-R1 custom tool-format system block."""
        env = self._env_proto
        return env.tools_format_func()

    def _retro_instruction_present(self, content: str) -> bool:
        """Return True when a system message already carries the Retro task instruction."""
        return (
            "professional organic chemist" in content
            and "eventually synthesized using ingredient molecules" in content
            and "maximum number of reaction steps" in content
        )

    def _sync_retro_max_steps(self, content: str) -> str:
        """Keep any existing Retro-R1 instruction aligned with this env maxstep."""
        return re.sub(
            r"The maximum number of reaction steps you can use is\s+\d+\.",
            f"The maximum number of reaction steps you can use is {int(self.max_env_steps)}.",
            content,
        )

    @staticmethod
    def _append_system_part(content: str, addition: str) -> str:
        """Append a system-prompt block once, preserving existing content."""
        content = content or ""
        addition = (addition or "").strip()
        if not addition or addition in content:
            return content.strip()
        if not content.strip():
            return addition
        return content.rstrip() + "\n\n" + addition

    def _inject_system_prompt(self, messages: List[Dict]) -> None:
        """Inject the official Retro-R1 instruction plus custom tool schema."""
        retro_instruction = build_retro_system_prompt(self.max_env_steps)
        tool_system = self._build_system_prompt()

        for msg in messages:
            if msg.get("role") != "system":
                continue
            content = str(msg.get("content") or "")
            if self._retro_instruction_present(content):
                content = self._sync_retro_max_steps(content)
            else:
                content = self._append_system_part(retro_instruction, content)
            content = self._append_system_part(content, self.system_prompt_ext)
            content = self._append_system_part(content, tool_system)
            msg["content"] = content
            return

        content = retro_instruction
        content = self._append_system_part(content, self.system_prompt_ext)
        content = self._append_system_part(content, tool_system)
        messages.insert(0, {"role": "system", "content": content})

    def _normalize_generation_response(
        self,
        response: str,
    ) -> tuple[str, str, Optional[Dict[str, Any]]]:
        """Normalize one model reply into answer or Retro-R1 tool-call form."""
        response = str(response or "")
        answer = _extract_answer(response)
        if answer:
            return response, answer, None

        tool_call = _extract_tool_call_json(response)
        if tool_call is None:
            return response, "", None

        think = _extract_tags(response, "think")
        normalized_parts: List[str] = []
        if think:
            normalized_parts.append(f"<think>\n{think}\n</think>")
        normalized_parts.append(_render_tool_call(tool_call))
        normalized_response = "\n".join(part for part in normalized_parts if part)
        return normalized_response, "", tool_call

    def _generate_structured_response(
        self,
        messages: List[Dict],
        *,
        stop: List[str],
        temperature: float,
        verbose: bool = False,
        max_repair_attempts: int = 1,
    ) -> tuple[str, str, Optional[Dict[str, Any]]]:
        """Generate one Retro-R1 reply, retrying once if formatting is invalid."""
        last_response = ""
        for attempt in range(max(0, int(max_repair_attempts)) + 1):
            attempt_messages = messages
            if attempt > 0:
                attempt_messages = copy.deepcopy(messages)
                attempt_messages.append({"role": "user", "content": RETRO_FORMAT_REPAIR_PROMPT})
                if verbose:
                    print("  [RetroAgent] Retrying with explicit format repair prompt")

            raw_response = self.model.generate(
                attempt_messages,
                stop=stop,
                temperature=temperature,
            )
            if not raw_response:
                return "", "", None

            last_response = raw_response
            normalized_response, answer, tool_call = self._normalize_generation_response(raw_response)
            if answer or tool_call is not None:
                return normalized_response, answer, tool_call

            if verbose:
                preview = re.sub(r"\s+", " ", str(raw_response)).strip()
                if len(preview) > 160:
                    preview = preview[:157] + "..."
                print(f"  [RetroAgent] Invalid structured reply: {preview or '(empty)'}")

        return last_response, "", None

    def _env_step(self, env, response: str):
        """Execute one step in the active Retro environment."""
        self._ensure_tools()
        return self._env_module.step(env, response)

    def clone_for_branching(self):
        """Create a fresh RetroAgent instance for one branch worker."""
        return self.__class__(
            model=_clone_model_for_branching(self.model),
            content_base_dir=self.content_base_dir,
            system_prompt_ext=self.system_prompt_ext,
            vlm_model=self.vlm_model,
            retro_r1_root=self.retro_r1_root,
            mlp_model_dump=self.mlp_model_dump,
            env_type=self.env_type,
            max_env_steps=self.max_env_steps,
            topk=self.topk,
            shuffle=self.shuffle,
        )

    def prepare_branching_context(self, base_messages: List[Dict]) -> tuple[List[Dict], Dict[str, Any]]:
        """Prepare messages plus opaque runtime state for one retro branch rollout."""
        self._ensure_tools()

        messages = copy.deepcopy(base_messages)
        target_mol = self._extract_target_molecule(messages)
        if not target_mol:
            return messages, {"env": None, "target_molecule": ""}

        env = self._env_proto.copy(target_mol)
        self._inject_system_prompt(messages)

        if not self._messages_contain_initial_state(messages):
            initial_state = self._build_initial_state(target_mol, env)
            for msg in messages:
                if msg.get("role") != "user":
                    continue
                if isinstance(msg.get("content"), str):
                    msg["content"] += "\n\n" + initial_state
                elif isinstance(msg.get("content"), list):
                    msg["content"].append({"type": "text", "text": "\n\n" + initial_state})
                break

        return messages, {
            "env": env,
            "target_molecule": target_mol,
        }

    def append_branching_final_turn_instruction(
        self,
        messages: List[Dict],
        state: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Force a final retro answer on the last branch turn."""
        final_text = (
            "\n\n## Final Turn\n"
            "You must provide the final answer now inside <answer> and </answer> "
            "without further <tool_call>."
        )
        for msg in messages:
            if msg.get("role") != "user":
                continue
            if isinstance(msg.get("content"), str):
                msg["content"] += final_text
            elif isinstance(msg.get("content"), list):
                msg["content"].append({"type": "text", "text": final_text})
            break

    def _clone_env_for_branching(self, env):
        """Clone Retro-R1 env state while sharing heavyweight tool models."""
        if env is None:
            return None

        kwargs = {
            "tools": getattr(env, "tools", None),
            "max_turns": getattr(env, "max_turns", 200),
            "maxstep": getattr(env, "maxstep", self.max_env_steps),
            "topk": getattr(env, "topk", self.topk),
            "shuffle": getattr(env, "shuffle", self.shuffle),
        }
        if hasattr(env, "force_noloop"):
            kwargs["force_noloop"] = getattr(env, "force_noloop")

        try:
            cloned = env.__class__(**kwargs)
        except TypeError:
            kwargs.pop("force_noloop", None)
            cloned = env.__class__(**kwargs)

        for key, value in getattr(env, "__dict__", {}).items():
            if key in {"tools", "tool_map", "tool_desc"}:
                continue
            setattr(cloned, key, copy.deepcopy(value))
        return cloned

    def clone_branching_state(self, state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Clone retro runtime state without duplicating the one-step model."""
        cloned_state: Dict[str, Any] = {}
        for key, value in (state or {}).items():
            if key == "env":
                cloned_state[key] = self._clone_env_for_branching(value)
            else:
                cloned_state[key] = copy.deepcopy(value)
        return cloned_state

    def get_branching_usage_snapshot(self) -> Dict[str, int]:
        """Capture token-usage counters for branching accounting."""
        return dict(self.model.get_usage() or {})

    def compute_branching_usage_delta(self, before: Optional[Dict[str, int]]) -> Dict[str, int]:
        """Compute token-usage delta from a previous branching snapshot."""
        before = dict(before or {})
        after = dict(self.model.get_usage() or {})
        return {
            "prompt_tokens": int(after.get("prompt_tokens", 0) or 0) - int(before.get("prompt_tokens", 0) or 0),
            "completion_tokens": int(after.get("completion_tokens", 0) or 0) - int(before.get("completion_tokens", 0) or 0),
            "total_tokens": int(after.get("total_tokens", 0) or 0) - int(before.get("total_tokens", 0) or 0),
        }

    def branching_step(
        self,
        *,
        messages: List[Dict],
        doc_id: str,
        turn: int,
        state: Optional[Dict[str, Any]],
        temperature: float,
        verbose: bool = False,
    ) -> Dict[str, Any]:
        """Advance one retro rollout step for online tree branching."""
        runtime_state = self.clone_branching_state(state)
        env = runtime_state.get("env")
        if env is None:
            return {
                "response": "",
                "done": True,
                "trajectory_step": None,
                "state": runtime_state,
            }

        response, answer, tool_call = self._generate_structured_response(
            messages,
            stop=["</tool_call>", "</answer>"],
            temperature=temperature,
            verbose=verbose,
        )
        if not response:
            return {
                "response": "",
                "done": True,
                "trajectory_step": None,
                "state": runtime_state,
            }

        thought = _extract_tags(response, "think")
        if verbose and thought:
            _print_debug_block("Think", f"<think>\n{thought}\n</think>")

        if answer:
            if verbose:
                _print_debug_block("Answer", f"<answer>\n{answer}\n</answer>")
            return {
                "response": response,
                "done": True,
                "trajectory_step": {
                    "turn": turn,
                    "thought": thought,
                    "action": None,
                    "observation": f"<answer>{answer}</answer>",
                },
                "state": runtime_state,
            }

        if tool_call is None:
            if verbose:
                _print_debug_block("Raw Response", response)
            return {
                "response": response,
                "done": True,
                "trajectory_step": {
                    "turn": turn,
                    "thought": thought,
                    "action": None,
                    "observation": None,
                },
                "state": runtime_state,
            }

        if verbose:
            _print_debug_block("Tool Call", _render_tool_call(tool_call))

        observation, reward, done, info = self._env_step(env, response)
        if verbose:
            _print_debug_block("Tool Response", f"<tool_response>\n{observation}\n</tool_response>")
        messages.append({"role": "assistant", "content": response})
        messages.append({
            "role": "user",
            "content": f"<tool_response>\n{observation}\n</tool_response>",
        })
        runtime_state["env"] = env
        success = self._check_success(env)
        result_response = response
        if success:
            result_response = f"{response}\n<answer>\n{self._get_success_info(env)}\n</answer>"

        return {
            "response": result_response,
            "done": bool(done or success),
            "trajectory_step": {
                "turn": turn,
                "thought": thought,
                "action": {
                    "name": tool_call.get("name", ""),
                    "parameters": tool_call.get("arguments", {}),
                },
                "observation": observation,
            },
            "state": runtime_state,
        }

    def augment_branching_result(
        self,
        result: Dict[str, Any],
        state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Attach retro-specific scoring metadata to one branch result."""
        runtime_state = state or {}
        env = runtime_state.get("env")
        success = self._check_success(env) if env is not None else False

        updates = {
            "_env": env,
            "_success": success,
        }
        if not result.get("response") and success:
            updates["response"] = f"<answer>\n{self._get_success_info(env)}\n</answer>"
        return updates

    # ── Main run ───────────────────────────────────────────────────────────

    def run(
        self,
        messages: List[Dict],
        doc_id: str,
        max_turns: int = 30,
        verbose: bool = True,
        temperature: float = 0.0,
    ) -> Dict:
        """
        Run the retro agent, returning the same dict structure as CurationAgent.

        The `messages` list is expected to already contain the playbook and
        reflection-injected user prompt.  The target molecule is extracted
        from the user message.

        Returns:
            {
                'response': str,         # final <answer>...</answer> or last response
                'all_responses': [str],   # every LLM response
                'trajectory': [dict],     # list of {turn, thought, action, observation}
                'num_turns': int,
                'token_usage': dict,
            }
        """
        self._ensure_tools()

        import copy as _copy
        messages = _copy.deepcopy(messages)

        # ── Extract target molecule from user prompt ──────────────────────
        target_mol = self._extract_target_molecule(messages)
        if not target_mol:
            print("  [RetroAgent] WARNING: could not extract target molecule from prompt")
            return self._empty_result()

        # ── Create a fresh env for this target ────────────────────────────
        env = self._env_proto.copy(target_mol)

        # ── Inject official Retro-R1 instruction and custom tool schema ───
        self._inject_system_prompt(messages)

        # ── Build initial state message and append to user prompt ─────────
        if not self._messages_contain_initial_state(messages):
            initial_state = self._build_initial_state(target_mol, env)
            for msg in messages:
                if msg["role"] == "user":
                    if isinstance(msg["content"], str):
                        msg["content"] += "\n\n" + initial_state
                    elif isinstance(msg["content"], list):
                        msg["content"].append({"type": "text", "text": "\n\n" + initial_state})
                    break

        # ── Multi-turn generation loop ────────────────────────────────────
        STOP_SEQUENCES = ["</tool_call>", "</answer>"]
        all_responses = []
        trajectory = []
        final_response_override = None
        usage_before = self.model.get_usage()

        for turn in range(max_turns):
            if verbose:
                print(f"\n  [RetroAgent] Turn {turn + 1}/{max_turns}")

            response, answer, tool_call = self._generate_structured_response(
                messages,
                stop=STOP_SEQUENCES,
                temperature=temperature,
                verbose=verbose,
            )
            if not response:
                if verbose:
                    print("  [RetroAgent] Model returned empty response")
                break

            all_responses.append(response)

            # Parse thought
            thought = _extract_tags(response, "think")
            if verbose and thought:
                _print_debug_block("Think", f"<think>\n{thought}\n</think>")

            # Check for <answer>
            if answer:
                trajectory.append({
                    "turn": turn,
                    "thought": thought,
                    "action": None,
                    "observation": f"<answer>{answer}</answer>",
                })
                if verbose:
                    _print_debug_block("Answer", f"<answer>\n{answer}\n</answer>")
                    print(f"  [RetroAgent] Got answer: {answer[:80]}...")
                break

            # Parse tool call
            if tool_call is None:
                # No tool call and no answer → done
                trajectory.append({
                    "turn": turn,
                    "thought": thought,
                    "action": None,
                    "observation": None,
                })
                if verbose:
                    _print_debug_block("Raw Response", response)
                    print("  [RetroAgent] No tool_call found, stopping")
                break

            if verbose:
                _print_debug_block("Tool Call", _render_tool_call(tool_call))

            # Execute via the configured Retro environment's step().
            observation, reward, done, info = self._env_step(env, response)

            trajectory.append({
                "turn": turn,
                "thought": thought,
                "action": {"name": tool_call.get("name", ""), "parameters": tool_call.get("arguments", {})},
                "observation": observation,
            })

            if verbose:
                _print_debug_block("Tool Response", f"<tool_response>\n{observation}\n</tool_response>")

            # Append assistant response + tool_response as new messages
            messages.append({"role": "assistant", "content": response})
            messages.append({
                "role": "user",
                "content": f"<tool_response>\n{observation}\n</tool_response>",
            })

            # Check if synthesis succeeded (unsolved_dict has an empty entry)
            if self._check_success(env):
                if verbose:
                    print("  [RetroAgent] Synthesis pathway found!")
                final_response_override = f"<answer>\n{self._get_success_info(env)}\n</answer>"
                break

            if done:
                if verbose:
                    print("  [RetroAgent] Environment says done (max turns)")
                break

        # ── Collect results ───────────────────────────────────────────────
        usage_after = self.model.get_usage()
        run_usage = {
            "prompt_tokens": usage_after["prompt_tokens"] - usage_before["prompt_tokens"],
            "completion_tokens": usage_after["completion_tokens"] - usage_before["completion_tokens"],
            "total_tokens": usage_after["total_tokens"] - usage_before["total_tokens"],
        }

        # Build final response string
        final_response = final_response_override or (all_responses[-1] if all_responses else "")
        # If no explicit <answer>, construct one from env state
        if "<answer>" not in final_response and self._check_success(env):
            success_info = self._get_success_info(env)
            final_response = f"<answer>\n{success_info}\n</answer>"

        return {
            "response": final_response,
            "all_responses": all_responses,
            "trajectory": trajectory,
            "num_turns": len(all_responses),
            "token_usage": run_usage,
            # Extra fields for retro-specific scoring
            "_env": env,
            "_success": self._check_success(env),
        }

    # ── Helpers ────────────────────────────────────────────────────────────

    def _extract_target_molecule(self, messages: List[Dict]) -> Optional[str]:
        """
        Extract the target molecule SMILES from the user message.
        
        Looks for patterns like:
          - "The target molecule is <SMILES>"
          - "Molecule 0-0: <SMILES>"
          - "target=<SMILES>"  (from retro_support data)
        """
        for msg in messages:
            if msg["role"] != "user":
                continue
            text = msg["content"] if isinstance(msg["content"], str) else \
                   " ".join(item.get("text", "") for item in msg["content"] if isinstance(item, dict))
            
            # Pattern 1: "The target molecule is <SMILES>"
            m = re.search(r"The target molecule is\s+(\S+)", text)
            if m:
                return m.group(1).strip().rstrip(".")
            
            # Pattern 2: "target_molecule=<SMILES>" or "target: <SMILES>"
            m = re.search(r"target(?:_molecule)?[=:]\s*(\S+)", text, re.IGNORECASE)
            if m:
                return m.group(1).strip().rstrip(".")
            
            # Pattern 3: "Molecule 0-0: <SMILES>"
            m = re.search(r"Molecule\s+0-0:\s+(\S+)", text)
            if m:
                return m.group(1).strip()

            # Pattern 4: "Input:\s+<SMILES>" (legacy GDV prompt format)
            m = re.search(r"Input:\s*(\S+)", text)
            if m:
                candidate = m.group(1).strip()
                # Basic SMILES validation: contains typical chemistry chars
                if any(c in candidate for c in "()=CNOcn["):
                    return candidate

        return None

    def _message_text(self, message: Dict[str, Any]) -> str:
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(
                item.get("text", "")
                for item in content
                if isinstance(item, dict)
            )
        return str(content or "")

    def _messages_contain_initial_state(self, messages: List[Dict]) -> bool:
        """Return True when the user prompt already includes Retro initial state."""
        for msg in messages:
            if msg.get("role") != "user":
                continue
            text = self._message_text(msg)
            if (
                "Molecule state 0" in text
                and "Molecule 0-0:" in text
                and "Now, 0 steps are used" in text
            ):
                return True
        return False

    def _build_initial_state(self, target_mol: str, env) -> str:
        """Build the initial molecule state message for the user prompt."""
        self._ensure_tools()
        env_module = self._env_module
        msg = env_module.Instruction.format(n=env.maxstep)
        msg += f"\nThe target molecule is {target_mol}. Now start to search for the pathway.\n"
        msg += env_module.Statei.format(i=0)
        msg += env_module.Molm.format(i=0, m=0, mol=target_mol)
        msg += env_module.Statei_step.format(n=0)
        msg += env_module.ToCall
        return msg

    def _check_success(self, env) -> bool:
        """Check if the environment has found a complete synthesis pathway."""
        for key, value in env.unsolved_dict.items():
            if not value:  # empty list = all molecules solved
                return True
        return False

    def _get_success_info(self, env) -> str:
        """Build a summary of the successful synthesis."""
        for key, value in env.unsolved_dict.items():
            if not value:
                steps = env.step_dict.get(key, "?")
                return f"Synthesis pathway found in {steps} steps."
        return "No pathway found."

    def _empty_result(self) -> Dict:
        """Return an empty result dict."""
        return {
            "response": "",
            "all_responses": [],
            "trajectory": [],
            "num_turns": 0,
            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "_env": None,
            "_success": False,
        }
