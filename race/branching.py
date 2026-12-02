"""
Branching utilities for seed-trajectory replay and continuation.

This module lets the training loop:
1. run one seed trajectory,
2. choose an anchor state on that trajectory,
3. replay the shared prefix into the agent context, and
4. continue generation from that anchor to obtain branch rollouts.
"""

import copy
import inspect
import math
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

from .agent.CurationAgent import colorize_text, normalize_response_tags


STOP_SEQUENCES = ["</tool_call>", "</answer>"]

def _get_user_message(messages: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for msg in messages:
        if msg.get("role") == "user":
            return msg
    return None


def append_user_text(messages: List[Dict[str, Any]], text: str) -> None:
    """Append plain text to the user message as a text content item."""
    if not text:
        return

    user_msg = _get_user_message(messages)
    if not user_msg:
        return

    if isinstance(user_msg.get("content"), str):
        user_msg["content"] = [{"type": "text", "text": user_msg["content"]}]

    if not isinstance(user_msg.get("content"), list):
        user_msg["content"] = [{"type": "text", "text": str(user_msg.get("content", ""))}]

    user_msg["content"].append({"type": "text", "text": f"\n{text.strip()}\n"})


def prepare_messages_for_agent(agent: Any, base_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Prepare agent messages for a branch rollout using the public branching hook."""
    messages, _ = _prepare_branching_context(agent, base_messages)
    return messages


def _prepare_branching_context(
    agent: Any,
    base_messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Prepare messages plus opaque runtime state for one branchable rollout."""
    if hasattr(agent, "prepare_branching_context"):
        prepared = agent.prepare_branching_context(copy.deepcopy(base_messages))
        if isinstance(prepared, tuple) and len(prepared) == 2:
            messages, state = prepared
            return messages, state if isinstance(state, dict) else {}
        return prepared, {}

    messages = copy.deepcopy(base_messages)
    system_found = False
    for msg in messages:
        if msg.get("role") == "system":
            msg["content"] = (msg.get("content") or "") + agent.system_prompt_ext
            system_found = True
            break

    if not system_found:
        messages.insert(0, {"role": "system", "content": agent.system_prompt_ext})

    return messages, {
        "interaction_history": [],
        "tool_call_history": {"searches": [], "pages_viewed": []},
        "seen_passages": set(),
        "fold_count": 0,
    }


def _clone_branching_state(agent: Any, state: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Clone opaque runtime state for a newly spawned branch."""
    if agent is not None and hasattr(agent, "clone_branching_state"):
        cloned = agent.clone_branching_state(state)
        if isinstance(cloned, dict):
            return cloned
    return copy.deepcopy(state or {})


def _append_branching_final_turn_instruction(
    agent: Any,
    messages: List[Dict[str, Any]],
    state: Optional[Dict[str, Any]],
) -> None:
    """Ask the agent to terminate with a final answer on the last turn."""
    if hasattr(agent, "append_branching_final_turn_instruction"):
        agent.append_branching_final_turn_instruction(messages, state)
        return
    agent._append_final_turn_instruction(messages)


def _get_branching_usage_snapshot(agent: Any) -> Dict[str, int]:
    """Capture token-usage counters for one branch worker."""
    if hasattr(agent, "get_branching_usage_snapshot"):
        snapshot = agent.get_branching_usage_snapshot()
        if isinstance(snapshot, dict):
            return snapshot

    usage = dict(getattr(agent, "model").get_usage() or {})
    vlm_model = getattr(agent, "vlm_model", None)
    if vlm_model:
        vlm_usage = dict(vlm_model.get_usage() or {})
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            usage[f"vlm_{key}"] = int(vlm_usage.get(key, 0) or 0)
    return usage


def _compute_branching_usage_delta(agent: Any, before: Optional[Dict[str, int]]) -> Dict[str, int]:
    """Compute token-usage delta for one branch step."""
    if hasattr(agent, "compute_branching_usage_delta"):
        usage = agent.compute_branching_usage_delta(before)
        if isinstance(usage, dict):
            return {
                "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
                "total_tokens": int(usage.get("total_tokens", 0) or 0),
            }

    before = dict(before or {})
    after = dict(getattr(agent, "model").get_usage() or {})
    run_usage = {
        "prompt_tokens": int(after.get("prompt_tokens", 0) or 0) - int(before.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(after.get("completion_tokens", 0) or 0) - int(before.get("completion_tokens", 0) or 0),
        "total_tokens": int(after.get("total_tokens", 0) or 0) - int(before.get("total_tokens", 0) or 0),
    }

    vlm_model = getattr(agent, "vlm_model", None)
    if vlm_model:
        vlm_after = dict(vlm_model.get_usage() or {})
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            run_usage[key] += int(vlm_after.get(key, 0) or 0) - int(before.get(f"vlm_{key}", 0) or 0)
    return run_usage


def _branching_step(
    agent: Any,
    *,
    messages: List[Dict[str, Any]],
    doc_id: str,
    traj_id: Optional[int] = None,
    turn: int,
    state: Optional[Dict[str, Any]],
    temperature: float,
    verbose: bool,
) -> Dict[str, Any]:
    """Advance one agent step via the public branching interface when available."""
    if hasattr(agent, "branching_step"):
        result = agent.branching_step(
            messages=messages,
            doc_id=doc_id,
            turn=turn,
            state=state,
            temperature=temperature,
            verbose=verbose,
        )
        if isinstance(result, dict):
            runtime_state = result.get("state", state or {})
            return {
                "response": result.get("response", "") or "",
                "done": bool(result.get("done")),
                "trajectory_step": result.get("trajectory_step"),
                "state": runtime_state if isinstance(runtime_state, dict) else {},
            }

    response = agent.model.generate(messages, stop=STOP_SEQUENCES, temperature=temperature)
    if not response:
        return {
            "response": "",
            "done": True,
            "trajectory_step": None,
            "state": _clone_branching_state(agent, state),
        }

    if verbose:
        normalized_response = normalize_response_tags(response)
        traj_label = "?" if traj_id is None else str(traj_id)
        print(f"\n{colorize_text('-'*60, 'g')}")
        print(colorize_text(f"TRAJECTORY {traj_label} TURN {turn + 1} MODEL OUTPUT", 'g'))
        print(f"{colorize_text('-'*60, 'g')}")
        print(colorize_text(normalized_response, 'g'))
        print(f"{colorize_text('-'*60, 'g')}")

    runtime_state = _clone_branching_state(agent, state)
    step_result = agent._process_turn_response(
        messages=messages,
        response=response,
        doc_id=doc_id,
        turn=turn,
        interaction_history=runtime_state.get("interaction_history", []),
        tool_call_history=runtime_state.get("tool_call_history", {"searches": [], "pages_viewed": []}),
        seen_passages=runtime_state.get("seen_passages", set()),
        fold_count=int(runtime_state.get("fold_count", 0) or 0),
        verbose=verbose,
    )
    runtime_state["interaction_history"] = copy.deepcopy(step_result.get("interaction_history", []))
    runtime_state["tool_call_history"] = copy.deepcopy(
        step_result.get("tool_call_history", {"searches": [], "pages_viewed": []})
    )
    runtime_state["seen_passages"] = set(step_result.get("seen_passages", set()))
    runtime_state["fold_count"] = int(step_result.get("fold_count", 0) or 0)
    return {
        "response": step_result.get("response", "") or "",
        "done": bool(step_result.get("done")),
        "trajectory_step": step_result.get("trajectory_step"),
        "state": runtime_state,
    }


def compact_anchor_state(step: Optional[Dict[str, Any]], fallback_turn: int = -1) -> Dict[str, Any]:
    """Create a compact anchor-state summary for prompts and logs."""
    if not step:
        return {
            "turn": "ROOT",
            "thought": "(root state before any action)",
            "action": None,
            "observation": "(empty)",
        }

    thought = re.sub(r"\s+", " ", str(step.get("thought") or "")).strip()
    observation = re.sub(r"\s+", " ", str(step.get("observation") or "")).strip()

    return {
        "turn": step.get("turn", fallback_turn),
        "thought": thought or "(empty)",
        "action": copy.deepcopy(step.get("action")),
        "observation": observation or "(empty)",
    }


def replay_prefix_to_anchor(
    agent: Any,
    base_messages: List[Dict[str, Any]],
    all_responses: List[str],
    trajectory: List[Dict[str, Any]],
    anchor_turn: int,
) -> Tuple[List[Dict[str, Any]], List[str], List[Dict[str, Any]]]:
    """Replay the shared prefix so branch rollouts continue from the anchor state."""
    messages = prepare_messages_for_agent(agent, base_messages)
    prefix_responses: List[str] = []
    prefix_trajectory: List[Dict[str, Any]] = []

    if anchor_turn < 0:
        return messages, prefix_responses, prefix_trajectory

    max_prefix = min(anchor_turn + 1, len(all_responses), len(trajectory))
    for turn in range(max_prefix):
        response = normalize_response_tags(all_responses[turn] or "")
        prefix_responses.append(response)
        prefix_step = copy.deepcopy(trajectory[turn])
        prefix_trajectory.append(prefix_step)

        if "</answer>" in response:
            break

        agent._preserve_previous_turn(messages, response, turn, verbose=False)
        observation = prefix_step.get("observation")
        if observation:
            append_user_text(messages, str(observation))

    return messages, prefix_responses, prefix_trajectory


def continue_from_branch(
    agent: Any,
    messages: List[Dict[str, Any]],
    doc_id: str,
    *,
    max_turns: int,
    start_turn: int,
    temperature: float,
    verbose: bool,
    prefix_responses: Optional[List[str]] = None,
    prefix_trajectory: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Continue agent rollout from a replayed anchor state."""
    messages = copy.deepcopy(messages)
    all_responses = copy.deepcopy(prefix_responses or [])
    trajectory = copy.deepcopy(prefix_trajectory or [])
    runtime_state: Dict[str, Any] = {
        "interaction_history": [],
        "tool_call_history": {"searches": [], "pages_viewed": []},
        "seen_passages": set(),
        "fold_count": 0,
    }

    usage_before = _get_branching_usage_snapshot(agent)

    for turn in range(start_turn, max_turns):
        if turn == max_turns - 1:
            _append_branching_final_turn_instruction(agent, messages, runtime_state)

        step_result = _branching_step(
            agent,
            messages=messages,
            doc_id=doc_id,
            turn=turn,
            state=runtime_state,
            temperature=temperature,
            verbose=verbose,
        )
        response = step_result.get("response", "") or ""
        if not response:
            break

        runtime_state = _clone_branching_state(agent, step_result.get("state", runtime_state))
        all_responses.append(response)

        trajectory_step = step_result.get("trajectory_step")
        if trajectory_step is not None:
            trajectory.append(trajectory_step)

        if "</answer>" in response:
            break

        if step_result.get("done"):
            break

    answer_content = ""
    if all_responses:
        answer_match = re.search(r"<answer>(.*?)</answer>", all_responses[-1], re.DOTALL)
        if answer_match:
            answer_content = f"<answer>\n{answer_match.group(1).strip()}\n</answer>"

    run_usage = _compute_branching_usage_delta(agent, usage_before)

    return {
        "response": answer_content,
        "all_responses": all_responses,
        "trajectory": trajectory,
        "num_turns": len(all_responses),
        "token_usage": run_usage,
        "branch_start_turn": start_turn,
        "shared_prefix_turns": max(0, start_turn),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# ONLINE TREE-BASED RANDOM BRANCHING
# ═══════════════════════════════════════════════════════════════════════════════


class BranchTree:
    """Manages tree-structured branching during trajectory generation.

    This class maintains a queue of active trajectories and supports
    online branching where new trajectories can be spawned from any
    active trajectory during generation.
    """

    def __init__(
        self,
        k: int,
        branch_rate: float = 0.5,
        seed: int = None,
        max_turns: int = 20,
        branch_prob_cap: float = 0.8,
    ):
        """Initialize the branch tree.

        Args:
            k: Maximum number of trajectories to generate
            branch_rate: Distance-based branching rate. Larger values make
                trajectories branch sooner after their previous split.
            seed: Random seed for reproducibility
            max_turns: Maximum turns per trajectory. Kept for API symmetry
                with rollout generation; branching probability does not depend
                on this value.
            branch_prob_cap: Upper bound applied to the distance-based
                branching probability.
        """
        self.k = k
        self.branch_rate = branch_rate
        self.seed = seed
        self.max_turns = max_turns
        self.branch_prob_cap = branch_prob_cap
        import random as _random
        self._rng = _random.Random(seed)

        self.trajectories: List[Dict[str, Any]] = []
        self.next_id = 0
        self.agent_template: Optional[Any] = None

    def add_trajectory(
        self,
        messages: List[Dict[str, Any]],
        trajectory: List[Dict[str, Any]],
        all_responses: List[str],
        parent_id: int = -1,
        parent_turn: int = -1,
        interaction_history: Optional[List[Dict[str, Any]]] = None,
        tool_call_history: Optional[Dict[str, List[Any]]] = None,
        seen_passages: Optional[set] = None,
        fold_count: int = 0,
        last_branch_turn: Optional[float] = None,
        runtime_state: Optional[Dict[str, Any]] = None,
        token_usage: Optional[Dict[str, int]] = None,
    ) -> int:
        """Add a new trajectory to the tree.

        Args:
            messages: Current message state
            trajectory: Current trajectory steps
            all_responses: All model responses so far
            parent_id: ID of parent trajectory (-1 for root/seed)
            parent_turn: Turn where branching occurred

        Returns:
            The ID of the newly added trajectory
        """
        traj_id = self.next_id
        self.next_id += 1

        if last_branch_turn is None:
            if parent_id == -1:
                # Warm-start the seed trajectory with effectively maximal
                # distance so the first branching decision begins at the cap.
                resolved_last_branch_turn = -float("inf")
            else:
                resolved_last_branch_turn = float(parent_turn)
        else:
            try:
                resolved_last_branch_turn = float(last_branch_turn)
            except (TypeError, ValueError):
                if parent_id == -1:
                    resolved_last_branch_turn = -float("inf")
                else:
                    resolved_last_branch_turn = float(parent_turn)

        self.trajectories.append({
            "id": traj_id,
            "parent_id": parent_id,
            "parent_turn": parent_turn,
            "messages": copy.deepcopy(messages),
            "trajectory": copy.deepcopy(trajectory),
            "all_responses": copy.deepcopy(all_responses),
            "active": True,
            "turn": len(trajectory),
            "interaction_history": copy.deepcopy(interaction_history or []),
            "tool_call_history": copy.deepcopy(tool_call_history or {"searches": [], "pages_viewed": []}),
            "seen_passages": set(seen_passages or set()),
            "fold_count": int(fold_count or 0),
            "last_branch_turn": resolved_last_branch_turn,
            "runtime_state": _clone_branching_state(self.agent_template, runtime_state)
            if runtime_state is not None else {
                "interaction_history": copy.deepcopy(interaction_history or []),
                "tool_call_history": copy.deepcopy(tool_call_history or {"searches": [], "pages_viewed": []}),
                "seen_passages": set(seen_passages or set()),
                "fold_count": int(fold_count or 0),
            },
            "token_usage": copy.deepcopy(token_usage or {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }),
        })

        return traj_id

    def get_active_trajectories(self) -> List[Dict[str, Any]]:
        """Get all currently active trajectories."""
        return [t for t in self.trajectories if t.get("active", True)]

    def deactivate_trajectory(self, traj_id: int):
        """Mark a trajectory as inactive."""
        for t in self.trajectories:
            if t["id"] == traj_id:
                t["active"] = False
                break

    def should_continue(self) -> bool:
        """Check if more trajectories should be generated."""
        return len(self.trajectories) < self.k

    def can_branch(self) -> bool:
        """Check if branching is still possible."""
        return len(self.trajectories) < self.k

    def branch_probability(self, current_turn: int = 0, last_branch_turn: Any = -1) -> float:
        """Compute the capped distance-based branch probability for one trajectory.

        Probability increases monotonically with the number of turns since this
        trajectory last split. Seed trajectories are warm-started with maximal
        distance, so their first branching decision begins at the cap. After a
        split, the parent and child both reset to that split turn, and the
        probability increases again as distance grows:

          distance = max(0, current_turn - last_branch_turn)
          prob = min(branch_prob_cap, 1 - exp(-branch_rate * distance))
        """
        try:
            turn = int(current_turn)
        except (TypeError, ValueError):
            turn = 0

        try:
            last_turn = float(last_branch_turn)
        except (TypeError, ValueError):
            last_turn = -1.0

        try:
            branch_rate = float(self.branch_rate)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(branch_rate) or branch_rate <= 0.0:
            return 0.0

        try:
            branch_prob_cap = float(self.branch_prob_cap)
        except (TypeError, ValueError):
            branch_prob_cap = 1.0
        if not math.isfinite(branch_prob_cap):
            branch_prob_cap = 1.0
        branch_prob_cap = min(1.0, max(0.0, branch_prob_cap))
        if branch_prob_cap <= 0.0:
            return 0.0

        distance = max(0.0, float(turn) - last_turn)
        raw_prob = 1.0 - math.exp(-branch_rate * distance)
        return min(branch_prob_cap, max(0.0, raw_prob))

    def maybe_branch(self, traj: Dict[str, Any], current_turn: int = 0) -> bool:
        """Decide whether to branch for one trajectory.

        Args:
            traj: Trajectory state dict containing its own ``last_branch_turn``
            current_turn: The current turn number

        Returns:
            True if should branch, False otherwise
        """
        remaining_slots = max(0, self.k - len(self.trajectories))
        if remaining_slots <= 0:
            return False

        adaptive_prob = self.branch_probability(
            current_turn=current_turn,
            last_branch_turn=traj.get("last_branch_turn", -1),
        )
        return self._rng.random() < adaptive_prob

    def record_branch(self, traj_id: int, turn: int) -> None:
        """Record a branch event for one trajectory.

        The split point becomes the new ``last_branch_turn`` for the parent
        branch. Children inherit the same turn when they are created.
        """
        traj = self.get_trajectory_by_id(traj_id)
        if traj is None:
            return
        traj["last_branch_turn"] = float(turn)

    def get_trajectory_by_id(self, traj_id: int) -> Optional[Dict[str, Any]]:
        """Get trajectory by ID."""
        for t in self.trajectories:
            if t["id"] == traj_id:
                return t
        return None


def _clone_model_like(model: Any) -> Any:
    """Best-effort model clone so trajectory steps can run concurrently."""
    if model is None:
        return None

    model_cls = model.__class__
    known_attrs = ("model_name", "api_key", "base_url", "max_retries", "timeout")

    try:
        signature = inspect.signature(model_cls.__init__)
        allowed = set(signature.parameters.keys())
    except (TypeError, ValueError):
        allowed = set()

    kwargs: Dict[str, Any] = {}
    for attr in known_attrs:
        if hasattr(model, attr) and (not allowed or attr in allowed):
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


def _clone_agent_like(agent: Any) -> Any:
    """Create an independent agent copy for one parallel tree step."""
    if hasattr(agent, "clone_for_branching"):
        try:
            cloned = agent.clone_for_branching()
            if cloned is not None:
                return cloned
        except Exception:
            pass

    agent_cls = agent.__class__

    try:
        signature = inspect.signature(agent_cls.__init__)
        allowed = set(signature.parameters.keys())
    except (TypeError, ValueError):
        allowed = set()

    kwargs: Dict[str, Any] = {}
    if not allowed or "model" in allowed:
        kwargs["model"] = _clone_model_like(getattr(agent, "model", None))
    if hasattr(agent, "content_base_dir") and (not allowed or "content_base_dir" in allowed):
        kwargs["content_base_dir"] = getattr(agent, "content_base_dir")
    if hasattr(agent, "system_prompt_ext") and (not allowed or "system_prompt_ext" in allowed):
        kwargs["system_prompt_ext"] = getattr(agent, "system_prompt_ext")
    if hasattr(agent, "vlm_model") and (not allowed or "vlm_model" in allowed):
        kwargs["vlm_model"] = _clone_model_like(getattr(agent, "vlm_model", None))

    try:
        return agent_cls(**kwargs)
    except TypeError:
        simplified_kwargs = {k: v for k, v in kwargs.items() if k in {"model", "content_base_dir", "vlm_model"}}
        try:
            return agent_cls(**simplified_kwargs)
        except TypeError:
            return agent


def _advance_tree_trajectory_step(
    agent_template: Any,
    traj: Dict[str, Any],
    sample_pmid: str,
    *,
    max_turns: int,
    temperature: float,
    verbose: bool,
) -> Dict[str, Any]:
    """Advance one trajectory by exactly one step."""
    agent = _clone_agent_like(agent_template)
    traj_state = {
        key: copy.deepcopy(value)
        for key, value in traj.items()
        if key != "runtime_state"
    }
    current_turn = traj_state.get("turn", 0)
    runtime_state = _clone_branching_state(agent, traj.get("runtime_state", {}))
    traj_state["runtime_state"] = runtime_state

    if current_turn >= max_turns:
        traj_state["active"] = False
        return {
            "traj_id": traj_state["id"],
            "state": traj_state,
            "branch_candidate": False,
        }

    if traj_state["all_responses"] and "</answer>" in traj_state["all_responses"][-1]:
        traj_state["active"] = False
        return {
            "traj_id": traj_state["id"],
            "state": traj_state,
            "branch_candidate": False,
        }

    if current_turn == max_turns - 1:
        _append_branching_final_turn_instruction(agent, traj_state["messages"], runtime_state)

    usage_before = _get_branching_usage_snapshot(agent)

    try:
        step_result = _branching_step(
            agent,
            messages=traj_state["messages"],
            doc_id=sample_pmid,
            traj_id=traj_state.get("id"),
            turn=current_turn,
            state=runtime_state,
            temperature=temperature,
            verbose=verbose,
        )
    except Exception as e:
        return {
            "traj_id": traj_state["id"],
            "state": traj_state,
            "branch_candidate": False,
            "error": str(e),
        }

    usage_delta = _compute_branching_usage_delta(agent, usage_before)
    token_usage = dict(traj_state.get("token_usage", {}) or {})
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        token_usage[key] = int(token_usage.get(key, 0) or 0) + int(usage_delta.get(key, 0) or 0)
    traj_state["token_usage"] = token_usage

    response = step_result.get("response", "") or ""
    if not response:
        traj_state["active"] = False
        return {
            "traj_id": traj_state["id"],
            "state": traj_state,
            "branch_candidate": False,
        }

    traj_state["all_responses"].append(response)
    updated_runtime_state = step_result.get("state", runtime_state)
    traj_state["runtime_state"] = _clone_branching_state(agent, updated_runtime_state)
    traj_state["interaction_history"] = copy.deepcopy(updated_runtime_state.get("interaction_history", []))
    traj_state["tool_call_history"] = copy.deepcopy(
        updated_runtime_state.get("tool_call_history", {"searches": [], "pages_viewed": []})
    )
    traj_state["seen_passages"] = set(updated_runtime_state.get("seen_passages", set()))
    traj_state["fold_count"] = int(updated_runtime_state.get("fold_count", 0) or 0)

    trajectory_step = step_result.get("trajectory_step")
    if trajectory_step is not None:
        traj_state["trajectory"].append(trajectory_step)

    if "</answer>" in response:
        traj_state["turn"] = current_turn + 1
        traj_state["active"] = False
        return {
            "traj_id": traj_state["id"],
            "state": traj_state,
            "branch_candidate": False,
        }
    traj_state["turn"] = current_turn + 1
    traj_state["active"] = not bool(step_result.get("done"))

    return {
        "traj_id": traj_state["id"],
        "state": traj_state,
        "branch_candidate": not bool(step_result.get("done")),
        "branch_turn": current_turn,
    }


def run_tree_branching(
    agent,
    base_messages: List[Dict[str, Any]],
    sample_pmid: str,
    k: int,
    branch_rate: float = 0.5,
    branch_prob_cap: float = 0.8,
    max_turns: int = 20,
    temperature: float = 0.5,
    seed_temperature: Optional[float] = None,
    branch_temperature: Optional[float] = None,
    verbose: bool = False,
    seed: int = None,
) -> List[Dict[str, Any]]:
    """Generate trajectories using online tree-based random branching.

    This function generates trajectories where:
    1. A seed trajectory starts first
    2. After each step, distance-based branching may spawn one new child
    3. Branches can also branch further (tree structure)
    4. Once K total trajectories exist, branching stops
    5. All existing trajectories continue until they terminate or max_turns is reached

    Args:
        agent: The agent instance to use for generation
        base_messages: Initial message prompt
        sample_pmid: Document ID for the sample
        k: Maximum number of trajectories to generate
        branch_rate: Distance-based branching rate. Larger values make
            trajectories branch sooner after their previous split.
        branch_prob_cap: Upper bound applied to the distance-based branching
            probability.
        max_turns: Maximum turns per trajectory
        temperature: Legacy fallback generation temperature used when
            seed_temperature and branch_temperature are not provided.
        seed_temperature: Temperature for the root seed trajectory.
        branch_temperature: Temperature for all spawned branch trajectories.
        verbose: Whether to print verbose output
        seed: Random seed for reproducibility

    Returns:
        List of trajectory dictionaries with metadata
    """
    branch_tree = BranchTree(
        k=k,
        branch_rate=branch_rate,
        seed=seed,
        max_turns=max_turns,
        branch_prob_cap=branch_prob_cap,
    )
    branch_tree.agent_template = agent
    resolved_seed_temperature = float(
        temperature if seed_temperature is None else seed_temperature
    )
    resolved_branch_temperature = float(
        temperature if branch_temperature is None else branch_temperature
    )

    # Initialize with seed trajectory
    initial_messages, initial_runtime_state = _prepare_branching_context(
        agent,
        copy.deepcopy(base_messages),
    )
    branch_tree.add_trajectory(
        messages=initial_messages,
        trajectory=[],
        all_responses=[],
        parent_id=-1,
        parent_turn=-1,
        interaction_history=[],
        tool_call_history={"searches": [], "pages_viewed": []},
        seen_passages=set(),
        fold_count=0,
        runtime_state=initial_runtime_state,
        token_usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
    )

    while True:
        active_trajectories = branch_tree.get_active_trajectories()

        if not active_trajectories:
            break

        # Process one step for each active trajectory in parallel so sibling
        # branches truly advance concurrently at the same depth.
        step_results: Dict[int, Dict[str, Any]] = {}
        max_workers = min(len(active_trajectories), 16)
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = {
                ex.submit(
                    _advance_tree_trajectory_step,
                    agent,
                    traj,
                    sample_pmid,
                    max_turns=max_turns,
                    temperature=(
                        resolved_seed_temperature
                        if int(traj.get("parent_id", -1)) == -1
                        else resolved_branch_temperature
                    ),
                    verbose=verbose,
                ): traj["id"]
                for traj in active_trajectories
            }
            for future in as_completed(futures):
                traj_id = futures[future]
                try:
                    step_results[traj_id] = future.result()
                except Exception as e:
                    step_results[traj_id] = {
                        "traj_id": traj_id,
                        "error": str(e),
                    }

        for traj in active_trajectories:
            result = step_results.get(traj["id"], {})
            error = result.get("error")
            if error:
                if verbose:
                    print(f"    Generation error: {error}")
                branch_tree.deactivate_trajectory(traj["id"])
                continue

            updated_state = result.get("state")
            if not isinstance(updated_state, dict):
                branch_tree.deactivate_trajectory(traj["id"])
                continue

            traj.update(updated_state)
            if not traj.get("active", True):
                branch_tree.deactivate_trajectory(traj["id"])
                continue

            branch_turn = result.get("branch_turn", traj.get("turn", 0) - 1)
            if (
                branch_tree.can_branch()
                and result.get("branch_candidate")
                and branch_tree.maybe_branch(traj=traj, current_turn=branch_turn)
            ):
                child_id = branch_tree.add_trajectory(
                    messages=traj["messages"],
                    trajectory=traj["trajectory"],
                    all_responses=traj["all_responses"],
                    parent_id=traj["id"],
                    parent_turn=branch_turn,
                    interaction_history=traj.get("interaction_history", []),
                    tool_call_history=traj.get("tool_call_history", {"searches": [], "pages_viewed": []}),
                    seen_passages=traj.get("seen_passages", set()),
                    fold_count=traj.get("fold_count", 0),
                    last_branch_turn=branch_turn,
                    runtime_state=_clone_branching_state(agent, traj.get("runtime_state", {})),
                    token_usage=traj.get("token_usage", {}),
                )
                branch_tree.record_branch(traj["id"], branch_turn)
                branch_tree.record_branch(child_id, branch_turn)

        # Check if all trajectories are done
        active = branch_tree.get_active_trajectories()
        if not active:
            break

    # Build result list with metadata
    results = []
    for traj in branch_tree.trajectories:
        # Extract answer
        answer_content = ""
        if traj["all_responses"]:
            answer_match = re.search(
                r"<answer>(.*?)</answer>",
                traj["all_responses"][-1],
                re.DOTALL,
            )
            if answer_match:
                answer_content = f"<answer>\n{answer_match.group(1).strip()}\n</answer>"

        result_payload = {
            "candidate_id": traj["id"],
            "response": answer_content,
            "all_responses": traj["all_responses"],
            "trajectory": traj["trajectory"],
            "num_turns": len(traj["all_responses"]),
            "token_usage": copy.deepcopy(traj.get("token_usage", {})),
            "parent_id": traj["parent_id"],
            "parent_turn": traj["parent_turn"],
            "is_seed": traj["parent_id"] == -1,
        }
        if hasattr(agent, "augment_branching_result"):
            extra = agent.augment_branching_result(
                result_payload,
                state=traj.get("runtime_state", {}),
            )
            if isinstance(extra, dict):
                result_payload.update(extra)

        results.append(result_payload)

    return results
