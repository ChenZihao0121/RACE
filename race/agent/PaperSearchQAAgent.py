import copy
import json
import os
import re
from typing import Any, Dict, List, Optional

import requests

from .CurationAgent import (
    CurationAgent,
    append_tool_call_error_message,
    build_tool_call_error_message,
    colorize_text,
    extract_tags,
    normalize_response_tags,
    parse_search_query,
    parse_tool_call_payload,
    validate_tool_call_arguments,
)


DEFAULT_SEARCH_URL = "http://127.0.0.1:8000/retrieve"
DEFAULT_SEARCH_TOPK = 3
STOP_SEQUENCES = ["</search>", "</tool_call>", "</answer>"]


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


def create_papersearchqa_tool_system_prompt() -> str:
    return """You are an intelligent biomedical literature QA agent.

You must reason inside <think> and </think>.
If you need outside knowledge, call the literature search tool in either of these formats:
1. SearchR1 style: <search>query</search>
2. JSON tool-call fallback: <tool_call>{"name":"search","parameters":{"query":["term1","term2"]}}</tool_call>

The search result will be returned inside <information> and </information>.
You can search multiple times. When you have enough evidence, provide only the short final answer span inside <answer> and </answer>.
Do not use get_page. Do not include explanations inside <answer>.
"""


class PaperSearchQAAgent(CurationAgent):
    """SearchR1-style literature QA agent backed by the official retrieval server."""

    def __init__(
        self,
        model,
        content_base_dir: str = "./GDVbench/documents/content",
        system_prompt_ext: Optional[str] = None,
        vlm_model=None,
        search_url: Optional[str] = None,
        search_topk: Optional[int] = None,
    ):
        super().__init__(
            model=model,
            content_base_dir=content_base_dir,
            system_prompt_ext=system_prompt_ext,
            vlm_model=vlm_model,
        )
        env_topk = os.getenv("PAPERSEARCHQA_SEARCH_TOPK", "").strip()
        try:
            resolved_topk = int(search_topk if search_topk is not None else (env_topk or DEFAULT_SEARCH_TOPK))
        except (TypeError, ValueError):
            resolved_topk = DEFAULT_SEARCH_TOPK

        self.search_url = str(
            search_url
            or os.getenv("PAPERSEARCHQA_SEARCH_URL", "").strip()
            or DEFAULT_SEARCH_URL
        )
        self.search_topk = max(1, resolved_topk)
        self.system_prompt_ext = system_prompt_ext or create_papersearchqa_tool_system_prompt()

    def clone_for_branching(self):
        return self.__class__(
            model=_clone_model_like(getattr(self, "model", None)),
            content_base_dir=getattr(self, "content_base_dir", "./GDVbench/documents/content"),
            system_prompt_ext=getattr(self, "system_prompt_ext", None),
            vlm_model=_clone_model_like(getattr(self, "vlm_model", None)),
            search_url=getattr(self, "search_url", DEFAULT_SEARCH_URL),
            search_topk=getattr(self, "search_topk", DEFAULT_SEARCH_TOPK),
        )

    def _append_final_turn_instruction(self, messages: List[Dict]) -> None:
        for msg in messages:
            if msg["role"] != "user":
                continue
            if isinstance(msg["content"], str):
                msg["content"] = [{"type": "text", "text": msg["content"]}]
            if not isinstance(msg.get("content"), list):
                msg["content"] = [{"type": "text", "text": str(msg.get("content", ""))}]
            msg["content"].append(
                {
                    "type": "text",
                    "text": (
                        "## Final Turn\n"
                        "You must provide the final answer now inside <answer> and </answer> "
                        "without any further <search> or <tool_call>.\n"
                    ),
                }
            )
            break

    def _preserve_previous_turn(
        self,
        messages: List[Dict],
        last_response: str,
        turn: int,
        verbose: bool = False,
    ):
        preserved_parts = []

        think_str = extract_tags(last_response, "think") or extract_tags(last_response, "reason")
        if think_str:
            preserved_parts.append(f"<think>\n{think_str}\n</think>")

        search_query = extract_tags(last_response, "search")
        if search_query:
            preserved_parts.append(f"<search>\n{search_query}\n</search>")

        tool_call_str = extract_tags(last_response, "tool_call")
        if tool_call_str:
            preserved_parts.append(f"<tool_call>\n{tool_call_str}\n</tool_call>")

        if not preserved_parts:
            return

        preserved_parts.insert(0, f"[Turn {turn}]")
        preserved_content = "\n".join(preserved_parts)

        for msg in messages:
            if msg["role"] != "user":
                continue
            if isinstance(msg["content"], str):
                msg["content"] = [{"type": "text", "text": msg["content"]}]
            if not isinstance(msg.get("content"), list):
                msg["content"] = [{"type": "text", "text": str(msg.get("content", ""))}]
            msg["content"].append({"type": "text", "text": f"\n{preserved_content}\n"})
            break

    def _append_information_to_messages(self, messages: List[Dict], info_text: str) -> None:
        payload = info_text.strip()
        if not payload.startswith("<information>"):
            payload = f"<information>\n{payload}\n</information>"

        for msg in messages:
            if msg["role"] != "user":
                continue
            if isinstance(msg["content"], str):
                msg["content"] = [{"type": "text", "text": msg["content"]}]
            if not isinstance(msg.get("content"), list):
                msg["content"] = [{"type": "text", "text": str(msg.get("content", ""))}]
            msg["content"].append({"type": "text", "text": f"\n{payload}\n"})
            break

    def _execute_search(self, query: str) -> str:
        payload = {
            "queries": [query],
            "topk": self.search_topk,
            "return_scores": True,
        }
        try:
            response = requests.post(self.search_url, json=payload, timeout=20)
            response.raise_for_status()
            response_data = response.json()
        except requests.exceptions.RequestException as exc:
            return (
                "<information>\n"
                f"Search request failed: {str(exc).strip() or 'unknown error'}\n"
                "</information>"
            )
        except Exception as exc:
            return (
                "<information>\n"
                f"Unexpected retrieval error: {str(exc).strip() or 'unknown error'}\n"
                "</information>"
            )

        results = response_data.get("result", [])
        if results and isinstance(results[0], list):
            retrieval_result = results[0]
        else:
            retrieval_result = results

        if not retrieval_result:
            return f"<information>\nNo results found for query: {query}\n</information>"

        lines: List[str] = []
        for idx, doc_item in enumerate(retrieval_result, start=1):
            document = doc_item.get("document", {}) if isinstance(doc_item, dict) else {}
            contents = str(document.get("contents", "") or "").strip()
            if not contents:
                continue
            parts = contents.split("\n")
            title = parts[0].strip().strip('"')
            text = "\n".join(parts[1:]).strip()
            line = f"Doc {idx}(Title: {title})"
            if text:
                line = f"{line} {text}"
            lines.append(line)

        if not lines:
            return f"<information>\nNo readable results found for query: {query}\n</information>"
        return "<information>\n" + "\n".join(lines) + "\n</information>"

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
        runtime_state = self.clone_branching_state(state)
        response = self.model.generate(
            messages,
            stop=STOP_SEQUENCES,
            temperature=temperature,
        )
        if not response:
            return {
                "response": "",
                "done": True,
                "trajectory_step": None,
                "state": runtime_state,
            }

        step_result = self._process_turn_response(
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
        if "<search>" in response and "</search>" not in response:
            response = response + "</search>"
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

        action_name = None
        action_params: Dict[str, Any] = {}
        search_query = ""
        continue_generation = False

        search_payload = parse_search_query(response)
        if search_payload:
            search_query = str(search_payload[0] or "").strip()
            action_name = "search"
            action_params = {"query": search_query}
            continue_generation = True
        else:
            tool_call_str = extract_tags(response, "tool_call")
            if tool_call_str:
                tool_name, tool_args, tool_error = parse_tool_call_payload(tool_call_str)
                if tool_error is None:
                    tool_args, tool_error = validate_tool_call_arguments(tool_name, tool_args)
                if tool_error is not None:
                    append_tool_call_error_message(messages, tool_error)
                    continue_generation = True
                    if verbose:
                        print(colorize_text(f"Tool call rejected: {tool_error}", "r"))
                elif tool_name == "search":
                    raw_query = tool_args.get("query", [])
                    if isinstance(raw_query, list):
                        search_query = " ".join(str(item).strip() for item in raw_query if str(item).strip())
                    else:
                        search_query = str(raw_query or "").strip()
                    action_name = "search"
                    action_params = {"query": search_query}
                    continue_generation = True
                elif tool_name:
                    error_message = build_tool_call_error_message(
                        f"Unsupported tool `{tool_name}`. Only `search` is available for PaperSearchQA."
                    )
                    self._append_raw_user_text(messages, error_message)
                    continue_generation = True
                    if verbose:
                        print(colorize_text(f"Unsupported tool: {tool_name}", "r"))

        if interaction_history:
            interaction_history[-1]["tool_name"] = action_name
            interaction_history[-1]["tool_args"] = action_params

        user_msg = next((m for m in messages if m["role"] == "user"), None)
        content_before = len(user_msg["content"]) if user_msg and isinstance(user_msg.get("content"), list) else 0

        if action_name == "search" and search_query:
            if search_query not in tool_call_history["searches"]:
                tool_call_history["searches"].append(search_query)
            info_text = self._execute_search(search_query)
            self._append_information_to_messages(messages, info_text)
            if verbose:
                print(colorize_text(f"Search query: {search_query}", "y"))
                print(colorize_text(info_text, "c"))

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
            "done": not continue_generation,
            "trajectory_step": {
                "turn": turn,
                "thought": reason_text,
                "action": {"name": action_name, "parameters": action_params} if action_name else None,
                "observation": observation_text,
            },
            "interaction_history": interaction_history,
            "tool_call_history": tool_call_history,
            "seen_passages": seen_passages,
            "fold_count": fold_count,
        }

    def _append_raw_user_text(self, messages: List[Dict], text: str) -> None:
        for msg in messages:
            if msg["role"] != "user":
                continue
            if isinstance(msg["content"], str):
                msg["content"] = [{"type": "text", "text": msg["content"]}]
            if not isinstance(msg.get("content"), list):
                msg["content"] = [{"type": "text", "text": str(msg.get("content", ""))}]
            msg["content"].append({"type": "text", "text": f"\n{text.strip()}\n"})
            break

    def _run_with_tool(
        self,
        messages: List[Dict],
        doc_id: str,
        max_turns: int = 20,
        verbose: bool = True,
        temperature: float = 0.0,
    ) -> Dict:
        messages = copy.deepcopy(messages)

        system_found = False
        for msg in messages:
            if msg["role"] == "system":
                msg["content"] = msg["content"] + self.system_prompt_ext
                system_found = True
                break
        if not system_found:
            messages.insert(0, {"role": "system", "content": self.system_prompt_ext})

        seen_passages = set()
        all_responses: List[str] = []
        trajectory: List[Dict[str, Any]] = []
        interaction_history: List[Dict[str, Any]] = []
        fold_count = 0

        usage_before = self.model.get_usage()
        vlm_usage_before = self.vlm_model.get_usage() if self.vlm_model else None
        tool_call_history = {"searches": [], "pages_viewed": []}

        for turn in range(max_turns):
            if verbose:
                print(f"\n{colorize_text(f'Turn {turn + 1}/{max_turns}', 'y')}")

            if turn == max_turns - 1:
                if verbose:
                    print(colorize_text("Max turns reached.", "r"))
                self._append_final_turn_instruction(messages)

            response = self.model.generate(messages, stop=STOP_SEQUENCES, temperature=temperature)
            if not response:
                if verbose:
                    print(colorize_text("Model returned None", "r"))
                break

            response = normalize_response_tags(response)
            if verbose:
                print(f"\n{colorize_text('-'*60, 'g')}")
                print(colorize_text("MODEL OUTPUT", "g"))
                print(f"{colorize_text('-'*60, 'g')}")
                print(colorize_text(response, "g"))
                print(f"{colorize_text('-'*60, 'g')}")

            step_result = self._process_turn_response(
                messages=messages,
                response=response,
                doc_id=doc_id,
                turn=turn,
                interaction_history=interaction_history,
                tool_call_history=tool_call_history,
                seen_passages=seen_passages,
                fold_count=fold_count,
                verbose=verbose,
            )
            interaction_history = step_result["interaction_history"]
            tool_call_history = step_result["tool_call_history"]
            seen_passages = step_result["seen_passages"]
            fold_count = step_result["fold_count"]
            all_responses.append(step_result["response"])

            trajectory_step = step_result.get("trajectory_step")
            if trajectory_step is not None:
                trajectory.append(trajectory_step)

            if "</answer>" in response:
                if verbose:
                    print(colorize_text("</answer> detected - completing", "y"))
                break

            if step_result.get("done"):
                break

        answer_content = ""
        if all_responses:
            response = all_responses[-1]
            answer_match = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
            if answer_match:
                answer_content = f"<answer>\n{answer_match.group(1).strip()}\n</answer>"

        if verbose:
            print(f"\n{colorize_text('='*80, 'y')}")
            print(colorize_text("Agent interaction completed", "y"))
            print(colorize_text(f"Total responses: {len(all_responses)}", "y"))
            print(f"{colorize_text('='*80, 'y')}")

        usage_after = self.model.get_usage()
        run_usage = {
            "prompt_tokens": usage_after["prompt_tokens"] - usage_before["prompt_tokens"],
            "completion_tokens": usage_after["completion_tokens"] - usage_before["completion_tokens"],
            "total_tokens": usage_after["total_tokens"] - usage_before["total_tokens"],
        }
        if self.vlm_model and vlm_usage_before is not None:
            vlm_usage_after = self.vlm_model.get_usage()
            for key in run_usage:
                run_usage[key] += vlm_usage_after[key] - vlm_usage_before[key]

        if verbose and run_usage["total_tokens"] > 0:
            print(
                colorize_text(
                    "Token usage: "
                    f"prompt={run_usage['prompt_tokens']}, "
                    f"completion={run_usage['completion_tokens']}, "
                    f"total={run_usage['total_tokens']}",
                    "c",
                )
            )

        return {
            "response": answer_content,
            "all_responses": all_responses,
            "trajectory": trajectory,
            "num_turns": len(all_responses),
            "token_usage": run_usage,
        }
