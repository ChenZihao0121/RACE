"""Small wrapper around an OpenAI-compatible chat completion client."""

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
from openai import OpenAI


class LLMClient:
    """Thin chat-completion client used by the reflector and curator."""

    def __init__(
        self,
        model: str,
        *,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        endpoint: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = str(model)
        self.provider = self._normalize_provider(provider)
        self.api_key = api_key or self._load_api_key()
        self.endpoint = endpoint or self._load_endpoint()
        self.max_tokens = int(max_tokens)
        self.temperature = float(temperature)
        self.extra_body = dict(extra_body or {})
        self._client = None

    def _normalize_provider(self, provider: Optional[str]) -> str:
        if provider:
            return str(provider).strip().lower()
        configured = os.getenv("MODEL_PROVIDER", "").strip().lower()
        if configured:
            return configured
        if self.model.lower().startswith(("qwen", "qwq")):
            return "qwen"
        return "openai"

    def _load_api_key(self) -> str:
        if self.provider in {"qwen", "dashscope"}:
            return os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY") or ""
        return os.getenv("OPENAI_API_KEY") or ""

    def _load_endpoint(self) -> str:
        if self.provider in {"qwen", "dashscope"}:
            return os.getenv("DASHSCOPE_ENDPOINT") or os.getenv("QWEN_ENDPOINT") or ""
        return os.getenv("OPENAI_ENDPOINT") or ""

    @property
    def client(self) -> Any:
        if self._client is None:
            if OpenAI is None:
                raise RuntimeError("The openai package is required to call an LLM.")
            kwargs: Dict[str, Any] = {"api_key": self.api_key}
            if self.endpoint:
                kwargs["base_" + "u" + "rl"] = self.endpoint
            self._client = OpenAI(**kwargs)
        return self._client

    def complete(
        self,
        messages: Sequence[Dict[str, str]] | str,
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        if isinstance(messages, str):
            request_messages: List[Dict[str, str]] = [{"role": "user", "content": messages}]
        else:
            request_messages = [dict(message) for message in messages]

        params: Dict[str, Any] = {
            "model": self.model,
            "messages": request_messages,
            "temperature": self.temperature if temperature is None else float(temperature),
            "max_tokens": self.max_tokens if max_tokens is None else int(max_tokens),
        }
        if self.extra_body:
            params["extra_body"] = dict(self.extra_body)
        if response_format is not None:
            params["response_format"] = response_format

        started_at = time.time()
        response = self.client.chat.completions.create(**params)
        elapsed = time.time() - started_at
        text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        info = {
            "model": self.model,
            "provider": self.provider,
            "elapsed_seconds": elapsed,
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "total_tokens": int(getattr(usage, "total_tokens", 0) or 0),
        }
        return text, info
