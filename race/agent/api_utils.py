from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


DEEPSEEK_API_BASE_URL = "https://api.deepseek.com"
DASHSCOPE_COMPAT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


@dataclass(frozen=True)
class ResolvedAPIConfig:
    provider: str
    api_key: Optional[str]
    base_url: Optional[str]
    request_model_name: str
    extra_body: Dict[str, Any] = field(default_factory=dict)


def detect_provider(model_name: str) -> str:
    """Infer the API provider from the configured model name."""
    model_lower = str(model_name or "").lower()
    if "gpt" in model_lower or "o1" in model_lower:
        return "openai"
    if "claude" in model_lower:
        return "anthropic"
    if "gemini" in model_lower:
        return "google"
    # DashScope's OpenAI-compatible endpoint serves both Qwen models and
    # selected third-party model families such as Llama.
    if "qwen" in model_lower or "llama" in model_lower:
        return "qwen"
    if "deepseek" in model_lower:
        return "deepseek"
    return "openai"


def resolve_api_config(
    model_name: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> ResolvedAPIConfig:
    """Resolve API credentials, endpoint, model aliasing, and request extras."""
    provider = detect_provider(model_name)

    if provider == "deepseek":
        return _resolve_deepseek_config(model_name=model_name, api_key=api_key, base_url=base_url)
    if provider == "qwen":
        return ResolvedAPIConfig(
            provider=provider,
            api_key=api_key or os.getenv("DASHSCOPE_API_KEY"),
            base_url=base_url or os.getenv("DASHSCOPE_BASE_URL") or DASHSCOPE_COMPAT_BASE_URL,
            request_model_name=model_name,
        )
    if provider == "openai":
        return ResolvedAPIConfig(
            provider=provider,
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url,
            request_model_name=model_name,
        )
    if provider == "anthropic":
        return ResolvedAPIConfig(
            provider=provider,
            api_key=api_key or os.getenv("ANTHROPIC_API_KEY"),
            base_url=base_url,
            request_model_name=model_name,
        )
    if provider == "google":
        return ResolvedAPIConfig(
            provider=provider,
            api_key=api_key or os.getenv("GOOGLE_API_KEY"),
            base_url=base_url,
            request_model_name=model_name,
        )
    return ResolvedAPIConfig(
        provider=provider,
        api_key=api_key,
        base_url=base_url,
        request_model_name=model_name,
    )


def _resolve_deepseek_config(
    model_name: str,
    api_key: Optional[str],
    base_url: Optional[str],
) -> ResolvedAPIConfig:
    route = _resolve_deepseek_route(model_name=model_name, api_key=api_key, base_url=base_url)
    if route == "dashscope":
        request_model_name = _resolve_dashscope_deepseek_model_name(model_name)
        extra_body = _resolve_dashscope_deepseek_extra_body(model_name)
        return ResolvedAPIConfig(
            provider="deepseek",
            api_key=api_key or os.getenv("DASHSCOPE_API_KEY"),
            base_url=base_url or os.getenv("DASHSCOPE_BASE_URL") or DASHSCOPE_COMPAT_BASE_URL,
            request_model_name=request_model_name,
            extra_body=extra_body,
        )

    return ResolvedAPIConfig(
        provider="deepseek",
        api_key=api_key or os.getenv("DEEPSEEK_API_KEY"),
        base_url=base_url or os.getenv("DEEPSEEK_BASE_URL") or DEEPSEEK_API_BASE_URL,
        request_model_name=model_name,
    )


def _resolve_deepseek_route(model_name: str, api_key: Optional[str], base_url: Optional[str]) -> str:
    explicit = (
        os.getenv("DEEPSEEK_API_PLATFORM")
        or os.getenv("DEEPSEEK_API_PROVIDER")
        or ""
    ).strip().lower()
    if explicit in {"dashscope", "qwen", "bailian"}:
        return "dashscope"
    if explicit in {"deepseek", "official"}:
        return "deepseek"

    base_url_lower = str(base_url or "").strip().lower()
    if "dashscope" in base_url_lower or "aliyuncs.com" in base_url_lower:
        return "dashscope"
    if "deepseek.com" in base_url_lower:
        return "deepseek"

    normalized_model = str(model_name or "").strip().lower()
    if normalized_model in {"deepseek-v3.2"}:
        return "dashscope"

    if api_key or os.getenv("DEEPSEEK_API_KEY"):
        return "deepseek"
    if os.getenv("DASHSCOPE_API_KEY"):
        return "dashscope"
    return "deepseek"


def _resolve_dashscope_deepseek_model_name(model_name: str) -> str:
    override = os.getenv("DEEPSEEK_COMPAT_MODEL") or os.getenv("DEEPSEEK_DASHSCOPE_MODEL")
    if override:
        return override

    normalized = str(model_name or "").strip().lower()
    if normalized in {"deepseek-chat", "deepseek-reasoner"}:
        return "deepseek-v3.2"
    return model_name


def _resolve_dashscope_deepseek_extra_body(model_name: str) -> Dict[str, Any]:
    normalized = str(model_name or "").strip().lower()
    if normalized in {"deepseek-chat", "deepseek-v3.2"}:
        return {"enable_thinking": False}
    if normalized == "deepseek-reasoner":
        return {"enable_thinking": True}
    return {}
