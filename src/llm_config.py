"""Shared LLM provider settings for ADK agents and MCP subprocesses."""

from __future__ import annotations

import os

_DEFAULT_MODELS = {
    "anthropic": "claude-haiku-4-5",
    "openai": "gpt-4o-mini",
}

_MCP_LLM_ENV_KEYS = (
    "LLM_PROVIDER",
    "LLM_API_BASE",
    "WIKI_AGENT_MODEL",
    "WEB_SEARCH_MODEL",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "BOT_RESPONSE_LANGUAGE",
    "LLM_NUM_RETRIES",
)

# How many times litellm/openai should retry a request that failed with a
# transient error (429 rate limits, 5xx, timeouts) before giving up. This is
# passed straight through to the underlying OpenAI/Anthropic SDK client,
# which already backs off with jitter and honors the API's `Retry-After`
# header - so bumping this is enough to ride out short TPM-limit spikes
# without any custom retry loop.
_DEFAULT_NUM_RETRIES = 6


def llm_provider() -> str:
    """Return ``anthropic`` or ``openai`` (explicit LLM_PROVIDER wins)."""
    explicit = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if explicit in _DEFAULT_MODELS:
        return explicit

    has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
    has_openai = bool(os.environ.get("OPENAI_API_KEY", "").strip())
    if has_openai and not has_anthropic:
        return "openai"
    return "anthropic"


def llm_api_base() -> str | None:
    base = os.environ.get("LLM_API_BASE", "").strip()
    return base or None


def _resolve_model_id(env_var: str, *, provider: str | None = None) -> str:
    raw = os.environ.get(env_var, "").strip()
    if raw:
        if "/" in raw:
            return raw
        return raw
    return _DEFAULT_MODELS[provider or llm_provider()]


def litellm_model() -> str:
    """LiteLLM model string for wiki agents."""
    model_id = _resolve_model_id("WIKI_AGENT_MODEL")
    if "/" in model_id:
        return model_id
    return f"{llm_provider()}/{model_id}"


def web_search_litellm_model() -> str:
    """LiteLLM model string for the web-search MCP server."""
    provider = llm_provider()
    model_id = _resolve_model_id("WEB_SEARCH_MODEL", provider=provider)
    if "/" in model_id:
        return model_id
    return f"{provider}/{model_id}"


def llm_num_retries() -> int:
    raw = os.environ.get("LLM_NUM_RETRIES", "").strip()
    if not raw:
        return _DEFAULT_NUM_RETRIES
    try:
        return max(0, int(raw))
    except ValueError:
        return _DEFAULT_NUM_RETRIES


def litellm_completion_kwargs() -> dict[str, object]:
    kwargs: dict[str, object] = {"num_retries": llm_num_retries()}
    if base := llm_api_base():
        kwargs["api_base"] = base
    return kwargs


def require_llm_api_key() -> None:
    provider = llm_provider()
    key_name = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
    if not os.environ.get(key_name, "").strip():
        raise RuntimeError(
            f"{key_name} is not set (check your .env; LLM_PROVIDER={provider})"
        )


def copy_llm_env(env: dict[str, str]) -> dict[str, str]:
    """Merge LLM-related env vars into *env* for MCP stdio subprocesses."""
    for key in _MCP_LLM_ENV_KEYS:
        value = os.environ.get(key, "")
        if value.strip():
            env[key] = value
    return env
