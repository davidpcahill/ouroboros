"""LLM providers and a per-role provider pool."""

from __future__ import annotations

import threading

from ouroboros.config import LLMConfig
from ouroboros.llm.base import (
    FatalProviderError,
    LLMResponse,
    Provider,
    ProviderError,
    ToolCall,
    ToolSpec,
    Usage,
    WebOptions,
)

__all__ = [
    "FatalProviderError",
    "LLMResponse",
    "Provider",
    "ProviderError",
    "ProviderPool",
    "ToolCall",
    "ToolSpec",
    "Usage",
    "WebOptions",
    "make_provider",
]


def make_provider(cfg: LLMConfig, provider: str | None = None, model: str | None = None) -> Provider:
    provider = provider or cfg.provider
    model = model or cfg.model
    if provider == "anthropic":
        from ouroboros.llm.anthropic_provider import AnthropicProvider

        return AnthropicProvider(
            model,
            max_tokens=cfg.max_tokens,
            thinking=cfg.thinking,
            refusal_fallback=cfg.refusal_fallback,
            timeout_s=cfg.timeout_s,
            max_retries=cfg.max_retries,
        )
    if provider == "openai":
        from ouroboros.llm.openai_provider import OpenAIProvider

        return OpenAIProvider(
            model,
            max_tokens=min(cfg.max_tokens, 32000),
            base_url=cfg.base_url,
            api_key_env=cfg.api_key_env,
            timeout_s=cfg.timeout_s,
            max_retries=cfg.max_retries,
        )
    if provider == "claude-cli":
        from ouroboros.llm.claude_cli_provider import ClaudeCLIProvider

        return ClaudeCLIProvider(
            model,
            executable=cfg.cli_path,
            timeout_s=cfg.timeout_s,
            max_retries=cfg.max_retries,
            max_concurrent=cfg.cli_max_concurrent,
            count_cost=cfg.cli_count_cost,
        )
    if provider == "mock":
        from ouroboros.llm.mock import MockProvider

        return MockProvider(model if model != cfg.model or cfg.provider == "mock" else "mock")
    raise ValueError(f"unknown provider {provider!r}")


class ProviderPool:
    """One provider instance per (provider, model); roles may override either."""

    def __init__(self, cfg: LLMConfig, override_provider: str | None = None) -> None:
        self.cfg = cfg
        self.override = override_provider
        self._cache: dict[tuple[str, str], Provider] = {}
        self._lock = threading.Lock()

    def for_role(self, role: str) -> Provider:
        rc = self.cfg.roles.get(role)
        provider = self.override or (rc.provider if rc and rc.provider else self.cfg.provider)
        if provider == "mock":
            model = "mock"
        else:
            model = rc.model if rc and rc.model else self.cfg.model
        key = (provider, model)
        with self._lock:
            if key not in self._cache:
                self._cache[key] = make_provider(self.cfg, provider, model)
            return self._cache[key]
