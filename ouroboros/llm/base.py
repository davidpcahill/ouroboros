"""Provider-neutral LLM types.

Conversations are lists of neutral messages:

* ``{"role": "user", "content": str}``
* ``{"role": "assistant", "text": str, "tool_calls": [ToolCall], "raw": <provider-native>}``
* ``{"role": "tool_results", "results": [{"id", "content", "is_error"}], "note": str | None}``

Each provider translates to its own wire format. ``raw`` keeps the provider's own
assistant content (thinking blocks included) so it can be replayed unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict


@dataclass
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read: int = 0
    cache_write: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read + other.cache_read,
            self.cache_write + other.cache_write,
        )


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    usage: Usage
    model: str
    raw: Any = None
    refusal: str | None = None
    extra: dict = field(default_factory=dict)
    # Set by providers that know the real charge (e.g. 0.0 on a subscription);
    # None means "price the usage from the pricing table".
    cost_usd: float | None = None


@dataclass
class WebOptions:
    """Server-side web tools (Anthropic). Host-side web is a normal client tool."""

    allowed_domains: list[str]
    max_uses: int = 5


class ProviderError(RuntimeError):
    """A provider call failed after the SDK's own retries."""


class FatalProviderError(ProviderError):
    """Retrying cannot help (bad or missing credentials, unknown model): stop the run."""


class Provider(Protocol):
    name: str
    model: str

    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[ToolSpec],
        effort: str | None = None,
        web: WebOptions | None = None,
    ) -> LLMResponse: ...
