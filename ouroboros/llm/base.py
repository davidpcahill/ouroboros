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
    # Server-side web tool requests (Anthropic): searches are billed per request.
    web_search: int = 0
    web_fetch: int = 0
    # Largest single-request prompt among the summed requests. Long-prompt price
    # tiers apply per request, so a sum of continuation requests must not trigger them.
    prompt_peak: int = 0

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_read + self.cache_write

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read + other.cache_read,
            self.cache_write + other.cache_write,
            self.web_search + other.web_search,
            self.web_fetch + other.web_fetch,
            max(self.prompt_peak or self.prompt_tokens, other.prompt_peak or other.prompt_tokens),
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
    """Server-side web tools (Anthropic, claude-cli). Host-side web is a normal client tool.

    max_uses is the configured allowance. The runner sends the same options for a whole
    conversation: to the Anthropic API max_uses is a per-request cap. A stateless provider
    (see Provider.stateless) also gets ``left``, what is left of the session's allowance, so
    that everything else (its cached system prompt) stays the same; once nothing is left the
    runner sends no web options at all.
    """

    allowed_domains: list[str]
    max_uses: int = 5
    # Only for stateless providers; never part of a request whose tools must stay identical.
    left: int | None = None


class ProviderError(RuntimeError):
    """A provider call failed after the SDK's own retries."""


class FatalProviderError(ProviderError):
    """Retrying cannot help (bad or missing credentials, unknown model): stop the run."""


class Provider(Protocol):
    """A model backend. A provider may also set a class attribute ``stateless = True`` when
    each call re-sends the conversation as plain text (no thinking-block replay), so request
    options such as the web tools may change between calls. Absent means False."""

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
