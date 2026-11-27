"""Claude via the official Anthropic SDK (streaming, adaptive thinking, prompt caching)."""

from __future__ import annotations

from typing import Any

from ouroboros.llm.base import FatalProviderError, LLMResponse, ProviderError, ToolCall, ToolSpec, Usage, WebOptions
from ouroboros.llm.pricing import base_model

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept the server-side `fallbacks` parameter.
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}

# Per-model request capabilities. Models not listed get the full current surface, so a
# newly released model works without an update here.
EFFORT_ORDER = ("low", "medium", "high", "xhigh", "max")
NO_EFFORT = {"claude-haiku-4-5", "claude-sonnet-4-5"}  # output_config.effort is a 400
EFFORT_LEVELS = {  # models that accept only some effort levels
    "claude-opus-4-6": ("low", "medium", "high", "max"),
    "claude-sonnet-4-6": ("low", "medium", "high", "max"),
    "claude-opus-4-5": ("low", "medium", "high"),
}
NO_ADAPTIVE = {"claude-haiku-4-5", "claude-sonnet-4-5", "claude-opus-4-5"}  # budget_tokens-only thinking
# The dynamic-filtering web tools (_20260209) need Opus/Sonnet 4.6 or a later Opus,
# Sonnet, Fable or Mythos; these models take the basic versions.
BASIC_WEB = {"claude-haiku-5-5", "claude-haiku-4-5", "claude-opus-4-5", "claude-sonnet-4-5"}

JSON_ATTEMPTS = 3


def effort_for(model: str, effort: str | None) -> str | None:
    """The effort level to send: None where the model rejects effort, else the closest
    accepted level at or below the one asked for (xhigh -> high on the 4.6 models)."""
    m = base_model(model)
    if not effort or m in NO_EFFORT:
        return None
    allowed = EFFORT_LEVELS.get(m)
    if allowed is None or effort in allowed or effort not in EFFORT_ORDER:
        return effort
    below = [e for e in allowed if EFFORT_ORDER.index(e) <= EFFORT_ORDER.index(effort)]
    return below[-1] if below else allowed[0]


def web_tool_types(model: str) -> tuple[str, str]:
    if base_model(model) in BASIC_WEB:
        return "web_search_20250305", "web_fetch_20250910"
    return "web_search_20260209", "web_fetch_20260209"


def _type(block: Any) -> str:
    return getattr(block, "type", "") or ""


def echo_blocks(blocks: list[Any]) -> list[Any]:
    """The blocks that may be acted on and echoed back after a mid-output refusal fallback.

    Before the last `fallback` block only text, paired server-tool blocks and fallback
    blocks survive: the declined model's thinking and tool calls are dropped (a refusal
    can cut a tool call off mid-input, and the fallback model never saw it). The
    fallback block stays where it was; the API validates thinking blocks by its position.
    """
    cut = max((i for i, b in enumerate(blocks) if _type(b) == "fallback"), default=-1)
    if cut < 0:
        return list(blocks)
    answered = {getattr(b, "tool_use_id", None) for b in blocks if _type(b).endswith("_tool_result")}
    paired = {getattr(b, "id", None) for b in blocks[:cut] if _type(b) == "server_tool_use"} & answered
    out = []
    for i, b in enumerate(blocks):
        t = _type(b)
        keep = (
            i >= cut
            or t in ("text", "fallback")
            or (t == "server_tool_use" and getattr(b, "id", None) in paired)
            or (t.endswith("_tool_result") and getattr(b, "tool_use_id", None) in paired)
        )
        if keep:
            out.append(b)
    return out


def to_api_messages(messages: list[dict]) -> list[dict]:
    """Neutral conversation -> Anthropic Messages API format."""
    out: list[dict] = []
    for m in messages:
        role = m["role"]
        if role == "user":
            out.append({"role": "user", "content": m["content"]})
        elif role == "assistant":
            raw = m.get("raw")
            # An empty content list is rejected anywhere but the final message, so an
            # empty turn falls through to the "(no output)" rebuild below.
            if raw and m.get("raw_provider", "anthropic") == "anthropic":
                # Replay the model's own blocks unchanged (thinking blocks must survive).
                out.append({"role": "assistant", "content": raw})
                continue
            blocks: list[dict] = []
            if m.get("text"):
                blocks.append({"type": "text", "text": m["text"]})
            for c in m.get("tool_calls", []):
                blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.input})
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(no output)"}]})
        elif role == "tool_results":
            blocks = [
                {
                    "type": "tool_result",
                    "tool_use_id": r["id"],
                    "content": r["content"] or "(empty)",
                    "is_error": bool(r.get("is_error")),
                }
                for r in m["results"]
            ]
            if m.get("note"):
                blocks.append({"type": "text", "text": m["note"]})
            out.append({"role": "user", "content": blocks})
        else:  # pragma: no cover - programming error
            raise ValueError(f"unknown role {role}")
    return out


def to_api_tools(tools: list[ToolSpec], web: WebOptions | None, streaming: bool = True, model: str = "") -> list[dict]:
    api: list[dict] = []
    for t in tools:
        spec: dict[str, Any] = {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        if streaming:
            # Large tool inputs (whole files) stream as generated; inputs are validated client-side.
            spec["eager_input_streaming"] = True
        api.append(spec)
    if web is not None:
        search_type, fetch_type = web_tool_types(model)
        search: dict[str, Any] = {"type": search_type, "name": "web_search", "max_uses": web.max_uses}
        fetch: dict[str, Any] = {"type": fetch_type, "name": "web_fetch", "max_uses": web.max_uses}
        if web.allowed_domains:
            search["allowed_domains"] = list(web.allowed_domains)
            fetch["allowed_domains"] = list(web.allowed_domains)
        api += [search, fetch]
    return api


def _server_uses(msg: Any, name: str, field: str) -> int:
    counted = getattr(getattr(msg.usage, "server_tool_use", None), field, 0) or 0
    # The usage count is what is billed; blocks are a floor where usage leaves it out.
    blocks = sum(1 for b in msg.content if _type(b) == "server_tool_use" and getattr(b, "name", "") == name)
    return max(int(counted), blocks)


def parse_message(msg: Any) -> LLMResponse:
    """Anthropic Message (or Beta message) -> neutral response."""
    blocks = echo_blocks(list(msg.content))
    text_parts: list[str] = []
    calls: list[ToolCall] = []
    for b in blocks:
        if b.type == "text":
            text_parts.append(b.text)
        elif b.type == "tool_use":
            inp = b.input if isinstance(b.input, dict) else {}
            calls.append(ToolCall(id=b.id, name=b.name, input=dict(inp)))
    u = msg.usage
    usage = Usage(
        input_tokens=getattr(u, "input_tokens", 0) or 0,
        output_tokens=getattr(u, "output_tokens", 0) or 0,
        cache_read=getattr(u, "cache_read_input_tokens", 0) or 0,
        cache_write=getattr(u, "cache_creation_input_tokens", 0) or 0,
        web_search=_server_uses(msg, "web_search", "web_search_requests"),
        web_fetch=_server_uses(msg, "web_fetch", "web_fetch_requests"),
    )
    usage.prompt_peak = usage.prompt_tokens
    refusal = None
    if msg.stop_reason == "refusal":
        details = getattr(msg, "stop_details", None)
        refusal = getattr(details, "explanation", None) or getattr(details, "category", None) or "refused"
    return LLMResponse(
        text="".join(text_parts),
        tool_calls=calls,
        stop_reason=msg.stop_reason or "end_turn",
        usage=usage,
        model=getattr(msg, "model", ""),
        raw=blocks,
        refusal=str(refusal) if refusal else None,
    )


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        model: str,
        *,
        max_tokens: int = 32000,
        thinking: str = "adaptive",
        refusal_fallback: bool = True,
        timeout_s: float = 900.0,
        max_retries: int = 4,
        client: Any = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.thinking = thinking
        self.refusal_fallback = refusal_fallback and model in FALLBACK_MODELS
        if client is None:
            import anthropic

            # Credentials resolve the SDK's usual way: ANTHROPIC_API_KEY, auth token, or `ant auth login`.
            client = anthropic.Anthropic(timeout=timeout_s, max_retries=max_retries)
        self.client = client

    def _request(self, system: str, api_messages: list[dict], tools: list[dict], effort: str | None) -> Any:
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            # The system prompt is stable across a session; auto-caching moves the
            # breakpoint forward each turn so the growing history is cached too.
            "system": system,
            "messages": api_messages,
            "cache_control": {"type": "ephemeral"},
        }
        if tools:
            params["tools"] = tools
        if self.thinking == "adaptive" and base_model(self.model) not in NO_ADAPTIVE:
            params["thinking"] = {"type": "adaptive"}
        effort = effort_for(self.model, effort)
        if effort:
            params["output_config"] = {"effort": effort}
        if self.refusal_fallback:
            with self.client.beta.messages.stream(betas=[FALLBACK_BETA], fallbacks="default", **params) as stream:
                return stream.get_final_message()
        with self.client.messages.stream(**params) as stream:
            return stream.get_final_message()

    def _request_retrying(self, system: str, api_messages: list[dict], tools: list[dict], effort: str | None) -> Any:
        last: ValueError | None = None
        for _ in range(JSON_ATTEMPTS):
            try:
                return self._request(system, api_messages, tools, effort)
            except ValueError as e:
                # With eager_input_streaming the SDK raises a plain ValueError for tool-input
                # JSON it cannot parse. Re-issuing the request is the documented recovery;
                # any other ValueError is a real bug and propagates.
                if "tool parameter JSON" not in str(e):
                    raise
                last = e
        raise ProviderError(f"invalid tool JSON from model after {JSON_ATTEMPTS} attempts: {str(last)[:300]}")

    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[ToolSpec],
        effort: str | None = None,
        web: WebOptions | None = None,
    ) -> LLMResponse:
        import anthropic

        api_messages = to_api_messages(messages)
        # Built once and sent unchanged on every continuation: thinking blocks are bound to the
        # tools array, so a changed definition (even one max_uses) would invalidate the replay.
        api_tools = to_api_tools(tools, web, model=self.model)
        content: list[Any] = []
        usage = Usage()
        try:
            for _ in range(6):  # pause_turn continuations for long server-tool turns
                msg = self._request_retrying(system, api_messages, api_tools, effort)
                resp = parse_message(msg)
                usage = usage + resp.usage
                content.extend(msg.content)
                if resp.stop_reason != "pause_turn":
                    break
                api_messages = api_messages + [{"role": "assistant", "content": resp.raw}]
        except anthropic.BadRequestError as e:
            raise ProviderError(f"bad request: {e.message}") from e
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
            raise FatalProviderError(
                f"Anthropic API authentication failed ({e.message}). Set a valid ANTHROPIC_API_KEY in your shell, "
                "or use your Claude login instead: --provider claude-cli"
            ) from e
        except anthropic.NotFoundError as e:
            raise FatalProviderError(f"model or endpoint not found: {e.message}") from e
        except anthropic.RateLimitError as e:
            raise ProviderError(f"rate limited after retries: {e.message}") from e
        except anthropic.APIStatusError as e:
            raise ProviderError(f"API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise ProviderError(f"connection error: {e}") from e
        except TypeError as e:  # the SDK raises TypeError when it finds no credentials at all
            if "authentication" not in str(e).lower():
                raise
            raise FatalProviderError(
                "no Anthropic API credentials found. Set ANTHROPIC_API_KEY in your shell, "
                "or use your Claude login instead: --provider claude-cli"
            ) from e
        # Merge continuation segments into one assistant turn. A fallback in a later
        # segment also governs what may be echoed from the earlier ones.
        raw = echo_blocks(content)
        text = "".join(b.text for b in raw if _type(b) == "text")
        calls = [
            ToolCall(id=b.id, name=b.name, input=dict(b.input) if isinstance(b.input, dict) else {})
            for b in raw
            if _type(b) == "tool_use"
        ]
        return LLMResponse(
            text=text,
            tool_calls=calls,
            stop_reason=resp.stop_reason,
            usage=usage,
            model=resp.model or self.model,
            raw=raw,
            refusal=resp.refusal,
        )
