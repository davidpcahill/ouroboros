"""Claude via the official Anthropic SDK (streaming, adaptive thinking, prompt caching)."""

from __future__ import annotations

from typing import Any

from ouroboros.llm.base import FatalProviderError, LLMResponse, ProviderError, ToolCall, ToolSpec, Usage, WebOptions

FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept the server-side `fallbacks` parameter.
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


def to_api_messages(messages: list[dict]) -> list[dict]:
    """Neutral conversation -> Anthropic Messages API format."""
    out: list[dict] = []
    for m in messages:
        role = m["role"]
        if role == "user":
            out.append({"role": "user", "content": m["content"]})
        elif role == "assistant":
            raw = m.get("raw")
            if raw is not None and m.get("raw_provider", "anthropic") == "anthropic":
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


def to_api_tools(tools: list[ToolSpec], web: WebOptions | None, streaming: bool = True) -> list[dict]:
    api: list[dict] = []
    for t in tools:
        spec: dict[str, Any] = {"name": t.name, "description": t.description, "input_schema": t.input_schema}
        if streaming:
            # Large tool inputs (whole files) stream as generated; inputs are validated client-side.
            spec["eager_input_streaming"] = True
        api.append(spec)
    if web is not None:
        search: dict[str, Any] = {"type": "web_search_20260209", "name": "web_search", "max_uses": web.max_uses}
        fetch: dict[str, Any] = {"type": "web_fetch_20260209", "name": "web_fetch", "max_uses": web.max_uses}
        if web.allowed_domains:
            search["allowed_domains"] = list(web.allowed_domains)
            fetch["allowed_domains"] = list(web.allowed_domains)
        api += [search, fetch]
    return api


def parse_message(msg: Any) -> LLMResponse:
    """Anthropic Message (or Beta message) -> neutral response."""
    text_parts: list[str] = []
    calls: list[ToolCall] = []
    for b in msg.content:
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
    )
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
        raw=list(msg.content),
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
        if self.thinking == "adaptive":
            params["thinking"] = {"type": "adaptive"}
        if effort:
            params["output_config"] = {"effort": effort}
        if self.refusal_fallback:
            with self.client.beta.messages.stream(betas=[FALLBACK_BETA], fallbacks="default", **params) as stream:
                return stream.get_final_message()
        with self.client.messages.stream(**params) as stream:
            return stream.get_final_message()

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
        api_tools = to_api_tools(tools, web)
        raw_all: list[Any] = []
        usage = Usage()
        try:
            for _ in range(6):  # pause_turn continuations for long server-tool turns
                msg = self._request(system, api_messages, api_tools, effort)
                resp = parse_message(msg)
                usage = usage + resp.usage
                raw_all.extend(resp.raw)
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
        # Merge continuation segments into one assistant turn.
        text = "".join(b.text for b in raw_all if getattr(b, "type", "") == "text")
        calls = [
            ToolCall(id=b.id, name=b.name, input=dict(b.input) if isinstance(b.input, dict) else {})
            for b in raw_all
            if getattr(b, "type", "") == "tool_use"
        ]
        return LLMResponse(
            text=text,
            tool_calls=calls,
            stop_reason=resp.stop_reason,
            usage=usage,
            model=resp.model or self.model,
            raw=raw_all,
            refusal=resp.refusal,
        )
