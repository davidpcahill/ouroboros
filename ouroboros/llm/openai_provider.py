"""OpenAI and OpenAI-compatible endpoints (vLLM, Ollama, LM Studio) via chat completions."""

from __future__ import annotations

import json
import os
from typing import Any

from ouroboros.llm.base import FatalProviderError, LLMResponse, ProviderError, ToolCall, ToolSpec, Usage, WebOptions


def to_api_messages(system: str, messages: list[dict]) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        role = m["role"]
        if role == "user":
            out.append({"role": "user", "content": m["content"]})
        elif role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": m.get("text") or None}
            if m.get("tool_calls"):
                msg["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.input)},
                    }
                    for c in m["tool_calls"]
                ]
            if msg["content"] is None and "tool_calls" not in msg:
                msg["content"] = "(no output)"
            out.append(msg)
        elif role == "tool_results":
            for r in m["results"]:
                content = r["content"] or "(empty)"
                if r.get("is_error"):
                    content = f"ERROR: {content}"
                out.append({"role": "tool", "tool_call_id": r["id"], "content": content})
            if m.get("note"):
                out.append({"role": "user", "content": m["note"]})
    return out


def to_api_tools(tools: list[ToolSpec]) -> list[dict]:
    return [
        {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
        for t in tools
    ]


class OpenAIProvider:
    name = "openai"

    def __init__(
        self,
        model: str,
        *,
        max_tokens: int | None = None,
        base_url: str | None = None,
        api_key_env: str | None = None,
        timeout_s: float = 900.0,
        max_retries: int = 4,
        client: Any = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.base_url = base_url
        if client is None:
            try:
                import openai
            except ImportError as e:  # pragma: no cover - optional dependency
                raise ProviderError("the openai provider needs `pip install ouroboros-rsi[openai]`") from e
            key = os.environ.get(api_key_env or "OPENAI_API_KEY") or ("not-needed" if base_url else None)
            client = openai.OpenAI(api_key=key, base_url=base_url, timeout=timeout_s, max_retries=max_retries)
        self.client = client

    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[ToolSpec],
        effort: str | None = None,
        web: WebOptions | None = None,
    ) -> LLMResponse:
        params: dict[str, Any] = {"model": self.model, "messages": to_api_messages(system, messages)}
        if tools:
            params["tools"] = to_api_tools(tools)
        # Output limits differ per model (16384 on gpt-4o), so the server's own default is
        # used unless the user set one. api.openai.com wants max_completion_tokens; most
        # compatible servers want max_tokens.
        if self.max_tokens is not None:
            params["max_tokens" if self.base_url else "max_completion_tokens"] = self.max_tokens
        try:
            resp = self.client.chat.completions.create(**params)
        except Exception as e:  # the openai SDK has its own retry policy
            status = getattr(e, "status_code", None)
            if status in (401, 403, 404):
                raise FatalProviderError(f"openai error {status}: {e}") from e
            raise ProviderError(f"openai error: {e}") from e
        choice = resp.choices[0]
        msg = choice.message
        calls: list[ToolCall] = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"__invalid_json__": tc.function.arguments}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, input=args if isinstance(args, dict) else {}))
        u = getattr(resp, "usage", None)
        cached = 0
        details = getattr(u, "prompt_tokens_details", None)
        if details is not None:
            cached = getattr(details, "cached_tokens", 0) or 0
        usage = Usage(
            input_tokens=max(0, (getattr(u, "prompt_tokens", 0) or 0) - cached),
            output_tokens=getattr(u, "completion_tokens", 0) or 0,
            cache_read=cached,
        )
        stop = {"tool_calls": "tool_use", "length": "max_tokens", "stop": "end_turn"}.get(
            choice.finish_reason or "stop", choice.finish_reason or "end_turn"
        )
        return LLMResponse(
            text=msg.content or "",
            tool_calls=calls,
            stop_reason=stop,
            usage=usage,
            model=getattr(resp, "model", self.model),
            raw=None,
        )
