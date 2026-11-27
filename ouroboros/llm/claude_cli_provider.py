"""Claude Code CLI provider: runs every model call through ``claude -p``.

This uses whatever the ``claude`` command is logged in with (for example a claude.ai
subscription via ``claude auth login``), so no API key is needed. Each call is
stateless: the neutral conversation is rendered into the prompt, and the model
answers with structured output (``--json-schema``) holding its text and the tool
calls it wants. The host runs those tools exactly as it does for the API providers.

The CLI is started with no built-in tools, no settings files (so no hooks, CLAUDE.md
or plugins), no MCP servers and no saved session. With server-side web enabled it
gets only WebSearch and WebFetch, pre-approved, and everything else is denied.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from ouroboros.llm.base import (
    FatalProviderError,
    LLMResponse,
    ProviderError,
    ToolCall,
    ToolSpec,
    Usage,
    WebOptions,
)

RESPONSE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "text": {"type": "string", "description": "Your reasoning summary or message for this step."},
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "input": {"type": "object"}},
                "required": ["name", "input"],
            },
        },
    },
    "required": ["text", "tool_calls"],
}

PROTOCOL = """\
# How to act in this session

You work inside a host program. You act only through your final structured output:
- "text": what you want to say or note for this step.
- "tool_calls": the tools you want the host to run now, as {"name": ..., "input": {...}} objects,
  in order. Use an empty list when you have nothing to run.

The host runs the tool calls and sends the results in the next message, which includes the
whole conversation so far. The tools below are host tools: never try to call them as native
tools, only request them in "tool_calls"."""

WEB_NOTE = """\
You may also use the native WebSearch and WebFetch tools during this step. Only your final
"text" and "tool_calls" are kept in the conversation, so put what you learned from the web
(with source URLs) in "text"."""

TAGS = ("transcript", "user", "assistant", "tool_call", "tool_result", "host_note")

# Environment variables that would make the CLI bill an API key instead of its login.
_KEY_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")

_semaphores: dict[int, threading.BoundedSemaphore] = {}
_sem_lock = threading.Lock()


def _semaphore(n: int) -> threading.BoundedSemaphore:
    with _sem_lock:
        if n not in _semaphores:
            _semaphores[n] = threading.BoundedSemaphore(n)
        return _semaphores[n]


def _esc(s: str) -> str:
    """Keep content from closing the transcript's own tags."""
    for t in TAGS:
        s = s.replace(f"</{t}>", f"<\\/{t}>")
    return s


def render_tools(tools: list[ToolSpec]) -> str:
    lines = ["# Host tools"]
    for t in tools:
        lines.append(f"\n## {t.name}\n{t.description}\ninput schema: {json.dumps(t.input_schema, separators=(',', ':'))}")
    return "\n".join(lines)


def render_system(system: str, tools: list[ToolSpec], web: bool) -> str:
    parts = [system, PROTOCOL]
    if web:
        parts.append(WEB_NOTE)
    parts.append(render_tools(tools) if tools else "# Host tools\n(none)")
    return "\n\n".join(parts)


def render_transcript(messages: list[dict]) -> str:
    out = ["<transcript>"]
    for m in messages:
        role = m["role"]
        if role == "user":
            out.append(f"<user>\n{_esc(m['content'])}\n</user>")
        elif role == "assistant":
            body = [_esc(m.get("text") or "")]
            for c in m.get("tool_calls") or []:
                body.append(
                    f'<tool_call id="{c.id}" name="{c.name}">{_esc(json.dumps(c.input, ensure_ascii=False))}</tool_call>'
                )
            out.append("<assistant>\n" + "\n".join(b for b in body if b) + "\n</assistant>")
        elif role == "tool_results":
            for r in m["results"]:
                err = ' error="true"' if r.get("is_error") else ""
                out.append(f'<tool_result id="{r["id"]}"{err}>\n{_esc(r["content"] or "(empty)")}\n</tool_result>')
            if m.get("note"):
                out.append(f"<host_note>\n{_esc(m['note'])}\n</host_note>")
    out.append("</transcript>")
    out.append("Continue as the assistant: give your next step as structured output.")
    return "\n\n".join(out)


def _parse_calls(raw: Any) -> list[ToolCall]:
    calls: list[ToolCall] = []
    if not isinstance(raw, list):
        return calls
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            continue
        inp = item.get("input")
        calls.append(ToolCall(id=f"cli_{uuid.uuid4().hex[:12]}", name=item["name"], input=inp if isinstance(inp, dict) else {}))
    return calls


def _structured(data: dict) -> dict | None:
    so = data.get("structured_output")
    if isinstance(so, dict):
        return so
    # Fall back to JSON in the plain result, if the CLI returned it there.
    result = data.get("result")
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


LOGIN_HINT = "Log the Claude CLI in with `claude auth login` (or run `claude` and use /login), then try again."


def classify_error(status: int | None, message: str) -> ProviderError:
    """Map a failed CLI call to a retryable or fatal error."""
    low = message.lower()
    if status in (401, 403) or any(s in low for s in ("not logged in", "/login", "invalid api key", "authentication", "oauth")):
        return FatalProviderError(f"Claude CLI authentication failed: {message}. {LOGIN_HINT}")
    if "usage limit" in low or "limit reached" in low:
        # Plan limits reset after hours, not seconds: retrying only burns time.
        return FatalProviderError(f"Claude plan usage limit reached: {message}. Wait for the reset, "
                                  "or use an API key with --provider anthropic.")
    if status == 404 or "issue with the selected model" in low or "unrecognized_model" in low:
        return FatalProviderError(f"Claude CLI model not available: {message}. Check llm.model (for example claude-opus-5-5).")
    return ProviderError(f"Claude CLI error{f' {status}' if status else ''}: {message}")


def _retryable(err: ProviderError, status: int | None) -> bool:
    if isinstance(err, FatalProviderError):
        return False
    return status is None or status == 429 or status >= 500


class ClaudeCLIProvider:
    name = "claude-cli"

    def __init__(
        self,
        model: str,
        *,
        executable: str = "claude",
        timeout_s: float = 900.0,
        max_retries: int = 4,
        max_concurrent: int = 2,
        count_cost: bool = False,
        workdir: Path | None = None,
    ) -> None:
        self.model = model
        self.executable = executable
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.count_cost = count_cost
        self.sem = _semaphore(max_concurrent)
        # A fixed, empty working directory: no project CLAUDE.md, memory or settings to pick up.
        self.workdir = workdir or Path(tempfile.gettempdir()) / "ouroboros-claude-cli"
        self.workdir.mkdir(parents=True, exist_ok=True)

    def command(self, system: str, effort: str | None, web: WebOptions | None) -> list[str]:
        cmd = [
            self.executable, "-p",
            "--output-format", "json",
            "--json-schema", json.dumps(RESPONSE_SCHEMA),
            "--system-prompt", system,
            "--model", self.model,
            "--setting-sources", "",
            "--strict-mcp-config",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--permission-mode", "dontAsk",
        ]
        if web is not None:
            allowed = ["WebSearch"]
            if web.allowed_domains:
                allowed += [f"WebFetch(domain:{d})" for d in web.allowed_domains]
            else:
                allowed.append("WebFetch")
            cmd += ["--tools", "WebSearch,WebFetch", "--allowedTools", ",".join(allowed),
                    "--max-turns", str(3 + max(1, web.max_uses))]
        else:
            cmd += ["--tools", "", "--max-turns", "3"]
        if effort:
            cmd += ["--effort", effort]
        return cmd

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in _KEY_VARS}
        env.setdefault("NO_COLOR", "1")
        return env

    def _call(self, cmd: list[str], prompt: str) -> tuple[dict | None, ProviderError | None, int | None]:
        try:
            with self.sem:
                proc = subprocess.run(
                    cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout_s,
                    cwd=self.workdir, env=self._env(),
                )
        except FileNotFoundError:
            return None, FatalProviderError(
                f"the Claude CLI ({self.executable!r}) was not found. Install Claude Code, "
                "or set llm.cli_path to the `claude` executable."), None
        except subprocess.TimeoutExpired:
            return None, ProviderError(f"Claude CLI timed out after {self.timeout_s:.0f}s"), None
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError:
            detail = (proc.stderr or proc.stdout or "").strip()[-600:] or f"exit code {proc.returncode}"
            return None, classify_error(None, detail), None
        if not isinstance(data, dict):
            return None, ProviderError("Claude CLI returned unexpected JSON"), None
        if data.get("is_error") or proc.returncode != 0:
            status = data.get("api_error_status")
            status = int(status) if isinstance(status, (int, float)) else None
            msg = str(data.get("result") or data.get("subtype") or proc.stderr.strip()[-600:] or "unknown error")
            return None, classify_error(status, msg), status
        return data, None, None

    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[ToolSpec],
        effort: str | None = None,
        web: WebOptions | None = None,
    ) -> LLMResponse:
        cmd = self.command(render_system(system, tools, web is not None), effort, web)
        prompt = render_transcript(messages)
        data: dict | None = None
        for attempt in range(self.max_retries + 1):
            data, err, status = self._call(cmd, prompt)
            if err is None:
                break
            if not _retryable(err, status) or attempt == self.max_retries:
                raise err
            time.sleep(min(30.0, 2.0 * 2**attempt))
        assert data is not None

        out = _structured(data)
        if out is None:
            text, calls = str(data.get("result") or ""), []
        else:
            text, calls = str(out.get("text") or ""), _parse_calls(out.get("tool_calls"))
        u = data.get("usage") or {}
        usage = Usage(
            input_tokens=int(u.get("input_tokens") or 0),
            output_tokens=int(u.get("output_tokens") or 0),
            cache_read=int(u.get("cache_read_input_tokens") or 0),
            cache_write=int(u.get("cache_creation_input_tokens") or 0),
        )
        models = list((data.get("modelUsage") or {}).keys())
        reported = float(data.get("total_cost_usd") or 0.0)
        return LLMResponse(
            text=text,
            tool_calls=calls,
            stop_reason="tool_use" if calls else "end_turn",
            usage=usage,
            model=models[0] if models else self.model,
            raw=None,
            cost_usd=reported if self.count_cost else 0.0,
            extra={"reported_cost_usd": reported, "num_turns": data.get("num_turns")},
        )
