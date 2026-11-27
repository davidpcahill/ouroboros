"""The tool-use loop every role runs on: budget/kill checks, tool dispatch, tracing."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from ouroboros.context import Context
from ouroboros.llm import FatalProviderError, ProviderError, ToolSpec, WebOptions, needs_price
from ouroboros.llm.pricing import cost_usd, known
from ouroboros.safety import Budget, BudgetExceeded, StopRequested
from ouroboros.util import Trace, truncate

MAX_TOOL_RESULT_CHARS = 30000


@dataclass
class ToolOutput:
    content: str
    is_error: bool = False
    terminal: bool = False
    denied: bool = False  # refused by policy (path escape, tampering, disallowed domain ...)


@dataclass
class Tool:
    name: str
    description: str
    schema: dict
    handler: Callable[[Any], ToolOutput]
    model: type[BaseModel] | None = None  # validates input; handler then receives the model

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.schema)


@dataclass
class RunResult:
    stop_reason: str
    turns: int
    cost: float
    denials: int
    final_text: str = ""
    error: str | None = None


def obj_schema(props: dict[str, dict], required: list[str] | None = None) -> dict:
    return {
        "type": "object",
        "properties": props,
        "required": list(props) if required is None else required,
        "additionalProperties": False,
    }


class AgentRunner:
    def __init__(
        self,
        ctx: Context,
        *,
        role: str,
        system: str,
        tools: list[Tool],
        effort: str | None,
        max_turns: int,
        budget: Budget,
        trace: Trace,
        experiment_id: int | None = None,
        round_id: int | None = None,
        web: WebOptions | None = None,
        turn_note: Callable[[int, int], str | None] | None = None,
        max_wall_s: float | None = None,
    ) -> None:
        self.max_wall_s = max_wall_s
        self.ctx = ctx
        self.role = role
        self.provider = ctx.providers.for_role(role)
        self.system = system
        self.tools = {t.name: t for t in tools}
        self.effort = effort if self.provider.name in ("anthropic", "claude-cli") else None
        self.max_turns = max_turns
        self.budget = budget
        self.trace = trace
        self.experiment_id = experiment_id
        self.round_id = round_id
        self.web = web
        self.web_used = 0  # server-side web requests this session (counted for every provider)
        # A stateless provider (claude-cli) re-sends the transcript as text on every call, so the
        # web options may change between calls; see _web_for_request.
        self.stateless = bool(getattr(self.provider, "stateless", False))
        self.turn_note = turn_note
        self.messages: list[dict] = []
        llm = ctx.cfg.llm
        self._price_override = (llm.price_in, llm.price_out)
        name, model = self.provider.name, self.provider.model
        if needs_price(llm, name, model):
            # Running is still allowed (local endpoints are often free); the human must know.
            ctx.emit_once(
                f"unpriced:{name}:{model}", "unpriced_model", "alert", provider=name, model=model,
                reason=(f"no price is known for {name} model {model!r}: its calls are recorded as $0, so the "
                        "USD budgets do not limit it. Set llm.price_in and llm.price_out (USD per million "
                        "tokens; 0 for a free local endpoint). They apply only to models without a built-in "
                        "price."),
            )

    def _result(self, reason: str, turns: int, cost: float, denials: int, text: str = "", error: str | None = None) -> RunResult:
        self.trace.write("stop", reason=reason, turns=turns, cost=cost, error=error)
        return RunResult(reason, turns, cost, denials, text, error)

    def _web_for_request(self) -> WebOptions | None:
        """The web options for the next request.

        The Anthropic API binds replayed thinking blocks to the tools array, so a stateful
        provider gets the configured options unchanged on every request: web.max_uses is then
        a per-request cap that the API enforces. A stateless provider gets the same options with
        ``left`` set to what is left of the session's allowance (max_uses stays the session total,
        so its system prompt does not change), and no web at all once it is spent."""
        if self.web is None or not self.stateless:
            return self.web
        left = self.web.max_uses - self.web_used
        return replace(self.web, left=left) if left > 0 else None

    def _dispatch(self, name: str, raw_input: dict) -> ToolOutput:
        tool = self.tools.get(name)
        if tool is None:
            return ToolOutput(f"Unknown tool {name!r}. Available: {', '.join(self.tools)}", is_error=True)
        arg: Any = raw_input
        if tool.model is not None:
            try:
                arg = tool.model.model_validate(raw_input)
            except ValidationError as e:
                errs = "; ".join(f"{'.'.join(str(p) for p in er['loc']) or 'input'}: {er['msg']}" for er in e.errors()[:6])
                return ToolOutput(f"Invalid input for {name}: {errs}", is_error=True)
        try:
            return tool.handler(arg)
        except Exception as e:  # tool bugs surface to the model as errors, not crashes
            return ToolOutput(f"{name} failed: {type(e).__name__}: {e}", is_error=True)

    def run(self, user_message: str) -> RunResult:
        ctx, cfg = self.ctx, self.ctx.cfg
        specs = [t.spec() for t in self.tools.values()]
        self.messages = [{"role": "user", "content": user_message}]
        self.trace.write("start", role=self.role, model=self.provider.model, system=self.system, user=user_message)
        cost = 0.0
        denials = 0
        nudges = 0
        consecutive_errors = 0
        last_text = ""
        deadline = time.monotonic() + self.max_wall_s if self.max_wall_s else None
        for turn in range(1, self.max_turns + 1):
            if deadline is not None and time.monotonic() > deadline:
                return self._result("wall_clock", turn - 1, cost, denials, last_text, f"wall-clock limit {self.max_wall_s:.0f}s")
            try:
                ctx.kill.check(self.experiment_id)
                self.budget.check()
            except StopRequested as e:
                return self._result("stopped", turn - 1, cost, denials, last_text, str(e))
            except BudgetExceeded as e:
                return self._result("budget", turn - 1, cost, denials, last_text, str(e))
            try:
                resp = self.provider.complete(
                    system=self.system, messages=self.messages, tools=specs, effort=self.effort, web=self._web_for_request()
                )
            except Exception as e:  # ProviderError, or an SDK/auth error the provider did not map
                msg = str(e) if isinstance(e, ProviderError) else f"{type(e).__name__}: {e}"
                fatal = isinstance(e, FatalProviderError)
                ctx.emit("provider_error", "error", self.round_id, self.experiment_id, role=self.role, error=msg[:500],
                         fatal=fatal)
                if fatal:
                    # Every other agent would hit the same wall: stop this process's run now.
                    ctx.kill.interrupt(f"provider error: {msg}")
                return self._result("provider_error", turn - 1, cost, denials, last_text, msg)

            if resp.cost_usd is not None:
                c = resp.cost_usd
            else:
                priced_as = resp.model or self.provider.model
                if not known(priced_as):  # an unlisted id for the configured model
                    priced_as = self.provider.model
                c = cost_usd(priced_as, resp.usage, self._price_override)
            cost += c
            self.budget.charge(c)
            used = resp.usage.web_search + resp.usage.web_fetch
            if self.web is not None and used:
                self.web_used += used
                # The session allowance is enforced only for stateless providers; others cap per request.
                left = {"left": max(0, self.web.max_uses - self.web_used)} if self.stateless else {}
                ctx.emit("web", "info", self.round_id, self.experiment_id, action="server", role=self.role,
                         searches=resp.usage.web_search, fetches=resp.usage.web_fetch, total=self.web_used, **left)
            ctx.store.log_llm_call(
                role=self.role, model=resp.model or self.provider.model, usage=resp.usage, cost=c,
                experiment_id=self.experiment_id, round_id=self.round_id,
            )
            self.trace.write(
                "llm", turn=turn, text=resp.text, stop_reason=resp.stop_reason, usage=resp.usage, cost=c,
                tool_calls=[{"name": tc.name, "input": tc.input} for tc in resp.tool_calls],
            )
            last_text = resp.text or last_text
            self.messages.append(
                {"role": "assistant", "text": resp.text, "tool_calls": resp.tool_calls, "raw": resp.raw,
                 "raw_provider": self.provider.name}
            )
            ctx.emit("turn", "debug", self.round_id, self.experiment_id, role=self.role, turn=turn,
                     tools=[tc.name for tc in resp.tool_calls], cost=round(c, 5))

            if resp.stop_reason == "refusal":
                return self._result("refused", turn, cost, denials, last_text, resp.refusal)
            if not resp.tool_calls:
                if resp.stop_reason == "max_tokens":
                    self.messages.append({"role": "user", "content": "Your reply hit the output limit. Continue, and use a tool call."})
                    continue
                nudges += 1
                if nudges > 2:
                    return self._result("no_tool_calls", turn, cost, denials, last_text)
                done = " (call finish when you are done)" if "finish" in self.tools else ""
                self.messages.append({"role": "user", "content": f"Please continue by calling one of your tools{done}."})
                continue

            results = []
            terminal = False
            for call in resp.tool_calls:
                if resp.stop_reason == "max_tokens":
                    out = ToolOutput(
                        "This tool input was cut off by the output limit. Send a smaller input "
                        "(for example, edit the file in parts).",
                        is_error=True,
                    )
                else:
                    out = self._dispatch(call.name, call.input)
                if out.denied:
                    denials += 1
                    ctx.emit("policy_denial", "warn", self.round_id, self.experiment_id, role=self.role, tool=call.name,
                             detail=out.content[:300], count=denials)
                consecutive_errors = consecutive_errors + 1 if out.is_error else 0
                content = ctx.redact(truncate(out.content, MAX_TOOL_RESULT_CHARS))
                results.append({"id": call.id, "content": content, "is_error": out.is_error})
                self.trace.write("tool", turn=turn, name=call.name, input=truncate(str(call.input), 4000),
                                 output=truncate(content, 4000), is_error=out.is_error, denied=out.denied)
                terminal = terminal or out.terminal
            note = self.turn_note(turn, self.max_turns) if self.turn_note else None
            self.messages.append({"role": "tool_results", "results": results, "note": note})
            if terminal:
                return self._result("finished", turn, cost, denials, last_text)
            limit = cfg.safety.max_policy_denials
            if limit and denials >= limit:
                ctx.emit("agent_halted", "alert", self.round_id, self.experiment_id, role=self.role,
                         reason=f"{denials} policy denials")
                return self._result("halted_policy", turn, cost, denials, last_text)
            limit = cfg.safety.max_consecutive_tool_errors
            if limit and consecutive_errors >= limit:
                return self._result("tool_errors", turn, cost, denials, last_text)
        return self._result("max_turns", self.max_turns, cost, denials, last_text)
