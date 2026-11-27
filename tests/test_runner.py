from pydantic import BaseModel

from conftest import Scripted, call, use_provider
from ouroboros.agents.runner import AgentRunner, Tool, ToolOutput, obj_schema
from ouroboros.llm.base import LLMResponse, ToolCall, Usage
from ouroboros.safety import Budget
from ouroboros.util import Redactor, Trace


class NIn(BaseModel):
    n: int


def make(ctx, tmp_path, steps, *, extra=None, budget=None, max_turns=8, eid=None, **kw):
    prov = Scripted(steps)
    use_provider(ctx, prov)
    seen = []

    def echo(a: NIn) -> ToolOutput:
        seen.append(a.n)
        return ToolOutput(f"got {a.n}")

    tools = [
        Tool("echo", "echo", obj_schema({"n": {"type": "integer"}}), echo, NIn),
        Tool("finish", "finish", obj_schema({}), lambda a: ToolOutput("bye", terminal=True)),
        *(extra or []),
    ]
    r = AgentRunner(ctx, role="researcher", system="s", tools=tools, effort=None, max_turns=max_turns,
                    budget=budget or Budget(), trace=Trace(tmp_path / "t.jsonl", ctx.redact), experiment_id=eid, **kw)
    return r, prov, seen


def test_finish_ends_the_session(ctx, tmp_path):
    r, _, seen = make(ctx, tmp_path, [call("echo", 0, n=3), call("finish", 1)])
    res = r.run("go")
    assert res.stop_reason == "finished" and res.turns == 2 and seen == [3]


def test_invalid_and_unknown_tools_become_errors(ctx, tmp_path):
    r, prov, seen = make(ctx, tmp_path, [call("echo", 0, n="x"), call("nope", 1), call("finish", 2)])
    res = r.run("go")
    assert res.stop_reason == "finished" and seen == []
    results = [m for m in prov.seen[-1] if m["role"] == "tool_results"]
    assert "Invalid input for echo" in results[0]["results"][0]["content"]
    assert "Unknown tool" in results[1]["results"][0]["content"]
    assert results[0]["results"][0]["is_error"]


def test_tool_exceptions_do_not_crash_the_loop(ctx, tmp_path):
    def boom(_):
        raise RuntimeError("kaput")

    r, prov, _ = make(ctx, tmp_path, [call("boom", 0), call("finish", 1)], extra=[Tool("boom", "b", obj_schema({}), boom)])
    assert r.run("go").stop_reason == "finished"
    assert "kaput" in prov.seen[-1][-1]["results"][0]["content"]


def deny_tool():
    return Tool("bad", "b", obj_schema({}), lambda a: ToolOutput("Refused by policy", is_error=True, denied=True))


def test_denials_are_counted_but_do_not_halt_by_default(ctx, tmp_path):
    r, _, _ = make(ctx, tmp_path, [call("bad", i) for i in range(4)] + [call("finish", 9)], extra=[deny_tool()])
    res = r.run("go")
    assert res.stop_reason == "finished" and res.denials == 4
    kinds = [e["kind"] for e in ctx.store.events_since(0)]
    assert kinds.count("policy_denial") == 4


def test_auto_halt_on_denials_is_opt_in(ctx, tmp_path):
    ctx.cfg.safety.max_policy_denials = 2
    r, _, _ = make(ctx, tmp_path, [call("bad", i) for i in range(4)], extra=[deny_tool()])
    res = r.run("go")
    assert res.stop_reason == "halted_policy" and res.denials == 2


def test_budget_stops_the_agent(ctx, tmp_path):
    ctx.cfg.llm.price_in = 100_000.0  # $1 per call at 10 input tokens
    r, _, _ = make(ctx, tmp_path, [call("echo", i, n=i) for i in range(5)], budget=Budget(1.5))
    res = r.run("go")
    assert res.stop_reason == "budget" and res.turns == 2 and abs(res.cost - 2.0) < 1e-9
    assert abs(ctx.store.spend() - 2.0) < 1e-9


def test_kill_switch_and_human_halt(ctx, tmp_path):
    ctx.kill.set("test")
    r, _, _ = make(ctx, tmp_path, [call("finish", 0)])
    assert r.run("go").stop_reason == "stopped"
    ctx.kill.clear()
    ctx.kill.halt(77, "look at this")
    r, _, _ = make(ctx, tmp_path, [call("finish", 0)], eid=77)
    res = r.run("go")
    assert res.stop_reason == "stopped" and "look at this" in res.error
    r, _, _ = make(ctx, tmp_path, [call("finish", 0)], eid=78)
    assert r.run("go").stop_reason == "finished"


def test_local_interrupt_only_affects_this_process(ctx, tmp_path):
    ctx.kill.interrupt("ctrl-c")
    assert not (ctx.data_dir / "STOP").exists()
    r, _, _ = make(ctx, tmp_path, [call("finish", 0)])
    assert r.run("go").stop_reason == "stopped"


def test_refusal_and_no_tool_calls(ctx, tmp_path):
    r, _, _ = make(ctx, tmp_path, [LLMResponse("", [], "refusal", Usage(), "scripted", refusal="policy")])
    assert r.run("go").stop_reason == "refused"
    r, prov, _ = make(ctx, tmp_path, [LLMResponse("thinking aloud", [], "end_turn", Usage(), "scripted")] * 3)
    assert r.run("go").stop_reason == "no_tool_calls"
    assert "calling one of your tools" in prov.seen[1][-1]["content"]


def test_truncated_tool_input_is_not_executed(ctx, tmp_path):
    cut = LLMResponse("", [ToolCall("c0", "echo", {"n": 1})], "max_tokens", Usage(), "scripted")
    r, prov, seen = make(ctx, tmp_path, [cut, call("finish", 1)])
    assert r.run("go").stop_reason == "finished" and seen == []
    assert "cut off" in prov.seen[-1][-1]["results"][0]["content"]


def test_wall_clock_limit(ctx, tmp_path):
    r, _, _ = make(ctx, tmp_path, [call("finish", 0)], max_wall_s=1e-9)
    assert r.run("go").stop_reason == "wall_clock"


def test_max_turns(ctx, tmp_path):
    r, _, _ = make(ctx, tmp_path, [call("echo", i, n=i) for i in range(10)], max_turns=3)
    assert r.run("go").stop_reason == "max_turns"


def test_provider_exceptions_end_cleanly(ctx, tmp_path):
    def raise_(_):
        raise TypeError("Could not resolve authentication method")

    r, _, _ = make(ctx, tmp_path, [raise_])
    res = r.run("go")
    assert res.stop_reason == "provider_error" and "authentication" in res.error


def test_secrets_are_redacted_from_results_and_traces(ctx, tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_API_KEY", "sk-very-secret-value")
    ctx.redact = Redactor()
    leak = Tool("leak", "l", obj_schema({}), lambda a: ToolOutput("key is sk-very-secret-value"))
    r, prov, _ = make(ctx, tmp_path, [call("leak", 0), call("finish", 1)], extra=[leak])
    r.run("go")
    assert "sk-very-secret-value" not in prov.seen[-1][-1]["results"][0]["content"]
    assert "sk-very-secret-value" not in (tmp_path / "t.jsonl").read_text()


class Named(Scripted):
    def __init__(self, name, model, steps, usage=None):
        super().__init__(steps, usage)
        self.name, self.model = name, model


def test_unpriced_model_raises_one_alert_and_still_runs(ctx, tmp_path):
    for _ in range(2):
        use_provider(ctx, Named("openai", "gpt-5", [call("finish", 0)]))
        r = AgentRunner(ctx, role="researcher", system="s", tools=[Tool("finish", "f", obj_schema({}), lambda a: ToolOutput("", terminal=True))],
                        effort=None, max_turns=3, budget=Budget(), trace=Trace(tmp_path / "t.jsonl", ctx.redact))
        assert r.run("go").stop_reason == "finished"
    alerts = [e for e in ctx.store.events_since(0) if e["kind"] == "unpriced_model"]
    assert len(alerts) == 1 and alerts[0]["level"] == "alert"
    assert "llm.price_in" in alerts[0]["data"]["reason"] and alerts[0]["data"]["model"] == "gpt-5"
    for name, model in (("claude-cli", "claude-opus-5-5"), ("anthropic", "claude-opus-5-5"), ("mock", "mock")):
        use_provider(ctx, Named(name, model, []))
        AgentRunner(ctx, role="researcher", system="s", tools=[], effort=None, max_turns=1, budget=Budget(),
                    trace=Trace(tmp_path / "t.jsonl", ctx.redact))
    ctx.cfg.llm.price_in = ctx.cfg.llm.price_out = 0.0  # a free local endpoint opts in explicitly
    use_provider(ctx, Named("openai", "llama-local", []))
    AgentRunner(ctx, role="researcher", system="s", tools=[], effort=None, max_turns=1, budget=Budget(),
                trace=Trace(tmp_path / "t.jsonl", ctx.redact))
    assert len([e for e in ctx.store.events_since(0) if e["kind"] == "unpriced_model"]) == 1


def test_unlisted_response_model_is_priced_as_the_configured_one(ctx, tmp_path):
    usage = Usage(input_tokens=1_000_000)
    resp = LLMResponse("", [ToolCall("c", "finish", {})], "tool_use", usage, "claude-opus-5-5-preview")
    use_provider(ctx, Named("anthropic", "claude-opus-5-5", [resp]))
    r = AgentRunner(ctx, role="researcher", system="s", tools=[Tool("finish", "f", obj_schema({}), lambda a: ToolOutput("", terminal=True))],
                    effort=None, max_turns=3, budget=Budget(), trace=Trace(tmp_path / "t.jsonl", ctx.redact))
    assert abs(r.run("go").cost - 4.0) < 1e-9


class WebProbe(Scripted):
    """Records the web options of every request; each request with web tools uses 3 of them."""

    name, model = "anthropic", "claude-opus-5-5"

    def __init__(self, steps):
        super().__init__(steps)
        self.webs = []

    def complete(self, *, system, messages, tools, effort=None, web=None):
        self.webs.append(web)
        resp = super().complete(system=system, messages=messages, tools=tools, effort=effort, web=web)
        resp.usage = Usage(input_tokens=10, web_search=2, web_fetch=1) if web else Usage(input_tokens=10)
        return resp


def web_runner(ctx, tmp_path, prov, max_uses=5, domains=("arxiv.org",)):
    from ouroboros.llm.base import WebOptions

    use_provider(ctx, prov)
    tools = [Tool("echo", "echo", obj_schema({"n": {"type": "integer"}}), lambda a: ToolOutput("ok"), NIn)]
    return AgentRunner(ctx, role="researcher", system="s", tools=tools, effort=None, max_turns=4, budget=Budget(),
                       trace=Trace(tmp_path / "t.jsonl", ctx.redact),
                       web=WebOptions(allowed_domains=list(domains), max_uses=max_uses))


def test_server_web_options_never_change_within_an_anthropic_conversation(ctx, tmp_path):
    # Thinking blocks are bound to the tools array: rebuilding it mid-conversation (a smaller
    # max_uses, or dropping the web tools) invalidates their replay. max_uses is per request here.
    prov = WebProbe([call("echo", i, n=i) for i in range(4)])
    r = web_runner(ctx, tmp_path, prov)
    res = r.run("go")
    assert res.stop_reason == "max_turns"
    assert len(prov.webs) == 4 and all(w is r.web for w in prov.webs)
    assert r.web_used == 12  # still counted, for visibility
    web_events = [e["data"] for e in ctx.store.events_since(0) if e["kind"] == "web"]
    assert [(e["searches"], e["fetches"], e["total"]) for e in web_events] == [(2, 1, 3), (2, 1, 6), (2, 1, 9), (2, 1, 12)]
    assert all("left" not in e for e in web_events)


class StatelessWebProbe(WebProbe):
    name, stateless = "claude-cli", True


def test_stateless_provider_gets_the_session_web_allowance(ctx, tmp_path):
    prov = StatelessWebProbe([call("echo", i, n=i) for i in range(4)])
    r = web_runner(ctx, tmp_path, prov)
    r.run("go")
    # max_uses stays the session total (the CLI's system prompt must not change); left counts down.
    assert [w.left if w else None for w in prov.webs] == [5, 2, None, None]
    assert [w.max_uses for w in prov.webs[:2]] == [5, 5]
    assert prov.webs[1].allowed_domains == ["arxiv.org"] and r.web_used == 6
    web_events = [e for e in ctx.store.events_since(0) if e["kind"] == "web"]
    assert [e["data"]["left"] for e in web_events] == [2, 0]


class RejectsChangedTools(WebProbe):
    """An API that, like thinking-block replay, refuses any request whose web tools differ from the first."""

    def complete(self, *, system, messages, tools, effort=None, web=None):
        if self.webs and web != self.webs[0]:
            from ouroboros.llm.base import ProviderError

            raise ProviderError("bad request: Invalid signature in thinking block")
        return super().complete(system=system, messages=messages, tools=tools, effort=effort, web=web)


def test_web_use_past_the_allowance_does_not_end_an_anthropic_session(ctx, tmp_path):
    prov = RejectsChangedTools([call("echo", i, n=i) for i in range(3)] + [call("finish", 3)])
    r = web_runner(ctx, tmp_path, prov, max_uses=2)
    r.tools["finish"] = Tool("finish", "finish", obj_schema({}), lambda a: ToolOutput("bye", terminal=True))
    res = r.run("go")
    assert res.stop_reason == "finished" and r.web_used == 12
    assert "provider_error" not in [e["kind"] for e in ctx.store.events_since(0)]
