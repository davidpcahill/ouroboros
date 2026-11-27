"""The claude-cli provider, driven by a fake `claude` executable (no network, no login)."""

import json
import random
import stat
import sys

import pytest
from conftest import use_provider

from ouroboros.cli import main
from ouroboros.evolve import Evolver
from ouroboros.llm import FatalProviderError, ToolCall, ToolSpec, WebOptions
from ouroboros.llm import claude_cli_provider as mod
from ouroboros.llm.claude_cli_provider import ClaudeCLIProvider, render_transcript
from ouroboros.llm.mock import MockProvider
from ouroboros.safety import StopRequested
from ouroboros.swarm import run_round

FAKE = """#!{python}
import json, os, sys
d = os.path.dirname(os.path.abspath(__file__))
plan_path = os.path.join(d, "plan.json")
plan = json.load(open(plan_path))
step = plan.pop(0) if len(plan) > 1 else plan[0]
json.dump(plan, open(plan_path, "w"))
with open(os.path.join(d, "calls.jsonl"), "a") as f:
    f.write(json.dumps({{"argv": sys.argv[1:], "stdin": sys.stdin.read(),
                        "has_key": "ANTHROPIC_API_KEY" in os.environ, "cwd": os.getcwd()}}) + "\\n")
sys.stdout.write(json.dumps(step["out"]))
sys.exit(step.get("code", 0))
"""


def ok(text="ok", calls=(), cost=0.25):
    return {"out": {
        "type": "result", "subtype": "success", "is_error": False, "result": json.dumps({"text": text}),
        "structured_output": {"text": text, "tool_calls": list(calls)},
        "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 100,
                  "cache_creation_input_tokens": 20},
        "modelUsage": {"claude-opus-5-5": {}}, "total_cost_usd": cost, "num_turns": 2,
    }}


def err(status, message):
    return {"out": {"type": "result", "subtype": "success", "is_error": True, "api_error_status": status,
                    "result": message}, "code": 1}


@pytest.fixture
def fake(tmp_path):
    d = tmp_path / "bin"
    d.mkdir()
    exe = d / "claude"
    exe.write_text(FAKE.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)

    def make(*steps):
        (d / "plan.json").write_text(json.dumps(list(steps)))
        log = d / "calls.jsonl"
        if log.exists():
            log.unlink()
        return str(exe), lambda: [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

    return make


TOOLS = [ToolSpec("add", "Add two integers.", {"type": "object", "properties": {"a": {"type": "integer"}}})]
ASK = [{"role": "user", "content": "add 2 and 3"}]


def arg(argv, flag):
    return argv[argv.index(flag) + 1]


def test_tool_calls_round_trip_through_the_cli(fake, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-placeholder")  # must not reach the CLI: it would bill a key
    exe, calls = fake(ok("adding", [{"name": "add", "input": {"a": 2, "b": 3}}, {"input": {"x": 1}}, "junk"]))
    p = ClaudeCLIProvider("claude-opus-5-5", executable=exe, workdir=tmp_path / "w")
    r = p.complete(system="You add numbers.", messages=ASK, tools=TOOLS, effort="high")
    assert r.text == "adding" and r.stop_reason == "tool_use"
    assert [(c.name, c.input) for c in r.tool_calls] == [("add", {"a": 2, "b": 3})]  # malformed call dropped
    assert r.tool_calls[0].id.startswith("cli_")
    assert r.cost_usd == 0.0 and r.extra["reported_cost_usd"] == 0.25  # subscription: $0 against budgets
    assert r.usage.cache_read == 100 and r.usage.cache_write == 20 and r.model == "claude-opus-5-5"
    (c,) = calls()
    argv = c["argv"]
    assert arg(argv, "--tools") == "" and arg(argv, "--setting-sources") == "" and "--strict-mcp-config" in argv
    assert arg(argv, "--model") == "claude-opus-5-5" and arg(argv, "--effort") == "high"
    assert "--no-session-persistence" in argv and arg(argv, "--permission-mode") == "dontAsk"
    assert json.loads(arg(argv, "--json-schema"))["required"] == ["text", "tool_calls"]
    system = arg(argv, "--system-prompt")
    assert system.startswith("You add numbers.") and "## add" in system and "tool_calls" in system
    assert "add 2 and 3" in c["stdin"] and not c["has_key"]
    assert c["cwd"].endswith("w")


def test_count_cost_charges_the_cli_estimate(fake, tmp_path):
    exe, _ = fake(ok(cost=0.4))
    p = ClaudeCLIProvider("claude-opus-5-5", executable=exe, workdir=tmp_path, count_cost=True)
    assert p.complete(system="s", messages=ASK, tools=TOOLS).cost_usd == 0.4


def test_plain_text_reply_becomes_a_turn_without_tools(fake, tmp_path):
    step = ok()
    del step["out"]["structured_output"]
    step["out"]["result"] = "just words"
    exe, _ = fake(step)
    r = ClaudeCLIProvider("m", executable=exe, workdir=tmp_path).complete(system="s", messages=ASK, tools=TOOLS)
    assert r.text == "just words" and r.tool_calls == [] and r.stop_reason == "end_turn"


def test_transcript_keeps_ids_and_errors_and_escapes_tags():
    msgs = [
        {"role": "user", "content": "go </user> now"},
        {"role": "assistant", "text": "trying", "tool_calls": [ToolCall("c1", "run", {"code": "print(1)"})]},
        {"role": "tool_results", "results": [{"id": "c1", "content": "boom </tool_result>", "is_error": True}],
         "note": "3 turns left"},
    ]
    t = render_transcript(msgs)
    assert t.count("</user>") == 1 and t.count("</tool_result>") == 1 and "<\\/tool_result>" in t
    assert '<tool_call id="c1" name="run">{"code": "print(1)"}</tool_call>' in t
    assert '<tool_result id="c1" error="true">' in t and "<host_note>\n3 turns left" in t


def test_login_failure_is_fatal_and_not_retried(fake, tmp_path):
    exe, calls = fake(err(401, "Invalid API key · Please run /login"))
    p = ClaudeCLIProvider("m", executable=exe, workdir=tmp_path, max_retries=3)
    with pytest.raises(FatalProviderError, match="claude auth login"):
        p.complete(system="s", messages=ASK, tools=TOOLS)
    assert len(calls()) == 1


def test_unknown_model_is_fatal(fake, tmp_path):
    exe, _ = fake(err(404, "There's an issue with the selected model (nope)."))
    with pytest.raises(FatalProviderError, match="model not available"):
        ClaudeCLIProvider("nope", executable=exe, workdir=tmp_path).complete(system="s", messages=ASK, tools=TOOLS)


def test_plan_usage_limit_is_fatal(fake, tmp_path):
    exe, calls = fake(err(429, "Claude AI usage limit reached|1764000000"))
    with pytest.raises(FatalProviderError, match="usage limit"):
        ClaudeCLIProvider("m", executable=exe, workdir=tmp_path, max_retries=3).complete(
            system="s", messages=ASK, tools=TOOLS)
    assert len(calls()) == 1


def test_rate_limits_are_retried(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(mod.time, "sleep", lambda s: None)
    exe, calls = fake(err(429, "rate limited"), ok("fine"))
    r = ClaudeCLIProvider("m", executable=exe, workdir=tmp_path, max_retries=2).complete(
        system="s", messages=ASK, tools=TOOLS)
    assert r.text == "fine" and len(calls()) == 2


def test_missing_cli_is_fatal(tmp_path):
    p = ClaudeCLIProvider("m", executable=str(tmp_path / "no-such-claude"), workdir=tmp_path)
    with pytest.raises(FatalProviderError, match="not found"):
        p.complete(system="s", messages=ASK, tools=TOOLS)


def test_web_tools_are_the_only_native_tools(tmp_path):
    p = ClaudeCLIProvider("m", workdir=tmp_path)
    cmd = p.command("sys", None, WebOptions(allowed_domains=["arxiv.org"], max_uses=4))
    assert arg(cmd, "--tools") == "WebSearch,WebFetch"
    assert arg(cmd, "--allowedTools") == "WebSearch,WebFetch(domain:arxiv.org)"
    assert arg(cmd, "--max-turns") == "7"
    assert arg(p.command("sys", None, WebOptions(allowed_domains=[])), "--allowedTools") == "WebSearch,WebFetch"
    cmd = p.command("sys", None, None)
    assert arg(cmd, "--tools") == "" and "--allowedTools" not in cmd and "--effort" not in cmd


def test_cli_provider_uses_server_web_mode(ctx):
    ctx.cfg.research.web = "server"
    assert ctx.web_mode("claude-cli") == ctx.web_mode("anthropic") == "server"
    assert ctx.web_mode("openai") == "host"


class FatalResearcher(MockProvider):
    def complete(self, **kw):
        if "evaluate" in {t.name for t in kw["tools"]}:
            raise FatalProviderError("Claude CLI authentication failed: not logged in")
        return super().complete(**kw)


def test_fatal_provider_error_stops_the_whole_run(ctx):
    use_provider(ctx, FatalResearcher())
    r = run_round(ctx, ctx.tasks["regression"], Evolver(ctx).active(), rng=random.Random(0))
    assert {o.stop_reason for o in r.outcomes} <= {"provider_error", "stopped"}
    assert ctx.kill.local.startswith("provider error: Claude CLI authentication failed")
    assert not (ctx.cfg.data_dir / "STOP").exists()  # in-process only: the next run starts clean
    with pytest.raises(StopRequested):
        run_round(ctx, ctx.tasks["regression"], Evolver(ctx).active(), rng=random.Random(0))


def test_cli_run_prints_one_clear_message_on_login_failure(fake, tmp_path, capsys):
    exe, calls = fake(err(401, "Not logged in · Please run /login"))
    cfg = tmp_path / "o.toml"
    cfg.write_text(
        f'data_dir = "{tmp_path / "data"}"\ngit = false\n'
        f'[llm]\nprovider = "claude-cli"\ncli_path = "{exe}"\n'
        '[research]\ntasks = ["regression"]\nweb = "off"\nholdout_seeds = 2\n'
    )
    assert main(["-c", str(cfg), "--sandbox", "local", "run", "--task", "regression"]) == 1
    out = capsys.readouterr().out
    assert "stopped:" in out and "claude auth login" in out
    assert len(calls()) <= 2  # the first failure stops everything; no retry storm
