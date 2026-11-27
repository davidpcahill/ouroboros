import random
from contextlib import contextmanager
from types import SimpleNamespace as NS

from ouroboros.llm.anthropic_provider import AnthropicProvider, parse_message, to_api_messages, to_api_tools
from ouroboros.llm.base import ToolCall, ToolSpec, WebOptions
from ouroboros.llm.mock import mutate_constants
from ouroboros.llm.openai_provider import OpenAIProvider
from ouroboros.llm.openai_provider import to_api_messages as oa_messages

SPEC = ToolSpec("echo", "echo", {"type": "object", "properties": {}})


def msg(*blocks, stop="end_turn", model="claude-opus-5-5"):
    return NS(content=list(blocks), stop_reason=stop, model=model,
              usage=NS(input_tokens=100, output_tokens=20, cache_read_input_tokens=50, cache_creation_input_tokens=10))


def text(t):
    return NS(type="text", text=t)


def tool(i, name, inp):
    return NS(type="tool_use", id=i, name=name, input=inp)


def test_anthropic_message_translation():
    raw = [text("hi"), tool("t1", "echo", {})]
    msgs = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "text": "hi", "tool_calls": [ToolCall("t1", "echo", {})], "raw": raw, "raw_provider": "anthropic"},
        {"role": "tool_results", "results": [{"id": "t1", "content": "", "is_error": False}], "note": "[harness] 3 turns left"},
        {"role": "assistant", "text": "x", "tool_calls": [ToolCall("t2", "echo", {"a": 1})], "raw": None, "raw_provider": "openai"},
    ]
    api = to_api_messages(msgs)
    assert api[1]["content"] is raw  # thinking/tool blocks replayed unchanged
    assert api[2]["content"][0] == {"type": "tool_result", "tool_use_id": "t1", "content": "(empty)", "is_error": False}
    assert api[2]["content"][1]["text"].startswith("[harness]")
    assert api[3]["content"][1] == {"type": "tool_use", "id": "t2", "name": "echo", "input": {"a": 1}}


def test_anthropic_tools_and_web():
    api = to_api_tools([SPEC], WebOptions(allowed_domains=["arxiv.org"], max_uses=3))
    assert api[0]["eager_input_streaming"] is True
    assert api[1]["type"] == "web_search_20260209" and api[1]["allowed_domains"] == ["arxiv.org"]
    assert api[2]["type"] == "web_fetch_20260209"
    assert "allowed_domains" not in to_api_tools([], WebOptions(allowed_domains=[], max_uses=3))[0]


def test_parse_message_usage_and_refusal():
    r = parse_message(msg(text("a"), tool("t", "echo", {"x": 1}), stop="tool_use"))
    assert r.text == "a" and r.tool_calls[0].input == {"x": 1}
    assert (r.usage.input_tokens, r.usage.cache_read, r.usage.cache_write) == (100, 50, 10)
    ref = parse_message(NS(content=[], stop_reason="refusal", model="m", usage=NS(), stop_details=NS(explanation="no")))
    assert ref.stop_reason == "refusal" and ref.refusal == "no"


class FakeStream:
    def __init__(self, queue, log):
        self.queue, self.log = queue, log

    @contextmanager
    def stream(self, **params):
        self.log.append(params)
        yield NS(get_final_message=lambda: self.queue.pop(0))


def fake_client(queue, log):
    s = FakeStream(queue, log)
    return NS(messages=NS(stream=s.stream), beta=NS(messages=NS(stream=s.stream)))


def test_anthropic_request_parameters_and_pause_turn():
    log = []
    queue = [msg(text("searching"), stop="pause_turn"), msg(tool("t", "echo", {}), stop="tool_use")]
    p = AnthropicProvider("claude-opus-5-5", client=fake_client(queue, log))
    r = p.complete(system="sys", messages=[{"role": "user", "content": "go"}], tools=[SPEC], effort="high")
    assert len(log) == 2  # paused turn was continued
    first = log[0]
    assert first["thinking"] == {"type": "adaptive"} and first["output_config"] == {"effort": "high"}
    assert first["cache_control"] == {"type": "ephemeral"} and first["betas"] and first["fallbacks"] == "default"
    assert log[1]["messages"][-1]["role"] == "assistant"
    assert r.text == "searching" and r.tool_calls[0].name == "echo" and r.usage.input_tokens == 200


def test_anthropic_without_fallback_or_thinking():
    log = []
    p = AnthropicProvider("claude-haiku-4-5", thinking="omit", client=fake_client([msg(text("ok"))], log))
    p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[])
    assert "thinking" not in log[0] and "betas" not in log[0] and "tools" not in log[0]


def test_openai_translation_and_response():
    msgs = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "text": "", "tool_calls": [ToolCall("c1", "echo", {"a": 1})]},
        {"role": "tool_results", "results": [{"id": "c1", "content": "ok", "is_error": False}], "note": "hurry"},
    ]
    api = oa_messages("sys", msgs)
    assert api[0] == {"role": "system", "content": "sys"}
    assert api[2]["tool_calls"][0]["function"]["name"] == "echo"
    assert api[3]["role"] == "tool" and api[3]["tool_call_id"] == "c1"
    assert api[-1]["content"] == "hurry"

    log = []

    def create(**params):
        log.append(params)
        tc = NS(id="c2", function=NS(name="echo", arguments='{"b": 2}'))
        return NS(choices=[NS(message=NS(content="", tool_calls=[tc]), finish_reason="tool_calls")], model="gpt",
                  usage=NS(prompt_tokens=30, completion_tokens=5, prompt_tokens_details=NS(cached_tokens=10)))

    p = OpenAIProvider("gpt", max_tokens=8000, client=NS(chat=NS(completions=NS(create=create))))
    r = p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[SPEC])
    assert r.tool_calls[0].input == {"b": 2} and r.stop_reason == "tool_use"
    assert r.usage.input_tokens == 20 and r.usage.cache_read == 10
    assert log[0]["max_completion_tokens"] == 8000
    p2 = OpenAIProvider("llama", base_url="http://localhost:11434/v1", max_tokens=8000,
                        client=NS(chat=NS(completions=NS(create=create))))
    p2.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[])
    assert log[1]["max_tokens"] == 8000


def test_mock_mutation_changes_one_number():
    code = "A = 0.1\nB = 10\n# C = 5\ndef f(x):\n    return x * 2\n"
    out = mutate_constants(code, random.Random(3))
    diffs = [(a, b) for a, b in zip(code.splitlines(), out.splitlines(), strict=True) if a != b]
    assert len(diffs) == 1 and "# C = 5" in out


def raising_client(exc):
    @contextmanager
    def stream(**params):
        raise exc
        yield  # pragma: no cover

    return NS(messages=NS(stream=stream), beta=NS(messages=NS(stream=stream)))


def test_missing_anthropic_credentials_are_fatal_and_point_at_the_cli_login():
    import pytest

    from ouroboros.llm.base import FatalProviderError

    p = AnthropicProvider("claude-opus-5-5", client=raising_client(TypeError('"Could not resolve authentication method."')))
    with pytest.raises(FatalProviderError, match="--provider claude-cli"):
        p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[])
    p = AnthropicProvider("claude-opus-5-5", client=raising_client(TypeError("some other bug")))
    with pytest.raises(TypeError):  # real bugs are not disguised as credential problems
        p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[])


def test_openai_auth_errors_are_fatal():
    import pytest

    from ouroboros.llm.base import FatalProviderError, ProviderError

    class Denied(Exception):
        status_code = 401

    class Busy(Exception):
        status_code = 503

    for exc, kind in ((Denied("bad key"), FatalProviderError), (Busy("overloaded"), ProviderError)):
        def create(_exc=exc, **params):
            raise _exc

        p = OpenAIProvider("gpt", client=NS(chat=NS(completions=NS(create=create))))
        with pytest.raises(kind) as info:
            p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[])
        assert isinstance(info.value, FatalProviderError) == (kind is FatalProviderError)


# ---- refusal fallback, tool JSON retries, empty turns, per-model capabilities ----------

def thinking(t="..."):
    return NS(type="thinking", thinking=t, signature="sig")


def fallback():
    return NS(type="fallback", **{"from_": NS(model="claude-opus-5-5"), "to": NS(model="claude-opus-4-8")})


def server_use(i, name="web_search"):
    return NS(type="server_tool_use", id=i, name=name, input={"query": "q"})


def server_result(i):
    return NS(type="web_search_tool_result", tool_use_id=i, content=[])


def test_tool_calls_before_a_refusal_fallback_are_neither_run_nor_echoed():
    content = [thinking(), text("partial "), server_use("s1"), server_result("s1"), server_use("s2"),
               tool("t_declined", "echo", {"s": "PARTIAL"}), fallback(), thinking("new"), text("rest"),
               tool("t_ok", "echo", {"s": "ok"})]
    r = parse_message(msg(*content, stop="tool_use"))
    assert [c.id for c in r.tool_calls] == ["t_ok"]
    kept = [(b.type, getattr(b, "id", None)) for b in r.raw]
    assert kept == [("text", None), ("server_tool_use", "s1"), ("web_search_tool_result", None), ("fallback", None),
                    ("thinking", None), ("text", None), ("tool_use", "t_ok")]
    assert r.text == "partial rest"
    # The same through complete(), where a later segment's fallback also governs earlier ones.
    log = []
    p = AnthropicProvider("claude-opus-5-5", client=fake_client([msg(thinking(), tool("t0", "echo", {}), stop="pause_turn"),
                                                                 msg(fallback(), tool("t_ok", "echo", {}), stop="tool_use")], log))
    out = p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[SPEC])
    assert [c.id for c in out.tool_calls] == ["t_ok"] and [b.type for b in out.raw] == ["fallback", "tool_use"]


def test_no_fallback_block_keeps_every_block():
    content = [thinking(), text("a"), tool("t1", "echo", {})]
    assert parse_message(msg(*content, stop="tool_use")).raw == content


def json_error_client(errors, queue, log):
    @contextmanager
    def stream(**params):
        log.append(params)
        if errors:
            raise errors.pop(0)
        yield NS(get_final_message=lambda: queue.pop(0))

    return NS(messages=NS(stream=stream), beta=NS(messages=NS(stream=stream)))


SDK_JSON_ERROR = "Unable to parse tool parameter JSON from model. Please retry your request or adjust your prompt."


def test_unparseable_tool_json_is_retried_then_classified():
    import pytest

    from ouroboros.llm.base import ProviderError

    log = []
    p = AnthropicProvider("claude-opus-5-5", client=json_error_client([ValueError(SDK_JSON_ERROR)], [msg(text("ok"))], log))
    assert p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[SPEC]).text == "ok"
    assert len(log) == 2
    log = []
    p = AnthropicProvider("claude-opus-5-5", client=json_error_client([ValueError(SDK_JSON_ERROR)] * 5, [], log))
    with pytest.raises(ProviderError, match="invalid tool JSON"):
        p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[SPEC])
    assert len(log) == 3  # bounded
    p = AnthropicProvider("claude-opus-5-5", client=json_error_client([ValueError("a real bug")], [], []))
    with pytest.raises(ValueError, match="a real bug"):  # other ValueErrors are not swallowed
        p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[SPEC])


def test_empty_assistant_turn_is_never_replayed_with_empty_content():
    api = to_api_messages([
        {"role": "user", "content": "go"},
        {"role": "assistant", "text": "", "tool_calls": [], "raw": [], "raw_provider": "anthropic"},
        {"role": "user", "content": "Please continue"},
    ])
    assert api[1]["content"] == [{"type": "text", "text": "(no output)"}]


def sent(model, effort="high", thinking="adaptive", web=None):
    log = []
    p = AnthropicProvider(model, thinking=thinking, refusal_fallback=False, client=fake_client([msg(text("ok"))], log))
    p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[SPEC], effort=effort, web=web)
    return log[0]


def test_effort_thinking_and_web_tool_versions_follow_the_model():
    web = WebOptions(allowed_domains=[], max_uses=4)
    old = sent("claude-haiku-4-5", web=web)
    assert "output_config" not in old and "thinking" not in old
    assert [t.get("type") for t in old["tools"][1:]] == ["web_search_20250305", "web_fetch_20250910"]
    assert "output_config" not in sent("claude-haiku-4-5-20251001")  # dated ids resolve to their model
    assert "output_config" not in sent("claude-sonnet-4-5")
    assert sent("claude-sonnet-4-6", effort="xhigh")["output_config"] == {"effort": "high"}
    assert sent("claude-opus-4-6", effort="max")["output_config"] == {"effort": "max"}
    assert sent("claude-opus-4-5", effort="max")["output_config"] == {"effort": "high"}
    assert sent("claude-opus-5-5", effort="xhigh")["output_config"] == {"effort": "xhigh"}
    assert sent("claude-some-future-model", effort="xhigh")["output_config"] == {"effort": "xhigh"}
    assert [t.get("type") for t in sent("claude-haiku-5-5", web=web)["tools"][1:]] == ["web_search_20250305", "web_fetch_20250910"]
    assert [t.get("type") for t in sent("claude-opus-4-6", web=web)["tools"][1:]] == ["web_search_20260209", "web_fetch_20260209"]
    assert sent("claude-opus-4-6")["thinking"] == {"type": "adaptive"}


def test_server_web_uses_are_counted_and_continuations_keep_the_same_tools():
    m = msg(server_use("s1"), server_result("s1"), server_use("f1", "web_fetch"), text("x"))
    m.usage.server_tool_use = NS(web_search_requests=2, web_fetch_requests=0)
    r = parse_message(m)
    assert (r.usage.web_search, r.usage.web_fetch) == (2, 1)  # billed count, block count as a floor
    log = []
    first = msg(server_use("s1"), stop="pause_turn")
    first.usage.server_tool_use = NS(web_search_requests=3, web_fetch_requests=0)
    p = AnthropicProvider("claude-opus-5-5", client=fake_client([first, msg(text("done"))], log))
    out = p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[SPEC],
                     web=WebOptions(allowed_domains=[], max_uses=5))
    # A continuation replays thinking blocks bound to the tools array: it must be byte-identical.
    assert [lg["tools"][1]["max_uses"] for lg in log] == [5, 5] and log[0]["tools"] == log[1]["tools"]
    assert out.usage.web_search == 3


def test_a_researcher_conversation_sends_one_tools_array_throughout(ctx, tmp_path):
    """Thinking blocks are bound to the tools array, so web use (even past research.web_max_uses)
    must never shrink max_uses or drop the web tools mid-conversation."""
    from ouroboros.agents.runner import AgentRunner, Tool, ToolOutput, obj_schema
    from ouroboros.safety import Budget
    from ouroboros.util import Trace

    def searched(*blocks, stop, searches=0, fetches=0):
        m = msg(*blocks, stop=stop)
        m.usage.server_tool_use = NS(web_search_requests=searches, web_fetch_requests=fetches)
        return m

    queue = [
        searched(thinking("t1"), server_use("s1"), server_result("s1"), tool("c1", "note", {}), stop="tool_use", searches=1),
        searched(thinking("t2"), server_use("s2"), server_result("s2"), server_use("f2", "web_fetch"), stop="pause_turn",
                 searches=1, fetches=1),
        searched(server_use("s3"), server_result("s3"), tool("c2", "note", {}), stop="tool_use", searches=1),
        searched(thinking("t3"), server_use("s4"), server_result("s4"), tool("c3", "note", {}), stop="tool_use", searches=1),
        msg(thinking("t4"), tool("c4", "finish", {}), stop="tool_use"),
    ]
    log = []
    prov = AnthropicProvider("claude-opus-5-5", client=fake_client(queue, log))
    ctx.providers.for_role = lambda role: prov
    tools = [Tool("note", "note", obj_schema({}), lambda a: ToolOutput("ok")),
             Tool("finish", "finish", obj_schema({}), lambda a: ToolOutput("done", terminal=True))]
    r = AgentRunner(ctx, role="researcher", system="sys", tools=tools, effort="high", max_turns=10, budget=Budget(),
                    trace=Trace(tmp_path / "t.jsonl", ctx.redact), web=WebOptions(allowed_domains=[], max_uses=3))
    res = r.run("go")
    assert res.stop_reason == "finished" and len(log) == 5
    assert r.web_used == 5  # over the allowance, still counted
    assert all(lg["tools"] == log[0]["tools"] for lg in log)
    assert [t.get("max_uses") for t in log[0]["tools"]] == [None, None, 3, 3]


def test_the_stateless_web_count_never_reaches_the_anthropic_tools_array():
    # WebOptions.left is for stateless providers only; the API's tools must not depend on it.
    base = to_api_tools([SPEC], WebOptions(allowed_domains=["arxiv.org"], max_uses=3))
    assert to_api_tools([SPEC], WebOptions(allowed_domains=["arxiv.org"], max_uses=3, left=1)) == base
    assert all("left" not in t for t in base)


def test_openai_sends_max_tokens_only_when_the_user_set_it(monkeypatch):
    from ouroboros.config import LLMConfig
    from ouroboros.llm import make_provider

    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    assert make_provider(LLMConfig(provider="openai", model="gpt-4o")).max_tokens is None
    assert make_provider(LLMConfig(provider="openai", model="gpt-4o", max_tokens=64000)).max_tokens == 64000
    log = []

    def create(**params):
        log.append(params)
        return NS(choices=[NS(message=NS(content="hi", tool_calls=None), finish_reason="stop")], model="gpt-4o", usage=None)

    OpenAIProvider("gpt-4o", client=NS(chat=NS(completions=NS(create=create)))).complete(
        system="s", messages=[{"role": "user", "content": "go"}], tools=[])
    assert "max_completion_tokens" not in log[0] and "max_tokens" not in log[0]
