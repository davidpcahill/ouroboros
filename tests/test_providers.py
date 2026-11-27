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

    p = OpenAIProvider("gpt", client=NS(chat=NS(completions=NS(create=create))))
    r = p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[SPEC])
    assert r.tool_calls[0].input == {"b": 2} and r.stop_reason == "tool_use"
    assert r.usage.input_tokens == 20 and r.usage.cache_read == 10
    assert "max_completion_tokens" in log[0]
    p2 = OpenAIProvider("llama", base_url="http://localhost:11434/v1", client=NS(chat=NS(completions=NS(create=create))))
    p2.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[])
    assert "max_tokens" in log[1]


def test_mock_mutation_changes_one_number():
    code = "A = 0.1\nB = 10\n# C = 5\ndef f(x):\n    return x * 2\n"
    out = mutate_constants(code, random.Random(3))
    diffs = [(a, b) for a, b in zip(code.splitlines(), out.splitlines()) if a != b]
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
        def create(**params):
            raise exc

        p = OpenAIProvider("gpt", client=NS(chat=NS(completions=NS(create=create))))
        with pytest.raises(kind) as info:
            p.complete(system="s", messages=[{"role": "user", "content": "go"}], tools=[])
        assert isinstance(info.value, FatalProviderError) == (kind is FatalProviderError)
