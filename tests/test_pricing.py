from ouroboros.config import LLMConfig, RoleModel
from ouroboros.llm import ProviderPool, needs_price
from ouroboros.llm.base import Usage
from ouroboros.llm.pricing import base_model, cost_usd, known, priced

M = 1_000_000


def test_cache_reads_use_each_models_own_price():
    reads = Usage(cache_read=M)
    assert abs(cost_usd("claude-opus-5-5", reads) - 0.20) < 1e-9
    assert abs(cost_usd("claude-sonnet-5-5", reads) - 0.10) < 1e-9
    assert abs(cost_usd("claude-fable-5-2", reads) - 0.20) < 1e-9
    assert abs(cost_usd("claude-opus-4-8", reads) - 0.50) < 1e-9
    # Writes are 1.25x input; plain input and output are unchanged.
    assert abs(cost_usd("claude-opus-5-5", Usage(input_tokens=M, output_tokens=M, cache_write=M)) - (4 + 20 + 5)) < 1e-9


def test_haiku_5_5_long_prompt_tier_applies_per_request():
    assert abs(cost_usd("claude-haiku-5-5", Usage(input_tokens=50_000, output_tokens=1000)) - (0.005 + 0.0005)) < 1e-12
    long = Usage(input_tokens=20_000, cache_read=130_000, output_tokens=1000)
    assert abs(cost_usd("claude-haiku-5-5", long) - (0.01 + 0.0065 + 0.0025)) < 1e-12
    # Two continuation requests of 60K each are summed, but neither crossed 100K.
    seg = Usage(input_tokens=60_000)
    seg.prompt_peak = seg.prompt_tokens
    both = seg + seg
    assert both.input_tokens == 120_000 and both.prompt_peak == 60_000
    assert abs(cost_usd("claude-haiku-5-5", both) - 0.012) < 1e-12


def test_web_searches_are_charged():
    assert abs(cost_usd("claude-opus-5-5", Usage(web_search=3, web_fetch=4)) - 0.03) < 1e-12


def test_dated_ids_and_overrides():
    assert base_model("claude-haiku-4-5-20251001") == "claude-haiku-4-5" == base_model("claude-haiku-4-5@20251001")
    assert known("claude-haiku-4-5-20251001")
    assert abs(cost_usd("claude-haiku-4-5-20251001", Usage(input_tokens=M)) - 1.0) < 1e-9
    # The override prices only models the table lacks (cache reads at 0.1x its input price).
    assert abs(cost_usd("claude-opus-5-5", Usage(cache_read=M), (8.0, None)) - 0.20) < 1e-9
    assert abs(cost_usd("claude-opus-5-5", Usage(input_tokens=M, output_tokens=M), (0.0, 0.0)) - 24.0) < 1e-9
    assert abs(cost_usd("gpt-5", Usage(input_tokens=M, cache_read=M, output_tokens=M), (2.0, 8.0)) - 10.2) < 1e-9
    assert cost_usd("gpt-5", Usage(input_tokens=M, output_tokens=M)) == 0.0
    assert not priced("gpt-5") and not priced("gpt-5", (2.0, None)) and priced("gpt-5", (0.0, 0.0))


def test_unpriced_models_are_listed_per_role():
    cfg = LLMConfig(provider="openai", model="gpt-5", roles={"reviewer": RoleModel(provider="anthropic", model="claude-opus-5-5")})
    assert ProviderPool(cfg).unpriced() == [("openai", "gpt-5")]
    assert needs_price(cfg, "openai", "gpt-5") and not needs_price(cfg, "claude-cli", "whatever")
    assert not needs_price(cfg, "mock", "mock")
    assert ProviderPool(LLMConfig(provider="openai", model="llama", price_in=0, price_out=0)).unpriced() == []
    assert ProviderPool(LLMConfig(), override_provider="mock").unpriced() == []


def test_a_free_local_model_override_keeps_claude_roles_priced(ctx, tmp_path):
    """Mixed setup: a free local researcher and Claude for the other roles. Following the
    unpriced_model alert (price_in = price_out = 0) must not make the Claude calls free."""
    from ouroboros.agents.runner import AgentRunner, Tool, ToolOutput, obj_schema
    from ouroboros.llm.base import LLMResponse, ToolCall
    from ouroboros.safety import Budget
    from ouroboros.util import Trace

    llm = ctx.cfg.llm
    llm.provider, llm.model = "anthropic", "claude-opus-5-5"
    llm.roles = {"researcher": RoleModel(provider="openai", model="llama3.1")}
    assert ProviderPool(llm).unpriced() == [("openai", "llama3.1")]
    llm.price_in = llm.price_out = 0.0
    assert ProviderPool(llm).unpriced() == []
    usage = Usage(input_tokens=M, output_tokens=200_000)

    class Fake:
        def __init__(self, name, model):
            self.name, self.model = name, model

        def complete(self, **kw):
            return LLMResponse("", [ToolCall("c", "finish", {})], "tool_use", usage, self.model)

    finish = [Tool("finish", "f", obj_schema({}), lambda a: ToolOutput("ok", terminal=True))]
    costs = {}
    for role, prov in (("reviewer", Fake("anthropic", "claude-opus-5-5")), ("researcher", Fake("openai", "llama3.1"))):
        ctx.providers.for_role = lambda r, p=prov: p
        res = AgentRunner(ctx, role=role, system="s", tools=finish, effort=None, max_turns=2, budget=Budget(),
                          trace=Trace(tmp_path / f"{role}.jsonl", ctx.redact)).run("go")
        costs[role] = res.cost
    assert abs(costs["reviewer"] - 8.0) < 1e-9 and costs["researcher"] == 0.0
    assert abs(ctx.store.spend() - 8.0) < 1e-9
    assert not [e for e in ctx.store.events_since(0) if e["kind"] == "unpriced_model"]
