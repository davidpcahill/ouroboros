from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import pytest

from ouroboros.config import Config
from ouroboros.context import Context, build_context
from ouroboros.llm.base import LLMResponse, ToolCall, Usage

REFERENCE = Path(__file__).parent / "reference"


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    c = Config()
    c.data_dir = tmp_path / "data"
    c.git = False
    c.llm.provider = "mock"
    c.sandbox.backend = "local"
    c.research.holdout_seeds = 2
    c.research.web = "off"
    c.research.max_turns = 12
    c.swarm.max_workers = 2
    c.swarm.max_parallel = 2
    c.budget.max_total_usd = 0
    c.budget.max_daily_usd = 0
    return c


@pytest.fixture
def ctx(cfg: Config):
    c = build_context(cfg, provider="mock", sandbox_backend="local")
    yield c
    c.store.close()


class Scripted:
    """A provider that replays a fixed script of responses (or callables of the messages)."""

    name = "scripted"
    model = "scripted"

    def __init__(self, steps: list[LLMResponse | Callable[[list[dict]], LLMResponse]], usage: Usage | None = None) -> None:
        self.steps = list(steps)
        self.seen: list[list[dict]] = []
        self.usage = usage or Usage(input_tokens=10, output_tokens=5)

    def complete(self, *, system: str, messages: list[dict], tools: list, effort: Any = None, web: Any = None) -> LLMResponse:
        self.seen.append(list(messages))
        if not self.steps:
            return LLMResponse("done", [], "end_turn", self.usage, self.model)
        step = self.steps.pop(0)
        return step(messages) if callable(step) else step


def call(name: str, i: int = 0, **inp: Any) -> LLMResponse:
    return LLMResponse("", [ToolCall(f"c{i}-{name}", name, inp)], "tool_use", Usage(input_tokens=10, output_tokens=5), "scripted")


def use_provider(ctx: Context, provider: Any) -> None:
    ctx.providers.for_role = lambda role: provider  # type: ignore[method-assign]
