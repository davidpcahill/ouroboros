"""USD cost accounting. Prices are per million tokens (input, output)."""

from __future__ import annotations

from ouroboros.llm.base import Usage

PRICES: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-haiku-4-5": (1.0, 5.0),
    "mock": (0.0, 0.0),
}

CACHE_WRITE_MULT = 1.25
CACHE_READ_MULT = 0.10


def cost_usd(model: str, usage: Usage, override: tuple[float | None, float | None] = (None, None)) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    if override[0] is not None:
        pin = override[0]
    if override[1] is not None:
        pout = override[1]
    total = (
        usage.input_tokens * pin
        + usage.cache_write * pin * CACHE_WRITE_MULT
        + usage.cache_read * pin * CACHE_READ_MULT
        + usage.output_tokens * pout
    )
    return total / 1_000_000


def known(model: str) -> bool:
    return model in PRICES
