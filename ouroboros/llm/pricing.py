"""USD cost accounting. Prices are USD per million tokens: (input, output, cache read).

Cache reads are priced per model because the discount differs: 0.1x input on most
models, 0.05x on Opus 5.5 and Sonnet 5.5, 0.025x on Fable / Mythos 5.1 and 5.2.
"""

from __future__ import annotations

import re

from ouroboros.llm.base import Usage

PRICES: dict[str, tuple[float, float, float]] = {
    "claude-fable-5-2": (8.0, 40.0, 0.20),
    "claude-mythos-5-2": (8.0, 40.0, 0.20),
    "claude-fable-5-1": (10.0, 50.0, 0.25),
    "claude-mythos-5-1": (10.0, 50.0, 0.25),
    "claude-fable-5": (10.0, 50.0, 1.00),
    "claude-mythos-5": (10.0, 50.0, 1.00),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 0.50),
    "claude-opus-4-8": (5.0, 25.0, 0.50),
    "claude-opus-4-7": (5.0, 25.0, 0.50),
    "claude-opus-4-6": (5.0, 25.0, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10),
    "claude-sonnet-5": (2.0, 10.0, 0.20),
    "claude-sonnet-4-6": (3.0, 15.0, 0.30),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-haiku-4-5": (1.0, 5.0, 0.10),
    "mock": (0.0, 0.0, 0.0),
}

# A request whose prompt is longer than the threshold is billed on a second rate card.
LONG_PROMPT: dict[str, tuple[int, tuple[float, float, float]]] = {
    "claude-haiku-5-5": (100_000, (0.50, 2.50, 0.05)),
}

CACHE_WRITE_MULT = 1.25  # 5-minute TTL, the only one the providers request
CACHE_READ_MULT = 0.10  # for price overrides on models the table lacks
WEB_SEARCH_USD = 0.01  # $10 per 1,000 searches; web fetch is not metered

_DATE_SUFFIX = re.compile(r"[-@]\d{8}$")


def base_model(model: str) -> str:
    """claude-haiku-4-5-20251001 (or @20251001) -> claude-haiku-4-5."""
    return _DATE_SUFFIX.sub("", model or "")


def cost_usd(model: str, usage: Usage, override: tuple[float | None, float | None] = (None, None)) -> float:
    """USD for one call. ``override`` (llm.price_in, llm.price_out) prices only models the
    table lacks: a mixed setup that sets it for a local model keeps its Claude prices."""
    name = base_model(model)
    pin, pout, pread = PRICES.get(name, (0.0, 0.0, 0.0))
    tier = LONG_PROMPT.get(name)
    if tier is not None and (usage.prompt_peak or usage.prompt_tokens) > tier[0]:
        pin, pout, pread = tier[1]
    if name not in PRICES:
        if override[0] is not None:
            pin = override[0]
            pread = pin * CACHE_READ_MULT
        if override[1] is not None:
            pout = override[1]
    total = (
        usage.input_tokens * pin
        + usage.cache_write * pin * CACHE_WRITE_MULT
        + usage.cache_read * pread
        + usage.output_tokens * pout
    )
    return total / 1_000_000 + usage.web_search * WEB_SEARCH_USD


def known(model: str) -> bool:
    return base_model(model) in PRICES


def priced(model: str, override: tuple[float | None, float | None] = (None, None)) -> bool:
    """True when every token of this model has a price: from the table, or else from the override."""
    return known(model) or (override[0] is not None and override[1] is not None)
