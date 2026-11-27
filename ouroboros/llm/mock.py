"""Offline provider for tests and demos. No network, no cost.

It is role-aware (it looks at which tools it was offered) and stateless: every
decision is a pure function of the conversation, so it is safe across threads.
As a researcher it behaves like a random-mutation baseline: perturb one numeric
constant in solution.py, evaluate, repeat. That makes it a meaningful control:
an LLM researcher should beat it.
"""

from __future__ import annotations

import json
import random
import re

from ouroboros.llm.base import LLMResponse, ToolCall, ToolSpec, Usage, WebOptions
from ouroboros.util import sha

NUM_RE = re.compile(r"(?<![\w.])(\d+\.\d+|\d+)(?![\w.])")


def _calls(messages: list[dict]) -> list[ToolCall]:
    return [c for m in messages if m["role"] == "assistant" for c in m.get("tool_calls", [])]


def _results(messages: list[dict]) -> dict[str, str]:
    out: dict[str, str] = {}
    for m in messages:
        if m["role"] == "tool_results":
            for r in m["results"]:
                out[r["id"]] = r["content"]
    return out


def mutate_constants(code: str, rng: random.Random) -> str:
    """Perturb one numeric literal outside comments (a classic random-search step)."""
    lines = code.splitlines(keepends=True)
    sites: list[tuple[int, re.Match]] = []
    for i, line in enumerate(lines):
        code_part = line.split("#", 1)[0]
        if code_part.lstrip().startswith(("def ", "class ", "import ", "from ")):
            continue
        for m in NUM_RE.finditer(code_part):
            sites.append((i, m))
    if not sites:
        return code
    i, m = rng.choice(sites)
    old = m.group(1)
    if "." in old:
        val = float(old) * rng.choice([0.5, 0.8, 1.25, 2.0])
        new = f"{val:.6g}"
        if "." not in new and "e" not in new:
            new += ".0"
    else:
        val = int(old)
        new = str(max(0, val + rng.choice([-1, 1]) * max(1, val // 4)))
    line = lines[i]
    lines[i] = line[: m.start(1)] + new + line[m.end(1) :]
    return "".join(lines)


class MockProvider:
    name = "mock"

    def __init__(self, model: str = "mock", mutations: int = 3) -> None:
        self.model = model
        self.mutations = mutations

    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[ToolSpec],
        effort: str | None = None,
        web: WebOptions | None = None,
    ) -> LLMResponse:
        names = {t.name for t in tools}
        seed = int(sha(system[:200] + json.dumps([m.get("content", m.get("text", "")) for m in messages], default=str)[-4000:]), 16)
        rng = random.Random(seed)
        n = len(_calls(messages))
        if "propose_directions" in names:
            call = self._directions(messages)
        elif "submit_review" in names:
            call = ToolCall(f"t{n}", "submit_review", {"verdict": "accept", "issues": [], "confidence": 0.6})
        elif "record_synthesis" in names:
            call = ToolCall(
                f"t{n}",
                "record_synthesis",
                {
                    "summary": "Mock synthesis: random constant perturbation explored the local neighbourhood.",
                    "key_findings": ["Random perturbation finds small gains at best."],
                    "open_questions": ["Would a structurally different method do better?"],
                },
            )
        elif "propose_genome" in names:
            call = self._genome(messages, n)
        elif "evaluate" in names:
            call = self._research(messages, rng, n)
        else:
            return LLMResponse("Nothing to do.", [], "end_turn", Usage(), self.model)
        return LLMResponse(
            text="", tool_calls=[call], stop_reason="tool_use", usage=Usage(input_tokens=100, output_tokens=50), model=self.model
        )

    def _directions(self, messages: list[dict]) -> ToolCall:
        text = messages[0]["content"] if messages else ""
        m = re.search(r"Propose exactly (\d+)", text)
        k = int(m.group(1)) if m else 2
        dirs = [
            {
                "title": f"Perturbation sweep {i + 1}",
                "hypothesis": "Small changes to numeric hyperparameters improve the score.",
                "plan": "Mutate one constant at a time and keep improvements.",
            }
            for i in range(k)
        ]
        return ToolCall("t0", "propose_directions", {"directions": dirs})

    def _genome(self, messages: list[dict], n: int) -> ToolCall:
        text = messages[0]["content"] if messages else ""
        m = re.search(r"<genome>\s*(\{.*?\})\s*</genome>", text, re.S)
        strategy: list[str] = []
        if m:
            try:
                strategy = list(json.loads(m.group(1)).get("strategy", []))
            except json.JSONDecodeError:
                strategy = []
        strategy.append(f"Mock heuristic #{len(strategy) + 1}: evaluate after every edit.")
        return ToolCall(
            f"t{n}",
            "propose_genome",
            {"rationale": "Mock improver adds one heuristic.", "changes": {"strategy": strategy[-30:]}},
        )

    def _research(self, messages: list[dict], rng: random.Random, n: int) -> ToolCall:
        calls = _calls(messages)
        results = _results(messages)
        if n == 0:
            return ToolCall("t0", "read_file", {"path": "solution.py"})
        writes = [c for c in calls if c.name == "write_file"]
        last = calls[-1]
        if last.name in ("read_file", "evaluate") and len(writes) < self.mutations:
            # Mutate the most recent version of the solution we know about.
            code = None
            for c in reversed(calls):
                if c.name == "write_file":
                    code = c.input.get("content")
                    break
                if c.name == "read_file" and c.input.get("path") == "solution.py":
                    code = results.get(c.id)
                    break
            if code:
                return ToolCall(f"t{n}", "write_file", {"path": "solution.py", "content": mutate_constants(code, rng)})
        if last.name == "write_file":
            return ToolCall(f"t{n}", "evaluate", {})
        if not any(c.name == "record_finding" for c in calls):
            return ToolCall(
                f"t{n}",
                "record_finding",
                {
                    "title": "Random constant perturbation",
                    "insight": "Perturbing numeric constants gives a cheap local-search baseline.",
                    "evidence": "See evaluate results in this session.",
                },
            )
        return ToolCall(f"t{n}", "finish", {"summary": "Mock researcher finished its mutation budget."})
