"""Research tasks: a seed program, an evaluator, and a direction to push the score.

A task directory holds ``task.toml``, ``seed.py`` (the starting program) and
``evaluate.py`` (the grader's scoring code, never shown to agents). Any extra files
in the directory (data, helpers) are copied next to the evaluator at grading time.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

BUILTIN_DIR = Path(__file__).parent / "builtin_tasks"


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    title: str
    description: str
    direction: Literal["maximize", "minimize"]
    entry: str = "solution.py"
    timeout_s: int = Field(120, ge=1)
    dev_seeds: list[int] = Field(default_factory=lambda: [1, 2, 3])
    # Normalised gain = improvement / gain_scale (default: |baseline|).
    gain_scale: float | None = Field(None, gt=0)
    # Scores outside these bounds are impossible and the grader rejects them.
    score_bounds: tuple[float, float] | None = None
    image: str | None = None
    integrity_allow: list[str] = Field(default_factory=list)
    integrity_forbid_modules: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    path: Path = Path(".")

    @property
    def seed_code(self) -> str:
        return (self.path / "seed.py").read_text()

    @property
    def evaluator(self) -> Path:
        return self.path / "evaluate.py"

    def support_files(self) -> list[Path]:
        skip = {"seed.py", "task.toml", "README.md", "evaluate.py"}
        return [p for p in self.path.iterdir() if p.is_file() and p.name not in skip and not p.name.startswith(".")]

    def better(self, a: float | None, b: float | None) -> bool:
        """Is score a strictly better than score b?"""
        if a is None:
            return False
        if b is None:
            return True
        return a > b if self.direction == "maximize" else a < b

    def gain(self, baseline: float | None, score: float | None) -> float:
        """Normalised improvement over baseline, clipped to [-1, 2]."""
        if baseline is None or score is None:
            return 0.0
        delta = score - baseline if self.direction == "maximize" else baseline - score
        scale = self.gain_scale or max(abs(baseline), 1e-9)
        return max(-1.0, min(2.0, delta / scale))

    def brief(self) -> str:
        """The TASK.md agents see. No evaluator source, no holdout seeds."""
        arrow = "higher is better" if self.direction == "maximize" else "lower is better"
        return (
            f"# {self.title}\n\n"
            f"Task id: `{self.name}`  |  Objective: **{self.direction}** the score ({arrow})\n"
            f"Program file: `{self.entry}`  |  Grading time limit: {self.timeout_s}s\n"
            f"Development seeds (used by the `evaluate` tool): {self.dev_seeds}\n"
            f"Final scores come from hidden held-out seeds.\n\n"
            f"{self.description.strip()}\n"
        )


def load_task(path: Path) -> TaskSpec:
    with (path / "task.toml").open("rb") as fh:
        raw = tomllib.load(fh)
    raw["path"] = path.resolve()
    spec = TaskSpec.model_validate(raw)
    for needed in ("seed.py", "evaluate.py"):
        if not (path / needed).exists():
            raise FileNotFoundError(f"task {spec.name}: missing {needed}")
    return spec


def discover_tasks(extra_dirs: list[Path] | None = None) -> dict[str, TaskSpec]:
    tasks: dict[str, TaskSpec] = {}
    roots = [BUILTIN_DIR, *(extra_dirs or [])]
    for root in roots:
        if not root.exists():
            continue
        candidates = [root] if (root / "task.toml").exists() else sorted(p for p in root.iterdir() if (p / "task.toml").exists())
        for d in candidates:
            t = load_task(d)
            tasks[t.name] = t  # later directories override built-ins
    return tasks
