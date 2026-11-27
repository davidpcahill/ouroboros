"""Research tasks: a seed program, an evaluator, and a direction to push the score.

A task directory holds ``task.toml``, ``seed.py`` (the starting program) and
``evaluate.py`` (the grader's scoring code, never shown to agents). Any extra files
in the directory (data, helpers, subdirectories) are copied next to the evaluator at
grading time. Once ``prepare`` has run they are deleted again, with the evaluator and
anything ``prepare`` wrote there, before the solution starts, except the paths listed in
``solution_files``. ``keep_evaluator = true`` turns that deletion off for one task.
"""

from __future__ import annotations

import os
import shutil
import tomllib
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

BUILTIN_DIR = Path(__file__).parent / "builtin_tasks"
TOP_LEVEL_SKIP = {"seed.py", "task.toml", "README.md", "evaluate.py"}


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
    # Support files (or directories of them, relative to the task directory) that stay in
    # the grading directory for the solution to read. Every other support file, and the
    # evaluator, is deleted after prepare() and before the solution starts.
    solution_files: list[str] = Field(default_factory=list)
    # Skip that deletion, and keep the grading directory on the evaluator's import path,
    # for evaluators that start spawn/forkserver worker processes (they re-run
    # evaluate.py from disk). The solution can then read the evaluator and the support
    # files, and plant modules the workers import.
    keep_evaluator: bool = False
    tags: list[str] = Field(default_factory=list)
    path: Path = Path(".")

    @field_validator("solution_files")
    @classmethod
    def _relative_paths(cls, v: list[str]) -> list[str]:
        out = []
        for p in v:
            pp = PurePosixPath(p)
            if pp.is_absolute() or ".." in pp.parts or not pp.parts:
                raise ValueError(f"solution_files: {p!r} must be a path inside the task directory")
            out.append(pp.as_posix())
        return out

    @property
    def seed_code(self) -> str:
        return (self.path / "seed.py").read_text()

    @property
    def evaluator(self) -> Path:
        return self.path / "evaluate.py"

    def support_files(self) -> list[Path]:
        """Every file copied next to the evaluator, subdirectories included.

        The copies land where graded code can read them, so a link is copied only when
        it resolves to a regular file inside the task directory. Hidden entries and
        __pycache__ are left out.
        """
        root = self.path.resolve()
        out = []
        for top, dirs, files in os.walk(root):  # does not descend into linked directories
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
            for name in sorted(files):
                p = Path(top) / name
                if name.startswith(".") or (p.parent == root and name in TOP_LEVEL_SKIP):
                    continue
                target = p.resolve()
                if target.is_file() and root in target.parents:
                    out.append(p)
        return out

    def copy_support_files(self, dest: Path) -> None:
        """Copy support_files() into dest, keeping their paths relative to the task directory."""
        root = self.path.resolve()
        for f in self.support_files():
            target = dest / f.relative_to(root)
            target.parent.mkdir(parents=True, exist_ok=True)
            # Contents and mode only: flags such as Finder's lock would make the copy undeletable.
            shutil.copy(f, target)

    def solution_can_read(self, rel: str) -> bool:
        """Is this support file (a path relative to the task directory) kept for the solution?"""
        return any(rel == k or rel.startswith(k + "/") for k in self.solution_files)

    def hidden_support_files(self) -> list[str]:
        """Support files to delete before the solution starts, relative to the task directory."""
        root = self.path.resolve()
        rels = (f.relative_to(root).as_posix() for f in self.support_files())
        return [r for r in rels if not self.solution_can_read(r)]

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
        files = ""
        if self.solution_files:
            files = "Files your program can read while it is graded: " + ", ".join(f"`{p}`" for p in self.solution_files) + "\n"
        return (
            f"# {self.title}\n\n"
            f"Task id: `{self.name}`  |  Objective: **{self.direction}** the score ({arrow})\n"
            f"Program file: `{self.entry}`  |  Grading time limit: {self.timeout_s}s\n"
            f"Development seeds (used by the `evaluate` tool): {self.dev_seeds}\n"
            f"Final scores come from hidden held-out seeds.\n"
            f"{files}\n"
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
