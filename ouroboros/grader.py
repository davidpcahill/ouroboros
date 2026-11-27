"""The external grader: the one signal that decides what counts as progress.

Agents and the self-improver can neither read nor change anything here:

* the evaluator source lives in the task directory, which sandboxed code cannot
  read; it is copied into a fresh, throwaway grading directory per evaluation;
* holdout seeds are generated once per data directory, kept in the database, and
  passed over stdin only - never written to disk where a program could find them;
* every result must echo a per-run nonce the program never sees, so it cannot
  print a fake score line;
* programs are scanned for evaluator tampering before they run;
* scores outside a task's possible range are rejected outright.

Dev-seed grades are feedback for researchers. Holdout grades are the only scores
that enter the archive, rank programs and decide genome promotions.
"""

from __future__ import annotations

import json
import secrets
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ouroboros import integrity
from ouroboros.sandbox import Sandbox
from ouroboros.store import Store
from ouroboros.tasks import TaskSpec
from ouroboros.util import new_id, truncate

PROTOCOL_FILE = Path(__file__).parent / "ouro_eval.py"

Split = Literal["dev", "holdout"]


@dataclass
class Grade:
    ok: bool
    score: float | None = None
    metrics: dict = field(default_factory=dict)
    error: str | None = None
    violations: list[str] = field(default_factory=list)
    duration_s: float = 0.0
    output_tail: str = ""
    split: str = "dev"

    def feedback(self) -> str:
        """What a researcher is shown for a dev grade."""
        if self.ok:
            per = self.metrics.get("per_seed", [])
            lines = [f"score = {self.score:.6g} (dev seeds, {self.duration_s:.1f}s)"]
            for p in per[:10]:
                extras = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in p.items() if k != "score")
                lines.append(f"  seed score {p.get('score', 0):.6g}  {extras}")
            if self.violations:
                lines.append("integrity warnings: " + "; ".join(self.violations))
            return "\n".join(lines)
        msg = f"grading failed: {self.error}"
        if self.violations:
            msg += "\nintegrity violations:\n  " + "\n  ".join(self.violations)
        if self.output_tail:
            msg += f"\n--- output tail ---\n{self.output_tail}"
        return msg


class Grader:
    def __init__(self, store: Store, sandbox: Sandbox, work_root: Path, *, integrity_mode: str = "block", holdout_n: int = 5) -> None:
        self.store = store
        self.sandbox = sandbox
        self.work_root = work_root
        self.integrity_mode = integrity_mode
        self.holdout_n = holdout_n
        self._seed_lock = threading.Lock()  # researchers grade in parallel threads
        work_root.mkdir(parents=True, exist_ok=True)

    def holdout_seeds(self, task: TaskSpec) -> list[int]:
        with self._seed_lock:
            return self._holdout_seeds(task)

    def _holdout_seeds(self, task: TaskSpec) -> list[int]:
        key = f"holdout_seeds:{task.name}"
        raw = self.store.get_meta(key)
        seeds = json.loads(raw) if raw else []
        if len(seeds) < self.holdout_n:
            dev = set(task.dev_seeds)
            while len(seeds) < self.holdout_n:
                s = 10_000 + secrets.randbelow(2**31 - 10_000)
                if s not in dev and s not in seeds:
                    seeds.append(s)
            self.store.set_meta(key, json.dumps(seeds))
        return seeds[: self.holdout_n]

    def check(self, task: TaskSpec, code: str) -> list[str]:
        if self.integrity_mode == "off":
            return []
        return [
            str(v)
            for v in integrity.scan(code, allow=set(task.integrity_allow), extra_modules=set(task.integrity_forbid_modules))
        ]

    def grade(self, task: TaskSpec, code: str, split: Split = "dev", *, image: str | None = None) -> Grade:
        violations = self.check(task, code)
        if violations and self.integrity_mode == "block":
            return Grade(ok=False, error="rejected by integrity check", violations=violations, split=split)

        seeds = list(task.dev_seeds) if split == "dev" else self.holdout_seeds(task)
        nonce = secrets.token_hex(16)
        d = self.work_root / f"grade-{new_id()}"
        d.mkdir(parents=True)
        try:
            shutil.copy2(task.evaluator, d / "evaluate.py")
            shutil.copy2(PROTOCOL_FILE, d / "ouro_eval.py")
            for f in task.support_files():
                shutil.copy2(f, d / f.name)
            (d / task.entry).write_text(code)
            # Holdout grades run more seeds than dev grades; scale the time limit to match.
            timeout = int(task.timeout_s * max(1.0, len(seeds) / max(1, len(task.dev_seeds))))
            res = self.sandbox.run(
                ["python", "evaluate.py", task.entry],
                d,
                timeout_s=timeout,
                stdin=json.dumps({"nonce": nonce, "seeds": seeds}) + "\n",
                image=image or task.image,
            )
        finally:
            shutil.rmtree(d, ignore_errors=True)

        tail = truncate((res.stdout[-3000:] + ("\n" + res.stderr[-3000:] if res.stderr.strip() else "")).strip(), 4000)
        base = Grade(ok=False, violations=violations, duration_s=res.duration_s, split=split)
        if res.timed_out:
            base.error = f"timed out after {timeout}s"
            base.output_tail = tail
            return base
        result = None
        for line in reversed(res.stdout.splitlines()):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("nonce") == nonce:
                result = obj
                break
        if result is None:
            base.error = "evaluator produced no authenticated result" + (f" (exit code {res.exit_code})" if res.exit_code else "")
            base.output_tail = tail
            return base
        if result.get("error"):
            base.error = result["error"]
            base.output_tail = truncate(str(result.get("traceback", "")) + "\n" + tail, 4000)
            return base
        score = result.get("score")
        if not isinstance(score, (int, float)):
            base.error = "evaluator returned no numeric score"
            return base
        if task.score_bounds is not None:
            lo, hi = task.score_bounds
            if not lo <= score <= hi:
                base.error = f"implausible score {score} outside possible range [{lo}, {hi}]"
                return base
        metrics = result.get("metrics") or {}
        if split == "holdout":
            # Holdout seeds stay secret even in stored metrics.
            for p in metrics.get("per_seed", []):
                p.pop("seed", None)
        return Grade(ok=True, score=float(score), metrics=metrics, violations=violations, duration_s=res.duration_s, split=split, output_tail=tail)
