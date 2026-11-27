"""Grader protocol helper. The harness writes this file next to every evaluator as
``ouro_eval.py``; evaluators call :func:`run`.

Protocol (designed so the graded program cannot forge or steer its own score):

1. The harness sends one JSON line on stdin: ``{"nonce": ..., "seeds": [...]}``.
   It is read *before* the solution is imported, so the solution never sees the
   nonce or the (possibly hidden) seeds.
2. ``prepare(seed)`` builds every seed's data before the solution is imported, so
   the solution cannot monkeypatch the generators.
3. ``evaluate(solution_module, data)`` scores the solution and returns
   ``(score, metrics)``.
4. The result line carries the nonce and is written straight to fd 1, then the
   process exits with ``os._exit`` so no solution code (atexit hooks, finalizers,
   threads) can run after it.
"""

import importlib.util
import json
import math
import os
import sys
import traceback

_dumps = json.dumps
_isfinite = math.isfinite
_write = os.write
_exit = os._exit
_format_exc = traceback.format_exc


def _read_request():
    line = sys.stdin.readline()
    req = json.loads(line) if line.strip() else {}
    return str(req.get("nonce", "")), [int(s) for s in req.get("seeds", [0])]


def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(prepare, evaluate):
    nonce, seeds = _read_request()
    path = sys.argv[1] if len(sys.argv) > 1 else "solution.py"
    out = {"nonce": nonce}
    try:
        data = [(s, prepare(s)) for s in seeds]
        mod = load_solution(path)
        scores, per_seed = [], []
        for s, d in data:
            score, metrics = evaluate(mod, d)
            score = float(score)
            if not _isfinite(score):
                raise ValueError(f"non-finite score on seed {s}")
            scores.append(score)
            per_seed.append({"seed": s, "score": score, **(metrics or {})})
        out["score"] = sum(scores) / len(scores)
        out["metrics"] = {"per_seed": per_seed}
    except BaseException as e:  # SystemExit/KeyboardInterrupt from solution code included
        out.pop("score", None)
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = _format_exc()[-3000:]
    try:
        payload = _dumps(out, default=str)
    except Exception as e:  # metrics that cannot serialise
        payload = _dumps({"nonce": nonce, "score": out.get("score"), "error": out.get("error"), "metrics_error": str(e)})
    _write(1, ("\n" + payload + "\n").encode())
    _exit(0)
