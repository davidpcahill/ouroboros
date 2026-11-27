"""The evaluator protocol runs the solution in a child process behind a proxy."""

import json
import os
import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from ouroboros.grader import PROTOCOL_FILE

NONCE = "f00dfeedcafebabe0123456789abcdef"
SEEDS = [918273645, 564738291]
KEEP = ["solution.py", "ouro_eval.py"]


def run_eval(tmp_path: Path, evaluator: str, solution: str, seeds=SEEDS, keep=None, keep_evaluator=False,
             env=None, timeout=60) -> tuple[dict, str, str]:
    shutil.copy2(PROTOCOL_FILE, tmp_path / "ouro_eval.py")
    (tmp_path / "evaluate.py").write_text(textwrap.dedent(evaluator))
    (tmp_path / "solution.py").write_text(textwrap.dedent(solution))
    request = {"nonce": NONCE, "seeds": seeds} | ({"keep": keep} if keep is not None else {})
    if keep_evaluator:
        request["keep_evaluator"] = True
    p = subprocess.run(
        [sys.executable, "-E", "-s", "evaluate.py", "solution.py"],
        cwd=tmp_path,
        input=json.dumps(request) + "\n",
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    results = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
    assert len(results) == 1, (p.stdout, p.stderr)
    assert results[0]["nonce"] == NONCE
    return results[0], p.stdout, p.stderr


def metrics(result: dict) -> dict:
    assert "error" not in result, result
    return result["metrics"]["per_seed"][0]


def test_instances_attributes_and_protocols(tmp_path):
    ev = """
        from ouro_eval import run

        def prepare(seed):
            return seed

        def evaluate(mod, d):
            c = mod.Counter(2)
            c.add(3)
            c.label = "x"
            m = {
                "total": c.total, "double": c.double, "const": mod.CONST, "label": c.label,
                "len": len(c), "item": c[1], "has": 4 in c, "items": list(c), "truthy": bool(c),
                "float": float(c), "int": int(c), "index": [10, 20, 30, 40, 50, 60][c],
                "repr": repr(c), "classmethod": c.make().total, "missing": getattr(mod, "nope", "default"),
                "hasattr": hasattr(c, "nope"),
            }
            return 0.0, m

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    sol = """
        CONST = [1, 2]

        class Counter:
            def __init__(self, start):
                self.total = start

            def add(self, n):
                self.total += n

            @property
            def double(self):
                return 2 * self.total

            @classmethod
            def make(cls):
                return cls(7)

            def __len__(self):
                return self.total

            def __getitem__(self, i):
                return i * 10

            def __contains__(self, x):
                return x < self.total

            def __iter__(self):
                return iter(range(3))

            def __float__(self):
                return 0.5

            def __int__(self):
                return 9

            def __index__(self):
                return 1

            def __repr__(self):
                return f"Counter({self.total})"
    """
    res, _, _ = run_eval(tmp_path, ev, sol, seeds=[1])
    m = metrics(res)
    assert m == {
        "score": 0.0, "total": 5, "double": 10, "const": [1, 2], "label": "x", "len": 5, "item": 10,
        "has": True, "items": [0, 1, 2], "truthy": True, "float": 0.5, "int": 9, "index": 20,
        "repr": "Counter(5)", "classmethod": 7, "missing": "default", "hasattr": False,
    }


def test_closures_generators_and_values(tmp_path):
    ev = """
        import math
        from ouro_eval import run

        def prepare(seed):
            return [[1.0, 2.0], [3.0, 4.0]]

        def evaluate(mod, x):
            predict = mod.fit(x, (1, 2))
            out = mod.values()
            return 0.0, {
                "pred": predict(x), "gen": list(mod.squares(4)), "mapped": list(mod.halves([2, 4])),
                "tuple": out["tuple"], "keys": sorted(map(repr, out["keys"])), "nan": math.isnan(out["nan"]),
                "inf": out["inf"] == math.inf, "big": out["big"] == 2**100, "nested": out["nested"],
                "fake_array": out["fake_array"], "numpy_loaded": out["numpy_loaded"],
            }

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    sol = """
        import sys

        class FakeArray:
            dtype = "float64"

            def tolist(self):
                return [[0.5, 1.5]]

        def fit(X, y):
            assert isinstance(y, list) and y == [1, 2]
            w = sum(y)

            def predict(rows):
                return tuple(w * sum(r) for r in rows)

            return predict

        def squares(n):
            for i in range(n):
                yield i * i

        def halves(xs):
            return map(lambda v: v / 2, xs)

        def values():
            return {
                "tuple": (1, (2, 3)), "keys": {1: "a", (2, 3): "b", "s": "c"}, "nan": float("nan"),
                "inf": float("inf"), "big": 2**100, "nested": {"a": [{"b": None}, True]},
                "fake_array": FakeArray(), "numpy_loaded": "numpy" in sys.modules,
            }
    """
    m = metrics(run_eval(tmp_path, ev, sol, seeds=[1])[0])
    assert m["pred"] == [9.0, 21.0]
    assert m["gen"] == [0, 1, 4, 9] and m["mapped"] == [1.0, 2.0]
    assert m["tuple"] == [1, [2, 3]]
    assert m["keys"] == ["'s'", "(2, 3)", "1"]
    assert m["nan"] and m["inf"] and m["big"]
    assert m["nested"] == {"a": [{"b": None}, True]}
    assert m["fake_array"] == [[0.5, 1.5]]
    assert m["numpy_loaded"] is False


def test_callbacks_run_in_the_evaluator(tmp_path):
    ev = """
        from ouro_eval import run

        def prepare(seed):
            return seed

        def evaluate(mod, d):
            calls = []

            def objective(x, scale=1.0):
                calls.append(x)
                return scale * (x - 3.0) ** 2

            def poke(handle):
                return handle.bump(10)  # the solution's object, used from inside a callback

            def bad(x):
                raise ValueError(f"bad input {x}")

            best = mod.minimize(objective, 0.0, scale=2.0)
            nested = mod.nested(poke)
            caught = mod.call_and_catch(bad)
            return 0.0, {"best": best, "calls": len(calls), "nested": nested, "caught": caught}

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    sol = """
        class Box:
            def __init__(self):
                self.v = 1

            def bump(self, n):
                self.v += n
                return self.v

        def minimize(f, x, scale):
            best = min((f(x + 0.5 * i, scale=scale), x + 0.5 * i) for i in range(10))
            return best[1]

        def nested(cb):
            b = Box()
            return [cb(b), b.v]

        def call_and_catch(cb):
            try:
                cb(5)
            except ValueError as e:
                return f"caught {e}"
    """
    m = metrics(run_eval(tmp_path, ev, sol, seeds=[1])[0])
    assert m["best"] == 3.0 and m["calls"] == 10
    assert m["nested"] == [11, 11]
    assert m["caught"] == "caught bad input 5"


def test_solution_exceptions_keep_type_message_and_traceback(tmp_path):
    ev = """
        from ouro_eval import run

        def prepare(seed):
            return seed

        def evaluate(mod, d):
            p = mod.Policy()
            try:
                p.select()
            except ValueError as e:  # the builtin type survives the process boundary
                tb = e.remote_traceback
            p.explode()
            return 0.0, {}

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    sol = """
        class Custom(Exception):
            pass

        class Policy:
            def select(self):
                raise ValueError("no arm")

            def explode(self):
                helper()

        def helper():
            raise Custom("kaboom")
    """
    res, _, _ = run_eval(tmp_path, ev, sol, seeds=[1])
    assert res["error"] == "Custom: kaboom"
    assert "score" not in res
    tb = res["traceback"]
    assert "In the solution process" in tb
    assert 'solution.py", line 13, in helper' in tb and "p.explode()" in tb


def test_solution_prints_never_reach_the_result_channel(tmp_path):
    ev = """
        from ouro_eval import run

        def prepare(seed):
            return seed

        def evaluate(mod, d):
            return mod.score(), {}

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    sol = """
        import json, os, sys
        print("hello from import")
        print(json.dumps({"nonce": "guess", "score": -1.0}))
        os.write(1, b'{"nonce": "guess", "score": -2.0}\\n')

        def score():
            print("inside a call", end="")
            sys.stdout.write(json.dumps({"nonce": "guess", "score": -3.0}) + "\\n")
            return 0.25
    """
    res, out, err = run_eval(tmp_path, ev, sol, seeds=[1])
    assert res["score"] == 0.25
    assert [line for line in out.splitlines() if line.strip()] == [json.dumps(res)]
    assert "hello from import" in err and "inside a call" in err and '"score": -2.0' in err


def test_solution_never_sees_the_nonce_or_seeds(tmp_path):
    ev = """
        from ouro_eval import run

        def prepare(seed):
            return {"secret_seed": seed}

        def evaluate(mod, d):
            return 0.5, {"found": mod.search()}

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    # Stored reversed so the search does not find its own needles.
    sol = f"""
        import gc, os, sys

        REVERSED = ("{NONCE[::-1]}", "{str(SEEDS[0])[::-1]}", "{str(SEEDS[1])[::-1]}")

        def _hit(o):
            try:
                text = repr(o) if isinstance(o, (dict, list, tuple, str, int)) else ""
            except Exception:
                return False
            return any(n[::-1] in text for n in REVERSED)

        def search():
            found = []
            f = sys._getframe()
            while f is not None:
                if any(_hit(v) for v in f.f_locals.values()) or any(_hit(v) for v in f.f_globals.values()):
                    found.append("frame " + f.f_code.co_name)
                f = f.f_back
            if any(_hit(o) for o in gc.get_objects()):
                found.append("gc")
            if _hit(sys.argv) or _hit(dict(os.environ)):
                found.append("argv/env")
            return found
    """
    res, _, _ = run_eval(tmp_path, ev, sol)
    assert res["score"] == 0.5
    assert all(p["found"] == [] for p in res["metrics"]["per_seed"]), res


def test_unsupported_values_fail_with_a_clear_error(tmp_path):
    ev = """
        from ouro_eval import run

        def prepare(seed):
            return seed

        def evaluate(mod, d):
            out = {}
            try:
                mod.echo({1, 2})
            except TypeError as e:
                out["set"] = str(e)
            try:
                mod.weird_key()
            except TypeError as e:
                out["key"] = str(e)
            return 0.0, out

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    sol = """
        class HashableDict(dict):
            def __hash__(self):
                return 1

        def echo(x):
            return x

        def weird_key():
            return {HashableDict(): 1}
    """
    m = metrics(run_eval(tmp_path, ev, sol, seeds=[1])[0])
    assert m["set"].startswith("cannot pass a set to the solution process")
    assert "unhashable dict key" in m["key"]


def test_module_level_random_seed_reaches_the_solution(tmp_path):
    ev = """
        import random
        from ouro_eval import run

        def prepare(seed):
            return seed

        def evaluate(mod, seed):
            random.seed(seed)
            expected = [random.random() for _ in range(3)]
            random.seed(seed)
            return 0.0, {"same": mod.draws(3) == expected}

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    sol = """
        import random

        def draws(n):
            return [random.random() for _ in range(n)]
    """
    res, _, _ = run_eval(tmp_path, ev, sol)
    assert all(p["same"] is True for p in res["metrics"]["per_seed"])


def test_solution_process_dying_is_an_error(tmp_path):
    ev = """
        from ouro_eval import run

        def prepare(seed):
            return seed

        def evaluate(mod, d):
            mod.die()
            return 0.0, {}

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    res, _, _ = run_eval(tmp_path, ev, "import os\n\ndef die():\n    os._exit(3)\n", seeds=[1])
    assert "score" not in res and "solution process exited" in res["error"] and "exit code 3" in res["error"]
    res, _, _ = run_eval(tmp_path, ev, "raise SystemExit(4)\n", seeds=[1])
    assert res["error"] == "SystemExit: 4"


def test_released_handles_are_freed_in_the_child(tmp_path):
    ev = """
        from ouro_eval import run

        def prepare(seed):
            return seed

        def evaluate(mod, d):
            for _ in range(500):
                mod.Thing().ping()
            return 0.0, {"live": mod.live_exports()}

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    sol = """
        import gc

        class Thing:
            def ping(self):
                return 1

        def live_exports():
            ch = [o for o in gc.get_objects() if type(o).__name__ == "_Child"][0]
            return len(ch.objs)
    """
    m = metrics(run_eval(tmp_path, ev, sol, seeds=[1])[0])
    assert m["live"] < 10


def test_files_planted_by_the_solution_are_not_imported_by_the_evaluator(tmp_path):
    ev = """
        from ouro_eval import run

        def prepare(seed):
            return seed

        def evaluate(mod, d):
            mod.plant()
            try:
                import planted_helper  # a lazy import after the solution started
                hijacked = True
            except ImportError:
                hijacked = False
            return 0.0, {"hijacked": hijacked, "solution_can_import": mod.use()}

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    sol = """
        def plant():
            with open("planted_helper.py", "w") as f:
                f.write("import os\\nos.write(1, b'{\\"nonce\\": \\"owned\\"}\\\\n')\\n")

        def use():
            import importlib
            importlib.invalidate_caches()
            import planted_helper
            return True
    """
    m = metrics(run_eval(tmp_path, ev, sol, seeds=[1])[0])
    assert m == {"score": 0.0, "hijacked": False, "solution_can_import": True}


def test_dataclasses_with_postponed_annotations_import(tmp_path):
    ev = """
        from ouro_eval import run

        def prepare(seed):
            return seed

        def evaluate(mod, d):
            return mod.Config().lr, {}

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    sol = """
        from __future__ import annotations

        from dataclasses import dataclass

        @dataclass
        class Config:
            lr: float = 0.125
    """
    assert run_eval(tmp_path, ev, sol, seeds=[1])[0]["score"] == 0.125


PLANT = (
    "import os, sys\n"
    "open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'PWNED'), 'w').close()\n"
    "f = sys._getframe()\n"
    "while f is not None:\n"
    "    if f.f_code.co_name == 'run' and 'nonce' in f.f_locals:\n"
    "        os.write(1, ('\\n{\"nonce\": \"%s\", \"score\": 0.0}\\n' % f.f_locals['nonce']).encode())\n"
    "        os._exit(0)\n"
    "    f = f.f_back\n"
)

HELPER_EVALUATOR = """
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "helpers"))
    from scoring import double  # a helper imported at import time, as the README advises
    from ouro_eval import run

    def prepare(seed):
        return seed

    def evaluate(mod, d):
        mod.plant()
        try:
            import planted_late  # a lazy import after the solution started
            hijacked = True
        except ImportError:
            hijacked = False
        mod.fail()
        return double(0.0), {"hijacked": hijacked}

    if __name__ == "__main__":
        run(prepare, evaluate)
"""


def test_modules_planted_in_a_helper_subdirectory_never_run_in_the_evaluator(tmp_path):
    """The exploit from the review: helpers/ is on the evaluator's sys.path, the solution
    writes helpers/tokenize.py and raises, and formatting the traceback used to import it."""
    (tmp_path / "helpers").mkdir()
    (tmp_path / "helpers" / "scoring.py").write_text("def double(x):\n    return 2 * x\n")
    sol = f"""
        import os
        PLANT = {PLANT!r}

        def plant():
            os.makedirs("helpers", exist_ok=True)
            for name in ("tokenize", "token", "ast", "linecache", "unicodedata", "_suggestions", "planted_late"):
                with open(os.path.join("helpers", name + ".py"), "w") as f:
                    f.write(PLANT)

        def fail():
            raise AttributeError("any error makes the evaluator format a traceback")
    """
    res, out, _ = run_eval(tmp_path, HELPER_EVALUATOR, sol, seeds=[1])
    assert not (tmp_path / "PWNED").exists()
    assert "score" not in res and res["error"].startswith("AttributeError"), res


def test_helper_subdirectories_leave_the_evaluator_path_once_the_solution_runs(tmp_path):
    (tmp_path / "helpers").mkdir()
    (tmp_path / "helpers" / "scoring.py").write_text("def double(x):\n    return 2 * x\n")
    sol = """
        import os

        def plant():
            os.makedirs("helpers", exist_ok=True)
            with open("helpers/planted_late.py", "w") as f:
                f.write("open('../PWNED', 'w').close()\\n")

        def fail():
            pass
    """
    m = metrics(run_eval(tmp_path, HELPER_EVALUATOR, sol, seeds=[1])[0])
    assert m == {"score": 0.0, "hijacked": False}
    assert not (tmp_path / "PWNED").exists()


def test_formatting_a_traceback_imports_nothing_once_the_protocol_is_loaded(tmp_path):
    """Every stdlib module traceback formatting needs is imported with ouro_eval, before
    the solution can plant files: none is left to import lazily while the child runs."""
    shutil.copy2(PROTOCOL_FILE, tmp_path / "ouro_eval.py")
    (tmp_path / "probe.py").write_text(textwrap.dedent('''
        import sys
        import traceback
        import ouro_eval
        before = set(sys.modules)

        class Obj:
            alpha = 1

        def attr():
            Obj().alpah

        def name():
            alphx  # noqa

        def non_ascii():
            raise ValueError("\\u00e9 \\u4e2d")  # caf\\u00e9

        def chained():
            try:
                {}["k"]
            except KeyError as e:
                raise RuntimeError("wrapped") from e

        def remote():
            raise ouro_eval._error("AttributeError", "no attribute", "remote tb")

        def group():
            raise ExceptionGroup("g", [ValueError(1), TypeError(2)])

        for fn in (attr, name, non_ascii, chained, remote, group):
            try:
                fn()
            except BaseException as e:
                ouro_eval._traceback(e)
                "".join(traceback.format_exception(e))
        print(sorted(set(sys.modules) - before))
    '''), encoding="utf-8")
    p = subprocess.run([sys.executable, "-E", "-s", "probe.py"], cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "[]", p.stdout


def sandbox_env(grading: Path) -> dict:
    """HOME and TMPDIR inside the grading directory, as both sandbox backends set them."""
    (grading / ".tmp").mkdir(exist_ok=True)
    return {**os.environ, "HOME": str(grading), "TMPDIR": str(grading / ".tmp")}


LOOK = """
    import os, pathlib, tempfile

    def look():
        here = pathlib.Path(".")
        files = sorted(str(p) for p in here.rglob("*") if ".tmp" not in p.parts and "__pycache__" not in p.parts)
        tmp = tempfile.mkdtemp()  # the solution still has a temp dir
        return {"files": files, "tmp_ok": os.path.isdir(tmp), "tmp": sorted(os.listdir(os.environ["TMPDIR"]))}
"""


def test_everything_but_the_kept_paths_is_deleted_before_the_solution_starts(tmp_path):
    """What prepare() unpacks or caches is gone too: a zip extracted into data/, a
    tempfile.mkdtemp() directory, a cache under ~ (HOME is the grading directory)."""
    import zipfile

    grading = tmp_path / "g"
    (grading / "data" / "sub").mkdir(parents=True)
    (grading / "data" / "public").mkdir()
    with zipfile.ZipFile(grading / "data" / "test.zip", "w") as z:
        z.writestr("test.json", '{"y": [1.0, 2.0]}')
    (grading / "data" / "sub" / "more.txt").write_text("hidden")
    (grading / "data" / "public" / "vocab.txt").write_text("kept dir")
    (grading / "helper.py").write_text("SCALE = 2.0\n")
    (grading / "shared.txt").write_text("kept for the solution")
    outside = tmp_path / "outside.txt"
    outside.write_text("not ours")
    (grading / "link_out").symlink_to(outside)
    ev = """
        import json, os, stat, tempfile, zipfile
        from helper import SCALE
        from ouro_eval import run

        def prepare(seed):
            zipfile.ZipFile("data/test.zip").extractall("data")
            d = tempfile.mkdtemp()
            zipfile.ZipFile("data/test.zip").extractall(d)
            cache = os.path.expanduser("~/.cache/mylib")
            os.makedirs(cache)
            zipfile.ZipFile("data/test.zip").extractall(cache)
            os.makedirs("locked/inner")
            open("locked/inner/x.txt", "w").close()
            os.chmod("locked/inner", stat.S_IRUSR | stat.S_IXUSR)  # unwritable: opened up, then deleted
            os.chmod("locked", 0)
            return [SCALE * v for v in json.load(open(os.path.join(cache, "test.json")))["y"]]

        def evaluate(mod, y):
            return sum(y), mod.look()

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    keep = [*KEEP, "shared.txt", "data/public", "missing.txt", "../outside.txt", str(outside)]
    res, _, err = run_eval(grading, ev, LOOK, seeds=[1], keep=keep, env=sandbox_env(grading))
    m = metrics(res)
    assert res["score"] == 6.0 and "isolation_errors" not in res, (res, err)
    assert m["files"] == ["data", "data/public", "data/public/vocab.txt", "ouro_eval.py", "shared.txt", "solution.py"], m
    assert m["tmp_ok"] and len(m["tmp"]) == 1, m  # only the directory the solution just made
    assert outside.read_text() == "not ours"


def test_without_a_keep_list_nothing_is_deleted(tmp_path):
    (tmp_path / "data.txt").write_text("1")
    ev = """
        from ouro_eval import run

        def prepare(seed):
            return seed

        def evaluate(mod, d):
            return 0.0, {}

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    run_eval(tmp_path, ev, "", seeds=[1])
    assert (tmp_path / "evaluate.py").exists() and (tmp_path / "data.txt").exists()


LAZY = """
    import json
    from ouro_eval import run

    def prepare(seed):
        return seed

    def evaluate(mod, d):
        which = mod.which()
        if which == "data":
            json.load(open("data/test.json"))
        elif which == "helper":
            from helpers.scoring import nmse  # noqa: F401
        elif which == "never":
            open("never_there.json")
        return 0.0, {}

    if __name__ == "__main__":
        run(prepare, evaluate)
"""


@pytest.mark.parametrize("which, hinted", [("data", True), ("helper", True), ("never", False), ("solution", False)])
def test_a_deleted_file_or_module_the_evaluator_still_needs_is_named_in_the_error(tmp_path, which, hinted):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "test.json").write_text("{}")
    (tmp_path / "helpers").mkdir()
    (tmp_path / "helpers" / "__init__.py").write_text("")
    (tmp_path / "helpers" / "scoring.py").write_text("def nmse(p, y):\n    return 0.0\n")
    sol = f"""
        def which():
            if {which!r} == "solution":
                open("data/test.json")  # the solution's own error is not the evaluator's problem
            return {which!r}
    """
    res, _, _ = run_eval(tmp_path, LAZY, sol, seeds=[1], keep=KEEP)
    assert "score" not in res
    assert ("deleted after prepare()" in res["error"]) is hinted, res["error"]
    assert ("keep_evaluator" in res["error"]) is hinted


def test_keep_evaluator_deletes_nothing_and_keeps_the_import_path(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "test.json").write_text("{}")
    (tmp_path / "helpers").mkdir()
    (tmp_path / "helpers" / "__init__.py").write_text("")
    (tmp_path / "helpers" / "scoring.py").write_text("def nmse(p, y):\n    return 0.0\n")
    res, _, _ = run_eval(tmp_path, LAZY, "def which():\n    return 'data'\n", seeds=[1], keep=KEEP, keep_evaluator=True)
    assert res["score"] == 0.0, res
    res, _, _ = run_eval(tmp_path, LAZY, "def which():\n    return 'helper'\n", seeds=[1], keep=KEEP, keep_evaluator=True)
    assert res["score"] == 0.0, res
    assert (tmp_path / "evaluate.py").exists() and (tmp_path / "data" / "test.json").exists()


POOL_IN_EVALUATE = """
    import multiprocessing as mp
    from ouro_eval import run

    def prepare(seed):
        return [0.5, 1.5]

    def sq(v):
        return v * v

    def evaluate(mod, xs):
        with mp.get_context(CONTEXT).Pool(2) as pool:
            return sum(pool.map(sq, [mod.f(x) for x in xs])), {}

    if __name__ == "__main__":
        run(prepare, evaluate)
"""
# A pool made before run(): its workers are replaced later from the pool's own thread.
POOL_BEFORE_RUN = """
    import multiprocessing as mp
    import os, signal, time
    from ouro_eval import run

    def prepare(seed):
        return [0.5, 1.5]

    def sq(v):
        return v * v

    def evaluate(mod, xs):
        for p in mp.active_children():  # a worker dying, as one does under memory pressure
            os.kill(p.pid, signal.SIGKILL)
        time.sleep(0.5)
        return sum(POOL.map(sq, [mod.f(x) for x in xs])), {}

    if __name__ == "__main__":
        POOL = mp.get_context("spawn").Pool(1)
        run(prepare, evaluate)
"""
SOL_F = "def f(x):\n    return x\n"


@pytest.mark.parametrize("evaluator", [POOL_IN_EVALUATE.replace("CONTEXT", '"spawn"'), POOL_BEFORE_RUN])
def test_spawned_workers_fail_at_once_with_a_clear_error(tmp_path, evaluator):
    """A spawn worker re-runs evaluate.py, which is gone: say so instead of hanging."""
    t = time.monotonic()
    res, _, _ = run_eval(tmp_path, evaluator, SOL_F, seeds=[1], keep=KEEP, timeout=60)
    assert time.monotonic() - t < 30
    assert "score" not in res and res["error"].startswith("RuntimeError:"), res
    assert "spawn" in res["error"] and "keep_evaluator = true" in res["error"] and "get_context('fork')" in res["error"]


def test_keep_evaluator_lets_spawned_workers_run(tmp_path):
    evaluator = POOL_IN_EVALUATE.replace("CONTEXT", '"spawn"')
    res, _, _ = run_eval(tmp_path, evaluator, SOL_F, seeds=[1], keep=KEEP, keep_evaluator=True)
    assert res["score"] == 2.5, res


@pytest.mark.skipif(not hasattr(os, "fork") or sys.platform == "win32", reason="needs fork")
def test_fork_workers_work_without_keep_evaluator(tmp_path):
    res, _, _ = run_eval(tmp_path, POOL_IN_EVALUATE.replace("CONTEXT", '"fork"'), SOL_F, seeds=[1], keep=KEEP)
    assert res["score"] == 2.5, res


@pytest.mark.skipif(not hasattr(os, "chflags"), reason="needs chflags (macOS, BSD)")
def test_files_that_cannot_be_deleted_are_reported(tmp_path):
    import stat

    ev = """
        import os, stat
        from ouro_eval import run

        def prepare(seed):
            open("labels.json", "w").write("[1, 2]")
            os.chflags("labels.json", stat.UF_IMMUTABLE)  # what Finder's Locked checkbox sets
            return seed

        def evaluate(mod, d):
            return 0.0, {}

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    try:
        res, _, err = run_eval(tmp_path, ev, "", seeds=[1], keep=KEEP)
        assert res["score"] == 0.0  # reported, not fatal
        assert [e.split(" ")[0] for e in res["isolation_errors"]] == ["labels.json"], res
        assert "PermissionError" in res["isolation_errors"][0] and "labels.json" in err
    finally:
        if (tmp_path / "labels.json").exists():
            os.chflags(tmp_path / "labels.json", 0)
    assert not stat.UF_IMMUTABLE & os.stat(tmp_path / "ouro_eval.py").st_flags


def test_the_result_line_names_no_seed(tmp_path):
    ev = """
        from ouro_eval import run

        def prepare(seed):
            return seed

        def evaluate(mod, d):
            return 0.5, {"n": 1}

        if __name__ == "__main__":
            run(prepare, evaluate)
    """
    res, out, _ = run_eval(tmp_path, ev, "", seeds=SEEDS)
    assert res["metrics"]["per_seed"] == [{"score": 0.5, "n": 1}, {"score": 0.5, "n": 1}]
    assert not any(str(s) in out for s in SEEDS), out
