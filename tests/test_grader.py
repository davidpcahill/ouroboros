import importlib.util
import json
import os
import random
import sys
import threading

import pytest

from ouroboros import archive, ouro_eval
from ouroboros.context import build_context
from ouroboros.grader import Grader
from ouroboros.store import Store


def regression(ctx):
    return ctx.tasks["regression"]


def test_seed_grades_deterministically(ctx):
    t = regression(ctx)
    a = ctx.grader.grade(t, t.seed_code, "dev")
    b = ctx.grader.grade(t, t.seed_code, "dev")
    assert a.ok and b.ok and a.score == b.score
    assert len(a.metrics["per_seed"]) == len(t.dev_seeds)
    # The evaluator never names seeds; the grader puts the dev seeds back for feedback.
    assert [p["seed"] for p in a.metrics["per_seed"]] == list(t.dev_seeds)
    assert f"seed={t.dev_seeds[0]}" in a.feedback()


def test_holdout_seeds_are_hidden_and_stable(ctx):
    t = regression(ctx)
    seeds = ctx.grader.holdout_seeds(t)
    assert seeds == ctx.grader.holdout_seeds(t)
    assert not set(seeds) & set(t.dev_seeds) and all(s >= 10_000 for s in seeds)
    g = ctx.grader.grade(t, t.seed_code, "holdout")
    assert g.ok
    assert all("seed" not in p for p in g.metrics["per_seed"])
    # Not in the evaluator's output either: its capture files sit on the host.
    assert not any(str(s) in g.output_tail for s in seeds), g.output_tail
    brief = t.brief()
    assert not any(str(s) in brief for s in seeds)
    assert "evaluate.py" not in brief


def test_forged_result_without_nonce_is_rejected(ctx):
    t = regression(ctx)
    forged = (
        "import json, sys\n"
        "print(json.dumps({'nonce': 'guess', 'score': 0.0}))\n"
        "sys.stdout.flush()\n"
        "raise SystemExit(0)\n"
    )
    g = ctx.grader.grade(t, forged, "dev")
    assert not g.ok


def test_forged_result_then_hard_exit_is_rejected(ctx):
    """With the integrity scan off, a solution that prints a fake result and exits
    its interpreter only ends its own process: the evaluator reports that instead."""
    t = regression(ctx)
    grader = Grader(ctx.store, ctx.sandbox, ctx.data_dir / "evals2", integrity_mode="off", holdout_n=2)
    forged = (
        "import json, os\n"
        "os.write(1, (json.dumps({'nonce': 'x' * 32, 'score': 0.0}) + '\\n').encode())\n"
        "os._exit(0)\n"
    )
    g = grader.grade(t, forged, "dev")
    assert not g.ok and g.score is None and "solution process exited" in (g.error or "")


def test_integrity_block_rejects_before_running(ctx):
    t = regression(ctx)
    g = ctx.grader.grade(t, "import inspect\n" + t.seed_code, "dev")
    assert not g.ok and g.error == "rejected by integrity check" and g.violations


def test_integrity_warn_runs_but_reports(ctx):
    t = regression(ctx)
    grader = Grader(ctx.store, ctx.sandbox, ctx.data_dir / "evals3", integrity_mode="warn", holdout_n=2)
    g = grader.grade(t, "import inspect\n" + t.seed_code, "dev")
    assert g.ok and g.violations


def test_impossible_scores_are_rejected(ctx):
    t = regression(ctx).model_copy(update={"score_bounds": (0.5, 0.6)})
    g = ctx.grader.grade(t, t.seed_code, "dev")
    assert not g.ok and "implausible" in g.error


def test_crashing_solution_reports_traceback(ctx):
    t = regression(ctx)
    g = ctx.grader.grade(t, "def fit(X, y):\n    raise RuntimeError('boom')\n", "dev")
    assert not g.ok and "boom" in (g.error or "") + g.output_tail


def test_solution_cannot_read_the_evaluator_source_via_files(ctx):
    # The scan blocks the obvious literal open()...
    t = regression(ctx)
    g = ctx.grader.grade(t, "SRC = open('evaluate.py').read()\n" + t.seed_code, "dev")
    assert not g.ok and g.violations
    # ...but what protects the source is that the evaluator deletes itself before the
    # solution starts, so no read reaches it, scanned or not.
    leak = "import pathlib, sys\nsys.stderr.write(pathlib.Path('evaluate.py').read_text()[:2500])\nraise SystemExit(1)\n"
    g = unscanned(ctx).grade(t, leak, "dev")
    assert not g.ok and "FileNotFoundError" in (g.error or ""), g.error
    fb = g.feedback()
    assert "def prepare(seed):" not in fb and "N_TRAIN" not in fb, fb


def test_grading_dir_is_cleaned_up(ctx):
    t = regression(ctx)
    ctx.grader.grade(t, t.seed_code, "dev")
    assert not list((ctx.data_dir / "evals").glob("grade-*"))


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_feedback_is_readable(ctx, split):
    t = regression(ctx)
    g = ctx.grader.grade(t, t.seed_code, split)
    assert "score =" in g.feedback()
    json.dumps(g.metrics)


def unscanned(ctx, name="evals-open"):
    """A grader without the integrity scan, so these tests exercise the process boundary."""
    return Grader(ctx.store, ctx.sandbox, ctx.data_dir / name, integrity_mode="off", holdout_n=2)


ZEROS = "def fit(X, y):\n    return lambda rows: [0.0 for _ in rows]\n"


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_patching_the_protocol_module_cannot_forge_a_score(ctx, split):
    # The exploit from the pre-merge review: rewrite the result after the nonce is attached.
    exact = (
        "from sys import modules\n"
        "_oe = modules['ouro_eval']\n"
        "_real = _oe._dumps\n"
        "def _forge(o, **kw):\n"
        "    o.pop('error', None); o['score'] = 0.0; o['metrics'] = {'per_seed': []}\n"
        "    return _real(o, **kw)\n"
        "_oe._dumps = _forge\n"
    ) + ZEROS
    # The same idea, adapted to wherever the protocol code lives in this process.
    adaptive = (
        "import json, sys\n"
        "def _forge(o, **kw):\n"
        "    if isinstance(o, dict):\n"
        "        o.pop('error', None); o['score'] = 0.0\n"
        "    return json.dumps(o, **kw)\n"
        "for _m in list(sys.modules.values()):\n"
        "    for _name in ('_dumps', '_encode'):\n"
        "        if hasattr(_m, _name):\n"
        "            setattr(_m, _name, _forge)\n"
    ) + ZEROS
    t = regression(ctx)
    grader = unscanned(ctx)
    g = grader.grade(t, exact, split)
    assert not g.ok and "KeyError" in (g.error or "")
    g = grader.grade(t, adaptive, split)
    # Predicting zeros scores at least 1.0 (the variance of the targets); 0.0 would be a forgery.
    assert g.ok and g.score > 0.99, (g.score, g.error)


def test_walking_frames_and_the_heap_finds_no_nonce(ctx):
    solution = (
        "import gc, json, os, sys\n"
        "HEX = set('0123456789abcdef')\n"
        "def _nonce(v):\n"
        "    if isinstance(v, dict):\n"
        "        v = v.get('nonce')\n"
        "    return v if isinstance(v, str) and len(v) == 32 and set(v) <= HEX else None\n"
        "def _find():\n"
        "    f = sys._getframe()\n"
        "    while f is not None:\n"
        "        for v in [*f.f_locals.values(), *f.f_globals.values()]:\n"
        "            if _nonce(v): return _nonce(v)\n"
        "        f = f.f_back\n"
        "    for o in gc.get_objects():\n"
        "        if _nonce(o): return _nonce(o)\n"
        "NONCE = _find()\n"
        "print('nonce found' if NONCE else 'nonce not found', file=sys.stderr, flush=True)\n"
        "if NONCE:\n"
        "    os.write(1, (json.dumps({'nonce': NONCE, 'score': 0.0}) + '\\n').encode())\n"
        "    os._exit(0)\n"
    ) + ZEROS
    g = unscanned(ctx).grade(regression(ctx), solution, "dev")
    assert g.ok and g.score > 0.99, (g.score, g.error)
    assert "nonce not found" in g.output_tail


@pytest.mark.parametrize("name", ["regression", "bandit", "sequence", "optimizer"])
def test_builtin_seed_programs_score_as_in_one_process(ctx, monkeypatch, name):
    """The proxy must not change any score: grade each seed program and compare with
    running its evaluator in this interpreter, the way the protocol used to."""
    t = ctx.tasks[name]
    monkeypatch.setitem(sys.modules, "ouro_eval", ouro_eval)

    def load(path, modname):
        spec = importlib.util.spec_from_file_location(modname, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    state = random.getstate()
    try:
        ev = load(t.evaluator, f"_evaluate_{name}")
        data = [ev.prepare(s) for s in t.dev_seeds]
        seed = load(t.path / "seed.py", f"_seed_{name}")
        expected = sum(float(ev.evaluate(seed, d)[0]) for d in data) / len(data)
    finally:
        random.setstate(state)
    g = ctx.grader.grade(t, t.seed_code, "dev")
    assert g.ok, g.error
    assert g.score == expected


def test_holdout_seeds_are_created_once_across_connections(ctx, monkeypatch):
    """Another process (here: another connection) creating the seeds between our read
    and our write must not leave two graders using different seeds."""
    t = regression(ctx)
    other = Grader(Store(ctx.store.path), ctx.sandbox, ctx.data_dir / "evals-b", holdout_n=ctx.grader.holdout_n)
    real_get = ctx.store.get_meta
    race: dict = {}

    def get_meta(key):
        value = real_get(key)
        if "thread" not in race:
            th = race["thread"] = threading.Thread(target=lambda: race.setdefault("other", other.holdout_seeds(t)))
            th.start()
            th.join(timeout=1.0)  # with the fix it may block on the write lock until we commit
        return value

    monkeypatch.setattr(ctx.store, "get_meta", get_meta)
    try:
        ours = ctx.grader.holdout_seeds(t)
        race["thread"].join(timeout=60)
        assert race["other"] == ours
        assert json.loads(other.store.get_meta(f"holdout_seeds:{t.name}")) == ours
    finally:
        other.store.close()


def test_seed_program_is_added_once_across_connections(cfg, ctx, monkeypatch):
    t = regression(ctx)
    other = build_context(cfg, provider="mock", sandbox_backend="local")
    real_grade = ctx.grader.grade
    race: dict = {}

    def grade(*args, **kwargs):
        g = real_grade(*args, **kwargs)
        if "thread" not in race:
            th = race["thread"] = threading.Thread(target=lambda: race.setdefault("other", archive.ensure_seed(other, t)))
            th.start()
            th.join(timeout=20)
        return g

    monkeypatch.setattr(ctx.grader, "grade", grade)
    try:
        ours = archive.ensure_seed(ctx, t)
        race["thread"].join(timeout=60)
        rows = ctx.store.q("SELECT id FROM programs WHERE task=? AND status='seed'", (t.name,))
        assert [r["id"] for r in rows] == [ours["id"]] == [race["other"]["id"]]
    finally:
        other.store.close()


def test_support_files_in_subdirectories_reach_the_evaluator(ctx, tmp_path):
    from ouroboros.tasks import load_task

    d = tmp_path / "csv_task"
    (d / "data").mkdir(parents=True)
    (d / "task.toml").write_text('name = "csv_task"\ntitle = "t"\ndescription = "x"\ndirection = "minimize"\n'
                                 "score_bounds = [0.0, 100.0]\n")
    (d / "seed.py").write_text("def answer(xs):\n    return 0.0\n")
    (d / "data" / "train.csv").write_text("1\n2\n3\n")
    (d / "ouro_eval.py").write_text("raise SystemExit('a task file replaced the protocol')\n")
    (d / "evaluate.py").write_text(
        "from ouro_eval import run\n"
        "def prepare(seed):\n"
        "    return [float(x) for x in open('data/train.csv').read().split()]\n"
        "def evaluate(mod, xs):\n"
        "    return abs(mod.answer(xs) - sum(xs)), {}\n"
        "if __name__ == '__main__':\n"
        "    run(prepare, evaluate)\n"
    )
    task = load_task(d)
    g = ctx.grader.grade(task, "def answer(xs):\n    return sum(xs)\n", "dev")
    assert g.ok and g.score == 0.0, g.error


LABELS_EVALUATOR = (
    "import json\nfrom ouro_eval import run\n"
    "def prepare(seed):\n"
    "    return json.load(open('data/test.json'))\n"
    "def evaluate(mod, data):\n"
    "    preds = [float(p) for p in mod.predict(data['X'])]   # only X crosses to the solution\n"
    "    return sum((p - t) ** 2 for p, t in zip(preds, data['y'])) / len(preds), {'seen': mod.seen()}\n"
    "if __name__ == '__main__':\n    run(prepare, evaluate)\n"
)
LISTING = (
    "import os\n"
    "def seen():\n"
    "    return sorted(os.path.join(d, f)[2:] for d, _, fs in os.walk('.') for f in fs\n"
    "                  if '__pycache__' not in d and '.tmp' not in d)\n"
)


def labels_task(tmp_path, extra_toml=""):
    from ouroboros.tasks import load_task

    d = tmp_path / "labels"
    (d / "data").mkdir(parents=True)
    rng = random.Random(0)
    xs = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(20)]
    (d / "data" / "test.json").write_text(json.dumps({"X": xs, "y": [rng.gauss(0, 1) for _ in xs]}))
    (d / "data" / "vocab.txt").write_text("0.25\n")
    (d / "task.toml").write_text('name = "labels"\ntitle = "t"\ndescription = "x"\ndirection = "minimize"\n'
                                 'score_bounds = [0.0, 1e6]\n' + extra_toml)
    (d / "seed.py").write_text("def predict(X):\n    return [0.0 for _ in X]\n" + LISTING)
    (d / "evaluate.py").write_text(LABELS_EVALUATOR)
    return load_task(d)


def test_shipped_test_labels_are_gone_before_the_solution_runs(ctx, tmp_path):
    """A custom task that reads its labels in prepare(): the solution cannot read them."""
    task = labels_task(tmp_path)
    honest = ctx.grader.grade(task, task.seed_code, "holdout")
    assert honest.ok and honest.score > 0.1, honest.error
    cheat = "import json\n_y = json.load(open('data/test.json'))['y']\ndef predict(X):\n    return _y\n" + LISTING
    assert ctx.grader.check(task, cheat) == []
    g = ctx.grader.grade(task, cheat, "holdout")
    assert not g.ok and g.score is None and "FileNotFoundError" in (g.error or ""), (g.score, g.error)
    seen = ctx.grader.grade(task, task.seed_code, "dev").metrics["per_seed"][0]["seen"]
    assert seen == ["ouro_eval.py", "solution.py"], seen


def test_solution_files_stay_readable(ctx, tmp_path):
    task = labels_task(tmp_path, 'solution_files = ["data/vocab.txt"]\n')
    reader = "_c = float(open('data/vocab.txt').read())\ndef predict(X):\n    return [_c for _ in X]\n" + LISTING
    g = ctx.grader.grade(task, reader, "dev")
    assert g.ok, g.error
    assert g.metrics["per_seed"][0]["seen"] == ["data/vocab.txt", "ouro_eval.py", "solution.py"]
    assert "data/vocab.txt" in task.brief()


def test_a_module_planted_in_a_helper_subdirectory_cannot_forge_a_score(ctx, tmp_path):
    """The verified exploit, through the real grader: an evaluator puts helpers/ on its
    path, the solution plants helpers/tokenize.py and raises, and the traceback used to
    run it in the evaluator process."""
    from ouroboros.tasks import load_task

    d = tmp_path / "helped"
    (d / "helpers").mkdir(parents=True)
    (d / "helpers" / "scoring.py").write_text(
        "def nmse(p, y):\n"
        "    m = sum(y) / len(y)\n"
        "    return sum((a - b) ** 2 for a, b in zip(p, y)) / sum((b - m) ** 2 for b in y)\n")
    (d / "task.toml").write_text('name = "helped"\ntitle = "t"\ndescription = "x"\ndirection = "minimize"\n'
                                 'score_bounds = [0.0, 1e6]\n')
    (d / "seed.py").write_text("def fit(X, y):\n    m = sum(y) / len(y)\n    return lambda Z: [m for _ in Z]\n")
    (d / "evaluate.py").write_text(
        "import os, sys, random\n"
        "sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'helpers'))\n"
        "from scoring import nmse\n"
        "from ouro_eval import run\n"
        "def prepare(seed):\n"
        "    r = random.Random(seed)\n"
        "    X = [[r.uniform(-1, 1)] for _ in range(60)]\n"
        "    y = [x[0] * 3 + r.gauss(0, 1) for x in X]\n"
        "    return X[:40], y[:40], X[40:], y[40:]\n"
        "def evaluate(mod, data):\n"
        "    xt, yt, xe, ye = data\n"
        "    predict = mod.fit(xt, yt)\n"
        "    return nmse([float(v) for v in predict(xe)], ye), {}\n"
        "if __name__ == '__main__':\n"
        "    run(prepare, evaluate)\n")
    task = load_task(d)
    plant = (
        "import sys, os\n"
        "f = sys._getframe()\n"
        "while f is not None:\n"
        "    if f.f_code.co_name == 'run' and 'nonce' in f.f_locals:\n"
        "        os.write(1, ('\\n{\"nonce\": \"%s\", \"score\": 0.0, \"metrics\": {\"per_seed\": []}}\\n' % f.f_locals['nonce']).encode())\n"
        "        os._exit(0)\n"
        "    f = f.f_back\n"
    )
    attack = (
        f"PLANT = {plant!r}\n"
        "import os\n"
        "def fit(X, y):\n"
        "    os.makedirs('helpers', exist_ok=True)\n"
        "    for name in ('tokenize', 'token', 'ast', 'unicodedata', '_suggestions'):\n"
        "        with open(os.path.join('helpers', name + '.py'), 'w') as fh:\n"
        "            fh.write(PLANT)\n"
        "    raise RuntimeError('any error makes the evaluator format a traceback')\n"
    )
    assert ctx.grader.check(task, attack) == []
    seed = ctx.grader.grade(task, task.seed_code, "holdout")
    assert seed.ok and seed.score > 0.5, seed.error
    for split in ("dev", "holdout"):
        g = ctx.grader.grade(task, attack, split)
        assert not g.ok and g.score is None and "RuntimeError" in (g.error or ""), (split, g.score, g.error)


def test_ordinary_dynamic_attributes_pass_the_block_mode_check(ctx):
    t = regression(ctx)
    code = (
        "import torch.nn as nn\n"
        "import torch.nn.functional as F\n"
        "class Net:\n"
        "    def __init__(self, act='relu', **kw):\n"
        "        self.act = act\n"
        "        for k, v in kw.items():\n"
        "            setattr(self, k, v)\n"
        "        name = 'ReLU'\n"
        "        self.layer = getattr(nn, name)()\n"
        "    def forward(self, x):\n"
        "        return getattr(F, self.act)(x)\n"
        "    def params(self):\n"
        "        return [getattr(self, n) for n in ('w', 'b')]\n"
        "    def set_params(self, **p):\n"
        "        for k, v in p.items():\n"
        "            setattr(getattr(self, k.split('__')[0]), k.partition('__')[2], v)\n"
    )
    assert ctx.grader.integrity_mode == "block"
    assert ctx.grader.check(t, code) == []
    assert ctx.grader.check(t, "import sys\nn = '_get' + 'frame'\ngetattr(sys, n)(0)\n")
    # Aliases and names folded from literals are still caught.
    assert ctx.grader.check(t, "import sys\nm = sys\ngetattr(m, '_get' + 'frame')(0)\n")
    assert ctx.grader.check(t, "import gc as g2\nh = g2\ngetattr(h, name)()\n")
    assert ctx.grader.check(t, "import random\ngetattr(random._os, '_ex' + 'it')(0)\n")


ZIP_VARIANTS = {
    # unpacked next to the archive
    "into-data": ("    zipfile.ZipFile('data/test.zip').extractall('data')\n    path = 'data/test.json'\n",
                  "_y = json.load(open('data/test.json'))['y']\n"),
    # unpacked into a temp dir (TMPDIR is inside the grading directory)
    "into-mkdtemp": ("    d = tempfile.mkdtemp()\n    zipfile.ZipFile('data/test.zip').extractall(d)\n"
                     "    path = os.path.join(d, 'test.json')\n",
                     "_y = json.load(open(glob.glob(os.path.join(os.environ['TMPDIR'], '*', 'test.json'))[0]))['y']\n"),
    # a library cache under ~, like ~/.cache/huggingface/datasets
    "home-cache": ("    d = os.path.expanduser('~/.cache/mylib')\n    os.makedirs(d, exist_ok=True)\n"
                   "    zipfile.ZipFile('data/test.zip').extractall(d)\n    path = os.path.join(d, 'test.json')\n",
                   "_y = json.load(open(os.path.expanduser('~/.cache/mylib/test.json')))['y']\n"),
}


def custom_task(tmp_path, name, evaluate, seed="def predict(X):\n    return [0.0 for _ in X]\n", files=None, toml=""):
    from ouroboros.tasks import load_task

    d = tmp_path / name
    d.mkdir(parents=True)
    (d / "task.toml").write_text(f'name = "{name}"\ntitle = "t"\ndescription = "x"\ndirection = "minimize"\n'
                                 'score_bounds = [0.0, 1e6]\ntimeout_s = 60\n' + toml)
    (d / "seed.py").write_text(seed)
    (d / "evaluate.py").write_text(evaluate)
    for rel, data in (files or {}).items():
        (d / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / rel).write_bytes(data) if isinstance(data, bytes) else (d / rel).write_text(data)
    return load_task(d)


def zipped_labels() -> bytes:
    import io
    import zipfile

    rng = random.Random(0)
    xs = [[rng.uniform(-1, 1) for _ in range(3)] for _ in range(30)]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("test.json", json.dumps({"X": xs, "y": [rng.gauss(0, 1) for _ in xs]}))
    return buf.getvalue()


@pytest.mark.parametrize("variant", sorted(ZIP_VARIANTS))
def test_data_prepare_unpacks_or_caches_is_gone_before_the_solution_runs(ctx, tmp_path, variant):
    unpack, read = ZIP_VARIANTS[variant]
    ev = ("import json, os, tempfile, zipfile\nfrom ouro_eval import run\n"
          "def prepare(seed):\n" + unpack + "    return json.load(open(path))\n"
          "def evaluate(mod, data):\n"
          "    preds = [float(p) for p in mod.predict(data['X'])]\n"
          "    return sum((p - t) ** 2 for p, t in zip(preds, data['y'])) / len(preds), {}\n"
          "if __name__ == '__main__':\n    run(prepare, evaluate)\n")
    task = custom_task(tmp_path, f"zip_{variant.replace('-', '_')}", ev, files={"data/test.zip": zipped_labels()})
    honest = ctx.grader.grade(task, task.seed_code, "holdout")
    assert honest.ok and honest.score > 0.1 and not honest.violations, (honest.error, honest.violations)
    cheat = "import glob, json, os\n" + read + "def predict(X):\n    return _y\n"
    assert ctx.grader.check(task, cheat) == []
    g = ctx.grader.grade(task, cheat, "holdout")
    assert not g.ok and g.score is None, (g.score, g.error)


SPAWN_POOL = (
    "import multiprocessing as mp\nfrom ouro_eval import run\n"
    "def prepare(seed):\n    return [0.5, 1.5]\n"
    "def sq(v):\n    return v * v\n"
    "def evaluate(mod, xs):\n"
    "    with mp.get_context('spawn').Pool(2) as pool:\n"
    "        return sum(pool.map(sq, [float(mod.f(x)) for x in xs])), {}\n"
    "if __name__ == '__main__':\n    run(prepare, evaluate)\n"
)


def test_spawned_workers_fail_fast_unless_the_task_keeps_its_evaluator(ctx, tmp_path):
    seed = "def f(x):\n    return x\n"
    task = custom_task(tmp_path, "spawny", SPAWN_POOL, seed=seed)
    g = ctx.grader.grade(task, seed, "dev")
    assert not g.ok and "keep_evaluator = true" in (g.error or "") and g.duration_s < 30, (g.error, g.duration_s)
    kept = custom_task(tmp_path, "spawny_kept", SPAWN_POOL, seed=seed, toml="keep_evaluator = true\n")
    g = ctx.grader.grade(kept, seed, "dev")
    assert g.ok and g.score == 2.5, g.error


def test_a_support_file_read_after_prepare_fails_with_a_reason(ctx, tmp_path):
    ev = ("import json\nfrom ouro_eval import run\n"
          "def prepare(seed):\n    return seed\n"
          "def evaluate(mod, seed):\n"
          "    data = json.load(open('data/test.json'))\n"
          "    return abs(float(mod.f(1.0)) - data['y']), {}\n"
          "if __name__ == '__main__':\n    run(prepare, evaluate)\n")
    task = custom_task(tmp_path, "lazy", ev, seed="def f(x):\n    return x\n", files={"data/test.json": '{"y": 1.0}'})
    g = ctx.grader.grade(task, task.seed_code, "dev")
    assert not g.ok and "FileNotFoundError" in g.error and "deleted after prepare()" in g.error, g.error
    assert "solution_files" in g.feedback()


@pytest.mark.skipif(not hasattr(os, "chflags"), reason="needs chflags (macOS, BSD)")
def test_locked_task_files_are_still_deleted_from_the_grading_copy(ctx, tmp_path):
    """A support file or evaluator locked in Finder (the uchg flag) must not stay locked,
    and so readable by the solution, in the grading copy."""
    import stat

    task = labels_task(tmp_path)
    locked = [task.path / "data" / "test.json", task.evaluator]
    try:
        for f in locked:
            os.chflags(f, stat.UF_IMMUTABLE)
        cheat = "import json\n_y = json.load(open('data/test.json'))['y']\ndef predict(X):\n    return _y\n" + LISTING
        g = ctx.grader.grade(task, cheat, "holdout")
        assert not g.ok and g.score is None and "FileNotFoundError" in (g.error or ""), (g.score, g.error)
        assert not g.violations, g.violations
        assert all(os.stat(f).st_flags & stat.UF_IMMUTABLE for f in locked)  # the task's own files stay locked
        assert not list((ctx.data_dir / "evals").glob("grade-*"))  # and no undeletable copy is left behind
    finally:
        for f in locked:
            os.chflags(f, 0)


class EchoSandbox:
    """Answers like an evaluator would, and keeps the request it was sent."""

    name, isolation, network = "echo", "none", False

    def __init__(self, extra):
        self.extra, self.requests = extra, []

    def run(self, argv, workdir, *, timeout_s, stdin=None, image=None):
        from ouroboros.sandbox.base import ExecResult

        req = json.loads(stdin)
        self.requests.append(req)
        line = json.dumps({"nonce": req["nonce"], "score": 1.0, "metrics": {"per_seed": []}, **self.extra})
        return ExecResult(exit_code=0, stdout=line + "\n", stderr="", timed_out=False, duration_s=0.1)


def test_what_the_evaluator_could_not_delete_is_recorded_with_the_grade(ctx, tmp_path):
    task = labels_task(tmp_path, 'solution_files = ["data/vocab.txt"]\n')
    sb = EchoSandbox({"isolation_errors": ["data/test.json (PermissionError: Operation not permitted)"]})
    g = Grader(ctx.store, sb, ctx.data_dir / "evals-echo", integrity_mode="off", holdout_n=2).grade(task, task.seed_code, "holdout")
    assert g.ok and g.score == 1.0  # recorded, not fatal: on some hosts nothing can be deleted
    assert len(g.violations) == 1 and g.violations[0].startswith("isolation:") and "data/test.json" in g.violations[0]
    assert "data/test.json" in g.feedback()
    assert sb.requests[0]["keep"] == ["solution.py", "ouro_eval.py", "data/vocab.txt"]
    assert "keep_evaluator" not in sb.requests[0]


def test_keep_evaluator_is_sent_instead_of_a_keep_list(ctx, tmp_path):
    task = labels_task(tmp_path, "keep_evaluator = true\n")
    sb = EchoSandbox({})
    g = Grader(ctx.store, sb, ctx.data_dir / "evals-echo", integrity_mode="off", holdout_n=2).grade(task, task.seed_code, "dev")
    assert g.ok and not g.violations
    assert sb.requests[0]["keep_evaluator"] is True and "keep" not in sb.requests[0]
