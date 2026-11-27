import os
import sqlite3
import subprocess
import sys

import pytest

from ouroboros.llm.base import Usage
from ouroboros.safety import Budget, BudgetExceeded, GlobalBudget, KillSwitch, StopRequested
from ouroboros.store import HOST, Store
from ouroboros.util import today


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "x.db")
    yield s
    s.close()


def test_findings_full_text_search(store):
    store.add_finding(task="bandit", experiment_id=1, round_id=1, kind="finding", title="UCB beats epsilon greedy",
                      body="Upper confidence bounds with c=0.1 improved regret.")
    store.add_finding(task="regression", experiment_id=2, round_id=1, kind="finding", title="Kernel ridge",
                      body="RBF kernels cut normalised MSE tenfold.")
    hits = store.search_findings("confidence bound regret")
    assert hits and hits[0]["task"] == "bandit"
    assert store.search_findings("kernel", task="regression")[0]["title"] == "Kernel ridge"
    assert store.search_findings("?!") == []  # punctuation-only queries must not raise


def test_skills_upsert_and_search(store):
    store.save_skill(name="ridge_solve", description="Solve ridge regression", code="def f(): pass", task="regression", experiment_id=1)
    store.save_skill(name="ridge_solve", description="Solve ridge regression fast", code="def g(): pass", task="regression", experiment_id=2)
    rows = store.search_skills("ridge regression")
    assert len(rows) == 1 and rows[0]["code"] == "def g(): pass"
    store.use_skill("ridge_solve")
    assert store.one("SELECT uses FROM skills")["uses"] == 1


def test_spend_ledger_and_events(store):
    store.log_llm_call(role="lead", model="m", usage=Usage(10, 5), cost=1.5, experiment_id=None, round_id=1)
    store.log_llm_call(role="researcher", model="m", usage=Usage(10, 5), cost=0.5, experiment_id=3, round_id=1)
    assert store.spend() == 2.0 and store.spend(today()) == 2.0 and store.spend("1999-01-01") == 0.0
    a = store.event("x", "info", k=1)
    store.event("y", "alert", k=2)
    evs = store.events_since(a)
    assert [e["kind"] for e in evs] == ["y"] and evs[0]["data"] == {"k": 2}


def test_blackboard(store):
    store.post(1, "lead", "plan")
    store.post(1, "worker-0", "note")
    store.post(2, "lead", "other round")
    assert [r["text"] for r in store.board(1)] == ["note", "plan"]


def test_budget_hierarchy():
    root = Budget(10.0, name="root")
    child = Budget(3.0, parent=root, name="child")
    child.charge(2.0)
    assert root.spent == 2.0 and child.remaining() == 1.0
    child.charge(1.5)
    with pytest.raises(BudgetExceeded):
        child.check()
    other = Budget(0.0, parent=root)  # unlimited child, limited parent
    other.charge(7.0)
    with pytest.raises(BudgetExceeded):
        other.check()


def test_global_budget_reads_the_ledger(store):
    gb = GlobalBudget(store, total=1.0, daily=0.0)
    gb.check()
    store.log_llm_call(role="r", model="m", usage=Usage(), cost=1.0, experiment_id=None, round_id=None)
    with pytest.raises(BudgetExceeded):
        gb.check()
    assert GlobalBudget(store, 0.0, 0.0).remaining() is None


def test_kill_switch_and_halts(store, tmp_path):
    k = KillSwitch(tmp_path, store)
    k.check(1)
    k.set("enough", by="human")
    assert k.is_set() and "enough" in k.reason()
    with pytest.raises(StopRequested):
        k.check()
    k.clear()
    k.halt(5, "odd behaviour")
    k.check(4)
    with pytest.raises(StopRequested):
        k.check(5)


def dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_old_databases_are_migrated(tmp_path):
    db = tmp_path / "old.db"
    c = sqlite3.connect(db)
    c.executescript("""
        CREATE TABLE genome_evals(id INTEGER PRIMARY KEY AUTOINCREMENT, genome_id TEXT, task TEXT, gain REAL, score REAL,
          baseline REAL, round_id INT, created_at TEXT);
        CREATE TABLE rounds(id INTEGER PRIMARY KEY AUTOINCREMENT, task TEXT, genome_id TEXT, mode TEXT, status TEXT,
          started_at TEXT, finished_at TEXT, best_before REAL, best_after REAL, cost_usd REAL DEFAULT 0, summary TEXT);
        CREATE TABLE experiments(id INTEGER PRIMARY KEY AUTOINCREMENT, round_id INT, task TEXT, genome_id TEXT, worker INT,
          direction TEXT, status TEXT);
        INSERT INTO genome_evals(genome_id, task, gain) VALUES ('g-old', 'regression', 0.9);
        INSERT INTO experiments(task, status) VALUES ('regression', 'running');
    """)
    c.commit()
    c.close()
    s = Store(db)
    try:
        cols = lambda t: {r["name"] for r in s.q(f"PRAGMA table_info({t})")}  # noqa: E731
        assert {"sample", "settings", "complete"} <= cols("genome_evals")
        assert {"pid", "host"} <= cols("rounds") and {"pid", "host", "run_dir"} <= cols("experiments")
        assert s.one("SELECT complete FROM genome_evals")["complete"] == 0
        assert s.genome_fitness("g-old") == (None, 0)  # unknown completeness and settings: not fitness
        assert s.reconcile_abandoned() == {"rounds": [], "experiments": []}  # no owner recorded: left alone
    finally:
        s.close()
    Store(db).close()  # opening again is a no-op


def test_rows_record_their_owner_and_dead_owners_are_reconciled(store):
    eid = store.start_experiment(round_id=1, task="t", genome_id="g", worker=0)
    rid = store.start_round("t", "g", "swarm:research", None)
    row = store.one("SELECT pid, host FROM experiments WHERE id=?", (eid,))
    assert (row["pid"], row["host"]) == (os.getpid(), HOST)
    assert store.one("SELECT pid FROM rounds WHERE id=?", (rid,))["pid"] == os.getpid()
    assert store.experiment_running(eid)

    ghost = store.start_experiment(round_id=1, task="t", genome_id="g", worker=1, pid=dead_pid())
    remote = store.start_experiment(round_id=1, task="t", genome_id="g", worker=2, pid=dead_pid(), host="elsewhere")
    alive = store.start_experiment(round_id=1, task="t", genome_id="g", worker=3, pid=os.getppid())
    ghost_round = store.start_round("t", "g", "swarm:research", None)
    store.x("UPDATE rounds SET pid=? WHERE id=?", (dead_pid(), ghost_round))
    assert not store.experiment_running(ghost)

    gone = store.reconcile_abandoned()
    # At startup no row can be this process's yet, so rows with its pid are from a dead process too.
    assert sorted(gone["experiments"]) == sorted([eid, ghost]) and sorted(gone["rounds"]) == sorted([rid, ghost_round])
    status = {r["id"]: (r["status"], r["stop_reason"]) for r in store.q("SELECT id, status, stop_reason FROM experiments")}
    assert status[ghost] == ("abandoned", "abandoned")
    assert status[remote][0] == "running" and status[alive][0] == "running"


def test_close_with_a_timeout_never_hangs_on_a_busy_store(tmp_path):
    """On a forced exit (a second SIGTERM, or a worker stuck past the grace period) the
    store is closed only if no other thread is in the middle of using it."""
    import threading
    import time

    s = Store(tmp_path / "busy.db")
    held, release = threading.Event(), threading.Event()

    def worker():
        with s._lock:
            held.set()
            release.wait(10)

    th = threading.Thread(target=worker)
    th.start()
    try:
        assert held.wait(5)
        t0 = time.monotonic()
        assert s.close(timeout=0.2) is False
        assert time.monotonic() - t0 < 2
    finally:
        release.set()
        th.join()
    s.event("still_open")  # it was left open for the thread that held it
    assert s.close(timeout=0.2) is True
    with pytest.raises(sqlite3.ProgrammingError):
        s.event("closed")
