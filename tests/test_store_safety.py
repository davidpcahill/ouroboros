import pytest

from ouroboros.llm.base import Usage
from ouroboros.safety import Budget, BudgetExceeded, GlobalBudget, KillSwitch, StopRequested
from ouroboros.store import Store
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
