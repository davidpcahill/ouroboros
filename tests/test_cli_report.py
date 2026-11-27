import os
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ouroboros.cli import main
from ouroboros.config import Config
from ouroboros.genome import Genome, GenomeChanges, apply_changes
from ouroboros.report import write_report
from ouroboros.store import Store
from ouroboros.system import Ouroboros


def test_demo_status_report_and_controls(tmp_path, capsys):
    d = str(tmp_path / "demo")
    assert main(["--data-dir", d, "demo", "--rounds", "2"]) == 0
    out = capsys.readouterr().out
    assert "baseline regression" in out and "generation" in out
    assert (tmp_path / "demo" / "report.html").exists()
    assert (tmp_path / "demo" / ".git").exists()  # run history is versioned
    assert main(["--data-dir", d, "status"]) == 0
    assert main(["--data-dir", d, "genomes"]) == 0
    assert main(["--data-dir", d, "--provider", "mock", "--sandbox", "local", "best", "regression"]) == 0
    assert main(["--data-dir", d, "stop", "testing"]) == 0
    assert (tmp_path / "demo" / "STOP").exists()
    assert main(["--data-dir", d, "--provider", "mock", "--sandbox", "local", "run", "--task", "regression"]) == 1
    assert main(["--data-dir", d, "resume"]) == 0
    assert main(["--data-dir", d, "halt", "3", "why"]) == 1  # experiment 3 has finished


def test_init_writes_example_config(tmp_path):
    p = tmp_path / "o.toml"
    assert main(["init", str(p)]) == 0
    Config.load(p)
    assert main(["init", str(p)]) == 1  # no silent overwrite


def test_report_escapes_agent_text(tmp_path):
    cfg = Config(data_dir=tmp_path)
    s = Store(tmp_path / "ouroboros.db")
    s.add_finding(task="regression", experiment_id=None, round_id=None, kind="finding",
                  title="<script>alert(1)</script>", body="<img src=x onerror=alert(2)>")
    s.close()
    html = write_report(cfg).read_text()
    assert "<script>alert(1)" not in html and "&lt;script&gt;alert(1)" in html
    assert "<img src=x" not in html


@pytest.mark.parametrize("argv", [["stop", "emergency"], ["resume"], ["halt", "3"], ["serve", "--port", "0"], ["genomes"],
                                  ["status"], ["reject", "g-x"], ["report"], ["best", "regression"], ["held"],
                                  ["approve-program", "p-x"], ["rollback"]])
def test_commands_refuse_a_data_dir_without_a_database(tmp_path, monkeypatch, capsys, argv):
    monkeypatch.chdir(tmp_path)  # no ouroboros.toml here: the default data dir is ./ouroboros-data

    def no_server(*a, **kw):
        raise AssertionError("serve must refuse before it starts a server")

    monkeypatch.setattr("ouroboros.monitor.make_server", no_server)
    assert main(argv) == 1
    assert not (tmp_path / "ouroboros-data").exists()  # nothing created, no STOP file anywhere
    out = capsys.readouterr().out.replace("\n", "")
    assert "no Ouroboros database in" in out and "--data-dir" in out


def test_halt_only_accepts_a_running_experiment(tmp_path, capsys):
    d = tmp_path / "data"
    s = Store(d / "ouroboros.db")
    try:
        eid = s.start_experiment(round_id=1, task="regression", genome_id="g", worker=0, direction="d")
        assert main(["--data-dir", str(d), "halt", str(eid + 1), "typo"]) == 1
        assert s.get_meta(f"halt:{eid + 1}") is None  # a future experiment {eid + 1} must not inherit it
        assert main(["--data-dir", str(d), "halt", str(eid), "why"]) == 0
        assert s.get_meta(f"halt:{eid}") == "human: why"
    finally:
        s.close()
    assert str(d) in capsys.readouterr().out.replace("\n", "")


def test_cli_prints_agent_text_verbatim(tmp_path, capsys):
    d = tmp_path / "data"
    s = Store(d / "ouroboros.db")
    s.save_genome(Genome(rationale="a [/] b [bold]c"), "active")
    s.close()
    assert main(["--data-dir", str(d), "genomes"]) == 0  # raised MarkupError before
    out = capsys.readouterr().out
    assert "a [/] b [bold]c" in out


def test_startup_marks_rows_of_dead_processes_abandoned(cfg):
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    s = Store(cfg.data_dir / "ouroboros.db")
    eid = s.start_experiment(round_id=1, task="regression", genome_id="g", worker=0, pid=p.pid)
    s.close()
    o = Ouroboros(cfg, provider="mock", sandbox="local")
    try:
        assert o.ctx.store.one("SELECT status FROM experiments WHERE id=?", (eid,))["status"] == "abandoned"
        ev = [e for e in o.ctx.store.events_since(0) if e["kind"] == "abandoned"]
        assert ev and ev[0]["data"]["experiments"] == [eid]
    finally:
        o.close()


def test_store_only_commands_work_while_docker_is_down(tmp_path, monkeypatch, capsys):
    """held, approve-program, reject-program, best, approve, reject and rollback never run
    code, so a stopped Docker daemon must not lock the human out of them."""
    monkeypatch.setattr("ouroboros.sandbox.docker_available", lambda: False)
    d = tmp_path / "data"
    s = Store(d / "ouroboros.db")
    for pid in ("p-held", "p-other"):
        s.add_program(id=pid, task="regression", parent_id=None, experiment_id=1, code="x = 1\n", code_hash=pid,
                      dev_score=1.0, holdout_score=0.3, metrics="{}", status="held", image=None, direction="d")
    root = Genome()
    child = apply_changes(root, GenomeChanges(explore_rate=0.9), "explore more")
    s.save_genome(root, "active")
    s.save_genome(child, "awaiting_approval")
    s.close()
    base = ["--data-dir", str(d), "--sandbox", "docker"]
    for argv in (["held"], ["approve-program", "p-held"], ["reject-program", "p-other"], ["best", "regression"],
                 ["approve", child.id], ["rollback"], ["reject", child.id]):
        assert main([*base, *argv]) == 0, argv
    out = capsys.readouterr().out
    assert "docker" not in out and "x = 1" in out
    s = Store(d / "ouroboros.db")
    try:
        assert [s.program(p)["status"] for p in ("p-held", "p-other")] == ["ok", "rejected"]
        assert s.one("SELECT status FROM genomes WHERE id=?", (root.id,))["status"] == "active"
    finally:
        s.close()
    assert main([*base, "run", "--task", "regression"]) == 1  # running code still needs the sandbox asked for
    assert "docker daemon is not reachable" in capsys.readouterr().out.replace("\n", " ")


def test_serve_passes_allow_host(tmp_path, monkeypatch):
    d = tmp_path / "data"
    Store(d / "ouroboros.db").close()
    seen = {}

    def fake_server(cfg, host, port, allow_hosts=()):
        seen.update(host=host, allow_hosts=list(allow_hosts))
        raise ValueError("not starting a server in a test")

    monkeypatch.setattr("ouroboros.monitor.make_server", fake_server)
    assert main(["--data-dir", str(d), "serve", "--host", "0.0.0.0", "--allow-host", "a.example", "--allow-host", "b.example"]) == 1
    assert seen == {"host": "0.0.0.0", "allow_hosts": ["a.example", "b.example"]}


def test_serve_refuses_an_allow_host_wildcard_that_would_match_nothing(tmp_path, monkeypatch, capsys):
    d = tmp_path / "data"
    Store(d / "ouroboros.db").close()
    started = []

    def fake_server(cfg, host, port, allow_hosts=()):
        started.append(list(allow_hosts))
        raise ValueError("not starting a server in a test")

    monkeypatch.setattr("ouroboros.monitor.make_server", fake_server)
    assert main(["--data-dir", str(d), "serve", "--host", "0.0.0.0", "--allow-host", "dash*.example.com"]) == 1
    out = capsys.readouterr().out.replace("\n", " ")
    assert "--allow-host takes" in out and "dash*.example.com" in out and not started
    # '*' inside a comma-separated value is the explicit opt-out: no "add --allow-host" hint.
    assert main(["--data-dir", str(d), "serve", "--host", "0.0.0.0", "--allow-host", "a.example,*"]) == 1
    assert started == [["a.example,*"]]
    assert "add --allow-host NAME" not in capsys.readouterr().out.replace("\n", " ")


SLEEPY_CLAUDE = """#!{python}
import os, sys, time
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pids"), "a") as f:
    f.write(str(os.getpid()) + "\\n")
sys.stdin.read()
time.sleep(120)
"""


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="POSIX signals")
@pytest.mark.parametrize("signame", ["SIGTERM", "SIGHUP"])
def test_a_killed_run_takes_its_claude_cli_calls_with_it(tmp_path, signame):
    """CLI calls run in their own session, so `kill` (SIGTERM) or a closed terminal (SIGHUP)
    does not reach them; the run must kill them itself instead of leaving them spending."""
    sig = getattr(signal, signame)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    exe = bindir / "claude"
    exe.write_text(SLEEPY_CLAUDE.format(python=sys.executable))
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    cfg = tmp_path / "o.toml"
    cfg.write_text(
        f'data_dir = "{tmp_path / "data"}"\ngit = false\n'
        f'[llm]\nprovider = "claude-cli"\ncli_path = "{exe}"\n'
        '[research]\ntasks = ["regression"]\nweb = "off"\nholdout_seeds = 2\n'
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    pids = bindir / "pids"
    with (tmp_path / "stderr.txt").open("w") as err:
        p = subprocess.Popen([sys.executable, "-m", "ouroboros.cli", "-c", str(cfg), "--sandbox", "local", "run",
                              "--task", "regression"], cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=err)
    children: list[int] = []
    try:
        deadline = time.monotonic() + 60
        while not (pids.exists() and pids.read_text().strip()):
            assert p.poll() is None, (tmp_path / "stderr.txt").read_text()
            assert time.monotonic() < deadline, "the run never called the CLI"
            time.sleep(0.1)
        time.sleep(0.3)  # the signal must land while the call is in flight, not before Popen returns
        children = [int(x) for x in pids.read_text().split()]
        p.send_signal(sig)
        assert p.wait(timeout=30) == 128 + sig, (tmp_path / "stderr.txt").read_text()
        deadline = time.monotonic() + 10
        while any(alive(c) for c in children) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not any(alive(c) for c in children)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
        for c in children or ([int(x) for x in pids.read_text().split()] if pids.exists() else []):
            if alive(c):
                os.kill(c, signal.SIGKILL)


SLOW_ENTRY = """
import os, subprocess, sys, time
import ouroboros.cli as cli
from ouroboros.llm import claude_cli_provider as ccp, mock
from ouroboros.sandbox import local

if os.environ.get("GRACE_S"):
    cli.SIGNAL_GRACE_S = float(os.environ["GRACE_S"])
OUT = os.environ["OUT_DIR"]
_complete = mock.MockProvider.complete


def slow(self, **kw):
    # An API request in flight: no signal interrupts it. Its stand-in child runs in its own
    # session, like a Claude CLI call, so only the run's own cleanup can kill it.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    with ccp._live_lock:
        ccp._live.add(child)
    with open(os.path.join(OUT, "children"), "a") as f:
        f.write(str(child.pid) + "\\n")
    time.sleep(60)
    return _complete(self, **kw)


mock.MockProvider.complete = slow
_runs = getattr(local, "kill_live_runs", None)


def kill_live_runs(*a, **kw):
    with open(os.path.join(OUT, "sandbox_runs_killed"), "a") as f:
        f.write("1\\n")
    if _runs is not None:
        _runs(*a, **kw)


local.kill_live_runs = kill_live_runs
sys.exit(cli.main())
"""


def start_slow_run(tmp_path: Path, grace: float | None = None):
    """``ouroboros run`` in a subprocess whose first LLM call hangs for 60 s; returns once
    that call is in flight."""
    entry = tmp_path / "entry.py"
    entry.write_text(SLOW_ENTRY)
    cfg = tmp_path / "o.toml"
    cfg.write_text(f'data_dir = "{tmp_path / "data"}"\ngit = false\n'
                   '[research]\ntasks = ["regression"]\nweb = "off"\nholdout_seeds = 2\n')
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1]), "OUT_DIR": str(tmp_path)}
    if grace is not None:
        env["GRACE_S"] = str(grace)
    with (tmp_path / "stderr.txt").open("w") as err:
        p = subprocess.Popen([sys.executable, str(entry), "-c", str(cfg), "--provider", "mock", "--sandbox", "local",
                              "run", "--task", "regression", "--mode", "single"],
                             cwd=tmp_path, env=env, stdout=subprocess.DEVNULL, stderr=err)
    marks = tmp_path / "children"
    deadline = time.monotonic() + 90
    while not (marks.exists() and marks.read_text().strip()):
        if p.poll() is not None or time.monotonic() > deadline:
            p.kill()
            p.wait()
            pytest.fail("the run never made its LLM call: " + (tmp_path / "stderr.txt").read_text()[-3000:])
        time.sleep(0.05)
    time.sleep(0.3)
    return p, [int(x) for x in marks.read_text().split()]


def wait_dead(pids: list[int], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while any(alive(c) for c in pids) and time.monotonic() < deadline:
        time.sleep(0.05)
    return not any(alive(c) for c in pids)


def cleanup(p, pids: list[int]) -> None:
    if p.poll() is None:
        p.kill()
        p.wait()
    for c in pids:
        if alive(c):
            os.kill(c, signal.SIGKILL)


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="POSIX signals")
def test_sigterm_does_not_wait_for_an_in_flight_api_call(tmp_path):
    """A swarm worker blocked in an API request cannot be interrupted, and interpreter
    shutdown joins it: SIGTERM used to wait for the whole call (here 60 s)."""
    from ouroboros.cli import SIGNAL_GRACE_S

    p, children = start_slow_run(tmp_path)
    try:
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=45) == 143, (tmp_path / "stderr.txt").read_text()[-3000:]
        took = time.monotonic() - t0
        assert took < SIGNAL_GRACE_S + 3, took  # the grace period, then out
        assert wait_dead(children), "the in-flight call's child outlived the run"
        assert (tmp_path / "sandbox_runs_killed").exists()  # local sandbox runs are killed too
        s = Store(tmp_path / "data" / "ouroboros.db")  # the store was left in a usable state
        try:
            assert s.one("SELECT COUNT(*) n FROM rounds")["n"] == 1
        finally:
            s.close()
    finally:
        cleanup(p, children)


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="POSIX signals")
def test_a_second_signal_ends_the_run_at_once_and_still_cleans_up(tmp_path):
    p, children = start_slow_run(tmp_path, grace=30.0)
    try:
        p.send_signal(signal.SIGTERM)
        time.sleep(0.5)
        assert p.poll() is None  # in the 30 s grace period
        t0 = time.monotonic()
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=20) == 143, (tmp_path / "stderr.txt").read_text()[-3000:]
        assert time.monotonic() - t0 < 3
        assert wait_dead(children)
    finally:
        cleanup(p, children)


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="POSIX signals")
def test_exit_signals_keeps_its_handler_when_a_signal_ends_the_command(monkeypatch):
    """A second SIGTERM during shutdown must reach _exit_on_signal (which kills the
    children), not the default action, which skips all cleanup."""
    from ouroboros import cli

    previous = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    hard = []
    monkeypatch.setattr(cli, "_hard_exit", lambda code, system=None: hard.append(code))
    monkeypatch.setattr(cli, "_kill_children", lambda: None)
    try:
        with cli.exit_signals():
            assert signal.getsignal(signal.SIGTERM) is cli._exit_on_signal
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL  # a normal end puts the old handler back
        with pytest.raises(SystemExit) as e:
            with cli.exit_signals():
                cli._exit_on_signal(signal.SIGTERM, None)
        assert e.value.code == 143
        assert signal.getsignal(signal.SIGTERM) is cli._exit_on_signal  # kept for a second signal
        with pytest.raises(SystemExit):
            cli._exit_on_signal(signal.SIGTERM, None)  # the second one: hard exit (stubbed here)
        assert hard == [143]
    finally:
        signal.signal(signal.SIGTERM, previous)
        cli._signalled.clear()
