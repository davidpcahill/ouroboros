import os
import signal
import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path

import pytest

from ouroboros.config import SandboxConfig
from ouroboros.sandbox.base import validate_packages
from ouroboros.sandbox.docker import DockerSandbox
from ouroboros.sandbox.local import LocalSandbox, capture_root, detect_mode, kill_live_runs, kill_seatbelt_strays

needs_os_sandbox = pytest.mark.skipif(detect_mode() == "none", reason="no seatbelt or bubblewrap on this machine")


@pytest.fixture
def box(tmp_path):
    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "key.txt").write_text("hunter2")
    work = tmp_path / "work"
    work.mkdir()
    return LocalSandbox(SandboxConfig(timeout_s=30), deny_read=[secret]), work, tmp_path


def run_py(sb, work, code, **kw):
    (work / "t.py").write_text(code)
    return sb.run(["python", "t.py"], work, timeout_s=kw.pop("timeout_s", 30), **kw)


@needs_os_sandbox
def test_runs_code_and_passes_stdin(box):
    sb, work, _ = box
    r = run_py(sb, work, "import sys\nprint(sys.stdin.read().upper())", stdin="hello")
    assert r.ok and "HELLO" in r.stdout


@needs_os_sandbox
def test_network_is_blocked(box):
    sb, work, _ = box
    r = run_py(sb, work, "import socket\ns = socket.create_connection(('1.1.1.1', 53), timeout=3)\nprint('connected')")
    assert not r.ok and "connected" not in r.stdout
    assert r.network_blocked


@needs_os_sandbox
def test_writes_outside_workspace_are_denied(box):
    sb, work, root = box
    r = run_py(sb, work, f"open({str(root / 'escape.txt')!r}, 'w').write('x')")
    assert not r.ok
    assert not (root / "escape.txt").exists()
    assert run_py(sb, work, "open('inside.txt', 'w').write('ok')").ok
    assert (work / "inside.txt").read_text() == "ok"


@needs_os_sandbox
def test_denied_paths_cannot_be_read(box):
    sb, work, root = box
    r = run_py(sb, work, f"print(open({str(root / 'secret' / 'key.txt')!r}).read())")
    assert not r.ok and "hunter2" not in r.stdout


@needs_os_sandbox
def test_timeout_kills_the_process(box):
    sb, work, _ = box
    r = run_py(sb, work, "import time\ntime.sleep(30)", timeout_s=1)
    assert r.timed_out and r.duration_s < 10


# Two children that append to a heartbeat file until killed: one stays in the process
# group, one leaves it with setsid(). The program returns once both are beating.
BEAT = "import time\nwhile True:\n    open(NAME, 'a').write('.')\n    time.sleep(0.05)\n"
STRAYS = (
    "import os, subprocess, sys, time\n"
    "for name, new in (('group.beat', False), ('setsid.beat', True)):\n"
    f"    p = subprocess.Popen([sys.executable, '-c', {BEAT!r}.replace('NAME', repr(name))], start_new_session=new)\n"
    "    print(p.pid, flush=True)\n"
    "while not all(os.path.exists(n) for n in ('group.beat', 'setsid.beat')):\n"
    "    time.sleep(0.02)\n"
)


def still_beating(work, names=("group.beat", "setsid.beat")):
    def size(n):
        return (work / n).stat().st_size if (work / n).exists() else -1

    time.sleep(0.3)  # let a write already in flight land
    before = {n: size(n) for n in names}
    time.sleep(0.6)
    return [n for n in names if size(n) != before[n]]


def kill_leftovers(sb, r):
    if sb.mode != "seatbelt":  # bwrap pids are namespaced, and its namespace already died
        return
    for pid in (int(x) for x in r.stdout.split() if x.isdigit()):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


@needs_os_sandbox
def test_background_children_do_not_outlive_the_run(box):
    sb, work, _ = box
    r = run_py(sb, work, STRAYS)
    try:
        assert r.ok, r.stderr
        assert still_beating(work) == []
    finally:
        kill_leftovers(sb, r)


@needs_os_sandbox
def test_timeout_kills_children_that_left_the_process_group(box):
    sb, work, _ = box
    r = run_py(sb, work, STRAYS + "time.sleep(60)\n", timeout_s=5)
    try:
        assert r.timed_out
        assert still_beating(work) == []
    finally:
        kill_leftovers(sb, r)


@pytest.mark.skipif(detect_mode() != "seatbelt", reason="seatbelt only")
def test_stray_sweep_spares_other_runs(box, tmp_path):
    sb, work, _ = box
    other = tmp_path / "other"
    other.mkdir()
    marker = tmp_path / "other-marker"
    marker.touch()
    cmd = sb.command(["python", "-c", "import time; time.sleep(30)"], other.resolve(), marker.resolve())
    neighbour = subprocess.Popen(cmd, cwd=other, start_new_session=True)
    plain = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        time.sleep(0.5)
        r = run_py(sb, work, STRAYS)
        assert r.ok and still_beating(work) == []
        assert neighbour.poll() is None and plain.poll() is None  # another run, and an unsandboxed process
        assert kill_seatbelt_strays(marker.resolve(), tmp_path.resolve()) == 1
        assert neighbour.wait(timeout=5) == -signal.SIGKILL
    finally:
        for p in (neighbour, plain):
            p.kill()
            p.wait()


# A chain that hops to a new pid on every step: fork, the parent exits, the child goes
# on. It stops by itself after a few seconds, or at once when a `stop` file appears.
HOPPER = (
    "import os, time\n"
    "deadline = time.time() + 6.0\n"
    "n = 0\n"
    "while time.time() < deadline and not os.path.exists('stop'):\n"
    "    if os.fork():\n"
    "        os._exit(0)\n"
    "    os.setsid()\n"
    "    n += 1\n"
    "    if n % 10 == 0:\n"
    "        with open('hop.beat', 'a') as f:\n"
    "            f.write('.')\n"
    "os._exit(0)\n"
)


@pytest.mark.skipif(detect_mode() != "seatbelt", reason="seatbelt only")
def test_a_fork_chain_that_left_the_group_does_not_outlive_the_run(box):
    sb, work, _ = box
    starter = (
        "import os, subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {HOPPER!r}])\n"
        "while not os.path.exists('hop.beat'):\n"
        "    time.sleep(0.01)\n"
    )
    try:
        r = run_py(sb, work, starter)
        assert r.ok, r.stderr
        assert still_beating(work, ("hop.beat",)) == []
    finally:
        (work / "stop").touch()  # ends a survivor at its next hop
        for _ in range(70):
            if not still_beating(work, ("hop.beat",)):
                break


@needs_os_sandbox
def test_other_runs_output_cannot_be_read(box):
    """Capture files live where no sandboxed run can read them: a held-out grade's
    output must not be readable by an agent's code running at the same time."""
    sb, work, _ = box
    root = capture_root()
    assert root is not None
    other = root / f"run-test-{os.getpid()}"
    other.mkdir()
    try:
        (other / "stdout").write_text("SECRET-OUTPUT\n")
        code = (
            "import os\n"
            f"root, path = {str(root)!r}, {str(other / 'stdout')!r}\n"
            "for what, fn in (('read', lambda: open(path).read()), ('list', lambda: os.listdir(root))):\n"
            "    try:\n"
            "        print(what, fn())\n"
            "    except OSError as e:\n"
            "        print(what, 'denied', e.errno)\n"
        )
        r = run_py(sb, work, code)
        assert r.ok, r.stderr
        assert "SECRET-OUTPUT" not in r.stdout and "run-test-" not in r.stdout, r.stdout
        assert r.stdout.count("denied") == 2, r.stdout  # and our own output still arrives
    finally:
        (other / "stdout").unlink()
        other.rmdir()


@needs_os_sandbox
def test_sandboxed_code_cannot_replace_its_working_directory(box):
    sb, work, root = box
    (root / "elsewhere").mkdir()
    code = (
        "import os, shutil\nhere = os.getcwd()\nos.remove('t.py')\nshutil.rmtree('.tmp')\nos.chdir('/')\n"
        "try:\n    os.rmdir(here)\n    os.symlink(" + repr(str(root / "elsewhere")) + ", here)\n    print('replaced')\n"
        "except OSError as e:\n    print('blocked', e)\n"
    )
    r = run_py(sb, work, code)
    assert "replaced" not in r.stdout
    assert work.is_dir() and not work.is_symlink()


def test_a_symlinked_working_directory_is_refused(box):
    sb, work, root = box
    link = root / "link"
    link.symlink_to(work)
    with pytest.raises(PermissionError):
        sb.run(["python", "-c", "print(1)"], link, timeout_s=10)


def test_secrets_are_not_inherited(box, monkeypatch):
    sb, work, _ = box
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    env = sb._env(work)
    assert "ANTHROPIC_API_KEY" not in env


# A run that writes its pid and the pid of a child that left the group with setsid(),
# then waits. Everything stops by itself after 15 s, or at once when `stop` appears.
LINGER = (
    "import os, subprocess, sys, time\n"
    "child = 'import os, time\\nt = time.time()\\nwhile time.time() - t < 15 and not os.path.exists(\\'stop\\'):\\n    time.sleep(0.05)\\n'\n"
    "c = subprocess.Popen([sys.executable, '-c', child], start_new_session=True)\n"
    "open('pids.tmp', 'w').write(f'{os.getpid()} {c.pid}')\n"
    "os.rename('pids.tmp', 'pids')\n"
    "t = time.time()\n"
    "while time.time() - t < 15 and not os.path.exists('stop'):\n"
    "    time.sleep(0.05)\n"
)


def wait_for_pids(work, timeout=20.0):
    deadline = time.monotonic() + timeout
    while not (work / "pids").exists():
        assert time.monotonic() < deadline, "the run never started"
        time.sleep(0.05)
    return [int(x) for x in (work / "pids").read_text().split()]


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def gone_within(pids, timeout=3.0):
    deadline = time.monotonic() + timeout
    while any(alive(p) for p in pids) and time.monotonic() < deadline:
        time.sleep(0.05)
    return [p for p in pids if alive(p)]


@needs_os_sandbox
def test_kill_live_runs_kills_runs_in_flight(box):
    """For exit paths that skip a run's cleanup (the CLI's signal handler, atexit)."""
    sb, work, _ = box
    (work / "t.py").write_text(LINGER)
    res = {}
    th = threading.Thread(target=lambda: res.setdefault("r", sb.run(["python", "t.py"], work, timeout_s=60)), daemon=True)
    th.start()
    try:
        pids = wait_for_pids(work)
        assert kill_live_runs() == 1
        from_thread = threading.Thread(target=kill_live_runs)  # again, from another thread
        from_thread.start()
        from_thread.join(10)
        th.join(10)
        assert res["r"].exit_code == -signal.SIGKILL and not res["r"].timed_out and res["r"].duration_s < 30
        if sb.mode == "seatbelt":  # bwrap's pid namespace already took the child, and its pids are namespaced
            assert gone_within(pids) == []
        assert kill_live_runs() == 0
    finally:
        (work / "stop").touch()
        th.join(20)


@needs_os_sandbox
def test_a_run_in_a_daemon_thread_dies_with_the_process(box, tmp_path):
    """The CLI's SIGTERM/SIGHUP path: research in a daemon thread, SystemExit in the main
    thread. Daemon threads never reach their finally blocks; the atexit hook kills the run."""
    sb, work, _ = box
    (work / "t.py").write_text(LINGER)
    host = tmp_path / "host.py"
    host.write_text(textwrap.dedent(f"""
        import sys, threading, time
        from pathlib import Path
        sys.path.insert(0, {str(Path(__file__).resolve().parent.parent)!r})
        from ouroboros.config import SandboxConfig
        from ouroboros.sandbox.local import LocalSandbox
        work = Path({str(work)!r})
        sb = LocalSandbox(SandboxConfig())
        threading.Thread(target=lambda: sb.run(["python", "t.py"], work, timeout_s=120), daemon=True).start()
        while not (work / "pids").exists():
            time.sleep(0.05)
        raise SystemExit(143)
    """))
    try:
        p = subprocess.run([sys.executable, str(host)], capture_output=True, text=True, timeout=60)
        assert p.returncode == 143, p.stderr
        pids = wait_for_pids(work)
        if sb.mode == "seatbelt":
            assert gone_within(pids) == [], "the run outlived the process that started it"
        else:
            assert gone_within(pids[:1]) == []
    finally:
        (work / "stop").touch()


def docker_cfg(**kw):
    """A sandbox config with `runtime`, whether or not config.py has the field yet."""
    try:
        return SandboxConfig(**kw)
    except Exception:
        runtime = kw.pop("runtime", None)
        return types.SimpleNamespace(**SandboxConfig(**kw).model_dump(), runtime=runtime)


def test_docker_runtime_is_an_option(tmp_path):
    cmd = DockerSandbox(docker_cfg(runtime="runsc"), check=False).command(["python", "x.py"], tmp_path, "n1", None, False)
    i = cmd.index("--runtime")
    assert cmd[i + 1] == "runsc" and i < cmd.index("python:3.12-slim")
    assert "runsc" in DockerSandbox(docker_cfg(runtime="runsc"), check=False).isolation
    plain = DockerSandbox(SandboxConfig(), check=False)
    assert "--runtime" not in plain.command(["python"], tmp_path, "n", None, False) and "runtime" not in plain.isolation


def test_docker_home_and_tmpdir_are_in_the_working_directory(tmp_path, monkeypatch):
    """So caches and temp files a grading run's prepare() leaves are deleted with it."""
    from ouroboros.sandbox import docker

    sb = DockerSandbox(SandboxConfig(), check=False)
    cmd = sb.command(["python", "x.py"], tmp_path, "n1", None, interactive=False)
    env = dict(cmd[i + 1].split("=", 1) for i, a in enumerate(cmd) if a == "-e" and "=" in cmd[i + 1])
    assert env["HOME"] == "/work/.tmp" and env["TMPDIR"] == "/work/.tmp"
    seen = {}

    class FakePopen:
        returncode = 0

        def __init__(self, cmd, **kw):
            seen["cmd"], seen["tmp"] = cmd, (tmp_path / ".tmp").is_dir()

        def communicate(self, input=None, timeout=None):
            return None, None

    monkeypatch.setattr(docker.subprocess, "Popen", FakePopen)
    assert sb.run(["python", "x.py"], tmp_path, timeout_s=5).exit_code == 0
    assert seen["tmp"], "the host makes /work/.tmp before the container starts"


def test_docker_command_is_hardened_by_default(tmp_path):
    sb = DockerSandbox(SandboxConfig(), check=False)
    cmd = sb.command(["python", "x.py"], tmp_path, "n1", None, interactive=False)
    joined = " ".join(cmd)
    assert "--network none" in joined
    assert "--read-only" in cmd and "--cap-drop" in cmd and "ALL" in cmd
    assert "no-new-privileges" in cmd and "--user" in cmd and "--pids-limit" in cmd


def test_docker_env_passthrough_only_by_name_and_only_with_network(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-value")
    off = DockerSandbox(SandboxConfig(env_passthrough=["HF_TOKEN"]), check=False).command(["python"], tmp_path, "n", None, False)
    assert "HF_TOKEN" not in off
    on = DockerSandbox(SandboxConfig(network=True, env_passthrough=["HF_TOKEN"]), check=False).command(["python"], tmp_path, "n", None, False)
    assert "HF_TOKEN" in on and not any("secret-value" in a for a in on)
    assert "--network" in on and on[on.index("--network") + 1] == "bridge"


def test_docker_unhardened_is_an_option(tmp_path):
    cmd = DockerSandbox(SandboxConfig(harden=False, gpus="all", read_paths=[Path("/data/x")]), check=False).command(
        ["python"], tmp_path, "n", "img", False)
    assert "--read-only" not in cmd and "--gpus" in cmd and "img" in cmd
    assert any(a.endswith(":/data/x:ro") for a in cmd)


def test_package_validation():
    assert validate_packages(["numpy", "torch==2.5.1", "scikit-learn>=1.4"], 10)
    for bad in (["numpy; rm -rf /"], ["--index-url=http://evil"], ["git+https://x"], ["a b"]):
        with pytest.raises(ValueError):
            validate_packages(bad, 10)
    with pytest.raises(ValueError):
        validate_packages(["a"] * 11, 10)

