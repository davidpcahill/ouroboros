from pathlib import Path

import pytest

from ouroboros.config import SandboxConfig
from ouroboros.sandbox.base import validate_packages
from ouroboros.sandbox.docker import DockerSandbox
from ouroboros.sandbox.local import LocalSandbox, detect_mode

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


def test_secrets_are_not_inherited(box, monkeypatch):
    sb, work, _ = box
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    env = sb._env(work)
    assert "ANTHROPIC_API_KEY" not in env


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

