import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_wheel_does_not_add_package_files_twice():
    """hatchling aborts the wheel build when a force-include repeats files that
    `packages` already ships ("A second file is being added to the wheel archive")."""
    wheel = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["hatch"]["build"]["targets"]["wheel"]
    packages = wheel["packages"]
    for src in wheel.get("force-include", {}):
        assert not any(src == p or src.startswith(p.rstrip("/") + "/") for p in packages), src
    # The builtin tasks and the evaluator runner ship because they live inside the package.
    assert "ouroboros" in packages
    assert (ROOT / "ouroboros" / "builtin_tasks" / "regression" / "evaluate.py").exists()
    assert (ROOT / "ouroboros" / "ouro_eval.py").exists()
