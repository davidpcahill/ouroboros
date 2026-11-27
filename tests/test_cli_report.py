from ouroboros.cli import main
from ouroboros.config import Config
from ouroboros.report import write_report
from ouroboros.store import Store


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
    assert main(["--data-dir", d, "halt", "3", "why"]) == 0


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
