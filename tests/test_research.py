import http.server
import socket
import threading

import pytest

from ouroboros import archive
from ouroboros import web as webtools
from ouroboros.agents.research import (EditIn, Empty, FindingIn, Outcome, PackagesIn, PathIn, ResearchSession, RunIn,
                                       SkillIn, UrlIn, WriteIn)
from ouroboros.evolve import Evolver
from ouroboros.safety import Budget


def session(ctx, tmp_path, task="regression"):
    t = ctx.tasks[task]
    parent = archive.ensure_seed(ctx, t)
    rid = ctx.store.start_round(t.name, "g", "swarm:test", parent["holdout_score"])
    s = ResearchSession(ctx, task=t, genome=Evolver(ctx).active(), parent=parent, direction={"title": "kernels"},
                        round_id=rid, worker=0, run_dir=tmp_path / "w0", turns=10, budget=Budget())
    s._setup()
    return s


def test_workspace_has_brief_but_no_grader(ctx, tmp_path):
    s = session(ctx, tmp_path)
    names = {p.name for p in s.ws.iterdir()}
    assert {"solution.py", "TASK.md", "NOTES.md"} <= names
    assert "evaluate.py" not in names and "ouro_eval.py" not in names
    brief = s.brief([])
    for seed in ctx.grader.holdout_seeds(s.task):
        assert str(seed) not in brief


def test_paths_outside_the_workspace_are_denied(ctx, tmp_path):
    s = session(ctx, tmp_path)
    for out in (s.t_read(PathIn(path="../../data/ouroboros.db")), s.t_write(WriteIn(path="/tmp/x", content="x"))):
        assert out.denied and out.is_error
    assert s.t_read(PathIn(path="TASK.md")).content.startswith("# ")


def test_edit_requires_a_unique_match(ctx, tmp_path):
    s = session(ctx, tmp_path)
    s.t_write(WriteIn(path="a.py", content="x = 1\nx = 1\n"))
    assert s.t_edit(EditIn(path="a.py", old="x = 1", new="x = 2")).is_error
    assert not s.t_edit(EditIn(path="a.py", old="x = 1\nx = 1", new="x = 2")).is_error
    assert (s.ws / "a.py").read_text() == "x = 2\n"


def test_run_python_and_evaluate(ctx, tmp_path):
    s = session(ctx, tmp_path)
    r = s.t_run(RunIn(code="print(sum(range(10)))"))
    assert "45" in r.content and not r.is_error
    assert not list(s.ws.glob("_run_*.py"))  # scratch scripts are cleaned up
    e = s.t_evaluate(Empty())
    assert "score =" in e.content and s.parent_dev is not None and s.best_code is not None
    s.t_write(WriteIn(path="solution.py", content="import inspect\n" + s.task.seed_code))
    bad = s.t_evaluate(Empty())
    assert bad.denied and "integrity" in bad.content


def test_findings_and_skills_are_shared(ctx, tmp_path):
    s = session(ctx, tmp_path)
    s.t_finding(FindingIn(title="Ridge helps", insight="lambda 1e-2 best", evidence="dev 0.9"))
    assert ctx.store.search_findings("ridge lambda")
    assert s.t_skill(SkillIn(name="Bad Name", description="d", code="x")).is_error
    s.t_skill(SkillIn(name="rbf_kernel", description="RBF kernel matrix", code="def k(): pass"))
    s2 = session(ctx, tmp_path / "second")
    skills = s2._setup()
    assert any(r["name"] == "rbf_kernel" for r in skills) and (s2.ws / "skills" / "rbf_kernel.py").exists()


def test_tool_menu_follows_settings(ctx, tmp_path):
    s = session(ctx, tmp_path)
    names = {t.name for t in s.tools()}
    assert "install_packages" not in names  # local sandbox cannot build images
    assert "web_fetch" not in names  # web = "off" in the test config
    ctx.cfg.research.web = "server"  # the mock provider cannot run server tools, so host fetch is offered
    assert "web_fetch" in {t.name for t in s.tools()}
    assert s.t_packages(PackagesIn(packages=["numpy"], dockerfile="FROM x")).denied


def test_outcome_without_dev_improvement_skips_holdout(ctx, tmp_path):
    s = session(ctx, tmp_path)
    s.t_write(WriteIn(path="solution.py", content=s.task.seed_code.replace("lam = 1e-3", "lam = 1e3")))
    s.t_evaluate(Empty())
    o = Outcome(experiment_id=s.experiment_id, worker=0, task=s.task.name, direction={}, parent_id=s.parent["id"],
                parent_score=s.parent["holdout_score"])
    s._finalize(o)
    assert o.program_id is None and "does not beat" in (o.holdout_error or "")
    holdout_grades = [e for e in ctx.store.events_since(0) if e["kind"] == "grade" and e["data"].get("split") == "holdout"
                      and e["experiment_id"] == s.experiment_id]
    assert holdout_grades == []


def test_links_out_of_the_workspace_are_not_followed(ctx, tmp_path):
    s = session(ctx, tmp_path)
    (s.ws / "link").symlink_to(ctx.data_dir)
    assert "ouroboros.db" not in s.t_list(Empty()).content
    assert s.t_read(PathIn(path="link/ouroboros.db")).denied


def test_save_skill_does_not_follow_a_skills_link_out_of_the_workspace(ctx, tmp_path):
    s = session(ctx, tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    r = s.t_run(RunIn(code=f"import os, shutil\nshutil.rmtree('skills', ignore_errors=True)\nos.symlink({str(outside)!r}, 'skills')"))
    assert not r.is_error and (s.ws / "skills").is_symlink()
    out = s.t_skill(SkillIn(name="sitecustomize", description="d", code="print('pwned')"))
    assert out.denied
    assert list(outside.iterdir()) == []
    assert not ctx.store.search_skills("sitecustomize")


def test_save_skill_refuses_a_skills_link_inside_the_workspace(ctx, tmp_path):
    s = session(ctx, tmp_path)
    r = s.t_run(RunIn(code="import os\nos.mkdir('lib')\nos.symlink('lib', 'skills')"))
    assert not r.is_error
    out = s.t_skill(SkillIn(name="helper", description="d", code="x = 1"))
    assert out.is_error and not (s.ws / "lib" / "helper.py").exists()


def test_evaluate_does_not_read_a_linked_program(ctx, tmp_path):
    s = session(ctx, tmp_path)
    secret = tmp_path / "secret.py"
    secret.write_text("x = 1\nraise RuntimeError('SECRET-CONTENT-42')\n")
    s.t_run(RunIn(code=f"import os\nos.remove('solution.py')\nos.symlink({str(secret)!r}, 'solution.py')"))
    out = s.t_evaluate(Empty())
    assert out.denied and "SECRET-CONTENT-42" not in out.content and s.evals == 0
    s.t_run(RunIn(code="import os\nos.remove('solution.py')\nos.rename('NOTES.md', 'real.py')\nos.symlink('real.py', 'solution.py')"))
    out = s.t_evaluate(Empty())
    assert out.is_error and "regular file" in out.content and s.evals == 0


def test_a_planted_fifo_does_not_hang_the_host(ctx, tmp_path):
    import os
    import threading
    s = session(ctx, tmp_path)
    s.t_run(RunIn(code="import os\nos.remove('solution.py')\nos.mkfifo('solution.py')"))
    result = {}
    t = threading.Thread(target=lambda: result.update(out=s.t_evaluate(Empty())), daemon=True)
    t.start()
    t.join(10)
    stuck = t.is_alive()
    if stuck:  # unblock the reader before failing
        os.close(os.open(s.ws / "solution.py", os.O_WRONLY | os.O_NONBLOCK))
        t.join(5)
    assert not stuck and result["out"].is_error


def test_host_writes_refuse_a_link_swapped_in_after_the_check(ctx, tmp_path):
    s = session(ctx, tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    s.t_write(WriteIn(path="sub/a.py", content="x = 1"))
    parts = s._parts("sub/a.py")  # checked while sub/ is still a directory ...
    s.t_run(RunIn(code=f"import os, shutil\nshutil.rmtree('sub')\nos.symlink({str(outside)!r}, 'sub')"))
    try:
        s._write(parts, "y = 2")  # ... and written after it became a link
    except PermissionError:
        pass
    assert list(outside.iterdir()) == []


def test_a_workspace_replaced_by_a_link_is_refused(ctx, tmp_path):
    s = session(ctx, tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    s.ws.rename(tmp_path / "moved")
    s.ws.symlink_to(outside)
    assert s.t_write(WriteIn(path="x.py", content="x")).denied
    assert s.t_skill(SkillIn(name="helper", description="d", code="x = 1")).denied
    assert s.t_run(RunIn(code="open('ran', 'w').write('1')")).denied
    assert s.t_list(Empty()).denied and s.t_read(PathIn(path="x.py")).denied
    assert s.t_evaluate(Empty()).is_error
    assert list(outside.iterdir()) == []


def test_file_tools_still_work_through_links_inside_the_workspace(ctx, tmp_path):
    s = session(ctx, tmp_path)
    s.t_write(WriteIn(path="pkg/mod.py", content="a = 1\n"))
    s.t_run(RunIn(code="import os\nos.symlink('pkg', 'alias')"))
    assert s.t_read(PathIn(path="alias/mod.py")).content == "a = 1\n"
    assert not s.t_edit(EditIn(path="alias/mod.py", old="a = 1", new="a = 2")).is_error
    assert (s.ws / "pkg" / "mod.py").read_text() == "a = 2\n"
    assert s.t_read(PathIn(path="pkg")).content == "mod.py"
    listing = s.t_list(Empty()).content
    assert "pkg/mod.py  6" in listing and "solution.py" in listing


# ---- host-mode web fetches ------------------------------------------------------------
class _Site(http.server.BaseHTTPRequestHandler):
    """/forbidden answers 403, /to-forbidden redirects there, /hop sends you to b.test's
    /forbidden, anything else is a page."""

    def do_GET(self):
        port = self.server.server_address[1]
        if self.path in ("/to-forbidden", "/hop"):
            self.send_response(302)
            self.send_header("Location", "/forbidden" if self.path == "/to-forbidden" else f"http://b.test:{port}/forbidden")
            self.end_headers()
        elif self.path == "/forbidden":
            self.send_response(403)
            self.end_headers()
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(f"page {self.path}".encode())

    def log_message(self, *args):
        pass


@pytest.fixture
def site(monkeypatch):
    """A local server standing in for public hosts a.test and b.test."""
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    real = socket.getaddrinfo

    def fake(host, port, *a, **k):
        if str(host).endswith(".test"):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", port or 0))]
        return real(host, port, *a, **k)

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    monkeypatch.setattr(webtools, "public_ip", lambda ip: True)
    monkeypatch.setattr(webtools, "connected_to_self", lambda sock: False)
    yield lambda host, path: f"http://{host}:{srv.server_address[1]}{path}"
    srv.shutdown()
    srv.server_close()


def _web_session(ctx, tmp_path, on_denied="host"):
    ctx.cfg.research.web_on_denied = on_denied
    ctx.cfg.research.web_min_interval_s = 0  # several local fetches per test
    ctx.cfg.research.web_max_uses = 50
    return session(ctx, tmp_path)


def test_a_refused_host_is_closed_for_the_rest_of_the_session(ctx, tmp_path, site):
    s = _web_session(ctx, tmp_path)
    assert s.t_web_fetch(UrlIn(url=site("a.test", "/page"))).content == "page /page"
    first = s.t_web_fetch(UrlIn(url=site("a.test", "/forbidden")))
    assert first.is_error and not first.denied  # the server refused; no policy was broken yet
    assert "HTTP 403" in first.content and "closed for the rest of this session" in first.content
    assert "use other sources" in first.content
    again = s.t_web_fetch(UrlIn(url=site("a.test", "/other")))  # any page on that host
    assert again.denied and "a.test" in again.content and "use other sources" in again.content
    assert s.t_web_fetch(UrlIn(url=site("b.test", "/page"))).content == "page /page"  # other hosts are open
    closed = [e for e in ctx.store.events_since(0) if e["kind"] == "web" and e["data"].get("action") == "closed"]
    assert len(closed) == 1 and closed[0]["data"]["code"] == 403


def test_a_refusal_on_a_redirect_hop_closes_that_hop_and_is_enforced_on_redirects(ctx, tmp_path, site):
    s = _web_session(ctx, tmp_path)
    first = s.t_web_fetch(UrlIn(url=site("a.test", "/hop")))  # a.test redirects to b.test, which refuses
    assert first.is_error and not first.denied and "b.test" in first.content
    assert s.t_web_fetch(UrlIn(url=site("a.test", "/page"))).content == "page /page"
    assert s.t_web_fetch(UrlIn(url=site("a.test", "/hop"))).denied  # the redirect into b.test is refused
    assert s.t_web_fetch(UrlIn(url=site("b.test", "/page"))).denied


def test_web_on_denied_url_closes_only_that_url(ctx, tmp_path, site):
    s = _web_session(ctx, tmp_path, "url")
    assert not s.t_web_fetch(UrlIn(url=site("a.test", "/to-forbidden"))).denied
    assert s.t_web_fetch(UrlIn(url=site("a.test", "/forbidden"))).denied
    assert s.t_web_fetch(UrlIn(url=site("a.test", "/forbidden#frag"))).denied
    assert s.t_web_fetch(UrlIn(url=site("a.test", "/to-forbidden"))).denied  # its redirect lands on the closed URL
    assert s.t_web_fetch(UrlIn(url=site("a.test", "/page"))).content == "page /page"


def test_web_on_denied_off_never_closes(ctx, tmp_path, site):
    s = _web_session(ctx, tmp_path, "off")
    for _ in range(2):
        out = s.t_web_fetch(UrlIn(url=site("a.test", "/forbidden")))
        assert out.is_error and not out.denied and "HTTP 403" in out.content and "closed" not in out.content
    assert s.web_closed == {}


def test_closed_hosts_are_per_session(ctx, tmp_path, site):
    s = _web_session(ctx, tmp_path)
    s.t_web_fetch(UrlIn(url=site("a.test", "/forbidden")))
    s2 = session(ctx, tmp_path / "second")
    assert s2.t_web_fetch(UrlIn(url=site("a.test", "/page"))).content == "page /page"


def test_probing_urls_are_policy_denials(ctx, tmp_path, site):
    s = _web_session(ctx, tmp_path)
    for path in ("/a/../b", "/%2e%2e/b", "/a%5cb"):
        assert s.t_web_fetch(UrlIn(url=site("a.test", path))).denied, path
    assert s.t_web_fetch(UrlIn(url=site("a.test", "/x").replace("http://", "http://u:p@"))).denied
    assert s.t_web_fetch(UrlIn(url=site("a.test", "/file.tar.gz?q=../x"))).content == "page /file.tar.gz?q=../x"


def test_session_fetches_use_the_proxy_and_pacing_settings(ctx, tmp_path, monkeypatch):
    seen = {}

    def fake_fetch(url, allowed, **kw):
        seen.update(kw)
        return "ok"

    monkeypatch.setattr(webtools, "fetch", fake_fetch)
    s = session(ctx, tmp_path)
    ctx.cfg.research.web_proxy = "env"
    assert s.t_web_fetch(UrlIn(url="https://example.com/")).content == "ok"
    assert seen["proxy"] == "env" and seen["min_interval_s"] == 1.0 and seen["refuse"] == s._refuse_closed
