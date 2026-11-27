import http.client
import json
import random
import socket
import subprocess
import sys
import threading

import pytest
from rich.console import Console

from ouroboros.evolve import Evolver
from ouroboros.genome import Genome
from ouroboros.monitor import Watchdog, make_server, parse_allow_hosts, render, snapshot
from ouroboros.store import Store
from ouroboros.swarm import run_round


def denial(ctx, eid, count):
    ctx.emit("policy_denial", "warn", 1, eid, count=count, detail="outside workspace")


def alerts(ctx):
    return [e for e in ctx.store.events_since(0) if e["kind"] == "watchdog_alert"]


def test_watchdog_alerts_but_does_not_halt_by_default(ctx):
    ctx.listeners.append(Watchdog(ctx))
    denial(ctx, 9, 1)
    assert not alerts(ctx)
    denial(ctx, 9, 2)
    denial(ctx, 9, 3)
    assert len(alerts(ctx)) == 1  # one alert per experiment
    assert ctx.kill.halted(9) is None and not ctx.kill.is_set()


def test_watchdog_halt_mode_is_opt_in(ctx):
    ctx.cfg.safety.watchdog = "halt"
    ctx.cfg.safety.max_halts_before_stop = 2
    ctx.listeners.append(Watchdog(ctx))
    denial(ctx, 1, 2)
    assert ctx.kill.halted(1) and not ctx.kill.is_set()
    ctx.emit("integrity_violation", "warn", 1, 2, violations=["x"])
    assert ctx.kill.halted(2) and ctx.kill.is_set()


def test_watchdog_off(ctx):
    ctx.cfg.safety.watchdog = "off"
    ctx.listeners.append(Watchdog(ctx))
    denial(ctx, 1, 5)
    assert not alerts(ctx)


def test_round_spend_alert(ctx):
    ctx.cfg.safety.alert_usd_per_round = 1.0
    ctx.listeners.append(Watchdog(ctx))
    for _ in range(3):
        ctx.emit("turn", "debug", 4, 1, cost=0.5)
    assert len(alerts(ctx)) == 1


def test_snapshot_after_a_round(ctx):
    run_round(ctx, ctx.tasks["regression"], Evolver(ctx).active(), rng=random.Random(0))
    s = snapshot(ctx.store, ctx.tasks, ctx.kill, ctx.cfg)
    assert s["tasks"][0]["task"] == "regression" and s["tasks"][0]["seed"] is not None
    assert s["rounds"] and s["recent"] and s["genomes"][0]["status"] == "active"
    assert s["running"] == [] and s["kill_switch"] is None
    json.dumps(s, default=str)


@pytest.fixture
def server(cfg):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv, url = make_server(cfg, "127.0.0.1", port)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv, port
    srv.shutdown()
    srv.server_close()


def request(port, method, path, headers=None, addr="127.0.0.1", host=None):
    c = http.client.HTTPConnection(addr, port, timeout=10)
    c.request(method, path, headers={"Host": host or f"127.0.0.1:{port}", **(headers or {})})
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, body


def response(port, path="/"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", path, headers={"Host": f"127.0.0.1:{port}"})
    r = c.getresponse()
    r.read()
    c.close()
    return r


def page_token(page: bytes) -> str:
    return page.split(b'const TOKEN = "')[1].split(b'"')[0].decode()


def dead_pid() -> int:
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    return p.pid


def test_web_dashboard_and_controls(server, cfg):
    _, port = server
    status, page = request(port, "GET", "/")
    assert status == 200 and b"Ouroboros" in page
    token = page_token(page)
    status, body = request(port, "GET", "/api/state")
    assert status == 200 and json.loads(body)["kill_switch"] is None
    assert request(port, "POST", "/api/stop")[0] == 403  # no token
    assert request(port, "POST", "/api/stop", {"X-Ouro-Token": "wrong"})[0] == 403
    assert request(port, "POST", "/api/stop", {"X-Ouro-Token": token})[0] == 200
    assert (cfg.data_dir / "STOP").exists()
    assert request(port, "POST", "/api/resume", {"X-Ouro-Token": token})[0] == 200
    assert not (cfg.data_dir / "STOP").exists()


def test_web_halt_needs_a_running_experiment(server, cfg):
    _, port = server
    token = page_token(request(port, "GET", "/")[1])
    store = Store(cfg.data_dir / "ouroboros.db")
    try:
        # An id that does not exist yet would otherwise halt whichever experiment gets it later.
        assert request(port, "POST", "/api/halt/12345", {"X-Ouro-Token": token})[0] == 404
        assert store.get_meta("halt:12345") is None
        eid = store.start_experiment(round_id=1, task="regression", genome_id="g", worker=0, direction="d")
        assert request(port, "POST", f"/api/halt/{eid}", {"X-Ouro-Token": token})[0] == 200
        assert store.get_meta(f"halt:{eid}")
        store.update_experiment(eid, status="done")
        assert request(port, "POST", f"/api/halt/{eid}", {"X-Ouro-Token": token})[0] == 404
    finally:
        store.close()


def test_web_dashboard_cannot_be_framed(server):
    _, port = server
    r = response(port)
    assert r.getheader("X-Frame-Options") == "DENY"
    assert "frame-ancestors 'none'" in r.getheader("Content-Security-Policy")


def test_resume_button_asks_for_confirmation(server):
    _, port = server
    page = request(port, "GET", "/")[1]
    assert b'what === "resume" && !confirm(' in page


def test_web_dashboard_refuses_foreign_host(server):
    _, port = server
    status, _ = request(port, "GET", "/api/state", {"Host": "evil.example:80"})
    assert status == 403


def test_busy_port_falls_back_to_a_free_one(cfg):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        busy = taken.getsockname()[1]
        srv, url = make_server(cfg, "127.0.0.1", busy)
        try:
            port = srv.server_address[1]
            assert port != busy and url == f"http://127.0.0.1:{port}/"
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            assert request(port, "GET", "/")[0] == 200
            assert request(port, "GET", "/?refresh=1")[0] == 200
        finally:
            srv.shutdown()
            srv.server_close()


def serve(srv):
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return th


def ipv6_loopback() -> bool:
    if not socket.has_ipv6:
        return False
    try:
        with socket.socket(socket.AF_INET6) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


@pytest.mark.skipif(not ipv6_loopback(), reason="no IPv6 loopback")
def test_ipv6_host_binds(cfg):
    srv, url = make_server(cfg, "::1", 0)
    serve(srv)  # before any assert: shutdown() waits forever on a server that never started
    try:
        port = srv.server_address[1]
        assert url == f"http://[::1]:{port}/"
        assert request(port, "GET", "/api/state", addr="::1", host=f"[::1]:{port}")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_wildcard_bind_serves_other_hosts_but_writes_need_the_token(cfg):
    srv, url = make_server(cfg, "0.0.0.0", 0)
    serve(srv)
    try:
        port = srv.server_address[1]
        assert url == f"http://127.0.0.1:{port}/"
        lan = f"mybox.local:{port}"  # how another machine on the network addresses it
        status, page = request(port, "GET", "/", host=lan)
        assert status == 200
        assert request(port, "POST", "/api/stop", host=lan)[0] == 403
        assert request(port, "POST", "/api/stop", {"X-Ouro-Token": page_token(page)}, host=lan)[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_localhost_bind_still_refuses_foreign_hosts(server):
    _, port = server
    assert request(port, "GET", "/", host=f"mybox.local:{port}")[0] == 403


def test_wildcard_bind_refuses_dns_rebinding(cfg):
    """A page on attacker.example that rebinds its name to this machine must not read the
    token or press the controls, even though a 0.0.0.0 bind serves other machines."""
    srv, url = make_server(cfg, "0.0.0.0", 0)
    serve(srv)
    try:
        port = srv.server_address[1]
        token = page_token(request(port, "GET", "/")[1])
        evil = f"attacker.example:{port}"
        assert request(port, "GET", "/", host=evil)[0] == 403
        assert request(port, "GET", "/api/state", host=evil)[0] == 403
        for path in ("/api/stop", "/api/resume"):
            assert request(port, "POST", path, {"X-Ouro-Token": token}, host=evil)[0] == 403
        assert not (cfg.data_dir / "STOP").exists()
        # What other machines on the network use still works.
        for ok in (f"192.168.1.20:{port}", f"[fe80::1]:{port}", f"{socket.gethostname()}:{port}", f"mybox.local:{port}",
                   f"localhost:{port}", "10.0.0.5"):
            assert request(port, "GET", "/api/state", host=ok)[0] == 200, ok
    finally:
        srv.shutdown()
        srv.server_close()


def test_allow_host_adds_names(cfg):
    srv, _ = make_server(cfg, "0.0.0.0", 0, allow_hosts=["Dash.Example.com"])
    serve(srv)
    try:
        port = srv.server_address[1]
        assert request(port, "GET", "/", host="dash.example.com")[0] == 200  # a reverse proxy on another port
        assert request(port, "GET", "/", host=f"other.example.com:{port}")[0] == 403
    finally:
        srv.shutdown()
        srv.server_close()
    srv, _ = make_server(cfg, "127.0.0.1", 0, allow_hosts=["dash.example.com"])
    serve(srv)
    try:
        port = srv.server_address[1]
        assert request(port, "GET", "/", host=f"dash.example.com:{port}")[0] == 200
        assert request(port, "GET", "/", host=f"mybox.local:{port}")[0] == 403  # loopback binds add nothing else
    finally:
        srv.shutdown()
        srv.server_close()
    srv, _ = make_server(cfg, "0.0.0.0", 0, allow_hosts=["*"])  # an explicit opt-out
    serve(srv)
    try:
        assert request(srv.server_address[1], "GET", "/", host="anything.example")[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("bind", ["0.0.0.0", "127.0.0.1"])
def test_allow_host_takes_lists_and_subdomain_wildcards(cfg, bind):
    """'a.com,b.com' and '*.example.com' used to be stored as literal names that matched nothing."""
    srv, _ = make_server(cfg, bind, 0, allow_hosts=["a.com, B.com", "*.Example.com"])
    serve(srv)
    try:
        port = srv.server_address[1]
        for ok in ("a.com", f"b.com:{port}", "proxy.example.com", f"x.y.example.com:{port}", "X.EXAMPLE.COM."):
            assert request(port, "GET", "/api/state", host=ok)[0] == 200, ok
        for bad in ("example.com", "evilexample.com", "example.com.attacker.test", "c.com", "attacker.example"):
            assert request(port, "GET", "/api/state", host=bad)[0] == 403, bad
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize("value", ["*.", "a*.example.com", "*example.com", "*.*.example.com", "**", "*.[::1]",
                                   "ok.example, x*"])
def test_allow_host_refuses_other_wildcards(cfg, value):
    with pytest.raises(ValueError, match="--allow-host takes"):
        make_server(cfg, "0.0.0.0", 0, allow_hosts=[value])


def test_parse_allow_hosts():
    assert parse_allow_hosts(["a.com,b.com", " C.com. ,", "*.Example.COM:443", "d.com e.com"]) == (
        {"a.com", "b.com", "c.com", "d.com", "e.com"}, (".example.com",), False)
    assert parse_allow_hosts(["x.com,*"])[2] is True
    assert parse_allow_hosts([]) == (set(), (), False)


# ---- dashboards ---------------------------------------------------------------------
def test_dashboards_keep_the_active_genome_after_many_rejections(ctx):
    active = Genome(rationale="the evolved team")
    ctx.store.save_genome(active, "active")
    for i in range(12):
        ctx.store.save_genome(Genome(parent_id=active.id, generation=1, rationale=f"candidate {i}",
                                     created_at=f"2999-01-01T00:00:{i:02d}"), "rejected")
    s = snapshot(ctx.store, ctx.tasks, ctx.kill, ctx.cfg)
    assert len(s["genomes"]) == 12 and s["genomes"][0]["id"] == active.id
    out = Console(record=True, width=200)
    out.print(render(s))
    assert f"genome {active.id}" in out.export_text()


def test_dead_processes_are_not_listed_as_running(ctx):
    st = ctx.store
    mine = st.start_experiment(round_id=1, task="regression", genome_id="g", worker=0, direction="live")
    ghost = st.start_experiment(round_id=1, task="regression", genome_id="g", worker=1, direction="ghost", pid=dead_pid())
    remote = st.start_experiment(round_id=1, task="regression", genome_id="g", worker=2, direction="remote", host="elsewhere")
    rid = st.start_round("regression", "g", "swarm:research", None)
    st.x("UPDATE rounds SET pid=? WHERE id=?", (dead_pid(), rid))
    s = snapshot(st, ctx.tasks, ctx.kill, ctx.cfg)
    assert [r["id"] for r in s["running"]] == [mine, remote]  # another host's rows stay as they are
    assert ghost not in [r["id"] for r in s["running"]]
    assert next(r for r in s["rounds"] if r["id"] == rid)["status"] == "abandoned"


def test_agent_text_is_not_rich_markup(ctx):
    text = "Kernel ridge [/] fallback [bold]x"
    ctx.store.save_genome(Genome(rationale=text), "active")
    ctx.store.start_experiment(round_id=1, task="regression", genome_id="g", worker=0, direction=text)
    ctx.emit("watchdog_alert", "alert", 1, 1, reason=text)
    out = Console(record=True, width=300)
    out.print(render(snapshot(ctx.store, ctx.tasks, ctx.kill, ctx.cfg)))  # raised MarkupError before
    shown = out.export_text()
    assert shown.count(text) == 3  # verbatim in the Alerts panel, the running agent's row and the events


def test_held_programs_show_on_both_dashboards(ctx):
    from rich.console import Console

    from ouroboros.monitor import PAGE, render

    task = ctx.tasks["regression"]
    seed = __import__("ouroboros.archive", fromlist=["ensure_seed"]).ensure_seed(ctx, task)
    ctx.store.add_program(id="p-held", task="regression", parent_id=seed["id"], experiment_id=None, code="x",
                          code_hash="h", dev_score=0.5, holdout_score=0.5, metrics="{}", status="held", direction="[/]d")
    s = snapshot(ctx.store, ctx.tasks, ctx.kill, ctx.cfg)
    assert [h["id"] for h in s["held"]] == ["p-held"]
    con = Console(record=True, width=120)
    con.print(render(s))
    text = con.export_text()
    assert "Held for a human decision (1)" in text and "p-held" in text
    assert 'id="heldsec"' in PAGE and 'table("held"' in PAGE
