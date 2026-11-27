import http.client
import json
import random
import socket
import threading

import pytest

from ouroboros.evolve import Evolver
from ouroboros.monitor import Watchdog, make_server, snapshot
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


def request(port, method, path, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, headers={"Host": f"127.0.0.1:{port}", **(headers or {})})
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, body


def test_web_dashboard_and_controls(server, cfg):
    _, port = server
    status, page = request(port, "GET", "/")
    assert status == 200 and b"Ouroboros" in page
    token = page.split(b'const TOKEN = "')[1].split(b'"')[0].decode()
    status, body = request(port, "GET", "/api/state")
    assert status == 200 and json.loads(body)["kill_switch"] is None
    assert request(port, "POST", "/api/stop")[0] == 403  # no token
    assert request(port, "POST", "/api/stop", {"X-Ouro-Token": "wrong"})[0] == 403
    assert request(port, "POST", "/api/stop", {"X-Ouro-Token": token})[0] == 200
    assert (cfg.data_dir / "STOP").exists()
    assert request(port, "POST", "/api/halt/12", {"X-Ouro-Token": token})[0] == 200
    assert request(port, "POST", "/api/resume", {"X-Ouro-Token": token})[0] == 200
    assert not (cfg.data_dir / "STOP").exists()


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
