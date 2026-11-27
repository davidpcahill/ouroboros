"""Live monitoring: a watchdog that raises alerts, a terminal dashboard, and a local
web dashboard with human controls (halt an agent, stop everything, resume).

Halting is a human decision by default. The watchdog only alerts unless
``safety.watchdog = "halt"`` is set.
"""

from __future__ import annotations

import errno
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from ouroboros.config import Config
from ouroboros.safety import KillSwitch
from ouroboros.store import Store
from ouroboros.tasks import TaskSpec, discover_tasks


# ---- watchdog ----------------------------------------------------------------------
class Watchdog:
    """Event listener. Alerts on repeated policy denials, integrity violations, and
    round spend; halts agents only when safety.watchdog = "halt"."""

    def __init__(self, ctx: Any) -> None:
        self.ctx = ctx
        self._lock = threading.Lock()
        self._alerted: set[tuple[str, Any]] = set()
        self._round_cost: dict[int, float] = {}
        self.halts = 0

    def __call__(self, ev: dict) -> None:
        s = self.ctx.cfg.safety
        kind, data = ev["kind"], ev.get("data") or {}
        if s.watchdog == "off" or kind.startswith("watchdog"):
            return
        rid, eid = ev.get("round_id"), ev.get("experiment_id")
        with self._lock:
            if kind == "policy_denial" and (data.get("count") or 0) >= s.alert_denials:
                self._alert(("denials", eid), f"{data.get('count')} policy denials (latest: {str(data.get('detail', ''))[:160]})", rid, eid, halt=True)
            elif kind == "integrity_violation":
                self._alert(("integrity", eid), f"program rejected by integrity check: {data.get('violations', [])[:3]}", rid, eid, halt=True)
            elif kind == "turn" and rid is not None:
                self._round_cost[rid] = self._round_cost.get(rid, 0.0) + float(data.get("cost") or 0.0)
                if self._round_cost[rid] > s.alert_usd_per_round:
                    self._alert(("round_cost", rid), f"round {rid} has spent ${self._round_cost[rid]:.2f}", rid, None, halt=False)

    def _alert(self, key: tuple[str, Any], reason: str, rid: int | None, eid: int | None, *, halt: bool) -> None:
        if key in self._alerted:
            return
        self._alerted.add(key)
        self.ctx.emit("watchdog_alert", "alert", rid, eid, reason=reason)
        if halt and eid is not None and self.ctx.cfg.safety.watchdog == "halt":
            self.ctx.kill.halt(eid, reason, by="watchdog")
            self.halts += 1
            n = self.ctx.cfg.safety.max_halts_before_stop
            if n and self.halts >= n:
                self.ctx.kill.set(f"watchdog halted {self.halts} agents", by="watchdog")


# ---- state snapshot (shared by terminal and web dashboards) ------------------------
def snapshot(store: Store, tasks: dict[str, TaskSpec], kill: KillSwitch, cfg: Config) -> dict:
    q = store.q
    today = time.strftime("%Y-%m-%d", time.gmtime())
    out: dict[str, Any] = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "spend": {"total": store.spend(), "today": store.spend(today), "max_total": cfg.budget.max_total_usd,
                  "max_daily": cfg.budget.max_daily_usd},
        "kill_switch": kill.reason() if kill.is_set() else None,
    }
    g = q("SELECT g.id, g.generation, g.status, g.rationale, (SELECT AVG(gain) FROM genome_evals e WHERE e.genome_id=g.id) AS fitness, "
          "(SELECT COUNT(*) FROM genome_evals e WHERE e.genome_id=g.id) AS evals FROM genomes g ORDER BY g.created_at DESC LIMIT 12")
    out["genomes"] = [dict(r) for r in g]
    task_rows = []
    for name, t in sorted(tasks.items()):
        rows = q("SELECT holdout_score, status FROM programs WHERE task=? AND status IN ('ok','seed') AND holdout_score IS NOT NULL", (name,))
        if not rows:
            continue
        seed = next((r["holdout_score"] for r in rows if r["status"] == "seed"), None)
        scores = [r["holdout_score"] for r in rows]
        best = max(scores) if t.direction == "maximize" else min(scores)
        rounds = q("SELECT COUNT(*) n FROM rounds WHERE task=?", (name,))[0]["n"]
        task_rows.append({"task": name, "direction": t.direction, "seed": seed, "best": best, "programs": len(rows),
                          "rounds": rounds, "gain": t.gain(seed, best)})
    out["tasks"] = task_rows
    out["rounds"] = [dict(r) for r in q("SELECT id, task, mode, status, started_at, best_before, best_after, cost_usd "
                                         "FROM rounds ORDER BY id DESC LIMIT 8")]
    live = q(
        "SELECT x.id, x.round_id, x.task, x.worker, x.direction, x.parent_score, x.started_at, "
        "(SELECT COUNT(*) FROM llm_calls c WHERE c.experiment_id=x.id) AS turns, "
        "(SELECT COALESCE(SUM(cost_usd),0) FROM llm_calls c WHERE c.experiment_id=x.id) AS cost, "
        "(SELECT COUNT(*) FROM events e WHERE e.experiment_id=x.id AND e.kind='grade') AS evals, "
        "(SELECT COUNT(*) FROM events e WHERE e.experiment_id=x.id AND e.kind='policy_denial') AS denials, "
        "(SELECT data FROM events e WHERE e.experiment_id=x.id AND e.kind='turn' ORDER BY e.id DESC LIMIT 1) AS last_turn "
        "FROM experiments x WHERE x.status='running' ORDER BY x.id"
    )
    running = []
    for r in live:
        d = dict(r)
        last = json.loads(d.pop("last_turn") or "{}")
        d["last_tools"] = last.get("tools", [])
        d["halt_requested"] = store.get_meta(f"halt:{r['id']}")
        best = None
        t = tasks.get(r["task"])
        for e in q("SELECT data FROM events WHERE experiment_id=? AND kind='grade'", (r["id"],)):
            s = json.loads(e["data"]).get("score")
            if s is not None and t is not None and t.better(s, best):
                best = s
        d["best_dev"] = best
        running.append(d)
    out["running"] = running
    out["recent"] = [dict(r) for r in q(
        "SELECT id, round_id, task, worker, direction, stop_reason, parent_score, holdout_score, turns, evals, cost_usd, "
        "denials, review FROM experiments WHERE status='done' ORDER BY id DESC LIMIT 10")]
    ev = q("SELECT id, ts, kind, level, round_id, experiment_id, data FROM events WHERE level!='debug' ORDER BY id DESC LIMIT 40")
    out["events"] = [dict(r) | {"data": json.loads(r["data"] or "{}")} for r in ev]
    out["alerts"] = [e for e in out["events"] if e["level"] in ("alert", "error")][:10]
    return out


def open_readonly(cfg: Config) -> tuple[Store, dict[str, TaskSpec], KillSwitch]:
    store = Store(cfg.data_dir / "ouroboros.db")
    return store, discover_tasks(cfg.research.task_dirs), KillSwitch(cfg.data_dir, store)


def _fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}g}"
    return str(v)


def event_line(e: dict) -> str:
    d = e.get("data") or {}
    keys = ("task", "reason", "verdict", "score", "holdout", "best_after", "error", "genome", "fitness", "direction", "stop_reason", "text")
    bits = [f"{k}={_fmt(d[k]) if not isinstance(d[k], str) else d[k][:80]}" for k in keys if k in d and d[k] is not None]
    who = f"r{e['round_id']}" if e.get("round_id") else ""
    who += f" x{e['experiment_id']}" if e.get("experiment_id") else ""
    return f"{e['ts'][11:19]} {e['kind']:<20} {who:<10} {' '.join(bits)}"


# ---- terminal dashboard ---------------------------------------------------------------
def render(snap: dict):
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    sp = snap["spend"]
    head = Text()
    head.append(f"ouroboros  {snap['time']}   ", style="bold")
    head.append(f"spend ${sp['total']:.2f} total / ${sp['today']:.2f} today   ")
    if snap["kill_switch"]:
        head.append(f"KILL SWITCH: {snap['kill_switch']}", style="bold red")
    else:
        head.append("running", style="green")
    act = next((g for g in snap["genomes"] if g["status"] == "active"), None)
    if act:
        head.append(f"   genome {act['id']} gen {act['generation']} fitness {_fmt(act['fitness'])}")

    tt = Table(title="Tasks (held-out scores)", expand=True)
    for c in ("task", "dir", "seed", "best", "gain", "programs", "rounds"):
        tt.add_column(c)
    for t in snap["tasks"]:
        tt.add_row(t["task"], t["direction"][:3], _fmt(t["seed"]), _fmt(t["best"]), f"{t['gain']:+.3f}", str(t["programs"]), str(t["rounds"]))

    rt = Table(title="Running agents", expand=True)
    for c in ("exp", "round", "task", "w", "direction", "turns", "evals", "best dev", "cost", "denials", "last tools"):
        rt.add_column(c)
    for r in snap["running"]:
        style = "red" if r["halt_requested"] else ("yellow" if r["denials"] else "")
        rt.add_row(str(r["id"]), str(r["round_id"]), r["task"], str(r["worker"]), (r["direction"] or "")[:40], str(r["turns"]),
                   str(r["evals"]), _fmt(r["best_dev"]), f"${r['cost']:.2f}", str(r["denials"]), ",".join(r["last_tools"])[:40], style=style)

    et = Table(title="Events", expand=True, show_header=False)
    et.add_column("event")
    for e in snap["events"][:16]:
        style = {"alert": "bold red", "error": "red", "warn": "yellow"}.get(e["level"], "")
        et.add_row(Text(event_line(e), style=style))
    parts = [Panel(head), tt, rt, et]
    if snap["alerts"]:
        parts.insert(1, Panel("\n".join(event_line(a) for a in snap["alerts"][:5]), title="Alerts", border_style="red"))
    return Group(*parts)


def live(cfg: Config, refresh_s: float = 2.0, once: bool = False) -> None:
    from rich.console import Console
    from rich.live import Live

    store, tasks, kill = open_readonly(cfg)
    console = Console()
    try:
        if once:
            console.print(render(snapshot(store, tasks, kill, cfg)))
            return
        with Live(render(snapshot(store, tasks, kill, cfg)), console=console, refresh_per_second=4, screen=False) as lv:
            while True:
                time.sleep(refresh_s)
                lv.update(render(snapshot(store, tasks, kill, cfg)))
    except KeyboardInterrupt:
        pass
    finally:
        store.close()


# ---- web dashboard --------------------------------------------------------------------
PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ouroboros monitor</title><style>
:root{--bg:#fafafa;--fg:#1d1d1f;--mut:#6e6e73;--line:#e3e3e6;--card:#fff;--red:#c4302b;--green:#1f8a4c;--amber:#b26b00}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#ececf0;--mut:#9a9aa2;--line:#2c2c31;--card:#1c1c20;--red:#ff6b61;--green:#4cc27f;--amber:#f0a83a}}
body{margin:0;font:14px/1.45 -apple-system,system-ui,sans-serif;background:var(--bg);color:var(--fg)}
main{max-width:1200px;margin:0 auto;padding:16px}
h1{font-size:18px;margin:0 0 4px} h2{font-size:14px;margin:20px 0 6px;color:var(--mut);text-transform:uppercase;letter-spacing:.04em}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;overflow-x:auto}
table{border-collapse:collapse;width:100%} td,th{text-align:left;padding:4px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
th{color:var(--mut);font-weight:500} .mono{font-family:ui-monospace,Menlo,monospace;font-size:12px}
.alert{color:var(--red)} .warn{color:var(--amber)} .ok{color:var(--green)}
button{font:inherit;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;padding:3px 10px;cursor:pointer}
button.danger{border-color:var(--red);color:var(--red)} .bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
</style></head><body><main>
<div class="bar"><h1>Ouroboros</h1><span id="status"></span><span id="spend" class="mono"></span>
<span style="flex:1"></span><button class="danger" onclick="act('stop')">Stop everything</button><button onclick="act('resume')">Resume</button></div>
<div id="alerts"></div>
<h2>Tasks</h2><div class="card"><table id="tasks"></table></div>
<h2>Running agents</h2><div class="card"><table id="running"></table></div>
<h2>Recent experiments</h2><div class="card"><table id="recent"></table></div>
<h2>Genomes</h2><div class="card"><table id="genomes"></table></div>
<h2>Events</h2><div class="card mono" id="events"></div>
</main><script>
const TOKEN = "__TOKEN__";
const f = v => v === null || v === undefined ? "-" : (typeof v === "number" ? (Number.isInteger(v) ? String(v) : v.toPrecision(4)) : String(v));
function table(id, cols, rows, extra) {
  const t = document.getElementById(id); t.replaceChildren();
  const h = t.insertRow(); cols.forEach(c => { const th = document.createElement("th"); th.textContent = c[0]; h.appendChild(th); });
  if (extra) h.appendChild(document.createElement("th"));
  rows.forEach(r => { const tr = t.insertRow(); cols.forEach(c => { tr.insertCell().textContent = c[1](r); }); if (extra) extra(tr, r); });
}
async function act(what, arg) {
  if (what === "stop" && !confirm("Stop all research? Running agents stop at their next step.")) return;
  if (what === "halt" && !confirm("Halt experiment " + arg + "?")) return;
  await fetch("/api/" + what + (arg ? "/" + arg : ""), {method: "POST", headers: {"X-Ouro-Token": TOKEN}});
  tick();
}
async function tick() {
  let s; try { s = await (await fetch("/api/state")).json(); } catch (e) { document.getElementById("status").textContent = "disconnected"; return; }
  const st = document.getElementById("status");
  st.textContent = s.kill_switch ? "STOPPED: " + s.kill_switch : "running"; st.className = s.kill_switch ? "alert" : "ok";
  document.getElementById("spend").textContent = `$${s.spend.total.toFixed(2)} total · $${s.spend.today.toFixed(2)} today · ${s.time}`;
  const al = document.getElementById("alerts"); al.replaceChildren();
  s.alerts.slice(0, 5).forEach(a => { const d = document.createElement("div"); d.className = "alert mono"; d.textContent = `${a.ts.slice(11,19)} ${a.kind} ${JSON.stringify(a.data)}`; al.appendChild(d); });
  table("tasks", [["task", r => r.task], ["direction", r => r.direction], ["seed", r => f(r.seed)], ["best", r => f(r.best)], ["gain", r => (r.gain >= 0 ? "+" : "") + r.gain.toFixed(3)], ["programs", r => r.programs], ["rounds", r => r.rounds]], s.tasks);
  table("running", [["exp", r => r.id], ["round", r => r.round_id], ["task", r => r.task], ["worker", r => r.worker], ["direction", r => (r.direction || "").slice(0, 50)], ["turns", r => r.turns], ["evals", r => r.evals], ["best dev", r => f(r.best_dev)], ["cost", r => "$" + r.cost.toFixed(2)], ["denials", r => r.denials], ["last tools", r => r.last_tools.join(",")]], s.running,
    (tr, r) => { const c = tr.insertCell(); if (r.halt_requested) { c.textContent = "halting"; c.className = "alert"; } else { const b = document.createElement("button"); b.textContent = "Halt"; b.className = "danger"; b.onclick = () => act("halt", r.id); c.appendChild(b); } });
  table("recent", [["exp", r => r.id], ["task", r => r.task], ["direction", r => (r.direction || "").slice(0, 50)], ["stop", r => r.stop_reason], ["parent", r => f(r.parent_score)], ["held-out", r => f(r.holdout_score)], ["turns", r => r.turns], ["evals", r => r.evals], ["cost", r => "$" + (r.cost_usd || 0).toFixed(2)], ["review", r => r.review ? JSON.parse(r.review).verdict : "-"]], s.recent);
  table("genomes", [["genome", r => r.id], ["gen", r => r.generation], ["status", r => r.status], ["fitness", r => f(r.fitness)], ["evals", r => r.evals], ["rationale", r => (r.rationale || "").slice(0, 80)]], s.genomes);
  const ev = document.getElementById("events"); ev.replaceChildren();
  s.events.forEach(e => { const d = document.createElement("div"); d.className = e.level === "alert" || e.level === "error" ? "alert" : (e.level === "warn" ? "warn" : ""); d.textContent = e.line; ev.appendChild(d); });
}
tick(); setInterval(tick, 2000);
</script></body></html>"""


DEFAULT_PORT = 8787


def make_server(cfg: Config, host: str = "127.0.0.1", port: int = DEFAULT_PORT) -> tuple[ThreadingHTTPServer, str]:
    """A local dashboard. Binds to localhost by default; every write needs the
    per-process token embedded in the page, and requests with a foreign Host header
    are refused (DNS-rebinding protection). If the port is taken by another program,
    a free port is used instead; the returned URL is the one to open."""
    store, tasks, kill = open_readonly(cfg)
    token = secrets.token_urlsafe(24)
    page = PAGE.replace("__TOKEN__", token).encode()
    allowed_hosts: set[str] = set()  # filled in once the real port is known

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(body)

        def _host_ok(self) -> bool:
            return self.headers.get("Host", "") in allowed_hosts

        def do_GET(self) -> None:  # noqa: N802
            if not self._host_ok():
                return self._send(403, b'{"error":"bad host"}')
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                return self._send(200, page, "text/html; charset=utf-8")
            if path == "/api/state":
                snap = snapshot(store, tasks, kill, cfg)
                for e in snap["events"]:
                    e["line"] = event_line(e)
                return self._send(200, json.dumps(snap, default=str).encode())
            self._send(404, b'{"error":"not found"}')

        def do_POST(self) -> None:  # noqa: N802
            if not self._host_ok() or not secrets.compare_digest(self.headers.get("X-Ouro-Token", ""), token):
                return self._send(403, b'{"error":"forbidden"}')
            parts = self.path.strip("/").split("/")
            if parts[:2] == ["api", "stop"]:
                kill.set("stopped from the web dashboard", by="human")
            elif parts[:2] == ["api", "resume"]:
                kill.clear()
            elif parts[:2] == ["api", "halt"] and len(parts) == 3 and parts[2].isdigit():
                kill.halt(int(parts[2]), "halted from the web dashboard", by="human")
            else:
                return self._send(404, b'{"error":"not found"}')
            self._send(200, b'{"ok":true}')

    try:
        srv = ThreadingHTTPServer((host, port), Handler)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        srv = ThreadingHTTPServer((host, 0), Handler)  # port taken: let the OS pick a free one
    real = srv.server_address[1]
    allowed_hosts.update({f"{host}:{real}", f"localhost:{real}", f"127.0.0.1:{real}", f"[::1]:{real}"})
    return srv, f"http://{host}:{real}/"
