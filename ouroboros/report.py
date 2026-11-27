"""A self-contained HTML report: progress per task, genome lineage, rounds, findings, spend.
Everything taken from the database is HTML-escaped (agents write some of it)."""

from __future__ import annotations

import html
from pathlib import Path

from ouroboros.config import Config
from ouroboros.genome import Genome, diff
from ouroboros.store import Store
from ouroboros.tasks import TaskSpec, discover_tasks
from ouroboros.util import now_iso, truncate

e = lambda s: html.escape("" if s is None else str(s), quote=True)  # noqa: E731


def _num(v: float | None) -> str:
    return "-" if v is None else f"{v:.5g}"


def progress_svg(points: list[tuple[str, float, str]], seed: float | None, maximize: bool, w: int = 640, h: int = 200) -> str:
    """Dots for every archived program (id, score, status) in creation order, and a
    step line for the best score so far."""
    if not points:
        return "<p class='mut'>No programs yet.</p>"
    ys = [p[1] for p in points] + ([seed] if seed is not None else [])
    lo, hi = min(ys), max(ys)
    if hi - lo < 1e-12:
        lo, hi = lo - 1, hi + 1
    pad = 28
    n = max(1, len(points) - 1)
    X = lambda i: pad + (w - 2 * pad) * i / n  # noqa: E731
    Y = lambda v: h - pad - (h - 2 * pad) * (v - lo) / (hi - lo)  # noqa: E731
    best, path = None, []
    for i, (_, v, _) in enumerate(points):
        if best is None or (v > best if maximize else v < best):
            best = v
        path.append(f"{'M' if i == 0 else 'L'}{X(i):.1f},{Y(best):.1f}")
    dots = "".join(
        f"<circle cx='{X(i):.1f}' cy='{Y(v):.1f}' r='3' class='dot {'seed' if st == 'seed' else ''}'>"
        f"<title>{e(pid)}: {v:.6g}</title></circle>"
        for i, (pid, v, st) in enumerate(points)
    )
    seed_line = ""
    if seed is not None:
        seed_line = f"<line x1='{pad}' x2='{w - pad}' y1='{Y(seed):.1f}' y2='{Y(seed):.1f}' class='seed'/>" \
                    f"<text x='{w - pad}' y='{Y(seed) - 4:.1f}' text-anchor='end' class='lbl'>seed {seed:.4g}</text>"
    return (
        f"<svg viewBox='0 0 {w} {h}' role='img' aria-label='score progress'>"
        f"<text x='{pad}' y='14' class='lbl'>{hi:.4g}</text><text x='{pad}' y='{h - 8}' class='lbl'>{lo:.4g}</text>"
        f"{seed_line}<path d='{' '.join(path)}' class='best'/>{dots}</svg>"
    )


CSS = """
:root{--bg:#fff;--fg:#1d1d1f;--mut:#6e6e73;--line:#e3e3e6;--accent:#2f6fde;--seed:#b26b00;--card:#fafafa}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#ececf0;--mut:#9a9aa2;--line:#2c2c31;--accent:#6ea0ff;--seed:#f0a83a;--card:#1c1c20}}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,system-ui,sans-serif}
main{max-width:1000px;margin:0 auto;padding:24px 16px}
h1{font-size:22px} h2{font-size:16px;margin-top:32px;border-bottom:1px solid var(--line);padding-bottom:4px}
table{border-collapse:collapse;width:100%;display:block;overflow-x:auto} td,th{text-align:left;padding:4px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--mut);font-weight:500} .mut{color:var(--mut)} .card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;margin:12px 0}
svg{width:100%;height:auto} .best{fill:none;stroke:var(--accent);stroke-width:2} .dot{fill:var(--accent);opacity:.45} .dot.seed{fill:var(--seed);opacity:1}
.seed{stroke:var(--seed);stroke-dasharray:4 4} .lbl{fill:var(--mut);font-size:11px} pre{white-space:pre-wrap;font-size:12px}
"""


def build(store: Store, tasks: dict[str, TaskSpec], out: Path) -> Path:
    q = store.q
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Ouroboros report</title><style>{CSS}</style></head><body><main>",
             f"<h1>Ouroboros research report</h1><p class='mut'>Generated {e(now_iso())}. "
             f"Spend ${store.spend():.2f}. Scores are held-out scores from the external grader.</p>"]

    parts.append("<h2>Tasks</h2>")
    for name, t in sorted(tasks.items()):
        rows = q("SELECT id, holdout_score, status, direction, created_at FROM programs WHERE task=? AND status IN ('ok','seed') "
                 "AND holdout_score IS NOT NULL ORDER BY created_at", (name,))
        if not rows:
            continue
        seed = next((r["holdout_score"] for r in rows if r["status"] == "seed"), None)
        pts = [(r["id"], r["holdout_score"], r["status"]) for r in rows]
        scores = [r["holdout_score"] for r in rows]
        best = max(scores) if t.direction == "maximize" else min(scores)
        best_row = next(r for r in rows if r["holdout_score"] == best)
        parts.append(
            f"<div class='card'><b>{e(t.title)}</b> <span class='mut'>({e(name)}, {e(t.direction)})</span><br>"
            f"seed {_num(seed)} → best {_num(best)} (gain {t.gain(seed, best):+.3f}), {len(rows)} programs. "
            f"Best: <code>{e(best_row['id'])}</code> — {e(truncate(best_row['direction'] or '', 160))}"
            f"{progress_svg(pts, seed, t.direction == 'maximize')}</div>"
        )

    parts.append("<h2>Genomes (self-improvement)</h2><table><tr><th>genome</th><th>gen</th><th>status</th><th>fitness</th>"
                 "<th>changes vs parent</th><th>rationale</th></tr>")
    bodies = {r["id"]: r for r in q("SELECT * FROM genomes ORDER BY created_at")}
    for gid, r in bodies.items():
        evals = store.genome_evals(gid)
        fit = sum(x["gain"] for x in evals) / len(evals) if evals else None
        changes = ""
        if r["parent_id"] and r["parent_id"] in bodies:
            try:
                changes = "<br>".join(e(c) for c in diff(Genome.model_validate_json(bodies[r["parent_id"]]["body"]),
                                                         Genome.model_validate_json(r["body"])))
            except ValueError:
                changes = ""
        parts.append(f"<tr><td><code>{e(gid)}</code></td><td>{r['generation']}</td><td>{e(r['status'])}</td>"
                     f"<td>{_num(fit)}</td><td>{changes}</td><td>{e(truncate(r['rationale'] or '', 400))}</td></tr>")
    parts.append("</table>")

    parts.append("<h2>Rounds</h2><table><tr><th>#</th><th>task</th><th>mode</th><th>status</th><th>best before → after</th>"
                 "<th>cost</th><th>summary</th></tr>")
    for r in q("SELECT * FROM rounds ORDER BY id DESC LIMIT 60"):
        parts.append(f"<tr><td>{r['id']}</td><td>{e(r['task'])}</td><td>{e(r['mode'])}</td><td>{e(r['status'])}</td>"
                     f"<td>{_num(r['best_before'])} → {_num(r['best_after'])}</td><td>${r['cost_usd'] or 0:.2f}</td>"
                     f"<td>{e(truncate(r['summary'] or '', 300))}</td></tr>")
    parts.append("</table>")

    parts.append("<h2>Findings</h2>")
    for f in q("SELECT * FROM findings WHERE kind IN ('synthesis','result','finding') ORDER BY id DESC LIMIT 40"):
        parts.append(f"<div class='card'><b>{e(f['title'])}</b> <span class='mut'>[{e(f['task'])}, {e(f['kind'])}, "
                     f"{e(f['created_at'][:16])}]</span><pre>{e(truncate(f['body'] or '', 2000))}</pre></div>")

    parts.append("<h2>Alerts and reviews</h2><table><tr><th>time</th><th>kind</th><th>details</th></tr>")
    for ev in q("SELECT * FROM events WHERE level IN ('alert','error') OR kind='review' ORDER BY id DESC LIMIT 60"):
        parts.append(f"<tr><td>{e(ev['ts'][:19])}</td><td>{e(ev['kind'])}</td><td><code>{e(truncate(ev['data'] or '', 400))}</code></td></tr>")
    parts.append("</table>")

    parts.append("<h2>Spend by role</h2><table><tr><th>role</th><th>model</th><th>calls</th><th>input tok</th><th>output tok</th>"
                 "<th>cache read</th><th>cost</th></tr>")
    for r in q("SELECT role, model, COUNT(*) n, SUM(input_tokens) i, SUM(output_tokens) o, SUM(cache_read) cr, SUM(cost_usd) c "
               "FROM llm_calls GROUP BY role, model ORDER BY c DESC"):
        parts.append(f"<tr><td>{e(r['role'])}</td><td>{e(r['model'])}</td><td>{r['n']}</td><td>{r['i'] or 0}</td>"
                     f"<td>{r['o'] or 0}</td><td>{r['cr'] or 0}</td><td>${r['c'] or 0:.2f}</td></tr>")
    parts.append("</table></main></body></html>")
    out.write_text("".join(parts))
    return out


def write_report(cfg: Config, out: Path | None = None) -> Path:
    store = Store(cfg.data_dir / "ouroboros.db")
    try:
        return build(store, discover_tasks(cfg.research.task_dirs), out or cfg.data_dir / "report.html")
    finally:
        store.close()
