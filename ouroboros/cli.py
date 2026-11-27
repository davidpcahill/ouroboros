"""Command-line interface: ``ouroboros <command>``."""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path
from typing import Any, Callable

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from ouroboros import __version__
from ouroboros.config import EXAMPLE_TOML, Config

console = Console()


# ---- helpers --------------------------------------------------------------------------
def load_config(args: argparse.Namespace) -> Config:
    cfg = Config.load(args.config)
    if getattr(args, "data_dir", None):
        cfg.data_dir = Path(args.data_dir).resolve()
    elif not cfg.data_dir.is_absolute():
        cfg.data_dir = cfg.data_dir.resolve()
    return cfg


def make_system(args: argparse.Namespace, cfg: Config | None = None):
    from ouroboros.system import Ouroboros

    return Ouroboros(cfg or load_config(args), provider=args.provider, sandbox=args.sandbox, seed=getattr(args, "seed", None))


def fmt(v: Any) -> str:
    return "-" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v))


def print_round(r) -> None:
    gain = ""
    if r.best_before is not None and r.best_after is not None:
        gain = f"  best {fmt(r.best_before)} -> {fmt(r.best_after)}"
    console.print(f"[bold]round {r.round_id}[/] {r.task} ({r.mode}){gain}  cost ${r.cost:.2f}  "
                  f"{'[green]improved[/]' if r.improved else '[dim]no improvement[/]'}")
    for o in r.outcomes:
        line = (f"  worker {o.worker}: {escape(repr(o.direction.get('title', '')[:60]))} {o.stop_reason}, {o.evals} evals, "
                f"held-out {fmt(o.holdout)} (parent {fmt(o.parent_score)}) review={o.review or '-'}")
        if o.error:
            line += f" [red]{escape(o.error[:160])}[/]"
        elif o.holdout_error:
            line += f" [dim]{escape(o.holdout_error[:160])}[/]"
        console.print(line)


def print_generation(g) -> None:
    console.print(f"[bold]generation[/] parent {g.parent} (fitness {fmt(g.parent_fitness)}) -> "
                  f"child {g.child or '-'} (fitness {fmt(g.child_fitness)}): [bold]{g.status}[/]")
    for c in g.changes:
        console.print(f"  {escape(c)}")


def run_guarded(system, fn: Callable[[], Any], live: bool) -> Any:
    """Run research in a worker thread so Ctrl-C (or the live view) stays responsive.
    Ctrl-C stops this process's agents at their next step; other processes are unaffected."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as e:  # re-raised in the main thread
            box["error"] = e

    th = threading.Thread(target=target, name="research", daemon=True)
    th.start()
    try:
        if live:
            from rich.live import Live

            from ouroboros.monitor import render, snapshot

            ctx = system.ctx
            with Live(render(snapshot(ctx.store, ctx.tasks, ctx.kill, ctx.cfg)), console=console, refresh_per_second=4) as lv:
                while th.is_alive():
                    th.join(2.0)
                    lv.update(render(snapshot(ctx.store, ctx.tasks, ctx.kill, ctx.cfg)))
        else:
            while th.is_alive():
                th.join(0.5)
    except KeyboardInterrupt:
        console.print("[yellow]Stopping: agents finish their current step...[/]")
        system.ctx.kill.interrupt("interrupted by user (Ctrl-C)")
        th.join()
    if "error" in box:
        raise box["error"]
    return box.get("value")


# ---- commands --------------------------------------------------------------------------
def cmd_init(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if path.exists() and not args.force:
        console.print(f"{path} already exists (use --force to overwrite)")
        return 1
    path.write_text(EXAMPLE_TOML)
    console.print(f"wrote {path}. Set ANTHROPIC_API_KEY, then try: ouroboros baseline && ouroboros run --live")
    return 0


def cmd_tasks(args: argparse.Namespace) -> int:
    from ouroboros.tasks import discover_tasks

    cfg = load_config(args)
    t = Table("task", "objective", "title", "time limit", "path")
    for name, spec in sorted(discover_tasks(cfg.research.task_dirs).items()):
        t.add_row(name, spec.direction, spec.title, f"{spec.timeout_s}s", str(spec.path))
    console.print(t)
    return 0


def provider_failure(s) -> int:
    """1 (after one clear message) if a fatal provider error stopped the run, else 0."""
    reason = s.ctx.kill.local or ""
    if reason.startswith("provider error: "):
        console.print(f"[red]stopped:[/] {escape(reason.removeprefix('provider error: '))}")
        return 1
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    s = make_system(args)
    try:
        for name, score in s.baseline(args.task or None).items():
            console.print(f"{name}: seed held-out score {score:.6g}")
    finally:
        s.close()
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    s = make_system(args)
    try:
        run_guarded(s, lambda: s.research(args.task, rounds=args.rounds, mode=args.mode, workers=args.workers,
                                          turns=args.turns, on_round=None if args.live else print_round), args.live)
        if args.live:
            for r in s.ctx.store.q("SELECT * FROM rounds ORDER BY id DESC LIMIT ?", (args.rounds,)):
                console.print(f"round {r['id']} {r['task']}: {fmt(r['best_before'])} -> {fmt(r['best_after'])} ${r['cost_usd'] or 0:.2f}")
        return provider_failure(s)
    finally:
        s.close()


def cmd_evolve(args: argparse.Namespace) -> int:
    s = make_system(args)
    try:
        run_guarded(s, lambda: s.evolve(args.generations, None if args.live else print_generation), args.live)
        return provider_failure(s)
    finally:
        s.close()


def cmd_loop(args: argparse.Namespace) -> int:
    s = make_system(args)
    try:
        rep = run_guarded(s, lambda: s.loop(max_rounds=args.max_rounds, on_round=None if args.live else print_round,
                                            on_generation=None if args.live else print_generation), args.live)
        if rep:
            console.print(f"loop finished: {rep.rounds} rounds, {rep.generations} generations ({escape(rep.stopped_because or '')})")
        return provider_failure(s)
    finally:
        s.close()


def cmd_status(args: argparse.Namespace) -> int:
    from ouroboros.monitor import live

    cfg = load_config(args)
    if not (cfg.data_dir / "ouroboros.db").exists():
        console.print(f"no data yet in {cfg.data_dir}")
        return 1
    live(cfg, once=True)
    return 0


def cmd_monitor(args: argparse.Namespace) -> int:
    from ouroboros.monitor import live

    cfg = load_config(args)
    if not (cfg.data_dir / "ouroboros.db").exists():
        console.print(f"no data yet in {cfg.data_dir}; start a run first")
        return 1
    live(cfg, refresh_s=args.refresh)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from ouroboros.monitor import make_server

    cfg = load_config(args)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        console.print("[yellow]warning: the dashboard has stop/halt controls; binding beyond localhost exposes them[/]")
    srv, url = make_server(cfg, args.host, args.port)
    if srv.server_address[1] != args.port:
        console.print(f"[yellow]port {args.port} is in use by another program; using {srv.server_address[1]} instead[/]")
    console.print(f"dashboard at [bold]{url}[/]  (data: {cfg.data_dir}; Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from ouroboros.report import write_report

    cfg = load_config(args)
    out = write_report(cfg, Path(args.out) if args.out else None)
    console.print(f"wrote {out}")
    return 0


def _store(args: argparse.Namespace):
    from ouroboros.safety import KillSwitch
    from ouroboros.store import Store

    cfg = load_config(args)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    store = Store(cfg.data_dir / "ouroboros.db")
    return cfg, store, KillSwitch(cfg.data_dir, store)


def cmd_stop(args: argparse.Namespace) -> int:
    _, store, kill = _store(args)
    kill.set(" ".join(args.reason) or "stopped by human", by="human")
    console.print("kill switch set; running agents stop at their next step. `ouroboros resume` clears it.")
    store.close()
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    _, store, kill = _store(args)
    kill.clear()
    console.print("kill switch cleared")
    store.close()
    return 0


def cmd_halt(args: argparse.Namespace) -> int:
    _, store, kill = _store(args)
    kill.halt(args.experiment, " ".join(args.reason) or "halted by human", by="human")
    console.print(f"experiment {args.experiment} will stop at its next step")
    store.close()
    return 0


def cmd_genomes(args: argparse.Namespace) -> int:
    _, store, _ = _store(args)
    try:
        if args.show:
            row = store.one("SELECT body FROM genomes WHERE id=?", (args.show,))
            if row is None:
                console.print(f"no genome {args.show}")
                return 1
            console.print_json(row["body"])
            return 0
        t = Table("genome", "parent", "gen", "status", "fitness", "evals", "rationale")
        for r in store.genome_rows():
            ev = store.genome_evals(r["id"])
            fit = sum(x["gain"] for x in ev) / len(ev) if ev else None
            t.add_row(r["id"], r["parent_id"] or "-", str(r["generation"]), r["status"], fmt(fit), str(len(ev)),
                      (r["rationale"] or "")[:70])
        console.print(t)
    finally:
        store.close()
    return 0


def _evolver(args: argparse.Namespace):
    s = make_system(args)
    return s, s.evolver


def cmd_approve(args: argparse.Namespace) -> int:
    s, ev = _evolver(args)
    try:
        ev.approve(args.genome)
        console.print(f"{args.genome} is now the active genome")
    finally:
        s.close()
    return 0


def cmd_reject(args: argparse.Namespace) -> int:
    s, ev = _evolver(args)
    try:
        ev.reject(args.genome)
        console.print(f"{args.genome} rejected")
    finally:
        s.close()
    return 0


def cmd_rollback(args: argparse.Namespace) -> int:
    s, ev = _evolver(args)
    try:
        g = ev.rollback(args.genome)
        console.print(f"active genome is now {g.id}")
    finally:
        s.close()
    return 0


def cmd_best(args: argparse.Namespace) -> int:
    s = make_system(args)
    try:
        from ouroboros import archive

        row = archive.best(s.ctx, s.ctx.tasks[args.task])
        if row is None:
            console.print("no programs yet")
            return 1
        console.print(f"# {row['id']}  held-out {row['holdout_score']:.6g}  ({row['direction']})")
        print(row["code"])
    finally:
        s.close()
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Offline end-to-end demo: mock LLM, local sandbox, two small tasks."""
    from ouroboros.report import write_report

    cfg = Config()
    cfg.data_dir = Path(args.data_dir or "ouroboros-demo").resolve()
    cfg.llm.provider = "mock"
    cfg.sandbox.backend = "local"
    cfg.research.tasks = ["regression", "bandit"]
    cfg.research.max_turns = 12
    cfg.research.holdout_seeds = 3
    cfg.research.web = "off"
    cfg.swarm.max_workers = 2
    cfg.swarm.max_parallel = 2
    cfg.evolution.benchmark_tasks = ["regression"]
    cfg.evolution.eval_turns = 8
    cfg.evolution.eval_workers = 1
    cfg.evolution.rounds_between_generations = 2
    cfg.evolution.min_improvement = 0.0
    args.provider = "mock"
    s = make_system(args, cfg)
    try:
        console.print(f"[bold]Ouroboros demo[/] (mock LLM, data in {cfg.data_dir})")
        for name, score in s.baseline().items():
            console.print(f"baseline {name}: {score:.6g}")
        rep = run_guarded(s, lambda: s.loop(max_rounds=args.rounds, on_round=print_round, on_generation=print_generation), False)
        out = write_report(cfg)
        console.print(f"done: {rep.rounds} rounds, {rep.generations} generations ({rep.stopped_because}). Report: {out}")
        console.print("Next: `ouroboros init`, set ANTHROPIC_API_KEY, `ouroboros run --live`.")
    finally:
        s.close()
    return 0


# ---- parser -----------------------------------------------------------------------------
def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ouroboros", description="Recursive self-improvement for automated AI research.")
    p.add_argument("--version", action="version", version=f"ouroboros {__version__}")
    p.add_argument("-c", "--config", help="path to ouroboros.toml (default: ./ouroboros.toml if present)")
    p.add_argument("--provider", choices=["anthropic", "claude-cli", "openai", "mock"], help="override the LLM provider for every role")
    p.add_argument("--sandbox", choices=["auto", "docker", "local"], help="override the sandbox backend")
    p.add_argument("--data-dir", help="override data_dir")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("init", help="write an example ouroboros.toml")
    s.add_argument("path", nargs="?", default="ouroboros.toml")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_init)

    sub.add_parser("tasks", help="list research tasks").set_defaults(fn=cmd_tasks)

    s = sub.add_parser("baseline", help="grade each task's seed program on held-out seeds")
    s.add_argument("--task", action="append")
    s.set_defaults(fn=cmd_baseline)

    s = sub.add_parser("run", help="run research rounds")
    s.add_argument("--task", help="task name (default: chosen by UCB over tasks)")
    s.add_argument("--rounds", type=int, default=1)
    s.add_argument("--mode", choices=["swarm", "single"], default="swarm")
    s.add_argument("--workers", type=int)
    s.add_argument("--turns", type=int)
    s.add_argument("--live", action="store_true", help="show the live dashboard while running")
    s.add_argument("--seed", type=int)
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("evolve", help="run self-improvement generations (improve the research team)")
    s.add_argument("--generations", type=int, default=1)
    s.add_argument("--live", action="store_true")
    s.add_argument("--seed", type=int)
    s.set_defaults(fn=cmd_evolve)

    s = sub.add_parser("loop", help="research continuously, evolving the team every few rounds")
    s.add_argument("--max-rounds", type=int)
    s.add_argument("--live", action="store_true")
    s.add_argument("--seed", type=int)
    s.set_defaults(fn=cmd_loop)

    sub.add_parser("status", help="print the current state once").set_defaults(fn=cmd_status)

    s = sub.add_parser("monitor", help="live terminal dashboard (run alongside `run`/`loop`)")
    s.add_argument("--refresh", type=float, default=2.0)
    s.set_defaults(fn=cmd_monitor)

    s = sub.add_parser("serve", help="live web dashboard with halt/stop controls (localhost)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8787)
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("report", help="write a static HTML report")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_report)

    s = sub.add_parser("stop", help="set the kill switch (all agents stop at their next step)")
    s.add_argument("reason", nargs="*")
    s.set_defaults(fn=cmd_stop)
    sub.add_parser("resume", help="clear the kill switch").set_defaults(fn=cmd_resume)

    s = sub.add_parser("halt", help="halt one running experiment")
    s.add_argument("experiment", type=int)
    s.add_argument("reason", nargs="*")
    s.set_defaults(fn=cmd_halt)

    s = sub.add_parser("genomes", help="list genomes (the research team's self-modifications)")
    s.add_argument("--show", metavar="ID")
    s.set_defaults(fn=cmd_genomes)
    for name, fn, nargs in (("approve", cmd_approve, None), ("reject", cmd_reject, None), ("rollback", cmd_rollback, "?")):
        s = sub.add_parser(name, help=f"{name} a genome")
        s.add_argument("genome", nargs=nargs)
        s.set_defaults(fn=fn)

    s = sub.add_parser("best", help="print the best program for a task")
    s.add_argument("task")
    s.set_defaults(fn=cmd_best)

    s = sub.add_parser("demo", help="offline end-to-end demo with a mock LLM")
    s.add_argument("--rounds", type=int, default=2)
    s.set_defaults(fn=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return int(args.fn(args) or 0)
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        from ouroboros.archive import TaskBroken
        from ouroboros.safety import BudgetExceeded, StopRequested
        from ouroboros.sandbox.base import SandboxUnavailable

        if isinstance(e, (SandboxUnavailable, TaskBroken, BudgetExceeded, StopRequested, KeyError, ValueError, FileNotFoundError)):
            console.print(f"[red]error:[/] {e}")
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())

