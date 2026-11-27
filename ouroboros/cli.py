"""Command-line interface: ``ouroboros <command>``."""

from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator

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


def require_db(cfg: Config) -> None:
    """Commands that act on an existing run refuse a data dir without one. Creating an
    empty one would report success (say, for `stop`) while the real run carries on."""
    if not (cfg.data_dir / "ouroboros.db").exists():
        raise FileNotFoundError(f"no Ouroboros database in {cfg.data_dir}. Start a run first, or point at the right "
                                "data with -c <ouroboros.toml> or --data-dir <dir>.")


def make_system(args: argparse.Namespace, cfg: Config | None = None, *, with_sandbox: bool = True):
    """``with_sandbox=False`` for commands that only use the database: they then work
    when ``sandbox.backend = "docker"`` and Docker is down."""
    from ouroboros.system import Ouroboros

    return Ouroboros(cfg or load_config(args), provider=args.provider, sandbox=args.sandbox, seed=getattr(args, "seed", None),
                     with_sandbox=with_sandbox)


def fmt(v: Any) -> str:
    return "-" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v))


def print_round(r) -> None:
    gain = ""
    if r.best_before is not None and r.best_after is not None:
        gain = f"  best {fmt(r.best_before)} -> {fmt(r.best_after)}"
    console.print(f"[bold]round {r.round_id}[/] {escape(r.task)} ({escape(r.mode)}){gain}  cost ${r.cost:.2f}  "
                  f"{'[green]improved[/]' if r.improved else '[dim]no improvement[/]'}")
    for o in r.outcomes:
        line = (f"  worker {o.worker}: {escape(repr(o.direction.get('title', '')[:60]))} {escape(o.stop_reason)}, {o.evals} evals, "
                f"held-out {fmt(o.holdout)} (parent {fmt(o.parent_score)}) review={escape(o.review or '-')}")
        if o.error:
            line += f" [red]{escape(o.error[:160])}[/]"
        elif o.holdout_error:
            line += f" [dim]{escape(o.holdout_error[:160])}[/]"
        console.print(line)


def print_generation(g) -> None:
    console.print(f"[bold]generation[/] parent {escape(g.parent)} (fitness {fmt(g.parent_fitness)}) -> "
                  f"child {escape(g.child or '-')} (fitness {fmt(g.child_fitness)}): [bold]{escape(g.status)}[/]")
    for c in g.changes:
        console.print(f"  {escape(c)}")


# ---- signals ----------------------------------------------------------------------------
_running: list[Any] = []  # systems whose research runs in this process now (see run_guarded)
_signalled: list[int] = []  # SIGTERM/SIGHUP received by this process, in order
SIGNAL_GRACE_S = 5.0  # after SIGTERM/SIGHUP, how long agents get to record where they stopped


def _kill_children() -> None:
    """Kill this process's Claude CLI calls and local sandbox runs. Both run in their own
    session, so a signal to this process does not reach them. A module that was never
    imported has nothing running; a failure here never blocks the exit."""
    cli = sys.modules.get("ouroboros.llm.claude_cli_provider")
    local = sys.modules.get("ouroboros.sandbox.local")
    for fn in (getattr(cli, "_kill_live", None), getattr(local, "kill_live_runs", None)):
        if fn is None:
            continue
        try:
            fn()
        except Exception:  # best effort on the way out
            pass


def _hard_exit(code: int, system: Any = None) -> None:
    """End the process now, without waiting for worker threads. A swarm worker blocked in
    an API request or a grading run cannot be interrupted, and interpreter shutdown joins
    it, so a plain exit would wait until that call returns (minutes, for an SDK timeout).
    Rows this process leaves 'running' are marked abandoned on the next start."""
    _kill_children()
    if system is not None:
        try:
            system.close(timeout=2.0)
        except Exception:  # a store another thread is using; WAL keeps what was committed
            pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    os._exit(code)


def _exit_on_signal(signum: int, frame: Any) -> None:
    """SIGTERM (`kill`) or SIGHUP (terminal closed). Python's default action ends the
    process without running atexit or finally blocks, so in-flight Claude CLI calls and
    sandbox runs, which run in their own session and do not get the signal, would keep
    running (and spending) until they finish. Stop this process's agents, kill those
    children, and exit normally. A second signal while that exit is under way kills the
    children again and ends the process at once."""
    _signalled.append(signum)
    if len(_signalled) > 1:
        _hard_exit(128 + signum)
    name = signal.Signals(signum).name
    for s in list(_running):
        s.ctx.kill.interrupt(f"stopped by {name}")
    _kill_children()
    raise SystemExit(128 + signum)


@contextmanager
def exit_signals() -> Iterator[None]:
    """Handle SIGTERM and SIGHUP while a command runs, then put the old handlers back (tests
    call main() in-process). Only the main thread can set handlers, and only signals still at
    their default action are taken over: under `nohup` SIGHUP stays ignored. When the command
    ends because of one of these signals the handlers stay, so a second signal during
    shutdown still kills the children instead of taking the default action."""
    previous: dict[int, Any] = {}
    _signalled.clear()
    if threading.current_thread() is threading.main_thread():
        for sig in (getattr(signal, n) for n in ("SIGTERM", "SIGHUP") if hasattr(signal, n)):
            try:
                if signal.getsignal(sig) is signal.SIG_DFL:
                    previous[sig] = signal.signal(sig, _exit_on_signal)
            except (ValueError, OSError):
                pass
    try:
        yield
    except SystemExit as e:
        if _signalled and e.code == 128 + _signalled[0]:
            previous.clear()  # exiting because of the signal: keep the handlers until the process ends
        raise
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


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
    _running.append(system)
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
    except SystemExit as e:
        # SIGTERM or SIGHUP (see _exit_on_signal): the agents were told to stop; let them
        # record it before the caller closes the store, but do not hold up the exit for long.
        th.join(SIGNAL_GRACE_S)
        if th.is_alive():
            # Still blocked (an API call or grading run in a swarm worker): exit without it.
            _hard_exit(e.code if isinstance(e.code, int) else 1, system)
        raise
    finally:
        _running.remove(system)
    if "error" in box:
        raise box["error"]
    return box.get("value")


# ---- commands --------------------------------------------------------------------------
def cmd_init(args: argparse.Namespace) -> int:
    path = Path(args.path)
    if path.exists() and not args.force:
        console.print(f"{escape(str(path))} already exists (use --force to overwrite)")
        return 1
    path.write_text(EXAMPLE_TOML)
    console.print(f"wrote {escape(str(path))}. Set ANTHROPIC_API_KEY, then try: ouroboros baseline && ouroboros run --live")
    return 0


def cmd_tasks(args: argparse.Namespace) -> int:
    from ouroboros.tasks import discover_tasks

    cfg = load_config(args)
    t = Table("task", "objective", "title", "time limit", "path")
    for name, spec in sorted(discover_tasks(cfg.research.task_dirs).items()):
        t.add_row(escape(name), escape(spec.direction), escape(spec.title), f"{spec.timeout_s}s", escape(str(spec.path)))
    console.print(t)
    return 0


def exit_code(s) -> int:
    """After a run: 1 (with one clear message) if a fatal provider error stopped it, 130 if the
    user pressed Ctrl-C, else 0."""
    reason = s.ctx.kill.local or ""
    if reason.startswith("provider error: "):
        console.print(f"[red]stopped:[/] {escape(reason.removeprefix('provider error: '))}")
        return 1
    return 130 if reason else 0


def guarded(s, fn: Callable[[], Any], live: bool) -> Any:
    """run_guarded, but an in-process stop that surfaces as StopRequested is reported by exit_code."""
    from ouroboros.safety import StopRequested

    try:
        return run_guarded(s, fn, live)
    except StopRequested:
        if s.ctx.kill.local is None:
            raise  # the STOP file or a halt: main() prints it
        return None


def warn_unpriced(s) -> None:
    for provider, model in s.ctx.providers.unpriced():
        console.print(f"[yellow]warning:[/] no price is known for {escape(provider)} model {escape(model)}; its calls "
                      "count as $0, so the USD budgets do not limit it. Set llm.price_in and llm.price_out "
                      "(USD per million tokens; 0 for a free local endpoint); they apply only to models without a "
                      "built-in price.")


def cmd_baseline(args: argparse.Namespace) -> int:
    s = make_system(args)
    try:
        for name, score in s.baseline(args.task or None).items():
            console.print(f"{escape(name)}: seed held-out score {score:.6g}")
    finally:
        s.close()
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    s = make_system(args)
    try:
        warn_unpriced(s)
        guarded(s, lambda: s.research(args.task, rounds=args.rounds, mode=args.mode, workers=args.workers,
                                          turns=args.turns, on_round=None if args.live else print_round), args.live)
        if args.live:
            for r in s.ctx.store.q("SELECT * FROM rounds ORDER BY id DESC LIMIT ?", (args.rounds,)):
                console.print(f"round {r['id']} {escape(r['task'])}: {fmt(r['best_before'])} -> {fmt(r['best_after'])} ${r['cost_usd'] or 0:.2f}")
        return exit_code(s)
    finally:
        s.close()


def cmd_evolve(args: argparse.Namespace) -> int:
    s = make_system(args)
    try:
        warn_unpriced(s)
        guarded(s, lambda: s.evolve(args.generations, None if args.live else print_generation), args.live)
        return exit_code(s)
    finally:
        s.close()


def cmd_loop(args: argparse.Namespace) -> int:
    s = make_system(args)
    try:
        warn_unpriced(s)
        rep = guarded(s, lambda: s.loop(max_rounds=args.max_rounds, on_round=None if args.live else print_round,
                                            on_generation=None if args.live else print_generation), args.live)
        if rep:
            console.print(f"loop finished: {rep.rounds} rounds, {rep.generations} generations ({escape(rep.stopped_because or '')})")
        return exit_code(s)
    finally:
        s.close()


def cmd_status(args: argparse.Namespace) -> int:
    from ouroboros.monitor import live

    cfg = load_config(args)
    require_db(cfg)
    live(cfg, once=True)
    return 0


def cmd_monitor(args: argparse.Namespace) -> int:
    from ouroboros.monitor import live

    cfg = load_config(args)
    require_db(cfg)
    live(cfg, refresh_s=args.refresh)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from ouroboros.monitor import WILDCARD_HOSTS, make_server, parse_allow_hosts

    cfg = load_config(args)
    require_db(cfg)
    _, _, any_name = parse_allow_hosts(args.allow_host)  # a malformed value fails here, with a clear error
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        console.print("[yellow]warning: the dashboard has stop/halt controls; binding beyond localhost exposes them to "
                      "anyone who can reach this port[/]")
    if args.host in WILDCARD_HOSTS and not any_name:
        console.print("[dim]Other machines can open it by IP address, this machine's name or a .local name; "
                      "for any other name (a reverse proxy, say), add --allow-host NAME.[/]")
    srv, url = make_server(cfg, args.host, args.port, allow_hosts=args.allow_host)
    if srv.server_address[1] != args.port:
        console.print(f"[yellow]port {args.port} is in use by another program; using {srv.server_address[1]} instead[/]")
    console.print(f"dashboard at [bold]{escape(url)}[/]  (data: {escape(str(cfg.data_dir))}; Ctrl-C to stop)")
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
    require_db(cfg)
    out = write_report(cfg, Path(args.out) if args.out else None)
    console.print(f"wrote {escape(str(out))}")
    return 0


def _store(args: argparse.Namespace):
    from ouroboros.safety import KillSwitch
    from ouroboros.store import Store

    cfg = load_config(args)
    require_db(cfg)
    store = Store(cfg.data_dir / "ouroboros.db")
    return cfg, store, KillSwitch(cfg.data_dir, store)


def cmd_stop(args: argparse.Namespace) -> int:
    cfg, store, kill = _store(args)
    kill.set(" ".join(args.reason) or "stopped by human", by="human")
    console.print(f"kill switch set in {escape(str(cfg.data_dir))}; running agents stop at their next step. "
                  "`ouroboros resume` clears it.")
    store.close()
    return 0


def cmd_resume(args: argparse.Namespace) -> int:
    cfg, store, kill = _store(args)
    was_set = kill.path.exists()
    kill.clear()
    console.print(f"kill switch {'cleared' if was_set else 'was not set'} in {escape(str(cfg.data_dir))}")
    store.close()
    return 0


def cmd_halt(args: argparse.Namespace) -> int:
    cfg, store, kill = _store(args)
    try:
        # A halt is stored by id and never expires, so an id that is not running now
        # would stop whichever experiment gets it later.
        if not store.experiment_running(args.experiment):
            row = store.one("SELECT status FROM experiments WHERE id=?", (args.experiment,))
            why = "no such experiment" if row is None else ("its process has exited" if row["status"] == "running" else row["status"])
            console.print(f"experiment {args.experiment} is not running in {escape(str(cfg.data_dir))} ({escape(why)}); nothing halted")
            return 1
        kill.halt(args.experiment, " ".join(args.reason) or "halted by human", by="human")
        console.print(f"experiment {args.experiment} will stop at its next step (data: {escape(str(cfg.data_dir))})")
    finally:
        store.close()
    return 0


def cmd_genomes(args: argparse.Namespace) -> int:
    _, store, _ = _store(args)
    try:
        if args.show:
            row = store.one("SELECT body FROM genomes WHERE id=?", (args.show,))
            if row is None:
                console.print(f"no genome {escape(args.show)}")
                return 1
            console.print_json(row["body"])
            return 0
        t = Table("genome", "parent", "gen", "status", "fitness", "evals", "rationale")
        settings = store.latest_eval_settings()
        for r in store.genome_rows():
            fit, n = store.genome_fitness(r["id"], settings)
            t.add_row(escape(r["id"]), escape(r["parent_id"] or "-"), str(r["generation"]), escape(r["status"]), fmt(fit), str(n),
                      escape((r["rationale"] or "")[:70]))
        console.print(t)
    finally:
        store.close()
    return 0


def _evolver(args: argparse.Namespace):
    cfg = load_config(args)
    require_db(cfg)
    s = make_system(args, cfg, with_sandbox=False)
    return s, s.evolver


def cmd_approve(args: argparse.Namespace) -> int:
    s, ev = _evolver(args)
    try:
        ev.approve(args.genome)
        console.print(f"{escape(args.genome)} is now the active genome")
    finally:
        s.close()
    return 0


def cmd_reject(args: argparse.Namespace) -> int:
    s, ev = _evolver(args)
    try:
        ev.reject(args.genome)
        console.print(f"{escape(args.genome)} rejected; the active genome is {escape(ev.active().id)}")
    finally:
        s.close()
    return 0


def cmd_held(args: argparse.Namespace) -> int:
    from ouroboros.swarm import held_programs

    cfg = load_config(args)
    require_db(cfg)
    s = make_system(args, cfg, with_sandbox=False)
    try:
        rows = held_programs(s.ctx)
        if not rows:
            console.print("no held programs")
            return 0
        t = Table("program", "task", "experiment", "held-out", "direction", "created")
        for r in rows:
            t.add_row(escape(r["id"]), escape(r["task"]), str(r["experiment_id"]), fmt(r["holdout_score"]),
                      escape((r["direction"] or "")[:60]), escape(str(r["created_at"])))
        console.print(t)
        console.print("Programs from stopped or halted experiments wait here unreviewed. "
                      "Decide with: ouroboros approve-program ID | reject-program ID")
    finally:
        s.close()
    return 0


def _resolve_program(args: argparse.Namespace, approve: bool) -> int:
    from ouroboros.swarm import resolve_held

    cfg = load_config(args)
    require_db(cfg)
    s = make_system(args, cfg, with_sandbox=False)
    try:
        resolve_held(s.ctx, args.program, approve=approve)
        console.print(f"{escape(args.program)} {'entered the archive' if approve else 'rejected'}")
    finally:
        s.close()
    return 0


def cmd_approve_program(args: argparse.Namespace) -> int:
    return _resolve_program(args, True)


def cmd_reject_program(args: argparse.Namespace) -> int:
    return _resolve_program(args, False)


def cmd_rollback(args: argparse.Namespace) -> int:
    s, ev = _evolver(args)
    try:
        g = ev.rollback(args.genome)
        console.print(f"active genome is now {escape(g.id)}")
    finally:
        s.close()
    return 0


def cmd_best(args: argparse.Namespace) -> int:
    cfg = load_config(args)
    require_db(cfg)  # in the wrong directory, a new empty database would make `stop` there "succeed"
    s = make_system(args, cfg, with_sandbox=False)
    try:
        from ouroboros import archive

        row = archive.best(s.ctx, s.ctx.tasks[args.task])
        if row is None:
            console.print("no programs yet")
            return 1
        console.print(f"# {row['id']}  held-out {row['holdout_score']:.6g}  ({row['direction']})", markup=False)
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
        console.print(f"[bold]Ouroboros demo[/] (mock LLM, data in {escape(str(cfg.data_dir))})")
        for name, score in s.baseline().items():
            console.print(f"baseline {escape(name)}: {score:.6g}")
        rep = run_guarded(s, lambda: s.loop(max_rounds=args.rounds, on_round=print_round, on_generation=print_generation), False)
        out = write_report(cfg)
        console.print(f"done: {rep.rounds} rounds, {rep.generations} generations ({escape(rep.stopped_because)}). "
                      f"Report: {escape(str(out))}")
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
    s.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                   help="also accept requests for this host name (repeatable or comma-separated; '*.example.com' "
                        "accepts any name under example.com, '*' accepts any). Without it, a 0.0.0.0 or :: bind "
                        "accepts IP addresses, this machine's name and .local names")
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

    sub.add_parser("held", help="list programs held for a human decision (their experiment was stopped or halted)"
                   ).set_defaults(fn=cmd_held)
    for name, fn in (("approve-program", cmd_approve_program), ("reject-program", cmd_reject_program)):
        s = sub.add_parser(name, help=f"{name.split('-')[0]} a held program")
        s.add_argument("program")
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
    with exit_signals():
        return _dispatch(args)


def _dispatch(args: argparse.Namespace) -> int:
    try:
        return int(args.fn(args) or 0)
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        from ouroboros.archive import TaskBroken
        from ouroboros.safety import BudgetExceeded, StopRequested
        from ouroboros.sandbox.base import SandboxUnavailable

        if isinstance(e, (SandboxUnavailable, TaskBroken, BudgetExceeded, StopRequested, KeyError, ValueError, FileNotFoundError)):
            console.print(f"[red]error:[/] {escape(str(e))}")
            return 1
        raise


if __name__ == "__main__":
    sys.exit(main())

