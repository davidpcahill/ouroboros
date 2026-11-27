"""SQLite store (WAL): genomes, rounds, experiments, programs, findings, skills,
blackboard, LLM spend, and the event stream the live monitor reads."""

from __future__ import annotations

import json
import os
import re
import socket
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ouroboros.util import dumps, now_iso, today

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS genomes(
  id TEXT PRIMARY KEY, parent_id TEXT, generation INT, status TEXT, created_at TEXT,
  body TEXT, rationale TEXT);
CREATE TABLE IF NOT EXISTS genome_evals(
  id INTEGER PRIMARY KEY AUTOINCREMENT, genome_id TEXT, task TEXT, gain REAL, score REAL,
  baseline REAL, round_id INT, created_at TEXT, sample TEXT, settings TEXT, complete INT DEFAULT 0);
CREATE TABLE IF NOT EXISTS rounds(
  id INTEGER PRIMARY KEY AUTOINCREMENT, task TEXT, genome_id TEXT, mode TEXT, status TEXT,
  started_at TEXT, finished_at TEXT, best_before REAL, best_after REAL, cost_usd REAL DEFAULT 0,
  summary TEXT, pid INT, host TEXT);
CREATE TABLE IF NOT EXISTS experiments(
  id INTEGER PRIMARY KEY AUTOINCREMENT, round_id INT, task TEXT, genome_id TEXT, worker INT,
  direction TEXT, parent_program_id TEXT, status TEXT, stop_reason TEXT, started_at TEXT,
  finished_at TEXT, turns INT DEFAULT 0, evals INT DEFAULT 0, cost_usd REAL DEFAULT 0,
  program_id TEXT, parent_score REAL, dev_score REAL, holdout_score REAL, review TEXT,
  denials INT DEFAULT 0, summary TEXT, run_dir TEXT, pid INT, host TEXT);
CREATE TABLE IF NOT EXISTS programs(
  id TEXT PRIMARY KEY, task TEXT, parent_id TEXT, experiment_id INT, code TEXT, code_hash TEXT,
  dev_score REAL, holdout_score REAL, metrics TEXT, status TEXT, children INT DEFAULT 0,
  image TEXT, direction TEXT, created_at TEXT);
CREATE INDEX IF NOT EXISTS programs_task ON programs(task, status);
CREATE TABLE IF NOT EXISTS findings(
  id INTEGER PRIMARY KEY AUTOINCREMENT, task TEXT, experiment_id INT, round_id INT, kind TEXT,
  title TEXT, body TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS skills(
  name TEXT PRIMARY KEY, description TEXT, code TEXT, task TEXT, experiment_id INT,
  uses INT DEFAULT 0, created_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS blackboard(
  id INTEGER PRIMARY KEY AUTOINCREMENT, round_id INT, author TEXT, text TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS llm_calls(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, day TEXT, role TEXT, model TEXT,
  experiment_id INT, round_id INT, input_tokens INT, output_tokens INT, cache_read INT,
  cache_write INT, cost_usd REAL);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, kind TEXT, level TEXT, round_id INT,
  experiment_id INT, data TEXT);
"""

FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS findings_fts USING fts5(title, body, task);
CREATE VIRTUAL TABLE IF NOT EXISTS skills_fts USING fts5(name, description, code);
"""


HOST = socket.gethostname()


def fts_query(text: str) -> str:
    tokens = [t for t in re.findall(r"[A-Za-z0-9_]{2,}", text.lower())][:12]
    return " OR ".join(f'"{t}"' for t in tokens)


def owner_dead(pid: int | None, host: str | None, *, own_pid_is_dead: bool = False) -> bool:
    """True only when the process that owns a row is known to be gone: it ran on this host
    and its pid no longer exists. Rows from other hosts (or without an owner) are left alone.
    ``own_pid_is_dead`` is for startup, when no row can belong to this process yet."""
    if pid is None or host != HOST or os.name == "nt":  # os.kill(pid, 0) terminates on Windows
        return False
    if pid == os.getpid():
        return own_pid_is_dead
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except OSError:  # EPERM: alive, owned by another user
        return False
    return False


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False, timeout=30, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.executescript(SCHEMA)
        self._migrate()
        try:
            self.conn.executescript(FTS_SCHEMA)
            self.fts = True
        except sqlite3.OperationalError:
            self.fts = False

    def _migrate(self) -> None:
        """Add columns that SCHEMA has and an older database lacks."""
        ref = sqlite3.connect(":memory:")
        try:
            ref.executescript(SCHEMA)
            tables = [r[0] for r in ref.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
            for table in tables:
                have = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
                for _, name, typ, _, default, _ in ref.execute(f"PRAGMA table_info({table})"):
                    if name in have:
                        continue
                    try:
                        self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {typ}" + (f" DEFAULT {default}" if default is not None else ""))
                    except sqlite3.OperationalError as e:
                        if "duplicate column" not in str(e):  # another process migrated it first
                            raise
        finally:
            ref.close()

    def close(self, timeout: float | None = None) -> bool:
        """Close the connection. With ``timeout``, give up (and leave it open) if another
        thread holds the store that long; used on the way out of a process that must not hang."""
        if not self._lock.acquire(timeout=-1 if timeout is None else max(0.0, timeout)):
            return False
        try:
            self.conn.close()
        finally:
            self._lock.release()
        return True

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            else:
                self.conn.execute("COMMIT")

    def q(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, args).fetchall()

    def one(self, sql: str, args: tuple = ()) -> sqlite3.Row | None:
        with self._lock:
            return self.conn.execute(sql, args).fetchone()

    def x(self, sql: str, args: tuple = ()) -> int:
        with self._lock:
            cur = self.conn.execute(sql, args)
            return cur.lastrowid or 0

    # meta ------------------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        r = self.one("SELECT value FROM meta WHERE key=?", (key,))
        return r["value"] if r else None

    def set_meta(self, key: str, value: str) -> None:
        self.x("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    # events ----------------------------------------------------------------
    def event(self, kind: str, level: str = "info", round_id: int | None = None, experiment_id: int | None = None, **data: Any) -> int:
        return self.x(
            "INSERT INTO events(ts,kind,level,round_id,experiment_id,data) VALUES(?,?,?,?,?,?)",
            (now_iso(), kind, level, round_id, experiment_id, dumps(data)),
        )

    def events_since(self, last_id: int, limit: int = 500) -> list[dict]:
        rows = self.q("SELECT * FROM events WHERE id>? ORDER BY id LIMIT ?", (last_id, limit))
        return [dict(r) | {"data": json.loads(r["data"] or "{}")} for r in rows]

    # spend -----------------------------------------------------------------
    def log_llm_call(self, *, role: str, model: str, usage: Any, cost: float, experiment_id: int | None, round_id: int | None) -> None:
        self.x(
            "INSERT INTO llm_calls(ts,day,role,model,experiment_id,round_id,input_tokens,output_tokens,"
            "cache_read,cache_write,cost_usd) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (now_iso(), today(), role, model, experiment_id, round_id, usage.input_tokens, usage.output_tokens,
             usage.cache_read, usage.cache_write, cost),
        )

    def spend(self, day: str | None = None) -> float:
        if day:
            r = self.one("SELECT COALESCE(SUM(cost_usd),0) s FROM llm_calls WHERE day=?", (day,))
        else:
            r = self.one("SELECT COALESCE(SUM(cost_usd),0) s FROM llm_calls")
        return float(r["s"]) if r else 0.0

    # genomes ---------------------------------------------------------------
    def save_genome(self, g: Any, status: str) -> None:
        self.x(
            "INSERT INTO genomes(id,parent_id,generation,status,created_at,body,rationale) VALUES(?,?,?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET status=excluded.status, body=excluded.body",
            (g.id, g.parent_id, g.generation, status, g.created_at, g.model_dump_json(), g.rationale),
        )

    def set_genome_status(self, gid: str, status: str) -> None:
        self.x("UPDATE genomes SET status=? WHERE id=?", (status, gid))

    def genome_rows(self, status: str | None = None) -> list[sqlite3.Row]:
        if status:
            return self.q("SELECT * FROM genomes WHERE status=? ORDER BY created_at", (status,))
        return self.q("SELECT * FROM genomes ORDER BY created_at")

    def add_genome_eval(self, genome_id: str, task: str, gain: float, score: float | None, baseline: float | None,
                        round_id: int | None, *, sample: str | None = None, settings: str | None = None) -> None:
        self.x(
            "INSERT INTO genome_evals(genome_id,task,gain,score,baseline,round_id,created_at,sample,settings) "
            "VALUES(?,?,?,?,?,?,?,?,?)",
            (genome_id, task, gain, score, baseline, round_id, now_iso(), sample, settings),
        )

    def complete_genome_sample(self, sample: str) -> None:
        """Mark a benchmark sample complete: every task and repeat finished."""
        self.x("UPDATE genome_evals SET complete=1 WHERE sample=?", (sample,))

    def genome_evals(self, genome_id: str, settings: str | None = None) -> list[sqlite3.Row]:
        """Rows of complete benchmark samples, taken under ``settings`` (default: the
        settings of the latest complete sample). Incomplete samples never count."""
        settings = settings or self.latest_eval_settings()
        return self.q("SELECT * FROM genome_evals WHERE genome_id=? AND complete=1 AND settings=? ORDER BY id",
                      (genome_id, settings))

    def genome_fitness(self, genome_id: str, settings: str | None = None) -> tuple[float | None, int]:
        """(mean gain, number of rows) over :meth:`genome_evals`."""
        rows = self.genome_evals(genome_id, settings)
        return (sum(r["gain"] for r in rows) / len(rows) if rows else None), len(rows)

    def latest_eval_settings(self) -> str | None:
        r = self.one("SELECT settings FROM genome_evals WHERE complete=1 ORDER BY id DESC LIMIT 1")
        return r["settings"] if r else None

    # rounds / experiments ----------------------------------------------------
    def start_round(self, task: str, genome_id: str, mode: str, best_before: float | None) -> int:
        return self.x(
            "INSERT INTO rounds(task,genome_id,mode,status,started_at,best_before,pid,host) VALUES(?,?,?,?,?,?,?,?)",
            (task, genome_id, mode, "running", now_iso(), best_before, os.getpid(), HOST),
        )

    def finish_round(self, rid: int, status: str, best_after: float | None, cost: float, summary: str) -> None:
        self.x(
            "UPDATE rounds SET status=?, finished_at=?, best_after=?, cost_usd=?, summary=? WHERE id=?",
            (status, now_iso(), best_after, cost, summary, rid),
        )

    def start_experiment(self, **f: Any) -> int:
        f.setdefault("started_at", now_iso())
        f.setdefault("status", "running")
        f.setdefault("pid", os.getpid())
        f.setdefault("host", HOST)
        cols = ",".join(f)
        return self.x(f"INSERT INTO experiments({cols}) VALUES({','.join('?' * len(f))})", tuple(f.values()))

    def update_experiment(self, eid: int, **f: Any) -> None:
        sets = ",".join(f"{k}=?" for k in f)
        self.x(f"UPDATE experiments SET {sets} WHERE id=?", (*f.values(), eid))

    def experiment_running(self, eid: int) -> bool:
        """The experiment exists, is running, and its process is not known to be dead."""
        r = self.one("SELECT status, pid, host FROM experiments WHERE id=?", (eid,))
        return r is not None and r["status"] == "running" and not owner_dead(r["pid"], r["host"])

    def reconcile_abandoned(self) -> dict[str, list[int]]:
        """Mark 'running' rounds and experiments whose process on this host has died as
        'abandoned'. Called at startup, before this process owns any row."""
        out: dict[str, list[int]] = {}
        for table in ("rounds", "experiments"):
            rows = self.q(f"SELECT id, pid, host FROM {table} WHERE status='running'")
            dead = [r["id"] for r in rows if owner_dead(r["pid"], r["host"], own_pid_is_dead=True)]
            extra = ", stop_reason=COALESCE(stop_reason, 'abandoned')" if table == "experiments" else ""
            for i in dead:
                self.x(f"UPDATE {table} SET status='abandoned', finished_at=?{extra} WHERE id=? AND status='running'", (now_iso(), i))
            out[table] = dead
        return out

    # programs --------------------------------------------------------------
    def add_program(self, **f: Any) -> None:
        f.setdefault("created_at", now_iso())
        cols = ",".join(f)
        self.x(f"INSERT INTO programs({cols}) VALUES({','.join('?' * len(f))})", tuple(f.values()))

    def program(self, pid: str) -> sqlite3.Row | None:
        return self.one("SELECT * FROM programs WHERE id=?", (pid,))

    def programs(self, task: str, statuses: tuple[str, ...] = ("ok", "seed")) -> list[sqlite3.Row]:
        marks = ",".join("?" * len(statuses))
        return self.q(
            f"SELECT * FROM programs WHERE task=? AND status IN ({marks}) AND holdout_score IS NOT NULL ORDER BY created_at",
            (task, *statuses),
        )

    def seed_program(self, task: str) -> sqlite3.Row | None:
        return self.one("SELECT * FROM programs WHERE task=? AND status='seed' ORDER BY created_at LIMIT 1", (task,))

    def set_program_status(self, pid: str, status: str) -> None:
        self.x("UPDATE programs SET status=? WHERE id=?", (status, pid))

    def bump_children(self, pid: str) -> None:
        self.x("UPDATE programs SET children=children+1 WHERE id=?", (pid,))

    # knowledge ---------------------------------------------------------------
    def add_finding(self, *, task: str, experiment_id: int | None, round_id: int | None, kind: str, title: str, body: str) -> int:
        with self.tx() as c:
            cur = c.execute(
                "INSERT INTO findings(task,experiment_id,round_id,kind,title,body,created_at) VALUES(?,?,?,?,?,?,?)",
                (task, experiment_id, round_id, kind, title, body, now_iso()),
            )
            fid = cur.lastrowid
            if self.fts:
                c.execute("INSERT INTO findings_fts(rowid,title,body,task) VALUES(?,?,?,?)", (fid, title, body, task))
        return int(fid or 0)

    def search_findings(self, query: str, task: str | None = None, limit: int = 8) -> list[sqlite3.Row]:
        fq = fts_query(query)
        if self.fts and fq:
            rows = self.q(
                "SELECT f.* FROM findings_fts JOIN findings f ON f.id = findings_fts.rowid "
                "WHERE findings_fts MATCH ? ORDER BY rank LIMIT ?",
                (fq, limit * 3),
            )
        else:
            like = f"%{query}%"
            rows = self.q(
                "SELECT * FROM findings WHERE title LIKE ? OR body LIKE ? ORDER BY id DESC LIMIT ?",
                (like, like, limit * 3),
            )
        if task:
            rows = sorted(rows, key=lambda r: r["task"] != task)
        return rows[:limit]

    def recent_findings(self, task: str | None = None, limit: int = 10, kind: str | None = None) -> list[sqlite3.Row]:
        sql = "SELECT * FROM findings WHERE 1=1"
        args: list[Any] = []
        if task:
            sql += " AND task=?"
            args.append(task)
        if kind:
            sql += " AND kind=?"
            args.append(kind)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        return self.q(sql, tuple(args))

    def save_skill(self, *, name: str, description: str, code: str, task: str, experiment_id: int | None) -> None:
        with self.tx() as c:
            existed = c.execute("SELECT 1 FROM skills WHERE name=?", (name,)).fetchone()
            c.execute(
                "INSERT INTO skills(name,description,code,task,experiment_id,created_at,updated_at) VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(name) DO UPDATE SET description=excluded.description, code=excluded.code, "
                "updated_at=excluded.updated_at",
                (name, description, code, task, experiment_id, now_iso(), now_iso()),
            )
            if self.fts:
                if existed:
                    c.execute("DELETE FROM skills_fts WHERE name=?", (name,))
                c.execute("INSERT INTO skills_fts(name,description,code) VALUES(?,?,?)", (name, description, code))

    def search_skills(self, query: str, limit: int = 5) -> list[sqlite3.Row]:
        fq = fts_query(query)
        if self.fts and fq:
            names = [r["name"] for r in self.q("SELECT name FROM skills_fts WHERE skills_fts MATCH ? ORDER BY rank LIMIT ?", (fq, limit))]
            if names:
                marks = ",".join("?" * len(names))
                rows = {r["name"]: r for r in self.q(f"SELECT * FROM skills WHERE name IN ({marks})", tuple(names))}
                return [rows[n] for n in names if n in rows]
        return self.q("SELECT * FROM skills ORDER BY uses DESC, updated_at DESC LIMIT ?", (limit,))

    def use_skill(self, name: str) -> None:
        self.x("UPDATE skills SET uses=uses+1 WHERE name=?", (name,))

    # blackboard --------------------------------------------------------------
    def post(self, round_id: int, author: str, text: str) -> None:
        self.x("INSERT INTO blackboard(round_id,author,text,created_at) VALUES(?,?,?,?)", (round_id, author, text, now_iso()))

    def board(self, round_id: int, limit: int = 40) -> list[sqlite3.Row]:
        return self.q("SELECT * FROM blackboard WHERE round_id=? ORDER BY id DESC LIMIT ?", (round_id, limit))
