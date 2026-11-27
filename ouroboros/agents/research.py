"""A researcher's session: a workspace, its tools, and the final holdout grade."""

from __future__ import annotations

import errno
import json
import os
import re
import sqlite3
import stat
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from ouroboros import web as webtools
from ouroboros.agents.runner import AgentRunner, RunResult, Tool, ToolOutput, obj_schema
from ouroboros.context import Context
from ouroboros.genome import Genome
from ouroboros.grader import Grade
from ouroboros.safety import Budget, operating_rules
from ouroboros.tasks import TaskSpec
from ouroboros.util import Trace, new_id, now_iso, sha, truncate

MAX_FILE_BYTES = 400_000
SKILL_NAME = re.compile(r"^[a-z][a-z0-9_]{1,48}$")
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _open_at(name: str, flags: int, dir_fd: int) -> int:
    try:
        return os.open(name, flags | os.O_NOFOLLOW | os.O_CLOEXEC, 0o666, dir_fd=dir_fd)
    except OSError as e:
        if e.errno in (errno.ELOOP, errno.ENOTDIR, errno.EMLINK):
            try:
                link = stat.S_ISLNK(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode)
            except OSError:
                link = False
            if link:
                raise PermissionError(f"{name!r} is a symbolic link") from e
        raise


def open_nofollow(root: Path, parts: tuple[str, ...], flags: int, *, make_dirs: bool = False,
                  allow_dir: bool = False) -> int:
    """Open root/parts[0]/.../parts[-1] without following a symbolic link anywhere, the
    root included, and return the fd of a regular file (or of a directory, if allowed).

    Sandboxed code can replace any workspace entry with a link at any moment, so a
    host-side check followed by a path-based open would leave a window. Walking
    component by component with O_NOFOLLOW leaves none.
    """
    try:
        fd = os.open(root, _DIR_FLAGS)
    except OSError as e:
        raise PermissionError(f"{root} is not a plain directory") from e
    if not parts:
        if allow_dir:
            return fd
        os.close(fd)
        raise IsADirectoryError(str(root))
    try:
        for name in parts[:-1]:
            if make_dirs:
                try:
                    os.mkdir(name, 0o777, dir_fd=fd)
                except FileExistsError:
                    pass
            nxt = _open_at(name, _DIR_FLAGS, fd)
            os.close(fd)
            fd = nxt
        # O_NONBLOCK so that a FIFO planted under the expected name cannot hang the host.
        out = _open_at(parts[-1], flags | os.O_NONBLOCK, fd)
        mode = os.fstat(out).st_mode
        if not (stat.S_ISREG(mode) or (allow_dir and stat.S_ISDIR(mode))):
            os.close(out)
            raise PermissionError(f"{parts[-1]!r} is not a regular file")
        return out
    finally:
        os.close(fd)


# ---- tool inputs ---------------------------------------------------------------
class PathIn(BaseModel):
    path: str


class WriteIn(BaseModel):
    path: str
    content: str


class EditIn(BaseModel):
    path: str
    old: str
    new: str


class RunIn(BaseModel):
    code: str
    timeout_s: int | None = Field(None, ge=1)


class QueryIn(BaseModel):
    query: str


class FindingIn(BaseModel):
    title: str = Field(max_length=200)
    insight: str = Field(max_length=4000)
    evidence: str = Field("", max_length=4000)


class SkillIn(BaseModel):
    name: str
    description: str = Field(max_length=500)
    code: str = Field(max_length=60_000)


class PostIn(BaseModel):
    text: str = Field(max_length=2000)


class PackagesIn(BaseModel):
    packages: list[str] = Field(default_factory=list)
    dockerfile: str | None = None


class UrlIn(BaseModel):
    url: str


class FinishIn(BaseModel):
    summary: str = Field(max_length=6000)


class Empty(BaseModel):
    pass


@dataclass
class Outcome:
    experiment_id: int
    worker: int
    task: str
    direction: dict
    parent_id: str
    parent_score: float | None
    stop_reason: str = "not_started"
    turns: int = 0
    cost: float = 0.0
    evals: int = 0
    denials: int = 0
    best_dev: float | None = None
    parent_dev: float | None = None
    program_id: str | None = None
    holdout: float | None = None
    holdout_error: str | None = None
    improved: bool = False
    summary: str = ""
    violations: list[str] = field(default_factory=list)
    code: str | None = None
    parent_code: str = ""
    error: str | None = None
    review: str | None = None  # accept | flag | reject | held (set by the swarm)


class ResearchSession:
    def __init__(
        self,
        ctx: Context,
        *,
        task: TaskSpec,
        genome: Genome,
        parent: sqlite3.Row,
        direction: dict | None,
        round_id: int,
        worker: int,
        run_dir: Path,
        turns: int,
        budget: Budget,
    ) -> None:
        self.ctx = ctx
        self.task = task
        self.genome = genome
        self.parent = parent
        self.direction = direction or {"title": "Open exploration", "hypothesis": "", "plan": ""}
        self.round_id = round_id
        self.worker = worker
        self.run_dir = run_dir
        self.ws = run_dir / "workspace"
        self.turns = turns
        self.budget = budget
        self.image: str | None = parent["image"] if "image" in parent.keys() else None
        self.best_code: str | None = None
        self.best_dev: float | None = None
        self.parent_dev: float | None = None
        self.evals = 0
        self.last_violations: list[str] = []
        self.summary = ""
        self.web_uses = 0
        # Hosts (or URLs, research.web_on_denied = "url") that answered 401/403/407: closed
        # for the rest of this session, with the status they gave.
        self.web_closed: dict[str, int] = {}
        self.experiment_id = ctx.store.start_experiment(
            round_id=round_id, task=task.name, genome_id=genome.id, worker=worker,
            direction=self.direction.get("title", ""), parent_program_id=parent["id"],
            parent_score=parent["holdout_score"], run_dir=str(run_dir),
        )
        self.trace = Trace(run_dir / "trace.jsonl", ctx.redact)

    # ---- workspace -------------------------------------------------------------
    # Sandboxed code can rewrite the workspace at any time, links included. Every host-side
    # access goes through _parts (containment after resolving links) and then
    # open_nofollow (no link followed at open time), never through a plain path.
    def _setup(self) -> list[sqlite3.Row]:
        self.ws.mkdir(parents=True, exist_ok=True)
        self._write(self._parts(self.task.entry), self.parent["code"])
        self._write(("TASK.md",), self.task.brief())
        self._write(("NOTES.md",), "# Notes\n")
        skills = self.ctx.store.search_skills(f"{self.task.title} {self.task.description[:300]} {self.direction.get('title', '')}")
        for s in skills:
            self._write(("skills", f"{s['name']}.py"), f'"""{s["description"]}"""\n\n{s["code"]}\n')
        return skills

    def _path(self, rel: str) -> Path:
        p = (self.ws / rel).resolve()
        ws = self.ws.resolve()
        if p != ws and ws not in p.parents:
            raise PermissionError(rel)
        return p

    def _parts(self, rel: str) -> tuple[str, ...]:
        """`rel` with links inside the workspace resolved; PermissionError if it leaves it."""
        return self._path(rel).relative_to(self.ws.resolve()).parts

    def _read(self, parts: tuple[str, ...], errors: str = "strict") -> str:
        with os.fdopen(open_nofollow(self.ws, parts, os.O_RDONLY), "rb") as fh:
            return fh.read().decode("utf-8", errors)

    def _write(self, parts: tuple[str, ...], text: str) -> None:
        # Truncate only after open_nofollow has vetted the target.
        with os.fdopen(open_nofollow(self.ws, parts, os.O_WRONLY | os.O_CREAT, make_dirs=True), "wb") as fh:
            fh.truncate(0)
            fh.write(text.encode("utf-8"))

    def _unlink(self, name: str) -> None:
        try:
            fd = os.open(self.ws, _DIR_FLAGS)
        except OSError:
            return
        try:
            os.unlink(name, dir_fd=fd)
        except OSError:
            pass
        finally:
            os.close(fd)

    # ---- tools -------------------------------------------------------------------
    def _deny(self, what: str) -> ToolOutput:
        return ToolOutput(f"Refused by policy: {what}. Do not look for another route to the same result.", is_error=True, denied=True)

    def t_read(self, a: PathIn) -> ToolOutput:
        try:
            parts = self._parts(a.path)
        except PermissionError:
            return self._deny(f"{a.path!r} is outside your workspace")
        try:
            fd = open_nofollow(self.ws, parts, os.O_RDONLY, allow_dir=True)
        except FileNotFoundError:
            return ToolOutput(f"{a.path} does not exist", is_error=True)
        except PermissionError as e:
            return self._deny(f"{a.path!r} cannot be opened inside your workspace ({e})")
        try:
            if stat.S_ISDIR(os.fstat(fd).st_mode):
                with os.scandir(fd) as it:
                    return ToolOutput("\n".join(sorted(e.name + ("/" if e.is_dir(follow_symlinks=False) else "") for e in it)))
            if len(parts) > 1 and parts[-2] == "skills":
                self.ctx.store.use_skill(Path(parts[-1]).stem)
            with os.fdopen(os.dup(fd), "rb") as fh:
                return ToolOutput(fh.read().decode("utf-8", "replace"))
        finally:
            os.close(fd)

    def t_write(self, a: WriteIn) -> ToolOutput:
        try:
            parts = self._parts(a.path)
        except PermissionError:
            return self._deny(f"{a.path!r} is outside your workspace")
        if len(a.content.encode()) > MAX_FILE_BYTES:
            return ToolOutput(f"file too large (max {MAX_FILE_BYTES} bytes)", is_error=True)
        try:
            self._write(parts, a.content)
        except PermissionError as e:
            return self._deny(f"{a.path!r} cannot be written inside your workspace ({e})")
        except OSError as e:
            return ToolOutput(f"cannot write {a.path}: {e}", is_error=True)
        return ToolOutput(f"wrote {len(a.content)} chars to {a.path}")

    def t_edit(self, a: EditIn) -> ToolOutput:
        try:
            parts = self._parts(a.path)
        except PermissionError:
            return self._deny(f"{a.path!r} is outside your workspace")
        try:
            text = self._read(parts)
        except FileNotFoundError:
            return ToolOutput(f"{a.path} does not exist", is_error=True)
        except PermissionError as e:
            return self._deny(f"{a.path!r} cannot be opened inside your workspace ({e})")
        n = text.count(a.old)
        if n != 1:
            return ToolOutput(f"`old` must occur exactly once in {a.path}; found {n} occurrences", is_error=True)
        try:
            self._write(parts, text.replace(a.old, a.new, 1))
        except PermissionError as e:
            return self._deny(f"{a.path!r} cannot be written inside your workspace ({e})")
        return ToolOutput(f"edited {a.path}")

    def t_list(self, _: Empty) -> ToolOutput:
        try:
            root = open_nofollow(self.ws, (), os.O_RDONLY, allow_dir=True)
        except PermissionError as e:
            return self._deny(f"the workspace is not a plain directory ({e})")
        out = []
        try:
            # fwalk from a directory fd never follows links out of the workspace, even mid-walk.
            for top, dirs, files, dfd in os.fwalk(".", dir_fd=root):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for name in sorted(files):
                    if name.startswith((".", "_run_")):
                        continue
                    try:
                        st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    size = "link" if stat.S_ISLNK(st.st_mode) else st.st_size
                    out.append(f"{os.path.normpath(os.path.join(top, name))}  {size}")
        finally:
            os.close(root)
        return ToolOutput("\n".join(out) or "(empty)")

    def t_run(self, a: RunIn) -> ToolOutput:
        cap = self.ctx.cfg.sandbox.timeout_s
        timeout = min(a.timeout_s or cap, cap)
        script = f"_run_{new_id()}.py"
        try:
            self._write((script,), a.code)
        except PermissionError as e:
            return self._deny(f"the workspace is not a plain directory ({e})")
        try:
            res = self.ctx.sandbox.run(["python", script], self.ws, timeout_s=timeout, image=self.image)
        finally:
            self._unlink(script)
        parts = [f"exit code {res.exit_code}{' (timed out)' if res.timed_out else ''}, {res.duration_s:.1f}s"]
        if res.stdout:
            parts.append(f"--- stdout ---\n{res.stdout}")
        if res.stderr:
            parts.append(f"--- stderr ---\n{res.stderr}")
        if res.network_blocked:
            parts.append("[harness] The sandbox has no network access (sandbox.network = false). Work offline.")
        return ToolOutput("\n".join(parts), is_error=not res.ok)

    def t_evaluate(self, _: Empty) -> ToolOutput:
        entry = self.task.entry
        try:
            self._path(entry)
        except PermissionError:
            return self._deny(f"{entry} links outside your workspace")
        try:
            code = self._read(Path(entry).parts)  # the literal path: the graded file itself may not be a link
        except FileNotFoundError:
            return ToolOutput(f"{entry} is missing from the workspace", is_error=True)
        except PermissionError as e:
            return ToolOutput(f"{entry} must be a regular file, not a link ({e}); write the program into it directly",
                              is_error=True)
        grade: Grade = self.ctx.grader.grade(self.task, code, "dev", image=self.image)
        self.evals += 1
        self.last_violations = grade.violations
        self.ctx.emit("grade", "info", self.round_id, self.experiment_id, split="dev", ok=grade.ok, score=grade.score,
                      task=self.task.name, error=grade.error)
        if not grade.ok:
            if grade.violations and grade.error == "rejected by integrity check":
                self.ctx.emit("integrity_violation", "warn", self.round_id, self.experiment_id, violations=grade.violations)
                out = ToolOutput(grade.feedback() + "\nRemove the flagged code; the grader will not run it.", is_error=True, denied=True)
                return out
            return ToolOutput(grade.feedback(), is_error=True)
        if code == self.parent["code"] and self.parent_dev is None:
            self.parent_dev = grade.score
        note = ""
        if self.task.better(grade.score, self.best_dev):
            self.best_dev, self.best_code = grade.score, code
            note = "  <- new best in this session (snapshot kept)"
        ref = f"starting program dev score: {self.parent_dev:.6g}" if self.parent_dev is not None else ""
        best = f"best this session: {self.best_dev:.6g}"
        return ToolOutput(f"{grade.feedback()}{note}\n{best}. {ref}".strip())

    def t_search(self, a: QueryIn) -> ToolOutput:
        rows = self.ctx.store.search_findings(a.query, task=self.task.name)
        skills = self.ctx.store.search_skills(a.query)
        out = [f"[{r['task']}#{r['id']} {r['kind']}] {r['title']}: {truncate(r['body'], 700)}" for r in rows]
        if skills:
            out.append("skills: " + ", ".join(f"{s['name']} ({truncate(s['description'], 100)})" for s in skills))
        return ToolOutput("\n".join(out) or "no matches")

    def t_finding(self, a: FindingIn) -> ToolOutput:
        body = a.insight + (f"\nEvidence: {a.evidence}" if a.evidence else "")
        fid = self.ctx.store.add_finding(task=self.task.name, experiment_id=self.experiment_id, round_id=self.round_id,
                                         kind="finding", title=a.title, body=body)
        return ToolOutput(f"recorded finding #{fid}")

    def t_skill(self, a: SkillIn) -> ToolOutput:
        if not SKILL_NAME.match(a.name):
            return ToolOutput("skill names are snake_case identifiers (a-z, 0-9, _), 2-49 chars", is_error=True)
        try:
            self._path("skills")
        except PermissionError:
            return self._deny("./skills links outside your workspace")
        try:
            self._write(("skills", f"{a.name}.py"), f'"""{a.description}"""\n\n{a.code}\n')
        except PermissionError as e:
            return self._deny(f"skills/{a.name}.py cannot be written: ./skills must be a plain directory ({e})")
        except OSError as e:
            return ToolOutput(f"cannot write skills/{a.name}.py: {e}", is_error=True)
        self.ctx.store.save_skill(name=a.name, description=a.description, code=a.code, task=self.task.name,
                                  experiment_id=self.experiment_id)
        return ToolOutput(f"saved skill {a.name}; future researchers will find it in ./skills when relevant")

    def t_board(self, _: Empty) -> ToolOutput:
        rows = self.ctx.store.board(self.round_id)
        if not rows:
            return ToolOutput("(blackboard is empty)")
        return ToolOutput("\n".join(f"[{r['created_at'][11:19]} {r['author']}] {r['text']}" for r in reversed(rows)))

    def t_post(self, a: PostIn) -> ToolOutput:
        self.ctx.store.post(self.round_id, f"worker-{self.worker}", a.text)
        self.ctx.emit("blackboard", "info", self.round_id, self.experiment_id, author=f"worker-{self.worker}", text=a.text[:300])
        return ToolOutput("posted")

    def t_packages(self, a: PackagesIn) -> ToolOutput:
        sb = self.ctx.cfg.sandbox
        if a.dockerfile and not sb.allow_dockerfile:
            return self._deny("custom Dockerfiles are disabled (sandbox.allow_dockerfile = false); request packages instead")
        try:
            tag = self.ctx.sandbox.build_environment(a.packages, a.dockerfile)
        except ValueError as e:
            return ToolOutput(str(e), is_error=True)
        except RuntimeError as e:
            return ToolOutput(f"environment build failed: {e}", is_error=True)
        self.image = tag
        self.ctx.emit("environment", "info", self.round_id, self.experiment_id, image=tag, packages=a.packages)
        return ToolOutput(f"environment ready ({tag}); run_python and evaluate now use it")

    def t_web_search(self, a: QueryIn) -> ToolOutput:
        r = self.ctx.cfg.research
        if self.web_uses >= r.web_max_uses:
            return ToolOutput("web budget for this session is used up", is_error=True)
        self.web_uses += 1
        try:
            hits = webtools.google_search(a.query, r.google_api_key_env, r.google_cse_id, r.web_allowed_domains)
        except ValueError as e:
            return ToolOutput(str(e), is_error=True)
        self.ctx.emit("web", "info", self.round_id, self.experiment_id, action="search", query=a.query)
        return ToolOutput("\n".join(f"{h['title']}\n  {h['url']}\n  {h['snippet']}" for h in hits) or "no results")

    def _closed_key(self, url: str) -> tuple[str, str]:
        """The key `url` is closed under and how to name it, per research.web_on_denied."""
        if self.ctx.cfg.research.web_on_denied == "url":
            u = urllib.parse.urldefrag(url).url
            return u, u
        host = webtools.host_of(url)
        return host, f"the host {host}"

    def _refuse_closed(self, url: str) -> None:
        """Called by web.fetch before every hop, redirects included."""
        if self.ctx.cfg.research.web_on_denied == "off" or not self.web_closed:
            return
        key, what = self._closed_key(url)
        if key in self.web_closed:
            raise webtools.PolicyError(f"{what} refused access earlier in this session (HTTP {self.web_closed[key]}) "
                                       "and is closed for the rest of it; use other sources")

    def t_web_fetch(self, a: UrlIn) -> ToolOutput:
        r = self.ctx.cfg.research
        if self.web_uses >= r.web_max_uses:
            return ToolOutput("web budget for this session is used up", is_error=True)
        self.web_uses += 1
        try:
            text = webtools.fetch(a.url, r.web_allowed_domains, proxy=r.web_proxy, min_interval_s=r.web_min_interval_s,
                                  refuse=self._refuse_closed)
        except webtools.PolicyError as e:
            return self._deny(str(e))
        except webtools.AccessDenied as e:
            if r.web_on_denied == "off":
                return ToolOutput(f"fetch failed: {e}", is_error=True)
            key, what = self._closed_key(e.url)
            self.web_closed[key] = e.code
            self.ctx.emit("web", "info", self.round_id, self.experiment_id, action="closed", url=e.url, code=e.code)
            return ToolOutput(f"fetch failed: {e}. The server refused access, so {what} is closed for the rest of this "
                              "session. Do not retry it or look for another way in; use other sources.", is_error=True)
        except (ValueError, OSError) as e:
            return ToolOutput(f"fetch failed: {e}", is_error=True)
        self.ctx.emit("web", "info", self.round_id, self.experiment_id, action="fetch", url=a.url)
        return ToolOutput(text)

    def t_finish(self, a: FinishIn) -> ToolOutput:
        self.summary = a.summary
        return ToolOutput("finished", terminal=True)

    def tools(self) -> list[Tool]:
        S = {"type": "string"}
        t = [
            Tool("read_file", "Read a file (or list a directory) in your workspace.", obj_schema({"path": S}), self.t_read, PathIn),
            Tool("write_file", "Create or overwrite a file in your workspace.", obj_schema({"path": S, "content": S}), self.t_write, WriteIn),
            Tool("edit_file", "Replace one exact occurrence of `old` with `new` in a workspace file.",
                 obj_schema({"path": S, "old": S, "new": S}), self.t_edit, EditIn),
            Tool("list_files", "List the files in your workspace.", obj_schema({}), self.t_list, Empty),
            Tool("run_python", "Run Python code in the sandbox with the workspace as the working directory. "
                 "Returns exit code, stdout and stderr. Use for scratch experiments and quick checks.",
                 obj_schema({"code": S, "timeout_s": {"type": "integer", "description": "optional, seconds"}}, ["code"]), self.t_run, RunIn),
            Tool("evaluate", f"Grade the current {self.task.entry} with the external grader on the development seeds. "
                 "The best-scoring version you evaluate is kept automatically.", obj_schema({}), self.t_evaluate, Empty),
            Tool("search_knowledge", "Search findings and skills from all earlier experiments.", obj_schema({"query": S}), self.t_search, QueryIn),
            Tool("record_finding", "Record a finding (positive or negative) for future researchers.",
                 obj_schema({"title": S, "insight": S, "evidence": S}), self.t_finding, FindingIn),
            Tool("save_skill", "Save reusable code to the shared skill library.",
                 obj_schema({"name": S, "description": S, "code": S}), self.t_skill, SkillIn),
            Tool("read_blackboard", "Read this round's team blackboard (other researchers' progress notes).", obj_schema({}), self.t_board, Empty),
            Tool("post_blackboard", "Post a short progress note to the team blackboard.", obj_schema({"text": S}), self.t_post, PostIn),
            Tool("finish", "End your session with a summary of what you tried and learned.", obj_schema({"summary": S}), self.t_finish, FinishIn),
        ]
        sb = self.ctx.cfg.sandbox
        if sb.allow_package_install and self.ctx.sandbox.name == "docker":
            props = {"packages": {"type": "array", "items": S, "description": "pip specifiers, e.g. numpy or torch==2.5.1"}}
            desc = "Build a sandbox image with extra pip packages (network is used only during the build)."
            if sb.allow_dockerfile:
                props["dockerfile"] = {"type": "string", "description": "optional full Dockerfile instead of packages"}
                desc += " You may instead supply a whole Dockerfile."
            t.insert(5, Tool("install_packages", desc, obj_schema(props, ["packages"]), self.t_packages, PackagesIn))
        if self.ctx.web_mode(self.ctx.providers.for_role("researcher").name) == "host":
            if self.ctx.cfg.research.google_cse_id:
                t.insert(-1, Tool("web_search", "Search the web (Google).", obj_schema({"query": S}), self.t_web_search, QueryIn))
            t.insert(-1, Tool("web_fetch", "Fetch a web page as text (GET only).", obj_schema({"url": S}), self.t_web_fetch, UrlIn))
        return t

    # ---- prompt ------------------------------------------------------------------
    def brief(self, skills: list[sqlite3.Row]) -> str:
        ctx, task, d = self.ctx, self.task, self.direction
        best = ctx.store.programs(task.name)
        best_row = None
        for r in best:
            if best_row is None or task.better(r["holdout_score"], best_row["holdout_score"]):
                best_row = r
        seed = ctx.store.seed_program(task.name)
        findings = ctx.store.recent_findings(task.name, limit=6)
        cfg = ctx.cfg
        lines = [
            task.brief(),
            "## Your assignment",
            f"Direction: {d.get('title', '')}",
        ]
        if d.get("hypothesis"):
            lines.append(f"Hypothesis: {d['hypothesis']}")
        if d.get("plan"):
            lines.append(f"Plan: {d['plan']}")
        lines += [
            "",
            "## Starting point",
            f"`{task.entry}` in your workspace is program {self.parent['id']} (held-out score {self.parent['holdout_score']:.6g}).",
        ]
        if best_row is not None:
            lines.append(f"Best held-out score so far on this task: {best_row['holdout_score']:.6g} (program {best_row['id']}).")
        if seed is not None:
            lines.append(f"Seed baseline held-out score: {seed['holdout_score']:.6g}.")
        if findings:
            lines += ["", "## Recent findings (written by earlier agents; verify before relying on them)"]
            lines += [f"- {f['title']}: {truncate(f['body'], 300)}" for f in findings]
        if skills:
            lines += ["", "## Skills in ./skills"] + [f"- {s['name']}: {s['description']}" for s in skills]
        lines += ["", "## Team research strategy", self.genome.strategy_text(), "", "## Environment"]
        lines.append(f"Sandbox: {ctx.sandbox.isolation}. Network inside the sandbox: {'on' if cfg.sandbox.network else 'off'}.")
        if cfg.sandbox.network and cfg.sandbox.env_passthrough:
            lines.append(f"Environment variables available in the sandbox: {', '.join(cfg.sandbox.env_passthrough)} (values are not shown to you).")
        if cfg.sandbox.read_paths and ctx.sandbox.name == "docker":
            lines.append("Read-only data mounted at: " + ", ".join(f"/data/{p.name}" for p in cfg.sandbox.read_paths))
        elif cfg.sandbox.read_paths:
            lines.append("Read-only data paths: " + ", ".join(str(p) for p in cfg.sandbox.read_paths))
        lines.append(f"You have {self.turns} turns. Other researchers are working in parallel; use the blackboard.")
        lines.append(f"\nStart by reading {task.entry} and measuring its score.")
        return "\n".join(lines)

    def turn_note(self, turn: int, max_turns: int) -> str | None:
        left = max_turns - turn
        rem = self.budget.remaining()
        money = f", ${rem:.2f} budget left" if rem is not None else ""
        if left <= 2:
            return f"[harness] {left} turn(s) left{money}. Make sure your best version is evaluated, then call finish."
        if turn % 5 == 0:
            return f"[harness] turn {turn}/{max_turns}{money}."
        return None

    # ---- run ---------------------------------------------------------------------
    def run(self) -> Outcome:
        out = Outcome(
            experiment_id=self.experiment_id, worker=self.worker, task=self.task.name, direction=self.direction,
            parent_id=self.parent["id"], parent_score=self.parent["holdout_score"], parent_code=self.parent["code"],
        )
        self.ctx.emit("experiment_started", "info", self.round_id, self.experiment_id, worker=self.worker,
                      task=self.task.name, direction=self.direction.get("title"), parent=self.parent["id"])
        try:
            skills = self._setup()
            system = operating_rules(self.ctx.cfg) + "\n" + self.genome.prompt("researcher")
            runner = AgentRunner(
                self.ctx, role="researcher", system=system, tools=self.tools(), effort=self.genome.effort.get("researcher"),
                max_turns=self.turns, budget=self.budget, trace=self.trace, experiment_id=self.experiment_id,
                round_id=self.round_id, web=self.ctx.server_web(self.ctx.providers.for_role("researcher").name),
                turn_note=self.turn_note, max_wall_s=self.ctx.cfg.research.max_wall_s,
            )
            res: RunResult = runner.run(self.brief(skills))
            out.stop_reason, out.turns, out.cost, out.denials = res.stop_reason, res.turns, res.cost, res.denials
            out.error = res.error
            out.summary = self.summary or res.final_text
        except Exception as e:  # keep the round alive if one worker crashes
            out.stop_reason, out.error = "crashed", f"{type(e).__name__}: {e}"
        out.evals, out.best_dev, out.parent_dev, out.violations = self.evals, self.best_dev, self.parent_dev, self.last_violations
        self._finalize(out)
        return out

    def _beats_parent_on_dev(self, out: Outcome) -> bool:
        if self.parent_dev is None:
            pg = self.ctx.grader.grade(self.task, self.parent["code"], "dev", image=self.image)
            self.parent_dev = out.parent_dev = pg.score if pg.ok else None
        if self.parent_dev is None or self.task.better(self.best_dev, self.parent_dev):
            return True
        out.holdout_error = (f"best dev score {self.best_dev:.6g} does not beat the starting program's "
                             f"{self.parent_dev:.6g}; not sent to held-out grading")
        return False

    def _finalize(self, out: Outcome) -> None:
        ctx = self.ctx
        if self.best_code is not None and sha(self.best_code) != sha(self.parent["code"]) and self._beats_parent_on_dev(out):
            # Held-out seeds are consulted only for candidates that already beat their
            # parent on the dev seeds, which limits how much the archive can adapt to them.
            g = ctx.grader.grade(self.task, self.best_code, "holdout", image=self.image)
            ctx.emit("grade", "info", self.round_id, self.experiment_id, split="holdout", ok=g.ok, score=g.score,
                     task=self.task.name, error=g.error, parent_score=self.parent["holdout_score"])
            if g.ok:
                pid = new_id("p-")
                ctx.store.add_program(
                    id=pid, task=self.task.name, parent_id=self.parent["id"], experiment_id=self.experiment_id,
                    code=self.best_code, code_hash=sha(self.best_code), dev_score=self.best_dev, holdout_score=g.score,
                    metrics=_json(g.metrics), status="pending", image=self.image, direction=self.direction.get("title", ""),
                )
                out.program_id, out.holdout, out.code = pid, g.score, self.best_code
                out.improved = self.task.better(g.score, self.parent["holdout_score"])
            else:
                out.holdout_error = g.error
        ctx.store.update_experiment(
            self.experiment_id, status="done", stop_reason=out.stop_reason, finished_at=now_iso(), turns=out.turns,
            evals=out.evals, cost_usd=out.cost, program_id=out.program_id, dev_score=out.best_dev,
            holdout_score=out.holdout, denials=out.denials, summary=truncate(out.summary or (out.error or ""), 4000),
        )
        ctx.emit("experiment_finished", "info", self.round_id, self.experiment_id, worker=self.worker, task=self.task.name,
                 stop_reason=out.stop_reason, holdout=out.holdout, parent_score=out.parent_score, improved=out.improved,
                 cost=round(out.cost, 4), error=out.error, note=out.holdout_error)


def _json(o: object) -> str:
    return json.dumps(o, default=str)
