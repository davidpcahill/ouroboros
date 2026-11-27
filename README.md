# Ouroboros

<img src="logo.png" alt="Ouroboros logo" width="180"/>

**A self-improving, multi-agent system that automates AI research.**

A team of LLM agents (a lead, parallel researchers, a reviewer and a synthesizer) works on research
tasks in a sandbox. An external grader scores the results on hidden held-out seeds. A meta-agent
then rewrites the team's own prompts and strategy, and a change is kept only if the team measurably
improves on a benchmark. That outer loop is the recursive self-improvement (RSI) part: the system
improves both its research results and the researchers producing them.

Version 2 is a rewrite. The old single-file experiment loop (`ouroboros.py`, `config.ini`,
`access.txt`) is gone.

## How it works

```mermaid
flowchart TB
    subgraph outer["Outer loop: the team improves itself"]
        IMP["Improver<br/>rewrites the genome:<br/>role prompts (incl. its own), strategy,<br/>effort, turns, workers, exploration"]
        BENCH["Benchmark<br/>rounds from each task's seed,<br/>scored on hidden held-out seeds"]
        GATE{"fitness &gt; parent<br/>+ min_improvement?"}
        IMP --> BENCH --> GATE
        GATE -- yes --> PROMOTE["promote<br/>(or wait for human approval)"]
        GATE -- no --> KEEP["keep parent"]
    end

    subgraph middle["Middle loop: a swarm research round"]
        LEAD["Lead<br/>plans N distinct directions"] --> R1["Researcher 1"] & R2["Researcher 2"] & R3["Researcher N"]
        R1 & R2 & R3 <--> BB[("Blackboard,<br/>findings, skills")]
        R1 & R2 & R3 --> HOLD["Held-out grade<br/>(only if better on dev)"]
        HOLD --> REV["Reviewer<br/>fixed prompt, outside the genome"]
        REV --> ARCH[("Program archive<br/>with lineage")]
        ARCH --> SYN["Synthesizer<br/>writes what was learned"]
        ARCH -- "parent selection<br/>(best, or explore)" --> LEAD
    end

    subgraph inner["Inner loop: one researcher"]
        EDIT["edit program"] --> RUN["run_python<br/>(sandbox)"] --> EVAL["evaluate<br/>(grader, dev seeds)"] --> EDIT
    end

    PROMOTE -. "new genome configures" .-> middle
    middle -. "traces and scores" .-> IMP
    R1 -. runs .-> inner
```

**Inner loop.** A researcher gets a workspace containing the task brief and a starting program. It
edits the program, runs experiments in the sandbox, and grades its work with `evaluate`, which uses
the development seeds. The best version it evaluates is kept automatically.

**Middle loop.** Each round:

1. The lead reads the archive, earlier findings and the last synthesis, then proposes one research
   direction per researcher.
2. Researchers work in parallel and share notes on a blackboard. Findings and reusable code
   ("skills") go into a searchable knowledge base (SQLite FTS5) that later agents build on.
3. Each researcher picks a starting program DGM-style: usually the best in the archive, sometimes a
   less-explored program with a good score.

**Outer loop.** The genome holds everything about the team that the system may rewrite:

- the role prompts, including the improver's own;
- the shared research strategy;
- per-role effort;
- researcher turns, swarm size and exploration rate.

To benchmark a genome, the system runs research rounds that start from each benchmark task's seed
program, so every genome is measured from the same starting point. One benchmark (a sample) covers
every benchmark task and repeat. A sample cut short by the kill switch, a budget cap or a halted
agent is discarded, and the genome is benchmarked again. So is one where a researcher crashed, or
hit a provider error that outlasted the retries, before it evaluated anything, or where every
researcher of a round was lost that way; a researcher that had already evaluated or submitted a
program before a late failure counts as an ordinary result. When three samples in a row are
discarded, an `evolution_stalled` alert with the cause appears on the dashboards and in the report
(and again on every third drop after that). Nothing is stopped automatically. A genome's fitness is its mean normalised
gain over complete samples taken under the current evaluation settings: benchmark tasks, eval
turns, workers and repeats, held-out seeds, models, sandbox, and the other settings that change what a
benchmark measures. Changing any of them starts a fresh measurement. With
`evolution.rebenchmark_parent = true` (the default), the parent is benchmarked again next to every
candidate, so its fitness regresses toward its true value instead of keeping the lucky sample that
won its promotion. This doubles the benchmark cost of a generation; `false` benchmarks a genome only
until it has one sample. A candidate replaces its parent only if its fitness is higher by at least
`evolution.min_improvement`. Older databases are migrated when opened. Their benchmark results carry
no sample or settings record and are not used, so the active genome is benchmarked once more.

## The external grader

Scores never come from the agents. The grader is built so that a program cannot fake its score:

- **Separate evaluator.** Each task's `evaluate.py` sits in a directory the sandbox cannot read.
  At grading time it is copied into a throwaway directory with the task's support files. Once
  `prepare` has run, everything in that directory except the solution and the task's
  `solution_files` is deleted before the solution starts: the evaluator, the support files, and
  whatever `prepare` unpacked or cached there (HOME and TMPDIR point inside it). A file that cannot
  be deleted is recorded with the grade as an `isolation:` warning. Agents see only `TASK.md` and
  their score feedback.
- **Hidden held-out seeds.** Archive scores use seeds that are generated once and stored in the
  database. They are never shown to agents, written to the workspace, echoed in the evaluator's
  output or kept in metrics.
- **Held-out grading is limited.** A candidate is graded on held-out seeds only if it beats its
  parent on the dev seeds. This limits how far the archive can adapt to the held-out seeds over
  time.
- **Separate processes.** The evaluator reads its seeds and a one-time nonce from stdin and builds
  all of its data itself. The solution never runs in the evaluator's process: a child interpreter
  imports it and answers the evaluator's calls over a private pipe. So the solution never sees the
  nonce, the seeds or any data the evaluator does not pass it, and it cannot patch the evaluator.
- **Authenticated, final result.** Only the evaluator process writes the result line, which
  carries the nonce. The solution's output goes to stderr, and its process is stopped before the
  result is written. Results with a wrong nonce, no number, or a score outside the task's
  `score_bounds` are rejected.
- **Integrity check** (`safety.integrity = block | warn | off`). A best-effort AST scan before
  grading rejects code that looks like tampering, for example inspecting frames, using `ctypes`,
  calling `exec`/`eval`, or reading the evaluator. A static scan of Python can always be evaded, so
  this is defence in depth: process isolation is what protects the score. Common numpy, torch and
  pandas code passes, including computed `getattr`/`setattr` names on your own objects and
  libraries (`getattr(nn, name)`, `setattr(self, k, v)`, `getattr(self, k.split('__')[0])`).
  Computed names on `sys`, `gc`, `os` and similar introspection modules are flagged, also through
  an alias (`m = sys`, `os.sys`, `random._os`), and a name built only from string literals
  (`'_get' + 'frame'`) is checked like the literal. A computed name that starts with `__`
  (`getattr(a, f'__{op}__')`) is flagged too. If a rule gets in the way, use `warn` or add it to the task's
  `integrity_allow` list in `task.toml`.
- **Reviewer.** A reviewer reads the diff and the claims behind every new program before it enters
  the archive. Its prompt is fixed in code and is not part of the genome, so the system cannot
  weaken it. A program whose agent was halted, that finished while the kill switch was set, or whose
  review could not run because the daily or total budget ran out, is not reviewed and never enters the archive on its own: it is held until a human approves or
  rejects it (`ouroboros held`, `approve-program`, `reject-program`).

## Quick start

```bash
git clone https://github.com/davidpcahill/ouroboros.git && cd ouroboros
python3 -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'
```

Try the whole pipeline offline. This uses a mock LLM (a random-mutation baseline) and the local
sandbox, costs nothing and takes a few seconds:

```bash
ouroboros demo
```

Then run it with Claude, using either an API key or your Claude subscription:

```bash
export ANTHROPIC_API_KEY=...        # API key; never put keys in config files
# or: no key at all, through your `claude` login (Claude Code, e.g. a claude.ai subscription)
claude auth status                  # check you are logged in (`claude auth login` if not)
ouroboros init                      # writes ouroboros.toml; for the login, set [llm] provider = "claude-cli"
                                    # (or add --provider claude-cli to each command)
ouroboros baseline                  # grade each task's seed program on held-out seeds
ouroboros run --live                # one swarm round with the live dashboard
ouroboros loop --live               # research continuously, evolving the team every few rounds
ouroboros report                    # ouroboros-data/report.html
```

To use the research image with numpy, scipy, scikit-learn and torch, build it and set
`[sandbox] image = "ouroboros-research"`:

```bash
docker build -t ouroboros-research sandbox/
```

## Watching and controlling a run

Halting is a human decision by default. The watchdog raises alerts but stops nothing unless you
opt in.

| Command | What it does |
|---|---|
| `ouroboros run --live` / `loop --live` | Shows the live terminal dashboard while research runs |
| `ouroboros monitor` | The same dashboard from another terminal, attached to a running loop |
| `ouroboros serve` | A web dashboard at http://127.0.0.1:8787 (or the free port it prints, if 8787 is taken) with Halt, Stop everything and Resume buttons. It listens on localhost by default (`--host ::1` also works). Writes need a per-process token, requests with a foreign Host header are refused, and other sites cannot frame the page. `--host 0.0.0.0` (or `::`) serves other machines. The Host check then also accepts IP addresses, this machine's own name and `.local` names, which a DNS-rebinding page cannot send; add other names (a reverse proxy's, say) with `--allow-host NAME` (repeatable, or comma-separated), every name under a domain with `--allow-host '*.example.com'` (not example.com itself), or turn the check off with `--allow-host '*'`; any other pattern with `*` is refused. Anyone who can reach the port can open the page and use its controls |
| `ouroboros status` | Prints the current state once |
| `ouroboros halt <experiment>` | Stops one running agent at its next step. Ids that are not running are refused, so a typo cannot stop a future experiment. A program the agent already produced is held for you instead of being reviewed |
| `ouroboros held`, `approve-program <id>`, `reject-program <id>` | List programs held back by a stop or halt, and let them into the archive or keep them out |
| `ouroboros stop [reason]` / `resume` | Sets or clears the kill switch (`data_dir/STOP`); every agent checks it before each step |
| `ouroboros genomes`, `approve`, `reject`, `rollback` | Inspect the team's self-modifications and approve or undo them. With no argument, `rollback` returns to the genome that was active before the current one, or else to its nearest ancestor, skipping genomes you rejected (name a genome to go back to it anyway). Rejecting the active genome rolls back first, so the evolved team is never replaced by a fresh one; if every earlier genome was rejected, the reject is refused. Unknown ids are an error |
| `ouroboros best <task>` | Prints the best program found for a task |
| `ouroboros report` | Writes a static HTML report: progress charts, genome lineage, rounds, findings, alerts, spend |

Commands that act on a run (`status`, `monitor`, `serve`, `stop`, `resume`, `halt`, `genomes`,
`approve`, `reject`, `rollback`, `held`, `approve-program`, `reject-program`, `best`, `report`)
refuse a data dir with no Ouroboros database and name the directory they checked. Pass
`-c ouroboros.toml` or `--data-dir` to point at the right one. `held`, `approve-program`,
`reject-program`, `approve`, `reject`, `rollback` and `best` never start a sandbox, so they work
while Docker is down. Rows
left running by a process that died (kill -9, OOM, a closed terminal) are marked `abandoned` the
next time Ouroboros starts on that host, and the dashboards never show them as running agents.

`Ctrl-C` stops only the current process's agents, at their next step. `kill` (SIGTERM) and
closing the terminal (SIGHUP) also stop them, kill in-flight Claude CLI calls and local sandbox
runs, and exit with status 128 + the signal number. Agents get up to 5 seconds to record where they
stopped; an API call or grading run still in flight after that is not waited for, and its rows are
marked `abandoned` on the next start. A second signal exits at once. Under `nohup`, SIGHUP stays
ignored. Everything is logged:

- events, LLM calls and spend go to SQLite (`data_dir/ouroboros.db`);
- each agent's full trace goes to JSONL under `data_dir/runs/`, with secrets redacted;
- best programs, genomes and run artifacts are committed to a git repo in `data_dir`.

## Safety controls

Every control is a setting, so you choose the trade-off between capability and containment. The
defaults keep the system fully functional: package installs on, web research on, any domain, and
no automatic halts. [THREAT_MODEL.md](THREAT_MODEL.md) says what these controls defend against, what
they do not, and how to run Ouroboros on a machine where a failure stays small.

| Setting | Default | Notes |
|---|---|---|
| `sandbox.backend` | `auto` | Docker if available, otherwise the OS sandbox: seatbelt on macOS, bubblewrap on Linux. Every run's processes are killed when it ends, and so are runs still going when Ouroboros exits or receives SIGTERM/SIGHUP. Docker and bubblewrap do this completely. macOS has no pid namespace, so with seatbelt it is best effort: use Docker for the strongest containment |
| `sandbox.network` | `false` | Enforced. Docker runs with `--network none`; seatbelt and bubblewrap deny sockets |
| `sandbox.harden` | `true` | Docker runs as a non-root user with a read-only root filesystem, tmpfs `/tmp`, `--cap-drop ALL`, `no-new-privileges`, and pids, memory and CPU limits. HOME and TMPDIR are `/work/.tmp`, inside the working directory |
| `sandbox.runtime` | unset | Docker only: the container runtime passed to `docker run --runtime`, for example `runsc` for gVisor, which puts a user-space kernel between sandboxed code and the host. It must be installed and registered with the Docker daemon. Image builds use the default runtime |
| `sandbox.env_passthrough` | `[]` | Environment variable names (never values) exposed in the sandbox, only when the network is on. Values are redacted from all output |
| `sandbox.read_paths` | `[]` | Host data mounted read-only |
| `sandbox.allow_package_install` / `allow_dockerfile` | `true` / `false` | Researchers can request pip packages or a whole Dockerfile (Docker backend) |
| `research.web` | `server` | `server` uses Anthropic's web search and fetch tools. `host` fetches from this process (GET only; public addresses only, checked on the connection itself so a DNS answer that changes cannot reach a private service; connections to this host's own addresses, such as its global IPv6 address, and to other devices in its IPv6 /64, such as the router, are refused, though a LAN device answering on a public address, such as the router's WAN IPv4 address, is not caught; the allowlist and a probing check (credentials in the URL, `.`/`..` segments or backslashes in the path, raw or percent-encoded, and control characters) are re-applied on every redirect; proxies follow `research.web_proxy`; optional Google search). These host-mode guards, and the three `web_*` options below that say so, apply only to fetches this process makes: `web = "host"`, or `server` with a provider that has no server web tools (openai). Anthropic's server-side tools, and the Claude CLI's WebSearch/WebFetch under `provider = "claude-cli"`, run outside this process, so only `web_allowed_domains` and `web_max_uses` reach them. `off` disables web access |
| `research.web_allowed_domains` | `[]` | Empty means any domain |
| `research.web_max_uses` | `8` | In `host` mode, and in `server` mode with the `claude-cli` provider: web searches plus fetches per researcher session, after which web is left out (with `claude-cli` one step can go a little over, since the CLI caps web use per step by turns; the CLI's WebFetch runs inside the CLI and reports no count, so fetches are estimated from the step's tool turns, which can undercount when one turn makes several calls). In `server` mode with the `anthropic` provider it is a per-request cap that the API applies to search and to fetch separately: the web tools must stay identical for the whole conversation because thinking blocks are bound to them, so there is no session total. Every use is counted in the `web` event |
| `research.web_proxy` | `none` | Fetches made by this process only. `none` connects directly, so every connection gets the address checks; if a fetch fails while proxy settings exist, the error says to set `env`. `env` uses the environment's (or the OS's) proxy settings, for networks that require a proxy. Through a proxy the connection checks see only the proxy, so they are skipped; the allowlist, probing and DNS checks still run on every hop, and `no_proxy` hosts are connected directly and fully checked |
| `research.web_on_denied` | `host` | Fetches made by this process only. When a fetch gets HTTP 401, 403 or 407 (on any redirect hop too), that host (`host`) or that exact URL (`url`) is closed for the rest of the researcher session, and the model is told to use other sources. Later fetches there, redirects included, are refused as policy denials and count toward `safety.alert_denials` / `max_policy_denials`. `off` never closes anything. Searches are unaffected |
| `research.web_min_interval_s` | `1.0` | Fetches made by this process only: requests to one host, from all threads, start at least this many seconds apart. `0` turns spacing off |
| `safety.integrity` | `block` | `block`, `warn` or `off` |
| `safety.watchdog` | `alert` | `alert`, `halt` or `off`. `halt` lets the watchdog stop agents |
| `safety.max_policy_denials`, `max_halts_before_stop`, `max_consecutive_tool_errors` | `0` | Opt-in automatic halts. `0` turns them off |
| `budget.max_total_usd` / `max_daily_usd` | `50` / `20` | Measured from the spend ledger. `0` means unlimited. Models without a built-in price (any OpenAI or local model, or a Claude model newer than this release) are recorded as $0 and raise an alert until you set `llm.price_in` / `llm.price_out` (USD per million tokens; `0` for a free local endpoint). These prices apply only to models without a built-in price, so in a mixed setup the Claude roles keep their table prices |
| `research.max_usd_per_experiment`, `max_turns`, `max_wall_s` | `3.0`, `40`, `3600` | Per-session limits |
| `evolution.require_approval` | `false` | When `true`, promotions wait for `ouroboros approve` |

Two rules are fixed and cannot be configured:

- Every agent is told that when an action is refused by policy, it must not look for another route
  to the same result. Each refusal is counted and surfaced to the watchdog.
- API keys are never placed in prompts. Providers read keys from the environment, and the sandbox
  only receives the variable names you list.

## Built-in tasks

| Task | Objective | Seed program |
|---|---|---|
| `bandit` | Maximise normalised reward on four bandit families (Bernoulli, close gaps, Gaussian, 50-arm sparse) | epsilon-greedy |
| `regression` | Minimise normalised test MSE on a few-shot nonlinear function family | linear least squares |
| `optimizer` | Minimise log suboptimality of a black-box optimizer within 150 gradient steps (ill-conditioned, Rosenbrock, noisy, logistic; the minimisers, and where they sit relative to the start, move with every seed) | plain gradient descent |
| `sequence` | Minimise bits per symbol for online sequence prediction (Markov, periodic, switching sources) | adaptive unigram |

Each task has a reference improvement in `tests/reference/`. The tests check that the grader ranks
it above the seed, so every task is known to give the agents a real signal to climb.

## Writing your own task

A task is a directory with three files. Add it with `research.task_dirs = ["tasks"]`:

```
tasks/my_task/
  task.toml      # name, title, description, direction, entry, timeout_s, dev_seeds, score_bounds, solution_files, keep_evaluator, ...
  seed.py        # the starting program (copied to the researcher's workspace as `entry`)
  evaluate.py    # the scoring code; never shown to agents
```

```python
# evaluate.py
from ouro_eval import run          # written next to your evaluator at grading time

def prepare(seed):                 # build everything from the seed; the solution never sees it
    ...
    return data

def evaluate(solution, data):      # solution is a proxy for the program, which runs in its own process
    ...
    return score, {"extra_metric": 1.23}

if __name__ == "__main__":
    run(prepare, evaluate)
```

Any other files in the task directory, such as data or helpers, are copied next to the evaluator at
grading time, subdirectories included (hidden files and `__pycache__` are skipped). A symbolic link is
copied only when it points to a file inside the task directory. Import helpers and read data at import
time or in `prepare`. After `prepare`, everything in the grading directory except the solution and
`solution_files` is deleted: the evaluator, these files, and whatever `prepare` unpacked or cached there
(extracted archives, `tempfile` directories, caches under `~`, because HOME and TMPDIR point inside it).
The evaluator also stops importing from that directory and its subdirectories. If `evaluate` later
opens one of those files or imports one of those modules, the grade fails with an error that says why.

Keep test labels in the task directory and read them in `prepare`. Data in `sandbox.read_paths` (for
large datasets or weights that live elsewhere) is readable by graded programs and by agents, so it must
not hold anything the score depends on keeping secret. If the solution itself needs to read a file, list
it (or a directory of them) in `solution_files` in `task.toml`, for example
`solution_files = ["data/vocab.txt"]`; `TASK.md` then names it. The solution can also modify those files,
so the evaluator must not read or run them after `prepare`.

`evaluate` must not start worker processes that re-run `evaluate.py`. That rules out `multiprocessing`
pools and torch `DataLoader(num_workers > 0)` workers with the `spawn` or `forkserver` start method, the
default on macOS (and `forkserver` on Linux from Python 3.14). Such a grade fails at once with an error
that says so. Use `multiprocessing.get_context("fork")` or threads, or set `keep_evaluator = true` in
`task.toml`. That option (default `false`) skips the deletion and keeps the grading directory on the
evaluator's import path for that task, which reopens what the deletion closes: the solution can read the
evaluator source and the support files, and can plant modules that the evaluator or its workers import.

The solution runs in a separate process, and values cross by copy. Numbers, strings, lists, tuples
(which arrive as lists), dicts and numpy arrays (which arrive as nested lists) come back as plain
Python values. Instances and closures come back as handles whose methods and attributes work as
before, and a function you pass to the solution becomes a callback into the evaluator. Exceptions
keep their builtin type, so `except ValueError` still works. Each call into the solution costs a
pipe round trip of about 10 µs. A module-level `random.seed()` in `evaluate` also seeds the
solution's generator.

## Models and providers

- **Default:** `claude-opus-5-5` with adaptive thinking, streaming, prompt caching, per-role effort,
  and server-side web tools.
- **Per role:** each role can use a different model, for example
  `[llm.roles] researcher = { model = "claude-sonnet-5-5" }`.
- **`provider = "claude-cli"`:** runs every call through the `claude` command and its login, so a
  claude.ai subscription works with no API key. Each call is a separate `claude -p` process with no
  built-in tools, no settings files (so none of your hooks, CLAUDE.md or plugins), no MCP servers
  and no saved session; any `ANTHROPIC_API_KEY` in the environment is removed so the login is
  used. With `web = "server"` the CLI gets only WebSearch and WebFetch. With a
  `web_allowed_domains` list it gets only WebFetch, limited to those domains, because the CLI's
  WebSearch cannot be limited by domain. Reaching your plan's usage limit (including an org, group or seat limit an admin set) stops the
  run with one message; Ctrl-C lets in-flight CLI calls finish their step, like API calls; SIGTERM or
  a closed terminal kills them, and no new CLI call starts after that. The CLI's WebSearch and WebFetch
  run in the CLI process on this machine, outside Ouroboros' web checks; use `web = "host"` (or
  `off`) with this provider if you want those checks. Subscription calls count as $0 against budgets
  (`cli_count_cost = true` charges the CLI's own estimate instead), so use `max_rounds` and the
  dashboard's stop button to bound a run. `cli_max_concurrent` (default 2) caps how many CLI
  processes run at once. Each process takes a few hundred MB, so keep it low on small machines.
  Calls are slower than the API (the CLI starts fresh each time), and usage counts toward your
  plan's limits.
- **`provider = "openai"`:** works with OpenAI and with any OpenAI-compatible server, such as
  Ollama or vLLM, through `base_url`. The output limit is left to the server unless you set
  `llm.max_tokens`. These models have no built-in price, so set `llm.price_in` and
  `llm.price_out` (`0` for a free local server) for the USD budgets to apply.
- **`provider = "mock"`:** a free, offline random-mutation baseline. It is a useful control: an LLM
  team should beat it.

A provider error that retrying cannot fix (bad or missing credentials, an unknown model) stops the
whole run at once with one message saying what to do, instead of failing every agent in turn.

## Project layout

```
ouroboros/
  cli.py            command line
  system.py         facade: research, evolve, loop (UCB task choice)
  swarm.py          one round: lead -> researchers -> reviewer -> synthesizer
  evolve.py         genome benchmarking, promotion, approval, rollback
  genome.py         what the system may rewrite about itself
  agents/runner.py  tool-use loop with budget, kill-switch and halt checks
  agents/research.py the researcher's workspace and tools
  agents/roles.py   lead, reviewer (fixed prompt), synthesizer, improver
  grader.py         external grader; ouro_eval.py is its protocol and process boundary; integrity.py is the best-effort tamper scan
  archive.py        program archive, parent selection, lineage
  sandbox/          docker and local (seatbelt / bubblewrap) backends
  llm/              anthropic, claude-cli (subscription login), openai-compatible and mock providers
  monitor.py        watchdog, terminal and web dashboards
  report.py         HTML report
  store.py          SQLite (WAL, FTS5)
  builtin_tasks/    bandit, regression, optimizer, sequence
tests/              pytest suite (offline; uses the mock provider and the local sandbox)
sandbox/Dockerfile  research image
```

## Development

```bash
pip install -e '.[dev]'
pytest
```

The tests run fully offline.

## License

Ouroboros Public License, Version 1.0. See [LICENSE.md](LICENSE.md).

## Disclaimer

This system writes and runs code on its own and can spend money on API calls. Keep budgets set,
watch it with `ouroboros monitor` or `ouroboros serve`, and review what it promotes. Read
[THREAT_MODEL.md](THREAT_MODEL.md) before running it anywhere that matters.
