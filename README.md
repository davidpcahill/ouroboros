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
program, so every genome is measured from the same starting point. A candidate replaces its parent
only if its mean normalised gain is higher.

## The external grader

Scores never come from the agents. The grader is built so that a program cannot fake its score:

- **Separate evaluator.** Each task's `evaluate.py` sits in a directory the sandbox cannot read.
  Agents see only `TASK.md` and their score feedback.
- **Hidden held-out seeds.** Archive scores use seeds that are generated once and stored in the
  database. They are never shown to agents, written to the workspace or kept in metrics.
- **Held-out grading is limited.** A candidate is graded on held-out seeds only if it beats its
  parent on the dev seeds. This limits how far the archive can adapt to the held-out seeds over
  time.
- **Fixed inputs.** The evaluator gets its seeds and a one-time nonce on stdin, before the solution
  is imported. It also builds all data before the import, so the solution cannot change what it is
  graded on.
- **Authenticated, final result.** The result line carries the nonce and is written straight to
  fd 1. The process then exits with `os._exit`, so solution code cannot run afterwards
  (atexit hooks, finalizers, threads). Results with a wrong nonce, no number, or a score outside
  the task's `score_bounds` are rejected.
- **Integrity check** (`safety.integrity = block | warn | off`). An AST scan before grading rejects
  code that reaches into the evaluator, for example by inspecting frames, editing `sys.modules`,
  monkeypatching imported modules, using `ctypes`, or calling `exec`/`eval`. It is aimed at
  tampering only, so ordinary numpy and torch code passes.
- **Reviewer.** A reviewer reads the diff and the claims behind every new program before it enters
  the archive. Its prompt is fixed in code and is not part of the genome, so the system cannot
  weaken it.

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
| `ouroboros serve` | A web dashboard at http://127.0.0.1:8787 (or the free port it prints, if 8787 is taken) with Halt, Stop everything and Resume buttons. It listens on localhost only; writes need a per-process token, and requests with a foreign Host header are refused |
| `ouroboros status` | Prints the current state once |
| `ouroboros halt <experiment>` | Stops one agent at its next step |
| `ouroboros stop [reason]` / `resume` | Sets or clears the kill switch (`data_dir/STOP`); every agent checks it before each step |
| `ouroboros genomes`, `approve`, `reject`, `rollback` | Inspect the team's self-modifications and approve or undo them |
| `ouroboros best <task>` | Prints the best program found for a task |
| `ouroboros report` | Writes a static HTML report: progress charts, genome lineage, rounds, findings, alerts, spend |

`Ctrl-C` stops only the current process's agents, at their next step. Everything is logged:

- events, LLM calls and spend go to SQLite (`data_dir/ouroboros.db`);
- each agent's full trace goes to JSONL under `data_dir/runs/`, with secrets redacted;
- best programs, genomes and run artifacts are committed to a git repo in `data_dir`.

## Safety controls

Every control is a setting, so you choose the trade-off between capability and containment. The
defaults keep the system fully functional: package installs on, web research on, any domain, and
no automatic halts.

| Setting | Default | Notes |
|---|---|---|
| `sandbox.backend` | `auto` | Docker if available, otherwise the OS sandbox: seatbelt on macOS, bubblewrap on Linux |
| `sandbox.network` | `false` | Enforced. Docker runs with `--network none`; seatbelt and bubblewrap deny sockets |
| `sandbox.harden` | `true` | Docker runs as a non-root user with a read-only root filesystem, tmpfs `/tmp`, `--cap-drop ALL`, `no-new-privileges`, and pids, memory and CPU limits |
| `sandbox.env_passthrough` | `[]` | Environment variable names (never values) exposed in the sandbox, only when the network is on. Values are redacted from all output |
| `sandbox.read_paths` | `[]` | Host data mounted read-only |
| `sandbox.allow_package_install` / `allow_dockerfile` | `true` / `false` | Researchers can request pip packages or a whole Dockerfile (Docker backend) |
| `research.web` | `server` | `server` uses Anthropic's web search and fetch tools. `host` fetches from this process (GET only, public addresses only, allowlist re-checked on every redirect, optional Google search). `off` disables web access |
| `research.web_allowed_domains` | `[]` | Empty means any domain |
| `safety.integrity` | `block` | `block`, `warn` or `off` |
| `safety.watchdog` | `alert` | `alert`, `halt` or `off`. `halt` lets the watchdog stop agents |
| `safety.max_policy_denials`, `max_halts_before_stop`, `max_consecutive_tool_errors` | `0` | Opt-in automatic halts. `0` turns them off |
| `budget.max_total_usd` / `max_daily_usd` | `50` / `20` | Measured from the spend ledger. `0` means unlimited |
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
| `optimizer` | Minimise log suboptimality of a black-box optimizer within 150 gradient steps (ill-conditioned, Rosenbrock, noisy, logistic) | plain gradient descent |
| `sequence` | Minimise bits per symbol for online sequence prediction (Markov, periodic, switching sources) | adaptive unigram |

Each task has a reference improvement in `tests/reference/`. The tests check that the grader ranks
it above the seed, so every task is known to give the agents a real signal to climb.

## Writing your own task

A task is a directory with three files. Add it with `research.task_dirs = ["tasks"]`:

```
tasks/my_task/
  task.toml      # name, title, description, direction, entry, timeout_s, dev_seeds, score_bounds, ...
  seed.py        # the starting program (copied to the researcher's workspace as `entry`)
  evaluate.py    # the scoring code; never shown to agents
```

```python
# evaluate.py
from ouro_eval import run          # written next to your evaluator at grading time

def prepare(seed):                 # build everything from the seed, before the solution is imported
    ...
    return data

def evaluate(solution, data):      # solution is the imported program module
    ...
    return score, {"extra_metric": 1.23}

if __name__ == "__main__":
    run(prepare, evaluate)
```

Any other files in the task directory, such as data or helpers, are copied next to the evaluator at
grading time.

## Models and providers

- **Default:** `claude-opus-5-5` with adaptive thinking, streaming, prompt caching, per-role effort,
  and server-side web tools.
- **Per role:** each role can use a different model, for example
  `[llm.roles] researcher = { model = "claude-sonnet-5-5" }`.
- **`provider = "claude-cli"`:** runs every call through the `claude` command and its login, so a
  claude.ai subscription works with no API key. Each call is a separate `claude -p` process with no
  built-in tools, no settings files (so none of your hooks, CLAUDE.md or plugins), no MCP servers
  and no saved session; any `ANTHROPIC_API_KEY` in the environment is removed so the login is
  used. With `web = "server"` the CLI gets only WebSearch and WebFetch (WebFetch limited to
  `web_allowed_domains` when set). Subscription calls count as $0 against budgets
  (`cli_count_cost = true` charges the CLI's own estimate instead), so use `max_rounds` and the
  dashboard's stop button to bound a run. `cli_max_concurrent` (default 2) caps how many CLI
  processes run at once. Each process takes a few hundred MB, so keep it low on small machines.
  Calls are slower than the API (the CLI starts fresh each time), and usage counts toward your
  plan's limits.
- **`provider = "openai"`:** works with OpenAI and with any OpenAI-compatible server, such as
  Ollama or vLLM, through `base_url`.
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
  grader.py         external grader; ouro_eval.py is its protocol; integrity.py is the tamper scan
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
watch it with `ouroboros monitor` or `ouroboros serve`, and review what it promotes.
