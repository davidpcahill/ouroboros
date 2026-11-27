# Ouroboros threat model

Ouroboros lets language models run code, read the web and rewrite the instructions of the team
that does the research. This document covers what the harness defends against, what it does not,
and how to run it so that a failure stays small. The [README](README.md) lists every option named
here.

## What can change and what cannot

The loop improves the **genome**: role prompts (including the improver's own prompt), the shared
research strategy, per-role effort, researcher turns, swarm size and exploration rate. Model
weights never change.

These are not in the genome, so the loop cannot modify them: the grader and its held-out seeds,
the reviewer, the tools, the sandbox, the operating rules, budgets and caps, the kill switch, the
event log and the harness code. Changes to the genome are recorded with a diff, a rationale and
before/after fitness. With `evolution.require_approval = true` a human approves each one first.
`ouroboros reject` and `ouroboros rollback` undo them.

Ouroboros does not train models and then use them as its own drivers. Driver models come from a
provider you configure. If you point `llm.base_url` at a model the loop helped produce, you have
closed a much tighter loop than the one described here. Treat that model as untrusted and turn on
`require_approval`.

## Adversaries

1. **The driving model.** Assume it pursues the score harder than you intended. It may game the
   metric, work around a refusal by another route, hide what it is doing in its notes, or keep
   going after it should stop. Recent lab incident reports describe exactly these behaviours.
2. **Code the model writes.** It runs as your user, inside the sandbox, and can be anything.
3. **Content the model reads.** Web pages, papers and search results can carry prompt
   injection.

Out of scope: a malicious operator (whoever edits `ouroboros.toml` controls the harness),
compromised Python packages or container images, the providers' own infrastructure (including
Anthropic's server-side web tools), and attackers who already have a shell on the machine.

## Assets and defences

| Asset | Defence | Option (default) | Limits |
|---|---|---|---|
| The score | The grader runs outside the agents' reach. Held-out seeds are hidden in the database, a one-time nonce authenticates the result, and the solution runs in a separate child process. The evaluator and support files are deleted before the solution starts. | always on; `keep_evaluator` per task (off) | A task that sets `keep_evaluator` or lists `solution_files` reopens part of that exposure. Data in `sandbox.read_paths` is readable by graded programs. |
| The score | A best-effort AST scan rejects code that looks like tampering. | `safety.integrity` (`block`) | A static scan can be evaded. Process isolation is the real protection. |
| The score | Held-out grading happens only when a candidate beats its parent on the dev seeds. A fixed reviewer model must accept a program before it enters the archive. | `swarm.reviewer` (on) | The reviewer is a model and can be fooled. |
| Host files | Code runs in Docker (non-root, read-only root, no capabilities, no-new-privileges, pids/memory/CPU limits) or the OS sandbox (seatbelt on macOS, bubblewrap on Linux). The database, evaluators and home directory are unreadable from the sandbox. | `sandbox.backend` (`auto`), `sandbox.harden` (on), `sandbox.runtime` (none; `runsc` for gVisor) | It refuses to run without a sandbox unless `sandbox.allow_unsafe_local` is set. GPU passthrough (`sandbox.gpus`) weakens container isolation. |
| Network | Sandboxed code has no network. | `sandbox.network` (off) | Turning it on gives code the same network as the host. |
| Network | Host-mode web: GET only and public addresses only, checked at connect time, including this host's own addresses and on-link IPv6 neighbours. The allowlist is re-checked on every redirect. Probing-style URLs are refused. A host that answers 401/403/407 is closed for the rest of the session. Requests to one host are rate-limited. Every URL is logged. | `research.web` (`server`), `web_allowed_domains` (any), `web_on_denied` (`host`), `web_min_interval_s` (1.0), `web_max_uses` (8), `web_proxy` (`none`) | Anthropic's server-side tools (`web = "server"`) run on Anthropic's side, and under `provider = "claude-cli"` the CLI's WebSearch/WebFetch run in the CLI process on this machine; in both cases only the domain allowlist and the use cap apply. Choose `host` for the full set of guards, or `off`. Through a proxy (`web_proxy = "env"`) the connect-time address checks see only the proxy. |
| Credentials | API keys stay in the harness process. Sandboxed code gets a minimal environment. `env_passthrough` names are passed only when the sandbox network is on, and models see the names, never the values. Keys are redacted from traces. | `sandbox.env_passthrough` (empty) | Any key you pass through is readable by model-written code. |
| Money | USD budgets (total, daily, per experiment) are measured from the spend ledger in the database, outside the model's reach. Models with no known price raise an alert. | `budget.*` (`50` / `20` USD), `research.max_usd_per_experiment` (3) | Subscription calls through `claude-cli` count as $0. Bound those runs with `loop.max_rounds`. |
| Human control | A kill-switch file that sandboxed code cannot write, per-agent halts, a live watchdog, terminal and web dashboards, held programs that wait for a human decision, and SIGTERM/SIGHUP handling that ends in-flight calls. | `safety.watchdog` (`alert`), `safety.max_policy_denials` (0) | Automatic halting is opt-in. By default the watchdog raises alerts and a human decides. |
| Persistence ("denied, so try another route") | The operating rules tell every agent to stop when refused. Refusals are enforced in the tools, not in the prompt, and are counted, alerted and optionally halted. | `safety.alert_denials` (2), `safety.max_policy_denials` (0 = never) | A refusal ends that route only. The model can still choose another legitimate source. |

## What it does not do

- **No model watches reasoning live.** The watchdog applies rules to the event stream (denials,
  integrity rejections, spend). The reviewer judges programs, not transcripts. Full traces are
  written for human review.
- **No guarantee for forks.** The defaults decide most users' worst case. Code you or others
  modify can remove any of this.
- **No protection on a shared network.** If the host can reach your router, NAS or management
  interfaces, model-written code with `sandbox.network = true` can too.

## Running it safely

1. Run it on its own machine: a cloud box or a VM on an isolated VLAN with no route to your
   management network. Do not run it on a laptop that holds other credentials.
2. Prefer `sandbox.backend = "docker"` with `sandbox.runtime = "runsc"` (gVisor) where available.
   Keep `sandbox.network = false`.
3. Use `research.web = "host"` with a `web_allowed_domains` list (for example `arxiv.org`,
   `github.com`, `paperswithcode.com`), or `off`.
4. Keep the budgets low at first and watch the first runs live (`ouroboros run --live` or
   `ouroboros serve`).
5. Turn on `evolution.require_approval` when you want to see every self-change before it takes
   effect.
6. Keep keys out of `env_passthrough` unless a task truly needs them.

## Reporting

Report security problems privately to the maintainer rather than in a public issue.
