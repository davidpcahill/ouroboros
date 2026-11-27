"""Configuration: a TOML file validated by pydantic. Secrets never live here.

Every capability is a switch. Safety measures are defaults that can be turned off;
none of them removes a capability.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Effort = Literal["low", "medium", "high", "xhigh", "max"]
ROLES = ("lead", "researcher", "reviewer", "synthesizer", "improver")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RoleModel(_Strict):
    """Per-role override, e.g. a different model for workers."""

    provider: Literal["anthropic", "claude-cli", "openai", "mock"] | None = None
    model: str | None = None


class LLMConfig(_Strict):
    provider: Literal["anthropic", "claude-cli", "openai", "mock"] = "anthropic"
    model: str = "claude-opus-5-5"
    max_tokens: int = Field(32000, ge=1024, le=128000)
    # "adaptive" sends thinking={"type": "adaptive"}; "omit" leaves the parameter out
    # (use "omit" for models that predate adaptive thinking).
    thinking: Literal["adaptive", "omit"] = "adaptive"
    # Anthropic server-side refusal fallback (fallbacks="default").
    refusal_fallback: bool = True
    # OpenAI-compatible endpoints (OpenAI, vLLM, Ollama, LM Studio ...).
    base_url: str | None = None
    api_key_env: str | None = None
    # Price overrides in USD per million tokens, for models the pricing table lacks.
    price_in: float | None = None
    price_out: float | None = None
    timeout_s: float = 900.0
    max_retries: int = 4
    # provider = "claude-cli": run calls through the `claude` command and its login
    # (e.g. a claude.ai subscription), so no API key is needed.
    cli_path: str = "claude"
    # Each CLI call is a separate process (a few hundred MB), so cap how many run at once.
    cli_max_concurrent: int = Field(2, ge=1, le=16)
    # A subscription is not billed per token, so CLI calls count as $0 against budgets.
    # True charges the CLI's own cost estimate instead.
    cli_count_cost: bool = False
    roles: dict[str, RoleModel] = Field(default_factory=dict)

    @field_validator("roles")
    @classmethod
    def _known_roles(cls, v: dict[str, RoleModel]) -> dict[str, RoleModel]:
        unknown = set(v) - set(ROLES)
        if unknown:
            raise ValueError(f"unknown roles {sorted(unknown)}; expected {ROLES}")
        return v


class SandboxConfig(_Strict):
    # auto: docker if the daemon answers, else the local OS sandbox (seatbelt/bubblewrap).
    backend: Literal["auto", "docker", "local"] = "auto"
    image: str = "python:3.12-slim"
    memory: str = "1g"
    cpus: float = Field(1.0, gt=0)
    pids_limit: int = Field(512, ge=16)
    tmpfs_size: str = "512m"
    # Real switch: false means no network inside the sandbox.
    network: bool = False
    gpus: str | None = None  # e.g. "all"
    # Env vars available inside the sandbox when network is on (replaces access.txt).
    # Models are told the names, never the values.
    env_passthrough: list[str] = Field(default_factory=list)
    # Extra host paths (datasets, model weights) readable inside the sandbox.
    read_paths: list[Path] = Field(default_factory=list)
    timeout_s: int = Field(300, ge=1, le=86400)
    max_output_chars: int = Field(12000, ge=1000)
    # Docker hardening: non-root user, read-only root fs, no capabilities, pids limit.
    harden: bool = True
    # Docker container runtime (docker run --runtime), e.g. "runsc" for gVisor, which puts a
    # user-space kernel between sandboxed code and the host's. None uses Docker's default (runc).
    runtime: str | None = None
    # Local backend on hosts without an OS sandbox (no isolation at all).
    allow_unsafe_local: bool = False
    # Researchers may ask for pip packages (docker backend; network only during build).
    allow_package_install: bool = True
    # Researchers may supply a whole Dockerfile (the original "dockerfile" action).
    allow_dockerfile: bool = False
    max_packages: int = Field(30, ge=1, le=500)


class ResearchConfig(_Strict):
    # Hard caps; a genome can ask for less, never more.
    max_turns: int = Field(40, ge=3, le=1000)
    max_usd_per_experiment: float = Field(3.0, ge=0)  # 0 = unlimited
    max_wall_s: int = Field(3600, ge=30)
    tasks: list[str] = Field(default_factory=list)  # empty = every discovered task
    task_dirs: list[Path] = Field(default_factory=list)
    holdout_seeds: int = Field(5, ge=1, le=100)
    # Web research for agents:
    #   server - Anthropic server-side web_search / web_fetch (falls back to host on other providers)
    #   host   - this process fetches pages (GET only) and runs Google Custom Search if keyed
    #   off    - none
    web: Literal["off", "server", "host"] = "server"
    # Empty = any domain. Otherwise the allowlist applies to search, fetch and redirects.
    web_allowed_domains: list[str] = Field(default_factory=list)
    web_max_uses: int = Field(8, ge=1, le=100)
    # Fetches this process makes (web = "host", or "server" on a provider without server web
    # tools). Anthropic's server tools and the claude CLI's web tools are outside our control.
    # Proxies: "none" connects directly so every connection is address-checked; "env" uses
    # the environment's (or the OS's) proxy settings, for networks that require a proxy.
    # Through a proxy the connection checks see only the proxy; the allowlist, probing and
    # DNS checks still run on every hop.
    web_proxy: Literal["none", "env"] = "none"
    # A 401, 403 or 407 closes that host ("host") or that exact URL ("url") for the rest of
    # the researcher session; later fetches there are refused as policy denials. "off" = never.
    web_on_denied: Literal["host", "url", "off"] = "host"
    # Fetches to one host from this process start at least this many seconds apart. 0 = off.
    web_min_interval_s: float = Field(1.0, ge=0)
    google_api_key_env: str = "GOOGLE_API_KEY"
    google_cse_id: str | None = None

    @field_validator("web", mode="before")
    @classmethod
    def _web_bool(cls, v: object) -> object:
        if v is True:
            return "server"
        if v is False:
            return "off"
        return v


class SwarmConfig(_Strict):
    max_workers: int = Field(4, ge=1, le=64)  # cap on genome.workers
    max_parallel: int = Field(2, ge=1, le=64)  # threads running at once
    reviewer: bool = True
    synthesizer: bool = True


class EvolutionConfig(_Strict):
    enabled: bool = True
    benchmark_tasks: list[str] = Field(default_factory=list)  # empty = research tasks
    mode: Literal["swarm", "single"] = "swarm"
    eval_turns: int = Field(12, ge=3)
    eval_workers: int = Field(2, ge=1)
    eval_repeats: int = Field(1, ge=1, le=10)
    # Benchmark the parent again next to every child, so its fitness (the mean over all its
    # samples) regresses toward its true value instead of keeping the lucky sample that won.
    # Each generation then costs two benchmarks; false benchmarks a genome only until it has one.
    rebenchmark_parent: bool = True
    min_improvement: float = Field(0.02, ge=0)
    require_approval: bool = False
    rounds_between_generations: int = Field(3, ge=1)


class SafetyConfig(_Strict):
    # Evaluator-tampering checks on submitted programs: block | warn | off.
    integrity: Literal["block", "warn", "off"] = "block"
    # Live watchdog over the event stream. "alert" flags problems in the monitor and log;
    # "halt" also stops the offending agent automatically. Halting is human-only by default.
    watchdog: Literal["alert", "halt", "off"] = "alert"
    # Opt-in automatic stops (0 = never; a human stops the system with `ouroboros stop`).
    max_policy_denials: int = Field(0, ge=0)  # halt an agent after this many denials
    max_halts_before_stop: int = Field(0, ge=0)  # trip the kill switch after this many halts
    max_consecutive_tool_errors: int = Field(0, ge=0)  # end a session stuck on errors
    # Watchdog thresholds (alerts).
    alert_denials: int = Field(2, ge=1)
    alert_usd_per_round: float = Field(10.0, gt=0)


class BudgetConfig(_Strict):
    max_total_usd: float = Field(50.0, ge=0)  # 0 = unlimited
    max_daily_usd: float = Field(20.0, ge=0)  # 0 = unlimited


class LoopConfig(_Strict):
    interval_minutes: float = Field(0.0, ge=0)
    max_rounds: int | None = Field(None, ge=1)


class Config(_Strict):
    data_dir: Path = Path("ouroboros-data")
    git: bool = True
    llm: LLMConfig = Field(default_factory=LLMConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    swarm: SwarmConfig = Field(default_factory=SwarmConfig)
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    loop: LoopConfig = Field(default_factory=LoopConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        """Load from TOML. Relative paths resolve against the file's directory."""
        if path is None:
            default = Path("ouroboros.toml")
            if not default.exists():
                return cls()
            path = default
        path = Path(path)
        with path.open("rb") as fh:
            raw = tomllib.load(fh)
        cfg = cls.model_validate(raw)
        base = path.resolve().parent
        cfg.resolve_paths(base)
        return cfg

    def resolve_paths(self, base: Path) -> None:
        if not self.data_dir.is_absolute():
            self.data_dir = base / self.data_dir
        self.research.task_dirs = [p if p.is_absolute() else base / p for p in self.research.task_dirs]
        self.sandbox.read_paths = [p if p.is_absolute() else base / p for p in self.sandbox.read_paths]


EXAMPLE_TOML = """\
# Ouroboros configuration. Secrets come from the environment, never from this file:
#   ANTHROPIC_API_KEY (or `ant auth login`); OPENAI_API_KEY for the openai provider.
#   provider = "claude-cli" needs no key: it uses the `claude` command's login.

data_dir = "ouroboros-data"
git = true                      # commit run artifacts and genomes to a git repo in data_dir

[llm]
provider = "anthropic"          # anthropic | claude-cli (your `claude` login) | openai | mock
model = "claude-opus-5-5"
# max_tokens = 32000            # default; provider = "openai" sends it only when set, else the server's limit applies
thinking = "adaptive"
refusal_fallback = true
# Per-role models (lead, researcher, reviewer, synthesizer, improver), e.g.:
# roles.researcher = { model = "claude-sonnet-5-5" }
# Local / OpenAI-compatible: provider = "openai", base_url = "http://localhost:11434/v1"
# Claude subscription: provider = "claude-cli" (after `claude auth login`)
cli_path = "claude"             # claude-cli: the `claude` executable
cli_max_concurrent = 2          # claude-cli: CLI processes at once (each uses a few hundred MB)
cli_count_cost = false          # claude-cli: false counts subscription calls as $0 against budgets
# Prices (USD per million tokens) for models without a built-in price, such as OpenAI or local
# models. Without them those calls count as $0, so the USD budgets cannot limit them (you get a
# warning). Use 0 for a free local endpoint.
# price_in = 0.0
# price_out = 0.0

[sandbox]
backend = "auto"                # auto | docker | local
image = "python:3.12-slim"      # sandbox/Dockerfile builds a numpy/scipy/sklearn/torch image
memory = "1g"
cpus = 1.0
network = false                 # true gives sandboxed code network access
timeout_s = 300
# gpus = "all"
# env_passthrough = ["HF_TOKEN"] # available in the sandbox when network = true
# read_paths = ["datasets"]     # host paths readable inside the sandbox
harden = true                   # non-root, read-only root fs, no capabilities
# runtime = "runsc"             # Docker runtime, e.g. gVisor's runsc (default: Docker's runc)
allow_package_install = true    # researchers may request pip packages (docker)
allow_dockerfile = false        # researchers may supply a full Dockerfile (docker)

[research]
max_turns = 40                  # cap per researcher session
max_usd_per_experiment = 3.0    # 0 = unlimited
max_wall_s = 3600               # wall-clock cap per researcher session
holdout_seeds = 5
tasks = []                      # empty = all discovered tasks
task_dirs = []                  # extra task directories, e.g. ["tasks"]
web = "server"                  # server (Anthropic web tools) | host (this process fetches) | off
web_allowed_domains = []        # empty = any domain
# Fetches made by this process (web = "host", or "server" on providers without server web tools):
web_proxy = "none"              # none (direct, every connection address-checked) | env (use proxy settings)
web_on_denied = "host"          # host | url | off: a 401/403/407 closes that host (or URL) for the session
web_min_interval_s = 1.0        # seconds between fetches to one host; 0 = no spacing
# google_cse_id = "..."         # host mode search; key read from $GOOGLE_API_KEY

[swarm]
max_workers = 4
max_parallel = 2
reviewer = true
synthesizer = true

[evolution]
enabled = true
benchmark_tasks = []            # tasks a genome is benchmarked on; empty = research tasks
mode = "swarm"                  # swarm | single
eval_turns = 12
eval_workers = 2
eval_repeats = 1                # more repeats = less noisy promotion decisions
rebenchmark_parent = true       # benchmark the parent again each generation (fitness = mean of its samples)
min_improvement = 0.02
require_approval = false        # true = promotions wait for `ouroboros approve`
rounds_between_generations = 3

[safety]
integrity = "block"             # block | warn | off  (evaluator-tampering checks)
watchdog = "alert"              # alert | halt | off  (halting is human-only by default)
max_policy_denials = 0          # opt-in: auto-halt an agent after N denials
max_halts_before_stop = 0       # opt-in: auto-trip the kill switch after N halts
max_consecutive_tool_errors = 0 # opt-in: end a session after N tool errors in a row
alert_denials = 2
alert_usd_per_round = 10.0

[budget]
max_total_usd = 50.0            # 0 = unlimited
max_daily_usd = 20.0            # 0 = unlimited

[loop]
interval_minutes = 0
# max_rounds = 20
"""
