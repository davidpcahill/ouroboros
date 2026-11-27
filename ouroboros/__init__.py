"""Ouroboros: a self-improving, multi-agent AI research system.

Three nested loops:

* inner  - a research agent edits a program and measures it against a task evaluator;
* middle - a swarm (lead, parallel researchers, reviewer, synthesizer) pushes an
           archive of programs forward, round after round;
* outer  - a meta-agent rewrites the swarm's own genome (role prompts, strategy,
           budgets) and keeps a change only if an external, hidden-seed grader says
           the team got better.

The grader, the sandbox, the reviewer and every budget sit outside the part the
system is allowed to change.
"""

__version__ = "2.0.0"
