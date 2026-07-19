"""Stage 5 — Local pass: superseded by the scout agent.

Per docs/adr/0001-agentic-pipeline.md, this stage is no longer a fixed
two-call prompt (Call A triage / Call B compression). It's implemented as
a bounded, tool-using agent instead — see arxiv_digest.agents.scout
(`run_scout`). This module is kept only as a pointer so anyone following
the original PROJECT_PLAN.md phase numbering lands somewhere useful; the
CLI wires `python -m arxiv_digest.pipeline scout` to agents.scout.run_scout
directly, not to anything in this file.
"""

from arxiv_digest.agents.scout import run_scout  # noqa: F401 -- re-exported for discoverability
