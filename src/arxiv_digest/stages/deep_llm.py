"""Stage 6 — Claude deep dive: superseded by the analyst agent.

Per docs/adr/0001-agentic-pipeline.md, this is no longer a single fixed
prompt against a pre-built condensed doc. It's a bounded Haiku evidence-
gathering loop followed by one batched Sonnet synthesis call — see
arxiv_digest.agents.analyst (`run_analyst`). The CLI wires
`python -m arxiv_digest.pipeline analyze` to agents.analyst.run_analyst
directly. This module is kept only as a pointer for anyone following the
original PROJECT_PLAN.md phase numbering.
"""

from arxiv_digest.agents.analyst import run_analyst  # noqa: F401 -- re-exported for discoverability
