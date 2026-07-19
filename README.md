# arXiv Daily AI Research Digest

A self-hosted pipeline that discovers new arXiv submissions daily, filters them
locally for relevance, and produces a deep-dive digest using the Claude API —
only for the papers that survive the free local filter.

The two LLM-touching stages (triage/compression and deep-dive) are bounded,
tool-using agents rather than fixed prompts — see
[`docs/adr/0001-agentic-pipeline.md`](./docs/adr/0001-agentic-pipeline.md).
There's also an on-demand `ask` CLI command for querying the digest DB
outside the nightly run.

See [`PROJECT_PLAN.md`](./PROJECT_PLAN.md) for the phased build plan and the
original architecture design doc for full detail (discovery, extraction,
local/paid routing, token accounting, error handling, data model).

## Status

Pre-implementation. See `PROJECT_PLAN.md` Phase 0 for prerequisites.

## Quickstart (once implemented)

```bash
cp .env.example .env          # fill in ANTHROPIC_API_KEY, DB settings
docker compose up -d          # postgres (+ pgvector)
ollama pull gemma4:12b
uv sync                       # or: pip install -e .
python -m arxiv_digest.pipeline discover
python -m arxiv_digest.pipeline acquire
python -m arxiv_digest.pipeline extract
python -m arxiv_digest.pipeline scout      # agentic, free
python -m arxiv_digest.pipeline route      # deterministic budget allocator
python -m arxiv_digest.pipeline analyze    # agentic, paid
python -m arxiv_digest.pipeline ask "what got flagged yesterday?"
```

## Repo layout

```
src/arxiv_digest/
├── config.py
├── models.py                # SQLAlchemy
├── stages/                  # deterministic ETL — discover/acquire/extract/prefilter
│   ├── discover.py          # OAI-PMH
│   ├── prefilter.py         # embeddings
│   ├── acquire.py           # throttled fetcher
│   ├── extract/
│   │   ├── latex.py         # source path
│   │   ├── equations.py     # env capture + placeholders
│   │   └── vision.py        # PDF fallback
│   └── digest.py
├── agents/                  # agentic stages — see docs/adr/0001
│   ├── tools.py              # shared read-only DB tool library
│   ├── loop.py                # bounded tool-call loop runner
│   ├── scout.py                # triage + compression (Ollama, free)
│   ├── router.py                # budget allocator (deterministic, not an LLM call)
│   ├── analyst.py                # deep dive (Haiku gather + batched Sonnet synthesis)
│   └── ask.py                     # on-demand CLI Q&A agent
├── metering/
│   ├── ledger.py             # token_usage writes
│   ├── rates.py               # rates.yaml loader
│   └── budget.py              # guard, checked per agent turn
├── errors.py                 # taxonomy + retry decorators
├── pipeline.py                # orchestration + CLI
└── api.py
docs/adr/0001-agentic-pipeline.md   # why the agentic split looks the way it does
```
