"""Agentic stages -- see docs/adr/0001-agentic-pipeline.md for the design.

- tools.py    shared read-only DB tool library (scout, analyst, ask)
- loop.py     generic bounded tool-call loop runner + AgentTrace/TokenUsage logging
- scout.py    Phase 4 replacement for local_llm.py -- free, Ollama/Gemma
- router.py   Phase 5 budget allocator -- deterministic, not an LLM call
- analyst.py  Phase 5 replacement for deep_llm.py -- paid, Haiku loop + batched Sonnet synthesis
- ask.py      CLI `ask` subcommand -- on-demand Q&A agent over the DB
"""
