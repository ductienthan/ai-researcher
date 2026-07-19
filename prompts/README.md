# Prompts

Store versioned prompt templates here (not inline in Python), so prompt
growth is visible in diffs and can be asserted against in CI (design doc
§6.2 — prompt bloat should fail a PR, not surprise you on the invoice).

Planned files:
- `triage.md` — Local Gemma 4 Call A (structured JSON triage).
- `compression.md` — Local Gemma 4 Call B (core-content doc).
- `deep_dive_system.md` — Claude deep-dive system prompt + rubric (marked
  for prompt caching, ephemeral 1h TTL).
- `deep_dive_examples.md` — few-shot examples for the deep-dive prompt.
