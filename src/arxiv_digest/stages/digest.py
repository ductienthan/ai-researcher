"""Stage 7 — Digest: render + deliver.

Phase 7 TODO:
- Render markdown digest from deep_analyzed + local_only papers.
- Run health footer (see design doc §8.4 for exact format): counts per stage,
  local vs. Claude token totals, cost, cache hit ratio, error summary.
- Serve via FastAPI GET /digest/{date}.
- Optional: email or Slack webhook delivery.
"""
