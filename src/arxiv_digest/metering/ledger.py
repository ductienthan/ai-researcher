"""token_usage table writer + spend queries.

Every model call -- local or paid, success or failure, a mid-loop tool-
orchestration turn or a final synthesis call -- writes exactly one row via
`record_usage`. This is the only source of truth BudgetGuard (budget.py) is
allowed to trust: never a running in-memory counter, since a crashed and
resumed run must see the same spend-so-far a fresh process would.

Local model calls (provider='local') always cost $0 by construction --
`record_usage` skips the rates.yaml lookup entirely for them, so a missing
rate entry for the Ollama model can never raise mid-run. Still record their
token counts (Ollama's prompt_eval_count/eval_count), because
avg_tool_calls_per_paper and similar loop-health diagnostics need them.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_digest.metering.rates import compute_cost_usd
from arxiv_digest.models import TokenUsage


def record_usage(
    session: Session,
    *,
    run_id: str,
    stage: str,
    provider: str,
    model: str,
    paper_id: int | None = None,
    request_id: str | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    cache_ttl: str | None = None,
    is_batch: bool = False,
    latency_ms: int | None = None,
    status: str = "ok",
) -> TokenUsage:
    if provider == "local":
        cost_usd = 0.0
    else:
        cost_usd = compute_cost_usd(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_input_tokens=cache_creation_input_tokens,
            cache_read_input_tokens=cache_read_input_tokens,
            cache_ttl=cache_ttl,
            is_batch=is_batch,
        )

    row = TokenUsage(
        run_id=run_id,
        paper_id=paper_id,
        stage=stage,
        provider=provider,
        model=model,
        request_id=request_id,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_creation_input_tokens=cache_creation_input_tokens,
        cache_read_input_tokens=cache_read_input_tokens,
        cache_ttl=cache_ttl,
        is_batch=is_batch,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        status=status,
    )
    session.add(row)
    session.flush()
    return row


def spend_since(session: Session, *, since: datetime) -> float:
    """Total cost_usd across all providers/stages/papers since `since`
    (typically now - 24h for the daily budget check). Includes failed
    calls -- a failed call that still burned tokens still cost money."""
    total = session.scalar(
        select(func.coalesce(func.sum(TokenUsage.cost_usd), 0.0)).where(TokenUsage.created_at >= since)
    )
    return float(total or 0.0)


def spend_on_paper(session: Session, *, paper_id: int) -> float:
    """Total cost_usd for one paper across every stage/run that has ever
    touched it -- what the per-paper ceiling checks against. Not scoped to
    `since`, so a paper re-analyzed after a v2 arXiv revision correctly
    accumulates against the same ceiling rather than resetting it."""
    total = session.scalar(
        select(func.coalesce(func.sum(TokenUsage.cost_usd), 0.0)).where(TokenUsage.paper_id == paper_id)
    )
    return float(total or 0.0)
