"""Budget-aware router -- deterministic, NOT an LLM call.

Runs between the scout and the analyst. This is a *different* top-N cut
than Phase 3's prefilter: prefilter (stages/prefilter.py) cuts on
relevance/bandwidth before any LLM has touched the paper, gating what
Acquire even downloads. This router cuts on dollars, after the scout has
already produced a free judgment for every prefiltered paper -- merging
what the original design had as two separate things (the router's own
allocation logic and the Phase 5 budget guard's pre-flight check) into one
pass:

1. Papers the scout marked NOT deep_dive_worthy go straight to
   'local_only' (they'll still appear in the digest via the scout's
   condensed_doc, just without a paid deep dive).
2. The rest are ranked by `priority_score` (the scout's own judgment of
   investigation payoff -- a free signal it already produced, with
   Phase 11's watch boost folded in additively) with `prefilter_score` as
   a tiebreaker (Phase 3's embedding similarity, also free).
3. Walk the ranked list spending a fixed per-paper cost estimate against
   `daily_budget_usd`; the moment the running total would exceed budget,
   every remaining paper gets 'deferred_budget' instead of 'routed_for_deep_dive'.

This is deliberately arithmetic, not agentic. Spending a Haiku call just to
decide *whether* to spend more Claude calls would eat the $1-2/month
target on accounting overhead alone -- see docs/adr/0001 §2. If this
allocator turns out to leave budget on the table most days (scores
clustering too tightly to rank meaningfully), the ADR's suggested fix is a
cheap Haiku tie-breaker only among papers within a narrow score band, not
a general-purpose ranking agent.

`ESTIMATED_COST_PER_DEEP_DIVE_USD` is a rough constant, not a live
`count_tokens` call -- that precision belongs to the analyst, per-turn,
once a paper is actually selected (agents/analyst.py). The running
reservation here is an in-memory total for this one allocation pass, not a
ledger write: it isn't a real API call, so it shouldn't pollute
`token_usage`, which is supposed to be nothing but a record of actual
spend (metering/ledger.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.logging_config import get_logger
from arxiv_digest.metering.budget import BudgetGuard
from arxiv_digest.models import LocalAnalysis, Paper

ESTIMATED_COST_PER_DEEP_DIVE_USD = 0.01


@dataclass
class RouterResult:
    run_id: str
    selected: int = 0
    deferred_budget: int = 0
    local_only: int = 0


def run_router(
    session_factory: sessionmaker[Session],
    daily_budget_usd: float,
    per_paper_ceiling_usd: float,
    estimated_cost_per_paper_usd: float = ESTIMATED_COST_PER_DEEP_DIVE_USD,
) -> RouterResult:
    run_id = str(uuid4())
    log = get_logger(stage="router", run_id=run_id)
    result = RouterResult(run_id=run_id)

    session = session_factory()
    try:
        guard = BudgetGuard(
            session, daily_budget_usd=daily_budget_usd, per_paper_ceiling_usd=per_paper_ceiling_usd
        )
        already_spent_today = guard.spent_today()

        rows = session.execute(
            select(Paper, LocalAnalysis)
            .join(LocalAnalysis, LocalAnalysis.paper_id == Paper.id)
            .where(Paper.status == "locally_analyzed")
        ).all()

        worthy: list[tuple[Paper, LocalAnalysis]] = []
        for paper, local in rows:
            if not local.deep_dive_worthy:
                paper.status = "local_only"
                result.local_only += 1
                continue
            worthy.append((paper, local))

        worthy.sort(
            key=lambda pair: (pair[1].priority_score + pair[0].watch_boost, pair[0].prefilter_score or 0.0),
            reverse=True,
        )

        reserved = 0.0
        for paper, local in worthy:
            if already_spent_today + reserved + estimated_cost_per_paper_usd > daily_budget_usd:
                paper.status = "deferred_budget"
                result.deferred_budget += 1
                log.info(
                    "router.paper.deferred_budget",
                    arxiv_id=paper.arxiv_id,
                    priority_score=local.priority_score,
                )
                continue
            paper.status = "routed_for_deep_dive"
            reserved += estimated_cost_per_paper_usd
            result.selected += 1
            log.info(
                "router.paper.selected",
                arxiv_id=paper.arxiv_id,
                priority_score=local.priority_score,
                running_reserved_usd=round(reserved, 4),
            )

        session.commit()
    finally:
        session.close()

    log.info(
        "router.complete",
        selected=result.selected,
        deferred_budget=result.deferred_budget,
        local_only=result.local_only,
        already_spent_today_usd=round(already_spent_today, 4),
    )
    return result
