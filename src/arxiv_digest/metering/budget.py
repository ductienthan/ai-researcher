"""Budget guard.

In the original one-shot design this was checked once per paper, before
the single Claude call. Agentic loops need it checked once per PAID TURN
instead (docs/adr/0001 §3) -- a Haiku evidence-gathering loop that keeps
calling tools must not be able to run three turns and only then discover
turn one already blew the ceiling.

- DAILY_BUDGET_USD (default 0.50), PER_PAPER_CEILING_USD (default 0.05),
  both from Settings (config.py), not hardcoded here.
- Use POST /v1/messages/count_tokens (free) to project cost before every
  paid call; agents/loop.py calls `BudgetGuard.check()` with that estimate
  before each turn, not just once before the loop starts.
- On BudgetExceededError the caller must degrade gracefully: mark the
  paper 'deferred_budget' and fall back to the scout's local-only summary
  for the digest. The digest must never fail because of cost.
- Raises rather than returning False so a forgotten check can't silently
  let a call through.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from arxiv_digest.metering.ledger import spend_on_paper, spend_since


class BudgetExceededError(Exception):
    """A projected call would push spend past the daily or per-paper
    ceiling. Callers must catch this and degrade (local-only summary /
    'deferred_budget' status) rather than let the exception kill the run."""


@dataclass
class BudgetGuard:
    session: Session
    daily_budget_usd: float = 0.50
    per_paper_ceiling_usd: float = 0.05

    def spent_today(self) -> float:
        since = datetime.now(timezone.utc) - timedelta(hours=24)
        return spend_since(self.session, since=since)

    def spent_on_paper(self, paper_id: int) -> float:
        return spend_on_paper(self.session, paper_id=paper_id)

    def check(self, *, projected_cost_usd: float, paper_id: int | None = None) -> None:
        """Call before every paid turn -- including mid-loop turns inside
        the analyst's evidence-gathering loop, not just once before the
        whole loop starts."""
        spent_today = self.spent_today()
        if spent_today + projected_cost_usd > self.daily_budget_usd:
            raise BudgetExceededError(
                f"projected +${projected_cost_usd:.4f} would push today's spend to "
                f"${spent_today + projected_cost_usd:.4f}, over daily budget "
                f"${self.daily_budget_usd:.2f}"
            )
        if paper_id is not None:
            spent_on_paper = self.spent_on_paper(paper_id)
            if spent_on_paper + projected_cost_usd > self.per_paper_ceiling_usd:
                raise BudgetExceededError(
                    f"paper {paper_id}: projected +${projected_cost_usd:.4f} would push its "
                    f"spend to ${spent_on_paper + projected_cost_usd:.4f}, over per-paper "
                    f"ceiling ${self.per_paper_ceiling_usd:.2f}"
                )

    def remaining_today(self) -> float:
        return max(0.0, self.daily_budget_usd - self.spent_today())
