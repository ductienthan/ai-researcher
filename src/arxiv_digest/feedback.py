"""Personalization feedback loop (Phase 14) -- elevates Phase 8's
"thumbs-up feedback loop" stub into the mechanism that eventually replaces
the hand-written interest profile (stages/prefilter.py's INTEREST_PROFILE)
once enough signal accumulates (see stages/prefilter.py's
`compute_centroid`). v1 capture is CLI-only (`feedback up/down <arxiv_id>`
via pipeline.py) -- webhook/email-reply parsing is a stretch goal, not
required for Done per the plan.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_digest.models import Feedback, Paper

VALID_SIGNALS = ("up", "down")


def record_feedback(session: Session, arxiv_id: str, signal: str) -> Feedback:
    if signal not in VALID_SIGNALS:
        raise ValueError(f"signal must be one of {VALID_SIGNALS}, got {signal!r}")
    paper = session.scalar(select(Paper).where(Paper.arxiv_id == arxiv_id))
    if paper is None:
        raise ValueError(f"no paper with arxiv_id={arxiv_id!r}")
    feedback = Feedback(paper_id=paper.id, signal=signal)
    session.add(feedback)
    session.commit()
    return feedback


def count_upvotes(session: Session) -> int:
    return session.scalar(
        select(func.count()).select_from(Feedback).where(Feedback.signal == "up")
    ) or 0


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def precision_report(session: Session) -> dict[str, Any]:
    """Compares prefilter_score for up- vs down-voted papers -- a simple
    proxy for whether current scoring (hand-written profile, or
    profile+centroid once blended) predicts what the user actually likes.
    Used to decide whether to fully cut over to the centroid, per the
    plan's "track prefilter precision before/after the switch"."""
    rows = session.execute(
        select(Feedback.signal, Paper.prefilter_score)
        .join(Paper, Paper.id == Feedback.paper_id)
        .where(Paper.prefilter_score.is_not(None))
    ).all()
    up_scores = [score for signal, score in rows if signal == "up"]
    down_scores = [score for signal, score in rows if signal == "down"]
    mean_up = _mean(up_scores)
    mean_down = _mean(down_scores)

    return {
        "up_count": len(up_scores),
        "down_count": len(down_scores),
        "mean_prefilter_score_up": mean_up,
        "mean_prefilter_score_down": mean_down,
        "separation": (mean_up - mean_down) if (mean_up is not None and mean_down is not None) else None,
    }
