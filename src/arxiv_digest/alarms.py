"""Data-quality alarms (Phase 8). PROJECT_PLAN.md's §8.5 exact thresholds
live in a design doc not present in this repo -- the checks and bounds
below are reasonable defaults derived from the tables actually queryable
(`local_analysis`, `extractions`, `papers`), not a transcription of a spec
this repo doesn't have.

Computed from existing tables only -- no new schema. `check_alarms` is
called from `stages/digest.py` so triggered alarms show up in the digest's
health footer, and each is also logged as a structlog warning so they're
visible without reading the digest itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from arxiv_digest.logging_config import get_logger
from arxiv_digest.models import Extraction, LocalAnalysis, Paper

COMPRESSION_RATIO_BOUNDS = (0.05, 0.35)
DEEP_DIVE_RATE_BOUNDS = (0.05, 0.40)
EQUATION_ENV_MARKERS = (
    "\\begin{equation",
    "\\begin{align",
    "\\begin{gather",
    "\\begin{multline",
    "\\begin{eqnarray",
)
DEEP_DIVE_STATUSES = {"routed_for_deep_dive", "deep_analyzed", "deferred_budget"}


@dataclass(frozen=True)
class Alarm:
    name: str
    severity: str  # 'warning' | 'error'
    message: str


def _compression_ratio_alarm(session: Session, target_date: date) -> Alarm | None:
    rows = session.execute(
        select(LocalAnalysis, Extraction)
        .join(Paper, Paper.id == LocalAnalysis.paper_id)
        .join(Extraction, Extraction.paper_id == Paper.id)
        .where(Paper.datestamp == target_date, LocalAnalysis.condensed_doc.is_not(None))
    ).all()
    ratios = [
        len(local.condensed_doc) / len(extraction.body_text)
        for local, extraction in rows
        if extraction.body_text
    ]
    if not ratios:
        return None
    mean_ratio = sum(ratios) / len(ratios)
    low, high = COMPRESSION_RATIO_BOUNDS
    if mean_ratio < low or mean_ratio > high:
        return Alarm(
            "compression_ratio",
            "warning",
            f"mean compression ratio {mean_ratio:.3f} outside [{low}, {high}] for {target_date.isoformat()}",
        )
    return None


def _empty_equations_alarm(session: Session, target_date: date) -> Alarm | None:
    rows = session.execute(
        select(Extraction)
        .join(Paper, Paper.id == Extraction.paper_id)
        .where(Paper.datestamp == target_date, Extraction.method == "latex_source")
    ).scalars().all()
    offenders = [
        row.paper_id
        for row in rows
        if not row.equations
        and row.body_text
        and any(marker in row.body_text for marker in EQUATION_ENV_MARKERS)
    ]
    if offenders:
        return Alarm(
            "empty_equations",
            "error",
            f"{len(offenders)} paper(s) with equation markers in body_text but zero "
            f"extracted equations: {offenders}",
        )
    return None


def _deep_dive_rate_alarm(session: Session, target_date: date) -> Alarm | None:
    statuses = session.execute(
        select(Paper.status)
        .join(LocalAnalysis, LocalAnalysis.paper_id == Paper.id)
        .where(Paper.datestamp == target_date)
    ).scalars().all()
    if not statuses:
        return None
    rate = sum(1 for status in statuses if status in DEEP_DIVE_STATUSES) / len(statuses)
    low, high = DEEP_DIVE_RATE_BOUNDS
    if rate < low or rate > high:
        return Alarm(
            "deep_dive_rate",
            "warning",
            f"deep-dive rate {rate:.2%} outside [{low:.0%}, {high:.0%}] for {target_date.isoformat()}",
        )
    return None


def _low_discovery_count_alarm(session: Session, target_date: date, min_count: int) -> Alarm | None:
    count = session.scalar(
        select(func.count()).select_from(Paper).where(Paper.datestamp == target_date)
    ) or 0
    if count < min_count:
        return Alarm(
            "low_discovery_count",
            "error",
            f"only {count} papers discovered for {target_date.isoformat()}, below floor {min_count}",
        )
    return None


def check_alarms(session: Session, target_date: date, min_daily_discovery_count: int = 50) -> list[Alarm]:
    checks = [
        _compression_ratio_alarm(session, target_date),
        _empty_equations_alarm(session, target_date),
        _deep_dive_rate_alarm(session, target_date),
        _low_discovery_count_alarm(session, target_date, min_daily_discovery_count),
    ]
    alarms = [alarm for alarm in checks if alarm is not None]
    if alarms:
        log = get_logger(stage="alarms")
        for alarm in alarms:
            log.warning(
                "alarm.triggered", name=alarm.name, severity=alarm.severity, message=alarm.message
            )
    return alarms
