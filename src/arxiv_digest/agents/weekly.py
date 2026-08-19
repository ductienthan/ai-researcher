"""Weekly synthesis agent (Phase 12) -- elevates Phase 8's "weekly topic
clustering" stub into a scheduled agent turn that writes a short
field-level summary, distinct from the nightly per-paper digest
(stages/digest.py). Clustering is free (k-means over the `Paper.embedding`
column Phase 3 already populates, no LLM call); one Haiku call per
CLUSTER (not per paper) summarizes the theme, budget-guarded the same way
the analyst's evidence-gathering loop is (agents/analyst.py).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import anthropic
from sklearn.cluster import KMeans
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.agents.analyst import GATHER_MODEL
from arxiv_digest.logging_config import get_logger
from arxiv_digest.metering.budget import BudgetExceededError, BudgetGuard
from arxiv_digest.metering.ledger import record_usage
from arxiv_digest.metering.rates import compute_cost_usd
from arxiv_digest.models import LocalAnalysis, Paper, WeeklyDigest

CLUSTER_SUMMARY_SYSTEM_PROMPT = """You name and summarize a cluster of related arXiv \
papers from a personal research digest's past week. Given a list of paper titles and \
one-line summaries, respond with ONLY a JSON object matching exactly this schema, no \
other text, no markdown fences:
{"theme_name": str, "summary": str}"""


def cluster_week(session: Session, week_end: date) -> list[list[int]]:
    """Free, no LLM call. `k = max(3, min(6, n // 8))` aims for the plan's
    "3-6 clusters" target on a typical week's volume; below 3 papers,
    clustering is meaningless, so everything lands in one group."""
    week_start = week_end - timedelta(days=6)
    rows = session.execute(
        select(Paper.id, Paper.embedding).where(
            Paper.datestamp >= week_start,
            Paper.datestamp <= week_end,
            Paper.embedding.is_not(None),
        )
    ).all()
    if not rows:
        return []
    if len(rows) < 3:
        return [[paper_id for paper_id, _ in rows]]

    paper_ids = [row[0] for row in rows]
    vectors = [row[1] for row in rows]
    k = min(max(3, min(6, len(rows) // 8)), len(rows))
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(vectors)

    clusters: dict[int, list[int]] = {}
    for paper_id, label in zip(paper_ids, labels):
        clusters.setdefault(int(label), []).append(paper_id)
    return list(clusters.values())


def summarize_cluster(
    session: Session,
    anthropic_api_key: str,
    guard: BudgetGuard,
    run_id: str,
    paper_ids: list[int],
) -> dict[str, Any]:
    lines = []
    for paper_id in paper_ids:
        paper = session.get(Paper, paper_id)
        if paper is None:
            continue
        local = session.get(LocalAnalysis, paper.id)
        one_line = local.one_line if local and local.one_line else paper.abstract[:150]
        lines.append(f"- {paper.title}: {one_line}")
    prompt = f"{CLUSTER_SUMMARY_SYSTEM_PROMPT}\n\nPapers:\n" + "\n".join(lines)

    projected = compute_cost_usd(model=GATHER_MODEL, input_tokens=1000, output_tokens=300)
    guard.check(projected_cost_usd=projected)  # raises BudgetExceededError -- caller handles

    client = anthropic.Anthropic(api_key=anthropic_api_key)
    start = time.monotonic()
    response = client.messages.create(
        model=GATHER_MODEL, max_tokens=500, messages=[{"role": "user", "content": prompt}]
    )
    latency_ms = int((time.monotonic() - start) * 1000)
    text = "".join(block.text for block in response.content if block.type == "text")
    parsed = json.loads(text)

    record_usage(
        session,
        run_id=run_id,
        stage="weekly_synthesis",
        provider="anthropic",
        model=GATHER_MODEL,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        latency_ms=latency_ms,
    )
    return {
        "theme_name": parsed.get("theme_name"),
        "summary": parsed.get("summary"),
        "paper_ids": paper_ids,
    }


def _render_weekly_markdown(week_start: date, week_end: date, clusters: list[dict[str, Any]]) -> str:
    lines = [f"# Weekly Digest — {week_start.isoformat()} to {week_end.isoformat()}", ""]
    if not clusters:
        lines.append("_No clustered papers for this week._")
        return "\n".join(lines)
    for cluster in clusters:
        lines.append(f"## {cluster.get('theme_name') or 'Untitled theme'}")
        lines.append("")
        lines.append(cluster.get("summary") or "")
        lines.append("")
    return "\n".join(lines)


@dataclass
class WeeklyResult:
    run_id: str
    week_start: date
    week_end: date
    clusters: int = 0
    deferred_budget: int = 0
    path: str | None = None


def run_weekly_synthesis(
    session_factory: sessionmaker[Session],
    anthropic_api_key: str,
    daily_budget_usd: float,
    per_paper_ceiling_usd: float,
    week_end: date | None = None,
    output_dir: Path | str = "data/digests/weekly",
) -> WeeklyResult:
    run_id = str(uuid4())
    log = get_logger(stage="weekly", run_id=run_id)
    day = week_end or (date.today() - timedelta(days=1))
    week_start = day - timedelta(days=6)

    session = session_factory()
    summaries: list[dict[str, Any]] = []
    deferred = 0
    try:
        guard = BudgetGuard(
            session, daily_budget_usd=daily_budget_usd, per_paper_ceiling_usd=per_paper_ceiling_usd
        )
        for paper_ids in cluster_week(session, day):
            try:
                summaries.append(summarize_cluster(session, anthropic_api_key, guard, run_id, paper_ids))
                session.commit()
            except BudgetExceededError:
                session.rollback()
                deferred += 1
                log.warning("weekly.cluster.deferred_budget", paper_count=len(paper_ids))

        session.add(WeeklyDigest(week_start=week_start, week_end=day, clusters=summaries))
        session.commit()

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{day.isoformat()}.md"
        out_path.write_text(_render_weekly_markdown(week_start, day, summaries))
    finally:
        session.close()

    log.info("weekly.complete", clusters=len(summaries), deferred_budget=deferred)
    return WeeklyResult(
        run_id=run_id,
        week_start=week_start,
        week_end=day,
        clusters=len(summaries),
        deferred_budget=deferred,
        path=str(out_path),
    )
