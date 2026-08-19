"""Stage 7 — Digest: render + deliver.

Combines deep-dive results (agents/analyst.py) and local-only summaries
(agents/scout.py) for one date into a single markdown digest, with a
run-health footer computed from tables that already exist: `token_usage`
(cost, local vs. paid tokens, cache hit ratio) and `pipeline_errors`
(unresolved error count). PROJECT_PLAN.md's §8.4 exact footer format lives
in a design doc not present in this repo -- the footer below is derived
from what's actually queryable, matching the two things docs/adr/0001
Consequences says are worth watching (`daily_spend`, and here also an
unresolved-error count).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import httpx
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.alarms import check_alarms
from arxiv_digest.logging_config import get_logger
from arxiv_digest.models import CodeLink, DeepAnalysis, LocalAnalysis, Paper, PipelineError, Run, TokenUsage


def _papers_for_date(session: Session, target_date: date) -> list[Paper]:
    return session.execute(select(Paper).where(Paper.datestamp == target_date)).scalars().all()


def _day_bounds(target_date: date) -> tuple[datetime, datetime]:
    start = datetime.combine(target_date, datetime.min.time(), tzinfo=timezone.utc)
    return start, start + timedelta(days=1)


def _code_badge(session: Session, paper_id: int) -> str:
    return " `[code available]`" if session.get(CodeLink, paper_id) is not None else ""


def _render_deep_entry(session: Session, paper: Paper, local: LocalAnalysis | None, deep: DeepAnalysis) -> str:
    parts = [f"### {paper.title} ({paper.arxiv_id}){_code_badge(session, paper.id)}"]
    if local and local.one_line:
        parts.append(local.one_line)
    if deep.algorithm_summary:
        parts.append(f"**Algorithm:** {deep.algorithm_summary}")
    if deep.novelty_assessment:
        parts.append(f"**Novelty:** {deep.novelty_assessment}")
    for eq in deep.equation_explanations or []:
        parts.append(f"- `{eq.get('equation_id')}`: {eq.get('explanation')}")
    if deep.what_would_break_it:
        parts.append(f"**What would break it:** {deep.what_would_break_it}")
    parts.append(f"**Verdict:** {'Read in full' if deep.read_in_full_verdict else 'Skip'}")
    return "\n\n".join(parts)


def health_footer(session: Session, target_date: date) -> str:
    start, end = _day_bounds(target_date)
    usage_rows = session.execute(
        select(TokenUsage).where(TokenUsage.created_at >= start, TokenUsage.created_at < end)
    ).scalars().all()

    total_cost = sum(row.cost_usd for row in usage_rows)
    local_tokens = sum(row.input_tokens + row.output_tokens for row in usage_rows if row.provider == "local")
    paid_tokens = sum(row.input_tokens + row.output_tokens for row in usage_rows if row.provider == "anthropic")
    cache_read = sum(row.cache_read_input_tokens for row in usage_rows)
    input_total = sum(row.input_tokens for row in usage_rows) + cache_read
    cache_hit_ratio = (cache_read / input_total) if input_total else 0.0

    error_count = session.scalar(
        select(func.count())
        .select_from(PipelineError)
        .where(
            PipelineError.created_at >= start,
            PipelineError.created_at < end,
            PipelineError.resolved.is_(False),
        )
    ) or 0

    lines = [
        "---",
        f"**Run health for {target_date.isoformat()}**",
        f"- Cost: ${total_cost:.4f}",
        f"- Tokens: {local_tokens} local / {paid_tokens} paid",
        f"- Cache hit ratio (synthesis): {cache_hit_ratio:.2%}",
        f"- Unresolved errors: {error_count}",
    ]

    alarms = check_alarms(session, target_date)
    if alarms:
        lines.append(f"- Alarms: {len(alarms)} triggered")
        for alarm in alarms:
            lines.append(f"  - [{alarm.severity}] {alarm.name}: {alarm.message}")
    else:
        lines.append("- Alarms: none")

    return "\n".join(lines)


def render_markdown_digest(session: Session, target_date: date) -> str:
    papers = _papers_for_date(session, target_date)

    deep_entries: list[str] = []
    local_entries: list[str] = []
    for paper in papers:
        local = session.get(LocalAnalysis, paper.id)
        deep = session.get(DeepAnalysis, paper.id)
        if deep is not None:
            deep_entries.append(_render_deep_entry(session, paper, local, deep))
        elif local is not None and local.one_line:
            local_entries.append(
                f"- **{paper.title}** ({paper.arxiv_id}){_code_badge(session, paper.id)}: {local.one_line}"
            )

    lines = [f"# arXiv Digest — {target_date.isoformat()}", ""]
    if deep_entries:
        lines.append("## Deep dives")
        lines.append("")
        for entry in deep_entries:
            lines.append(entry)
            lines.append("")
    if local_entries:
        lines.append("## Also discovered")
        lines.append("")
        lines.extend(local_entries)
        lines.append("")
    if not deep_entries and not local_entries:
        lines.append("_No analyzed papers for this date._")
        lines.append("")

    lines.append(health_footer(session, target_date))
    return "\n".join(lines)


def deliver_digest(markdown: str, slack_webhook_url: str) -> None:
    """No-op unless a Slack webhook is configured. Email delivery isn't
    built -- it needs real SMTP credentials to test against; documented as
    a manual follow-up rather than shipping untestable code."""
    if not slack_webhook_url:
        return
    httpx.post(slack_webhook_url, json={"text": markdown[:3000]}, timeout=10.0)


@dataclass
class DigestRunResult:
    run_id: str
    target_date: date
    path: str
    delivered: bool = False


def run_digest(
    session_factory: sessionmaker[Session],
    target_date: date | None = None,
    output_dir: Path | str = "data/digests",
    slack_webhook_url: str = "",
) -> DigestRunResult:
    run_id = str(uuid4())
    log = get_logger(stage="digest", run_id=run_id)
    day = target_date or (date.today() - timedelta(days=1))

    session = session_factory()
    try:
        markdown = render_markdown_digest(session, day)

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{day.isoformat()}.md"
        out_path.write_text(markdown)

        delivered = False
        if slack_webhook_url:
            deliver_digest(markdown, slack_webhook_url)
            delivered = True

        session.add(
            Run(
                id=run_id,
                stage="digest",
                counts={"papers": len(_papers_for_date(session, day))},
                status="completed",
                finished_at=datetime.now(timezone.utc),
            )
        )
        session.commit()
    finally:
        session.close()

    log.info("digest.complete", target_date=day.isoformat(), path=str(out_path), delivered=delivered)
    return DigestRunResult(run_id=run_id, target_date=day, path=str(out_path), delivered=delivered)
