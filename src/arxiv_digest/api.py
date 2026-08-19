"""FastAPI app.

GET /health, /digest/{date}, /papers/{id}, /runs/{id} -- a read-only view
over the same DB every CLI stage writes to. No write endpoints: mutation
happens exclusively through the CLI (pipeline.py) and the scheduled `serve`
job -- the status column is still the queue, this is just a read surface
on top of it, per docs/adr/0001's "status machine is not replaced".
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date as date_type

from fastapi import Depends, FastAPI, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.config import get_settings
from arxiv_digest.db import init_db, make_engine, make_session_factory
from arxiv_digest.models import DeepAnalysis, LocalAnalysis, Paper, Run, WeeklyDigest
from arxiv_digest.stages.digest import render_markdown_digest

app = FastAPI(title="arXiv Daily AI Research Digest")

_session_factory: sessionmaker[Session] | None = None


def _default_session_factory() -> sessionmaker[Session]:
    global _session_factory
    if _session_factory is None:
        settings = get_settings()
        engine = make_engine(settings.database_url)
        init_db(engine)
        _session_factory = make_session_factory(engine)
    return _session_factory


def get_session() -> Iterator[Session]:
    """FastAPI dependency -- overridden in tests via
    `app.dependency_overrides[get_session]` to point at a SQLite fixture DB
    instead of `_default_session_factory`'s Postgres URL."""
    session = _default_session_factory()()
    try:
        yield session
    finally:
        session.close()


def _local_dict(local: LocalAnalysis | None) -> dict | None:
    if local is None:
        return None
    return {
        "one_line": local.one_line,
        "relevance_score": local.relevance_score,
        "deep_dive_worthy": local.deep_dive_worthy,
        "reason": local.reason,
    }


def _deep_dict(deep: DeepAnalysis | None) -> dict | None:
    if deep is None:
        return None
    return {
        "algorithm_summary": deep.algorithm_summary,
        "novelty_assessment": deep.novelty_assessment,
        "what_would_break_it": deep.what_would_break_it,
        "read_in_full_verdict": deep.read_in_full_verdict,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/digest/{target_date}")
def get_digest(target_date: date_type, session: Session = Depends(get_session)) -> dict[str, str]:
    return {"date": target_date.isoformat(), "markdown": render_markdown_digest(session, target_date)}


@app.get("/digest/weekly/{week_end}")
def get_weekly_digest(week_end: date_type, session: Session = Depends(get_session)) -> dict:
    row = session.scalar(
        select(WeeklyDigest)
        .where(WeeklyDigest.week_end == week_end)
        .order_by(WeeklyDigest.created_at.desc())
    )
    if row is None:
        raise HTTPException(status_code=404, detail="no weekly digest for this week_end")
    return {
        "week_start": row.week_start.isoformat(),
        "week_end": row.week_end.isoformat(),
        "clusters": row.clusters,
    }


@app.get("/papers/{paper_id}")
def get_paper(paper_id: int, session: Session = Depends(get_session)) -> dict:
    paper = session.get(Paper, paper_id)
    if paper is None:
        raise HTTPException(status_code=404, detail="paper not found")
    return {
        "paper_id": paper.id,
        "arxiv_id": paper.arxiv_id,
        "title": paper.title,
        "status": paper.status,
        "local_analysis": _local_dict(session.get(LocalAnalysis, paper.id)),
        "deep_analysis": _deep_dict(session.get(DeepAnalysis, paper.id)),
    }


@app.get("/runs/{run_id}")
def get_run(run_id: str, session: Session = Depends(get_session)) -> dict:
    run = session.get(Run, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    return {
        "id": run.id,
        "stage": run.stage,
        "status": run.status,
        "counts": run.counts,
        "cost_usd": run.cost_usd,
        "error_count": run.error_count,
        "started_at": run.started_at.isoformat(),
        "finished_at": run.finished_at.isoformat() if run.finished_at else None,
    }
