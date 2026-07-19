"""Shared read-only tool library for the scout, analyst, and ask agents.

Every tool here only reads data already in Postgres or the filesystem --
none of them make a paid API call themselves (docs/adr/0001 §1-3). That's
what keeps the scout free and the analyst's evidence-gathering loop cheap:
looping harder costs wall-clock time, not dollars, until the loop's own
model turns get billed -- that billing happens in agents/loop.py, not here.

Tool handlers take `(session, **kwargs)` and return a JSON-serializable
dict. They never raise for bad input or missing data -- they return
`{"error": ...}` instead, because `dispatch()` feeds the return value
straight back to the model as a tool_result: an agent that gets a clear
error string can often self-correct on the next turn; one that gets a
Python traceback usually can't.

The one intentionally paid, side-effecting tool -- `rerun_deep_dive` -- is
NOT here. It lives in agents/ask.py because it needs the CLI's
`--allow-spend` confirmation gate, which doesn't belong in a shared
read-only library.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from arxiv_digest.metering.ledger import spend_since
from arxiv_digest.models import DeepAnalysis, Extraction, LocalAnalysis, Paper

ToolHandler = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: ToolHandler


def _paper_by_arxiv_id(session: Session, arxiv_id: str) -> Paper | None:
    return session.scalar(select(Paper).where(Paper.arxiv_id == arxiv_id))


def get_full_text(session: Session, *, paper_id: int) -> dict[str, Any]:
    """Body text with equation placeholders, from the Extract stage."""
    extraction = session.get(Extraction, paper_id)
    if extraction is None:
        return {"error": f"no extraction for paper_id={paper_id} -- has Extract run yet?"}
    return {"paper_id": paper_id, "method": extraction.method, "body_text": extraction.body_text}


def get_section(session: Session, *, paper_id: int, section_title: str) -> dict[str, Any]:
    """Case-insensitive substring match against extracted section titles."""
    extraction = session.get(Extraction, paper_id)
    if extraction is None or not extraction.sections:
        return {"error": f"no sections for paper_id={paper_id}"}
    needle = section_title.lower()
    matches = [s for s in extraction.sections if needle in s.get("title", "").lower()]
    if not matches:
        titles = [s.get("title") for s in extraction.sections]
        return {"error": f"no section matching {section_title!r}", "available_titles": titles}
    return {"paper_id": paper_id, "sections": matches}


def get_equations(
    session: Session, *, paper_id: int, equation_ids: list[str] | None = None
) -> dict[str, Any]:
    """All equations, or only the given placeholder IDs (e.g. 'eq_7')."""
    extraction = session.get(Extraction, paper_id)
    if extraction is None or not extraction.equations:
        return {"error": f"no equations for paper_id={paper_id}"}
    equations = extraction.equations
    if equation_ids:
        wanted = set(equation_ids)
        equations = [e for e in equations if e.get("id") in wanted]
    return {"paper_id": paper_id, "equations": equations}


def get_similar_papers(session: Session, *, paper_id: int, limit: int = 5) -> dict[str, Any]:
    """Nearest neighbors by pgvector cosine distance on `papers.embedding`
    (Phase 3). Postgres+pgvector only -- degrades to an empty list rather
    than raising if the column/extension isn't present yet (e.g. the
    SQLite fixtures in tests, or before the Phase 3 migration lands),
    since a tool error should never be what kills an agent loop."""
    try:
        subquery = select(Paper.embedding).where(Paper.id == paper_id).scalar_subquery()
        rows = session.execute(
            select(Paper.id, Paper.arxiv_id, Paper.title)
            .where(Paper.id != paper_id)
            .order_by(Paper.embedding.cosine_distance(subquery))
            .limit(limit)
        ).all()
        return {"similar_papers": [{"paper_id": r[0], "arxiv_id": r[1], "title": r[2]} for r in rows]}
    except (DBAPIError, AttributeError) as exc:
        return {"error": f"similarity search unavailable: {exc}", "similar_papers": []}


def search_papers(session: Session, *, query: str, limit: int = 10) -> dict[str, Any]:
    """Keyword search over title/abstract -- works on SQLite and Postgres
    alike, unlike get_similar_papers, so this is the fallback when
    pgvector search isn't set up yet."""
    like = f"%{query}%"
    rows = session.scalars(
        select(Paper).where((Paper.title.ilike(like)) | (Paper.abstract.ilike(like))).limit(limit)
    ).all()
    return {
        "papers": [
            {"paper_id": p.id, "arxiv_id": p.arxiv_id, "title": p.title, "status": p.status}
            for p in rows
        ]
    }


def query_digest(session: Session, *, target_date: str) -> dict[str, Any]:
    """Every paper discovered on `target_date` (Paper.datestamp), with its
    scout/analyst output if present."""
    day = date.fromisoformat(target_date)
    rows = session.scalars(select(Paper).where(Paper.datestamp == day)).all()
    out = []
    for p in rows:
        local = session.get(LocalAnalysis, p.id)
        deep = session.get(DeepAnalysis, p.id)
        out.append(
            {
                "paper_id": p.id,
                "arxiv_id": p.arxiv_id,
                "title": p.title,
                "status": p.status,
                "relevance_score": local.relevance_score if local else None,
                "one_line": local.one_line if local else None,
                "read_in_full_verdict": deep.read_in_full_verdict if deep else None,
            }
        )
    return {"date": target_date, "papers": out}


def get_paper_detail(session: Session, *, arxiv_id: str) -> dict[str, Any]:
    paper = _paper_by_arxiv_id(session, arxiv_id)
    if paper is None:
        return {"error": f"no paper with arxiv_id={arxiv_id!r}"}
    local = session.get(LocalAnalysis, paper.id)
    deep = session.get(DeepAnalysis, paper.id)
    return {
        "paper_id": paper.id,
        "arxiv_id": paper.arxiv_id,
        "title": paper.title,
        "abstract": paper.abstract,
        "status": paper.status,
        "local_analysis": (
            {
                "one_line": local.one_line,
                "relevance_score": local.relevance_score,
                "deep_dive_worthy": local.deep_dive_worthy,
                "reason": local.reason,
            }
            if local
            else None
        ),
        "deep_analysis": (
            {
                "algorithm_summary": deep.algorithm_summary,
                "novelty_assessment": deep.novelty_assessment,
                "what_would_break_it": deep.what_would_break_it,
                "read_in_full_verdict": deep.read_in_full_verdict,
            }
            if deep
            else None
        ),
    }


def get_spend_summary(session: Session, *, days: int = 1) -> dict[str, Any]:
    since = datetime.now(timezone.utc) - timedelta(days=days)
    return {"since": since.isoformat(), "spend_usd": round(spend_since(session, since=since), 4)}


def _build_registry() -> dict[str, Tool]:
    return {
        "get_full_text": Tool(
            name="get_full_text",
            description=(
                "Fetch the full extracted body text (equations replaced with "
                "placeholder IDs) for a paper already through the Extract stage."
            ),
            input_schema={
                "type": "object",
                "properties": {"paper_id": {"type": "integer"}},
                "required": ["paper_id"],
            },
            handler=get_full_text,
        ),
        "get_section": Tool(
            name="get_section",
            description=(
                "Fetch one or more extracted sections by a case-insensitive "
                "title match (e.g. 'method', 'related work')."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "paper_id": {"type": "integer"},
                    "section_title": {"type": "string"},
                },
                "required": ["paper_id", "section_title"],
            },
            handler=get_section,
        ),
        "get_equations": Tool(
            name="get_equations",
            description=(
                "Fetch equations for a paper, optionally filtered to specific "
                "placeholder IDs (e.g. ['eq_3','eq_7']). Omit equation_ids for all of them."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "paper_id": {"type": "integer"},
                    "equation_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["paper_id"],
            },
            handler=get_equations,
        ),
        "get_similar_papers": Tool(
            name="get_similar_papers",
            description=(
                "Find papers with similar embeddings (pgvector cosine distance). "
                "Requires Phase 3's embedding column; returns an empty list if unavailable."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "paper_id": {"type": "integer"},
                    "limit": {"type": "integer", "default": 5},
                },
                "required": ["paper_id"],
            },
            handler=get_similar_papers,
        ),
        "search_papers": Tool(
            name="search_papers",
            description="Keyword search over paper titles/abstracts. Works without pgvector.",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "default": 10},
                },
                "required": ["query"],
            },
            handler=search_papers,
        ),
        "query_digest": Tool(
            name="query_digest",
            description="List every paper analyzed for a given date (YYYY-MM-DD) with scores and verdicts.",
            input_schema={
                "type": "object",
                "properties": {"target_date": {"type": "string"}},
                "required": ["target_date"],
            },
            handler=query_digest,
        ),
        "get_paper_detail": Tool(
            name="get_paper_detail",
            description="Full detail -- title, abstract, local and deep analysis -- for one paper by arXiv ID.",
            input_schema={
                "type": "object",
                "properties": {"arxiv_id": {"type": "string"}},
                "required": ["arxiv_id"],
            },
            handler=get_paper_detail,
        ),
        "get_spend_summary": Tool(
            name="get_spend_summary",
            description="Total spend in USD over the last N days, from the token_usage ledger.",
            input_schema={
                "type": "object",
                "properties": {"days": {"type": "integer", "default": 1}},
                "required": [],
            },
            handler=get_spend_summary,
        ),
    }


READ_ONLY_TOOLS: dict[str, Tool] = _build_registry()


def dispatch(
    session: Session,
    tool_name: str,
    args: dict[str, Any],
    *,
    registry: dict[str, Tool] | None = None,
) -> dict[str, Any]:
    """Look up and call a tool by name. Never raises -- see module docstring."""
    registry = READ_ONLY_TOOLS if registry is None else registry
    tool = registry.get(tool_name)
    if tool is None:
        return {"error": f"unknown tool {tool_name!r}. Available: {sorted(registry)}"}
    try:
        return tool.handler(session, **args)
    except TypeError as exc:
        return {"error": f"bad arguments for {tool_name!r}: {exc}"}


def schemas_for(names: list[str], *, registry: dict[str, Tool] | None = None) -> list[dict[str, Any]]:
    """Anthropic/Ollama-shaped tool schemas for the given subset of tool
    names -- each agent (scout/analyst/ask) requests only the tools it's
    allowed to use, so e.g. the scout never even sees a tool it shouldn't call."""
    registry = READ_ONLY_TOOLS if registry is None else registry
    schemas = []
    for name in names:
        tool = registry.get(name)
        if tool is not None:
            schemas.append(
                {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema}
            )
    return schemas
