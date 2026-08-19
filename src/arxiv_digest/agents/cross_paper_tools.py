"""Cross-paper research tools for the ask agent (Phase 10) -- extends
agents/ask.py's tool set beyond the local DB lookups already in Phase 9 so
`ask` can answer comparative/citation questions instead of only "what got
flagged yesterday."

Deliberately NOT in agents/tools.py's shared READ_ONLY_TOOLS, same
reasoning as ask.py's own `_rerun_deep_dive_tool`: both of these touch
either a paid model (`compare_papers`, one Haiku call) or an external,
rate-limited API (`find_citing_papers`, Semantic Scholar), so they're only
assembled by `build_cross_paper_tools` and added to the tool set when the
CLI caller passes `--allow-spend` -- consistent with the existing rule
that the flag grants permission to try, not to ignore budget (`compare_papers`
still runs through `BudgetGuard.check()` regardless).
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import anthropic
import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_digest.agents.analyst import GATHER_MODEL
from arxiv_digest.agents.tools import Tool
from arxiv_digest.metering.budget import BudgetExceededError, BudgetGuard
from arxiv_digest.metering.ledger import record_usage
from arxiv_digest.metering.rates import compute_cost_usd
from arxiv_digest.models import CitationCache, DeepAnalysis, LocalAnalysis, Paper

CITATION_CACHE_TTL = timedelta(days=7)


def _age(fetched_at: datetime) -> timedelta:
    """SQLite (used by every test in this repo, via db.init_db) round-trips
    `DateTime(timezone=True)` as a naive datetime, unlike Postgres -- so
    `fetched_at` may or may not carry tzinfo depending on the backend.
    Normalize to UTC-aware before subtracting either way."""
    if fetched_at.tzinfo is None:
        fetched_at = fetched_at.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc) - fetched_at

COMPARE_PAPERS_SYSTEM_PROMPT = """Compare two arXiv papers for a personal research \
digest reader, given each paper's condensed analysis. Respond with ONLY a JSON object \
matching exactly this schema, no other text, no markdown fences:
{"approach_diff": str, "novelty_diff": str, "benchmark_diff": str}"""


def _paper_summary(session: Session, arxiv_id: str) -> dict[str, Any] | None:
    """DeepAnalysis if it exists, else LocalAnalysis, else just the
    abstract -- same fallback order the plan specifies for compare_papers."""
    paper = session.scalar(select(Paper).where(Paper.arxiv_id == arxiv_id))
    if paper is None:
        return None
    deep = session.get(DeepAnalysis, paper.id)
    if deep is not None:
        return {
            "arxiv_id": arxiv_id,
            "title": paper.title,
            "algorithm_summary": deep.algorithm_summary,
            "novelty_assessment": deep.novelty_assessment,
        }
    local = session.get(LocalAnalysis, paper.id)
    if local is not None:
        return {"arxiv_id": arxiv_id, "title": paper.title, "one_line": local.one_line, "reason": local.reason}
    return {"arxiv_id": arxiv_id, "title": paper.title, "abstract": paper.abstract}


def _find_citing_papers_tool(base_url: str, log, http_client: httpx.Client | None = None) -> Tool:
    def handler(session: Session, *, arxiv_id: str) -> dict[str, Any]:
        cached = session.get(CitationCache, arxiv_id)
        if cached is not None and _age(cached.fetched_at) < CITATION_CACHE_TTL:
            return cached.payload

        client = http_client or httpx
        try:
            response = client.get(
                f"{base_url}/paper/arXiv:{arxiv_id}/citations",
                params={"fields": "title,externalIds"},
                timeout=10.0,
            )
            response.raise_for_status()
        except httpx.HTTPError as exc:
            return {"error": f"semantic scholar lookup failed: {exc}"}

        data = response.json()
        citing = [
            {
                "title": (item.get("citingPaper") or {}).get("title"),
                "arxiv_id": ((item.get("citingPaper") or {}).get("externalIds") or {}).get("ArXiv"),
            }
            for item in data.get("data", [])
        ]
        payload = {"arxiv_id": arxiv_id, "citing_papers": citing}

        now = datetime.now(timezone.utc)
        if cached is None:
            session.add(CitationCache(arxiv_id=arxiv_id, payload=payload, fetched_at=now))
        else:
            cached.payload = payload
            cached.fetched_at = now
        session.flush()
        log.info("cross_paper.find_citing_papers", arxiv_id=arxiv_id, count=len(citing))
        return payload

    return Tool(
        name="find_citing_papers",
        description=(
            "Find papers that cite a given arXiv paper by ID, via Semantic Scholar "
            "(cached for 7 days). Use to check what's built on or contradicted a paper."
        ),
        input_schema={
            "type": "object",
            "properties": {"arxiv_id": {"type": "string"}},
            "required": ["arxiv_id"],
        },
        handler=handler,
    )


def _compare_papers_tool(anthropic_api_key: str, guard: BudgetGuard, run_id: str, log) -> Tool:
    def handler(session: Session, *, arxiv_id_1: str, arxiv_id_2: str) -> dict[str, Any]:
        summary_1 = _paper_summary(session, arxiv_id_1)
        summary_2 = _paper_summary(session, arxiv_id_2)
        if summary_1 is None or summary_2 is None:
            missing = arxiv_id_1 if summary_1 is None else arxiv_id_2
            return {"error": f"no paper with arxiv_id={missing!r}"}

        projected = compute_cost_usd(model=GATHER_MODEL, input_tokens=1200, output_tokens=400)
        try:
            guard.check(projected_cost_usd=projected)
        except BudgetExceededError as exc:
            return {"error": f"refused: {exc}"}

        prompt = (
            f"{COMPARE_PAPERS_SYSTEM_PROMPT}\n\nPaper A:\n{json.dumps(summary_1)}\n\n"
            f"Paper B:\n{json.dumps(summary_2)}"
        )
        client = anthropic.Anthropic(api_key=anthropic_api_key)
        start = time.monotonic()
        response = client.messages.create(
            model=GATHER_MODEL, max_tokens=800, messages=[{"role": "user", "content": prompt}]
        )
        latency_ms = int((time.monotonic() - start) * 1000)
        text = "".join(block.text for block in response.content if block.type == "text")
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"error": "compare_papers produced invalid JSON"}

        record_usage(
            session,
            run_id=run_id,
            stage="ask_compare_papers",
            provider="anthropic",
            model=GATHER_MODEL,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=latency_ms,
        )
        log.info(
            "cross_paper.compare_papers.spending",
            arxiv_id_1=arxiv_id_1,
            arxiv_id_2=arxiv_id_2,
        )
        return {"arxiv_id_1": arxiv_id_1, "arxiv_id_2": arxiv_id_2, **parsed}

    return Tool(
        name="compare_papers",
        description=(
            "Structured diff (approach, novelty, benchmarks) between two papers by "
            "arXiv ID. Costs one Haiku call, budget-guarded."
        ),
        input_schema={
            "type": "object",
            "properties": {"arxiv_id_1": {"type": "string"}, "arxiv_id_2": {"type": "string"}},
            "required": ["arxiv_id_1", "arxiv_id_2"],
        },
        handler=handler,
    )


def build_cross_paper_tools(
    anthropic_api_key: str,
    guard: BudgetGuard,
    run_id: str,
    semantic_scholar_base_url: str,
    log,
) -> list[Tool]:
    return [
        _find_citing_papers_tool(semantic_scholar_base_url, log),
        _compare_papers_tool(anthropic_api_key, guard, run_id, log),
    ]
