"""Scout agent -- agentic triage + compression via local Gemma/Ollama.

Free: runs on Ollama, so extra tool calls cost wall-clock time, not
dollars. Replaces the original fixed two-call design (Call A triage, Call
B compression) with a bounded tool-call loop (agents/loop.py): the scout
decides how much of the paper to read before scoring relevance/novelty,
instead of always seeing the same pre-built condensed doc. See
docs/adr/0001-agentic-pipeline.md §1.

Tools available: get_full_text, get_section, get_equations,
get_similar_papers (agents/tools.py). Title + abstract are already in the
opening message, so a well-behaved scout only reaches for a tool when the
abstract alone isn't enough to decide -- most papers should be judged from
the abstract.

Output contract is the original Phase 4 design's schema (§5.3) plus one
addition: `priority_score`, a 0-1 judgment of investigation payoff that
the router (agents/router.py) uses to rank survivors without spending a
paid call on ranking.

Retry policy (simplified from the original one-shot design, since each
retry here re-runs the whole bounded loop rather than reprompting inside
a single conversation -- a reasonable scaffold-stage simplification, worth
tightening once real usage shows whether mid-loop reprompting is needed):
- Invalid JSON twice in a row -> fall back to abstract-only heuristic
  triage (relevance_score from prefilter_score, deep_dive_worthy=False),
  so one stubborn paper can't stall the run.
- Ollama connection error 3x (30s apart) -> abort the whole run, not just
  the paper -- if Ollama is down, every remaining paper fails the same
  way, so failing fast beats burning through the batch one item at a time.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import ollama
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.agents.loop import ModelTurn, run_bounded_loop
from arxiv_digest.errors import log_pipeline_error
from arxiv_digest.logging_config import get_logger
from arxiv_digest.models import LocalAnalysis, Paper

SCOUT_TOOL_NAMES = ["get_full_text", "get_section", "get_equations", "get_similar_papers"]
MAX_ITERATIONS = 6  # loop-runaway guard, not a cost guard -- this stage is free
MAX_ATTEMPTS = 3  # shared ceiling for both invalid-JSON retries and Ollama-down retries

SCOUT_SYSTEM_PROMPT = """You are triaging arXiv papers for a personal research digest. \
You'll see a title and abstract. Score relevance and novelty; use the available tools \
(get_full_text, get_section, get_equations, get_similar_papers) ONLY if the abstract \
genuinely isn't enough to decide -- most papers should be judged from the abstract alone. \
When you're done investigating, respond with ONLY a JSON object matching this schema, no \
other text, no markdown fences:
{
  "is_novel_method": bool, "contribution_type": str, "named_method": str or null,
  "one_line": str, "topics": [str], "relevance_score": float (0-1),
  "priority_score": float (0-1, investigation payoff for a deeper read),
  "deep_dive_worthy": bool, "reason": str,
  "condensed_doc": str or null (only if deep_dive_worthy: ~1500-token, extractive-biased \
core-content doc -- problem, method, headline results, limitations; equations referenced \
by placeholder ID, never regenerated)
}"""


class OllamaClient:
    """ModelClient adapter (agents/loop.py) for Ollama tool calling.
    `provider = 'local'` -- metering.ledger always prices these at $0, and
    agents/loop.py skips the budget check for them entirely."""

    provider = "local"

    def __init__(self, model: str, host: str) -> None:
        self.model = model
        self._client = ollama.Client(host=host)

    def send(self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> ModelTurn:
        ollama_tools = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in tool_schemas
        ]
        start = time.monotonic()
        response = self._client.chat(
            model=self.model,
            messages=_to_ollama_messages(messages),
            tools=ollama_tools or None,
            options={"temperature": 0},
        )
        latency_ms = int((time.monotonic() - start) * 1000)
        message = response["message"]
        raw_tool_calls = message.get("tool_calls") or []
        tool_calls = [
            {"id": str(i), "name": c["function"]["name"], "args": c["function"]["arguments"]}
            for i, c in enumerate(raw_tool_calls)
        ]
        return ModelTurn(
            stop_reason="tool_use" if tool_calls else "end_turn",
            text=message.get("content"),
            tool_calls=tool_calls,
            input_tokens=response.get("prompt_eval_count", 0),
            output_tokens=response.get("eval_count", 0),
            latency_ms=latency_ms,
        )

    def project_cost_usd(self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> float:
        return 0.0


def _to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate the loop's normalized messages into Ollama's chat format.
    Verified against the installed ollama>=0.3 client's `Message` model
    (ollama._types.Message): `content` must be `str | None`, and pending
    tool calls go in a separate `tool_calls` field shaped
    `[{"function": {"name": str, "arguments": dict}}]` -- NOT inline in
    `content` the way agents/loop.py's provider-agnostic assistant message
    (`{"role": "assistant", "content": [ToolCall, ...]}`) represents them."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "tool":
            for result in m["content"]:
                out.append({"role": "tool", "content": json.dumps(result["content"])})
        elif m["role"] == "assistant" and isinstance(m["content"], list):
            out.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": call["name"], "arguments": call["args"]}}
                        for call in m["content"]
                    ],
                }
            )
        else:
            out.append(m)
    return out


@dataclass
class ScoutResult:
    run_id: str
    analyzed: int = 0
    fallback_triage: int = 0
    failed: int = 0


def run_scout(
    session_factory: sessionmaker[Session],
    ollama_model: str,
    ollama_host: str,
    limit: int | None = None,
) -> ScoutResult:
    run_id = str(uuid4())
    log = get_logger(stage="scout", run_id=run_id)
    client = OllamaClient(model=ollama_model, host=ollama_host)
    result = ScoutResult(run_id=run_id)

    session = session_factory()
    try:
        query = select(Paper).where(Paper.status == "extracted")
        if limit:
            query = query.limit(limit)
        papers = session.execute(query).scalars().all()

        for paper in papers:
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    _scout_one(session, client, paper, run_id)
                    session.commit()
                    result.analyzed += 1
                    log.info("scout.paper.ok", arxiv_id=paper.arxiv_id, attempt=attempt)
                    break
                except json.JSONDecodeError as exc:
                    session.rollback()
                    if attempt >= MAX_ATTEMPTS:
                        _fallback_triage(session, paper)
                        session.commit()
                        result.fallback_triage += 1
                        log.warning(
                            "scout.paper.fallback_triage", arxiv_id=paper.arxiv_id, error=str(exc)
                        )
                        break
                    log.warning(
                        "scout.paper.invalid_json_retry", arxiv_id=paper.arxiv_id, attempt=attempt
                    )
                except (ConnectionError, TimeoutError) as exc:
                    session.rollback()
                    if attempt >= MAX_ATTEMPTS:
                        log_pipeline_error(
                            session, run_id=run_id, paper_id=paper.id, stage="scout",
                            error=exc, error_type="retryable", attempt=attempt,
                        )
                        session.commit()
                        result.failed += 1
                        log.error("scout.ollama_down.abort_run", error=str(exc))
                        return result  # Ollama down -- every remaining paper fails the same way
                    log.warning("scout.ollama_error_retry", arxiv_id=paper.arxiv_id, attempt=attempt)
                    time.sleep(30)
    finally:
        session.close()

    log.info(
        "scout.complete",
        analyzed=result.analyzed,
        fallback_triage=result.fallback_triage,
        failed=result.failed,
    )
    return result


def _scout_one(session: Session, client: OllamaClient, paper: Paper, run_id: str) -> None:
    user_message = f"{SCOUT_SYSTEM_PROMPT}\n\nTitle: {paper.title}\n\nAbstract: {paper.abstract}"
    loop_result = run_bounded_loop(
        session,
        client=client,
        user_message=user_message,
        tool_names=SCOUT_TOOL_NAMES,
        max_iterations=MAX_ITERATIONS,
        run_id=run_id,
        agent_name="scout",
        paper_id=paper.id,
        stage="scout",
    )
    if not loop_result.final_text:
        raise json.JSONDecodeError("scout produced no text", "", 0)
    parsed = json.loads(loop_result.final_text)  # raises JSONDecodeError on malformed output

    fields = dict(
        is_novel_method=parsed["is_novel_method"],
        contribution_type=parsed.get("contribution_type"),
        named_method=parsed.get("named_method"),
        one_line=parsed.get("one_line"),
        topics=parsed.get("topics", []),
        relevance_score=parsed["relevance_score"],
        priority_score=parsed.get("priority_score", parsed["relevance_score"]),
        deep_dive_worthy=parsed["deep_dive_worthy"],
        reason=parsed.get("reason"),
        condensed_doc=parsed.get("condensed_doc"),
        iterations_used=loop_result.iterations_used,
    )
    _upsert_local_analysis(session, paper, fields)
    paper.status = "locally_analyzed"


def _fallback_triage(session: Session, paper: Paper) -> None:
    """Abstract-only heuristic triage when the scout can't produce valid
    JSON within MAX_ATTEMPTS -- keeps the paper moving through the
    pipeline instead of stalling the run on one stubborn item."""
    fields = dict(
        is_novel_method=False,
        one_line=paper.abstract[:200],
        relevance_score=paper.prefilter_score or 0.0,
        priority_score=paper.prefilter_score or 0.0,
        deep_dive_worthy=False,
        reason="fallback: scout produced invalid JSON after max attempts",
        iterations_used=0,
    )
    _upsert_local_analysis(session, paper, fields)
    paper.status = "locally_analyzed"


def _upsert_local_analysis(session: Session, paper: Paper, fields: dict[str, Any]) -> None:
    existing = session.get(LocalAnalysis, paper.id)
    if existing is None:
        session.add(LocalAnalysis(paper_id=paper.id, **fields))
    else:
        for key, value in fields.items():
            setattr(existing, key, value)
