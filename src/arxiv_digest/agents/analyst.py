"""Analyst agent -- paid deep-dive, split into a cheap Haiku loop and one
batched Sonnet synthesis call. See docs/adr/0001-agentic-pipeline.md §3.

Two phases, run back to back across the whole batch of routed papers:

1. **Evidence-gathering** (Haiku, synchronous, bounded at
   MAX_GATHER_ITERATIONS tool round-trips per paper). Reuses the read-only
   tools (agents/tools.py) to check whatever the scout's condensed_doc
   didn't already resolve -- a flagged equation, a specific section, or
   whether the method resembles prior work. Budget-guarded PER TURN via
   agents/loop.py, not just once before the paper starts. A paper that
   blows budget mid-loop is marked 'deferred_budget' and skipped, never
   failed -- the digest must never fail because of cost.
2. **Synthesis** (Sonnet 5, one call per paper, submitted together as a
   single Batch API request once every paper's evidence-gathering has
   finished). This is the one part of the agentic redesign that keeps the
   original Phase 6 discount: synthesis doesn't need further tool calls,
   so batching it is free money the evidence-gathering loop can't claim
   (that loop needs a synchronous round-trip to decide its next tool
   call, which Batch API can't do).

TODOs before the first real run against a live account -- none of this has
been smoke-tested against actual API keys/network:
- Verify `anthropic.Anthropic().messages.create()` response shape
  (content block types, usage fields incl. cache_creation/read tokens)
  against the installed anthropic>=0.34 SDK.
- Verify the Batch API surface (`client.messages.batches.create/retrieve/
  results`) against that same SDK version -- this has changed across
  releases and the request/response shapes below are a best-effort
  sketch, not a copy from a working example.
- Replace `AnthropicHaikuClient.project_cost_usd`'s fixed estimate with a
  real `POST /v1/messages/count_tokens` pre-flight call.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import anthropic
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.agents.loop import ModelTurn, run_bounded_loop
from arxiv_digest.errors import log_pipeline_error
from arxiv_digest.logging_config import get_logger
from arxiv_digest.metering.budget import BudgetExceededError, BudgetGuard
from arxiv_digest.metering.ledger import record_usage
from arxiv_digest.metering.rates import compute_cost_usd
from arxiv_digest.models import AgentTrace, DeepAnalysis, LocalAnalysis, Paper

GATHER_MODEL = "claude-haiku-4-5-20251001"
SYNTHESIS_MODEL = "claude-sonnet-5"
GATHER_TOOL_NAMES = ["get_equations", "get_section", "get_similar_papers"]
MAX_GATHER_ITERATIONS = 3  # the one place a real multi-turn tool loop touches the paid API

GATHER_SYSTEM_PROMPT = """You're gathering evidence to write a deep-dive analysis of an \
arXiv paper for a personal research digest reader who wants to know: what's the \
algorithm, what's actually new, what would break it, is it worth reading in full. You \
already have the paper's condensed doc. Use get_equations, get_section, or \
get_similar_papers ONLY for specific gaps the condensed doc leaves open -- e.g. a \
flagged equation it references but doesn't explain, or checking whether the method \
resembles prior work worth comparing against. Keep it to a few calls at most. When \
you're done, respond with a short plain-text summary of what you found (not JSON) -- \
this feeds a separate synthesis step, it is not the final digest entry."""

SYNTHESIS_SYSTEM_PROMPT = """You write the deep-dive entry for a personal arXiv research \
digest, given a paper's condensed doc and evidence-gathering notes. Respond with ONLY a \
JSON object matching exactly this schema, no other text, no markdown fences:
{
  "algorithm_summary": str, "novelty_assessment": str,
  "equation_explanations": [{"equation_id": str, "explanation": str}],
  "what_would_break_it": str, "read_in_full_verdict": bool
}"""


class AnthropicHaikuClient:
    """ModelClient adapter (agents/loop.py) for the evidence-gathering
    loop. `provider = 'anthropic'` -- metering.ledger prices every turn."""

    provider = "anthropic"
    model = GATHER_MODEL

    def __init__(self, api_key: str) -> None:
        self._client = anthropic.Anthropic(api_key=api_key)

    def send(self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> ModelTurn:
        anthropic_tools = [
            {"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
            for t in tool_schemas
        ]
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=1024,
            system=GATHER_SYSTEM_PROMPT,
            messages=_to_anthropic_messages(messages),
        )
        if anthropic_tools:
            kwargs["tools"] = anthropic_tools

        start = time.monotonic()
        response = self._client.messages.create(**kwargs)
        latency_ms = int((time.monotonic() - start) * 1000)

        tool_calls = [
            {"id": b.id, "name": b.name, "args": b.input} for b in response.content if b.type == "tool_use"
        ]
        text = "\n".join(b.text for b in response.content if b.type == "text") or None

        return ModelTurn(
            stop_reason="tool_use" if response.stop_reason == "tool_use" else "end_turn",
            text=text,
            tool_calls=tool_calls,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cache_creation_input_tokens=getattr(response.usage, "cache_creation_input_tokens", 0) or 0,
            cache_read_input_tokens=getattr(response.usage, "cache_read_input_tokens", 0) or 0,
            latency_ms=latency_ms,
        )

    def project_cost_usd(self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]) -> float:
        # Conservative fixed estimate for a typical evidence-gathering turn
        # (condensed doc + tool schemas in, short text/tool-call out) until
        # this is swapped for a real count_tokens pre-flight call.
        return compute_cost_usd(model=self.model, input_tokens=1500, output_tokens=200)


def _to_anthropic_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate agents/loop.py's normalized messages into the Anthropic
    Messages API's content-block format."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "tool":
            content = [
                {"type": "tool_result", "tool_use_id": r["tool_call_id"], "content": json.dumps(r["content"])}
                for r in m["content"]
            ]
            out.append({"role": "user", "content": content})
        elif m["role"] == "assistant" and isinstance(m["content"], list):
            content = [
                {"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["args"]}
                for c in m["content"]
            ]
            out.append({"role": "assistant", "content": content})
        else:
            out.append(m)
    return out


@dataclass
class PendingSynthesis:
    paper_id: int
    arxiv_id: str
    custom_id: str
    prompt: str
    evidence_gathered: list[dict[str, Any]]


class AnthropicBatchClient:
    """Wraps the Anthropic Batch API for the synthesis step -- one
    request per paper, submitted together after every paper's
    evidence-gathering loop has finished, so the whole night's synthesis
    calls get the 50% batch discount plus 1h prompt caching on the shared
    system prompt (Phase 6 of the original design, preserved here)."""

    def __init__(
        self,
        api_key: str,
        poll_interval_seconds: float = 30.0,
        poll_timeout_seconds: float = 3600.0,
    ) -> None:
        self._client = anthropic.Anthropic(api_key=api_key)
        self._poll_interval = poll_interval_seconds
        self._poll_timeout = poll_timeout_seconds

    def submit(self, pending: list[PendingSynthesis]) -> str:
        requests = [
            {
                "custom_id": item.custom_id,
                "params": {
                    "model": SYNTHESIS_MODEL,
                    "max_tokens": 1500,
                    "system": [
                        {
                            "type": "text",
                            "text": SYNTHESIS_SYSTEM_PROMPT,
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        }
                    ],
                    "messages": [{"role": "user", "content": item.prompt}],
                },
            }
            for item in pending
        ]
        batch = self._client.messages.batches.create(requests=requests)
        return batch.id

    def poll_until_complete(self, batch_id: str) -> dict[str, dict[str, Any]]:
        waited = 0.0
        while True:
            batch = self._client.messages.batches.retrieve(batch_id)
            if batch.processing_status == "ended":
                break
            if waited >= self._poll_timeout:
                raise TimeoutError(f"batch {batch_id} did not complete within {self._poll_timeout}s")
            time.sleep(self._poll_interval)
            waited += self._poll_interval

        results: dict[str, dict[str, Any]] = {}
        for entry in self._client.messages.batches.results(batch_id):
            if entry.result.type != "succeeded":
                results[entry.custom_id] = {"error": entry.result.type}
                continue
            message = entry.result.message
            text = "".join(b.text for b in message.content if b.type == "text")
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                results[entry.custom_id] = {"error": "invalid_json"}
                continue
            results[entry.custom_id] = {
                "parsed": parsed,
                "input_tokens": message.usage.input_tokens,
                "output_tokens": message.usage.output_tokens,
                "cache_read_input_tokens": getattr(message.usage, "cache_read_input_tokens", 0) or 0,
            }
        return results


@dataclass
class AnalystResult:
    run_id: str
    gathered: int = 0
    deferred_budget: int = 0
    synthesized: int = 0
    failed: int = 0


def run_analyst(
    session_factory: sessionmaker[Session],
    anthropic_api_key: str,
    daily_budget_usd: float,
    per_paper_ceiling_usd: float,
    limit: int | None = None,
) -> AnalystResult:
    run_id = str(uuid4())
    log = get_logger(stage="analyst", run_id=run_id)
    result = AnalystResult(run_id=run_id)
    gather_client = AnthropicHaikuClient(api_key=anthropic_api_key)

    session = session_factory()
    pending: list[PendingSynthesis] = []
    try:
        guard = BudgetGuard(
            session, daily_budget_usd=daily_budget_usd, per_paper_ceiling_usd=per_paper_ceiling_usd
        )

        query = select(Paper).where(Paper.status == "routed_for_deep_dive")
        if limit:
            query = query.limit(limit)
        papers = session.execute(query).scalars().all()

        for paper in papers:
            local = session.get(LocalAnalysis, paper.id)
            condensed_doc = (local.condensed_doc if local and local.condensed_doc else paper.abstract)

            loop_result = run_bounded_loop(
                session,
                client=gather_client,
                user_message=f"{GATHER_SYSTEM_PROMPT}\n\nCondensed doc:\n{condensed_doc}",
                tool_names=GATHER_TOOL_NAMES,
                max_iterations=MAX_GATHER_ITERATIONS,
                run_id=run_id,
                agent_name="analyst_gather",
                paper_id=paper.id,
                stage="analyst_gather",
                budget_guard=guard,
            )
            if loop_result.stopped_reason == "budget_exceeded":
                paper.status = "deferred_budget"
                result.deferred_budget += 1
                session.commit()
                log.info("analyst.paper.deferred_budget", arxiv_id=paper.arxiv_id)
                continue

            trace_rows = session.execute(
                select(AgentTrace).where(
                    AgentTrace.run_id == run_id,
                    AgentTrace.paper_id == paper.id,
                    AgentTrace.role == "tool_call",
                )
            ).scalars().all()
            evidence_gathered = [{"tool": t.tool_name, "args": t.tool_args} for t in trace_rows]

            pending.append(
                PendingSynthesis(
                    paper_id=paper.id,
                    arxiv_id=paper.arxiv_id,
                    custom_id=f"paper-{paper.id}",
                    prompt=_build_synthesis_prompt(condensed_doc, loop_result.final_text or ""),
                    evidence_gathered=evidence_gathered,
                )
            )
            result.gathered += 1
            session.commit()

        if not pending:
            log.info("analyst.complete", gathered=0, synthesized=0, deferred_budget=result.deferred_budget)
            return result

        batch_client = AnthropicBatchClient(api_key=anthropic_api_key)
        batch_id = batch_client.submit(pending)
        log.info("analyst.batch.submitted", batch_id=batch_id, count=len(pending))
        batch_results = batch_client.poll_until_complete(batch_id)

        for item in pending:
            outcome = batch_results.get(item.custom_id)
            paper = session.get(Paper, item.paper_id)
            if outcome is None or outcome.get("error"):
                paper.status = "failed_analyst"
                result.failed += 1
                log_pipeline_error(
                    session,
                    run_id=run_id,
                    paper_id=item.paper_id,
                    stage="analyst_synthesize",
                    error=RuntimeError(str(outcome)),
                    error_type="retryable",
                )
                log.error("analyst.paper.synthesis_failed", arxiv_id=item.arxiv_id, outcome=outcome)
                continue

            parsed = outcome["parsed"]
            session.add(
                DeepAnalysis(
                    paper_id=item.paper_id,
                    algorithm_summary=parsed.get("algorithm_summary"),
                    novelty_assessment=parsed.get("novelty_assessment"),
                    equation_explanations=parsed.get("equation_explanations"),
                    what_would_break_it=parsed.get("what_would_break_it"),
                    read_in_full_verdict=parsed.get("read_in_full_verdict", False),
                    evidence_gathered=item.evidence_gathered,
                    model_used=SYNTHESIS_MODEL,
                    is_batch=True,
                )
            )
            record_usage(
                session,
                run_id=run_id,
                stage="analyst_synthesize",
                provider="anthropic",
                model=SYNTHESIS_MODEL,
                paper_id=item.paper_id,
                input_tokens=outcome["input_tokens"],
                output_tokens=outcome["output_tokens"],
                cache_read_input_tokens=outcome.get("cache_read_input_tokens", 0),
                is_batch=True,
            )
            paper.status = "deep_analyzed"
            result.synthesized += 1

        session.commit()
    finally:
        session.close()

    log.info(
        "analyst.complete",
        gathered=result.gathered,
        synthesized=result.synthesized,
        deferred_budget=result.deferred_budget,
        failed=result.failed,
    )
    return result


def _build_synthesis_prompt(condensed_doc: str, gather_notes: str) -> str:
    return (
        f"{SYNTHESIS_SYSTEM_PROMPT}\n\n"
        f"Condensed doc:\n{condensed_doc}\n\n"
        f"Evidence-gathering notes:\n{gather_notes}"
    )


def run_single_deep_dive(
    session: Session,
    paper: Paper,
    anthropic_api_key: str,
    run_id: str,
    budget_guard: BudgetGuard,
) -> DeepAnalysis:
    """Synchronous, non-batched version of the two-phase pipeline above,
    for exactly one paper. Used by the ask agent's `rerun_deep_dive` tool
    (agents/ask.py), where a human is waiting on an answer right now and
    the Batch API's async turnaround isn't acceptable. Same Haiku-gather +
    Sonnet-synthesis cost per paper as the batch path, just without the
    50% batch discount on synthesis -- that discount is the price of
    "tonight's batch", not "right now"."""
    gather_client = AnthropicHaikuClient(api_key=anthropic_api_key)
    local = session.get(LocalAnalysis, paper.id)
    condensed_doc = local.condensed_doc if local and local.condensed_doc else paper.abstract

    loop_result = run_bounded_loop(
        session,
        client=gather_client,
        user_message=f"{GATHER_SYSTEM_PROMPT}\n\nCondensed doc:\n{condensed_doc}",
        tool_names=GATHER_TOOL_NAMES,
        max_iterations=MAX_GATHER_ITERATIONS,
        run_id=run_id,
        agent_name="analyst_gather",
        paper_id=paper.id,
        stage="analyst_gather",
        budget_guard=budget_guard,
    )
    if loop_result.stopped_reason == "budget_exceeded":
        raise BudgetExceededError(f"evidence-gathering for {paper.arxiv_id} exceeded budget")

    prompt = _build_synthesis_prompt(condensed_doc, loop_result.final_text or "")
    projected = compute_cost_usd(model=SYNTHESIS_MODEL, input_tokens=2000, output_tokens=800)
    budget_guard.check(projected_cost_usd=projected, paper_id=paper.id)

    client = anthropic.Anthropic(api_key=anthropic_api_key)
    response = client.messages.create(
        model=SYNTHESIS_MODEL,
        max_tokens=1500,
        system=SYNTHESIS_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in response.content if b.type == "text")
    parsed = json.loads(text)

    record_usage(
        session,
        run_id=run_id,
        stage="analyst_synthesize_sync",
        provider="anthropic",
        model=SYNTHESIS_MODEL,
        paper_id=paper.id,
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        is_batch=False,
    )

    fields = dict(
        algorithm_summary=parsed.get("algorithm_summary"),
        novelty_assessment=parsed.get("novelty_assessment"),
        equation_explanations=parsed.get("equation_explanations"),
        what_would_break_it=parsed.get("what_would_break_it"),
        read_in_full_verdict=parsed.get("read_in_full_verdict", False),
        evidence_gathered=[],
        model_used=SYNTHESIS_MODEL,
        is_batch=False,
    )
    deep = session.get(DeepAnalysis, paper.id)
    if deep is None:
        deep = DeepAnalysis(paper_id=paper.id, **fields)
        session.add(deep)
    else:
        for key, value in fields.items():
            setattr(deep, key, value)
    paper.status = "deep_analyzed"
    session.commit()
    return deep
