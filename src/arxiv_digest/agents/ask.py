"""Ask agent -- on-demand CLI Q&A over the digest DB.

`python -m arxiv_digest.pipeline ask "<question>"` (pipeline.py cmd_ask).
Free by default: the client is the same local Ollama model the scout
uses, since most questions ("what got flagged yesterday", "show me papers
about X") are pure DB lookups a free local model handles fine. Bounded at
MAX_ITERATIONS -- more generous than the analyst's
evidence-gathering loop (8 vs 3) since this is one user-triggered question,
not a per-paper step multiplied across a whole night's batch, but still
bounded: an open-ended agent with no ceiling is exactly the failure mode
docs/adr/0001 rejected for the analyst, and there's no reason to accept it
here just because a human is watching.

The one paid, side-effecting tool -- `rerun_deep_dive` -- is NOT in
agents/tools.py's shared read-only library; it's assembled here, and only
added to the tool set when the caller passes `--allow-spend` on the CLI.
Even then, `BudgetGuard.check()` still enforces the daily/per-paper
ceiling regardless of what the model decides to do with the tool -- the
CLI flag grants permission to try, not permission to ignore budget.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.agents.analyst import SYNTHESIS_MODEL, run_single_deep_dive
from arxiv_digest.agents.cross_paper_tools import build_cross_paper_tools
from arxiv_digest.agents.loop import run_bounded_loop
from arxiv_digest.agents.scout import OllamaClient
from arxiv_digest.agents.tools import READ_ONLY_TOOLS, Tool
from arxiv_digest.logging_config import get_logger
from arxiv_digest.metering.budget import BudgetExceededError, BudgetGuard
from arxiv_digest.metering.rates import compute_cost_usd
from arxiv_digest.models import Paper

ASK_TOOL_NAMES = ["query_digest", "search_papers", "get_paper_detail", "get_spend_summary"]
MAX_ITERATIONS = 8

ASK_SYSTEM_PROMPT = """You answer questions about a personal arXiv research digest \
database -- papers discovered, their relevance/novelty scores, and deep-dive analyses \
where they exist. Use query_digest, search_papers, get_paper_detail, and \
get_spend_summary as needed. If a rerun_deep_dive tool is available and the user is \
clearly asking for a fresh or deeper analysis of a specific paper that doesn't have one \
yet, you may use it -- but it costs real money (a few cents), so only reach for it when \
the request is unambiguous, and mention in your final answer what it cost. If \
find_citing_papers or compare_papers tools are available, use them for questions about \
what cites a paper or how two papers differ -- compare_papers also costs a small amount, \
mention it in your answer when used. When you have an answer, respond in plain text, \
not JSON."""


def _rerun_deep_dive_tool(anthropic_api_key: str, guard: BudgetGuard, run_id: str, log) -> Tool:
    def handler(session: Session, *, arxiv_id: str) -> dict:
        paper = session.scalar(select(Paper).where(Paper.arxiv_id == arxiv_id))
        if paper is None:
            return {"error": f"no paper with arxiv_id={arxiv_id!r}"}
        projected = compute_cost_usd(model=SYNTHESIS_MODEL, input_tokens=3500, output_tokens=1000)
        try:
            guard.check(projected_cost_usd=projected, paper_id=paper.id)
        except BudgetExceededError as exc:
            return {"error": f"refused: {exc}"}
        log.info(
            "ask.rerun_deep_dive.spending", arxiv_id=arxiv_id, projected_cost_usd=round(projected, 4)
        )
        try:
            deep = run_single_deep_dive(session, paper, anthropic_api_key, run_id, guard)
        except BudgetExceededError as exc:
            return {"error": f"refused mid-run: {exc}"}
        return {
            "arxiv_id": arxiv_id,
            "algorithm_summary": deep.algorithm_summary,
            "novelty_assessment": deep.novelty_assessment,
            "read_in_full_verdict": deep.read_in_full_verdict,
            "estimated_cost_usd": round(projected, 4),
        }

    return Tool(
        name="rerun_deep_dive",
        description=(
            "Run a full paid deep-dive analysis (Haiku evidence-gathering + Sonnet "
            "synthesis, roughly a few cents) on one paper by arXiv ID, immediately -- "
            "not batched. Only use this when the user clearly asks for it."
        ),
        input_schema={
            "type": "object",
            "properties": {"arxiv_id": {"type": "string"}},
            "required": ["arxiv_id"],
        },
        handler=handler,
    )


@dataclass
class AskResult:
    answer: str | None
    iterations_used: int
    cost_usd: float


def run_ask(
    session_factory: sessionmaker[Session],
    question: str,
    ollama_model: str,
    ollama_host: str,
    anthropic_api_key: str,
    daily_budget_usd: float,
    per_paper_ceiling_usd: float,
    allow_spend: bool = False,
    semantic_scholar_base_url: str = "https://api.semanticscholar.org/graph/v1",
) -> AskResult:
    run_id = str(uuid4())
    log = get_logger(stage="ask", run_id=run_id)
    session = session_factory()
    try:
        guard = BudgetGuard(
            session, daily_budget_usd=daily_budget_usd, per_paper_ceiling_usd=per_paper_ceiling_usd
        )
        # Free by default -- the same local model the scout uses. Most
        # questions are DB lookups, not reasoning a bigger paid model
        # would do meaningfully better. `--allow-spend` doesn't change
        # this client; it only unlocks the rerun_deep_dive tool below.
        client = OllamaClient(model=ollama_model, host=ollama_host)

        tool_names = list(ASK_TOOL_NAMES)
        registry = dict(READ_ONLY_TOOLS)
        if allow_spend:
            spend_tool = _rerun_deep_dive_tool(anthropic_api_key, guard, run_id, log)
            registry[spend_tool.name] = spend_tool
            tool_names.append(spend_tool.name)

            for cross_paper_tool in build_cross_paper_tools(
                anthropic_api_key, guard, run_id, semantic_scholar_base_url, log
            ):
                registry[cross_paper_tool.name] = cross_paper_tool
                tool_names.append(cross_paper_tool.name)

        loop_result = run_bounded_loop(
            session,
            client=client,
            user_message=f"{ASK_SYSTEM_PROMPT}\n\nQuestion: {question}",
            tool_names=tool_names,
            max_iterations=MAX_ITERATIONS,
            run_id=run_id,
            agent_name="ask",
            stage="ask",
            budget_guard=guard,
            tool_registry=registry,
        )
        session.commit()
        log.info(
            "ask.complete",
            iterations_used=loop_result.iterations_used,
            cost_usd=round(loop_result.total_cost_usd, 4),
        )
        return AskResult(
            answer=loop_result.final_text,
            iterations_used=loop_result.iterations_used,
            cost_usd=loop_result.total_cost_usd,
        )
    finally:
        session.close()
