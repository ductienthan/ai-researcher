"""Generic bounded tool-call loop runner.

Both the scout (Ollama, free) and the analyst's evidence-gathering pass
(Claude Haiku, paid) share this loop -- the only difference is which
`ModelClient` they hand it and whether a `BudgetGuard` is attached. See
docs/adr/0001-agentic-pipeline.md.

The loop, per iteration:
1. If a BudgetGuard is attached and the client isn't local, project the
   next turn's cost and check it BEFORE sending -- not after. A blown
   budget mid-loop stops the loop, it doesn't get discovered afterwards.
2. Send the running `messages` + tool schemas to the model.
3. If the model asks for tool calls: dispatch each one against
   agents.tools.dispatch (never raises), log an AgentTrace row per call,
   append the results, go to 1.
4. If the model returns plain text: stop, return it.
5. If `max_iterations` is hit before either of the above: force one more
   call with tools removed so the model must answer with what it already
   has, rather than the loop erroring out and losing the paper entirely.

`messages` is a normalized, provider-agnostic structure -- a list of
`{"role": "user"|"assistant"|"tool", "content": ...}` dicts. Each
`ModelClient` implementation is responsible for translating this to and
from its provider's actual wire format (Ollama's chat API, Anthropic's
Messages API with tool_use/tool_result content blocks). That translation
lives in the concrete client classes (agents/scout.py's OllamaClient,
agents/analyst.py's AnthropicClient), not here -- this module never
imports `anthropic` or `ollama` directly.

Every model turn writes one TokenUsage row via metering.ledger, including
local turns (at cost_usd=0) -- so `avg_tool_calls_per_paper` and similar
loop-health diagnostics stay comparable across both providers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from sqlalchemy.orm import Session

from arxiv_digest.agents.tools import Tool, dispatch, schemas_for
from arxiv_digest.metering.budget import BudgetExceededError, BudgetGuard
from arxiv_digest.metering.ledger import record_usage
from arxiv_digest.models import AgentTrace

Message = dict[str, Any]
ToolCall = dict[str, Any]  # {"id": str, "name": str, "args": dict}


@dataclass
class ModelTurn:
    """One model response, normalized across providers."""

    stop_reason: str  # 'tool_use' | 'end_turn' | 'max_tokens'
    text: str | None
    tool_calls: list[ToolCall]
    input_tokens: int
    output_tokens: int
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    cache_ttl: str | None = None
    request_id: str | None = None
    latency_ms: int | None = None


class ModelClient(Protocol):
    """Adapter interface implemented once per provider. `provider` must be
    exactly 'local' or 'anthropic' -- metering.ledger.record_usage branches
    on that string to skip rate lookup for local calls."""

    provider: str
    model: str

    def send(self, messages: list[Message], tool_schemas: list[dict[str, Any]]) -> ModelTurn: ...

    def project_cost_usd(
        self, messages: list[Message], tool_schemas: list[dict[str, Any]]
    ) -> float:
        """Pre-flight estimate for the NEXT turn (e.g. via Anthropic's free
        /v1/messages/count_tokens). Local clients should return 0.0
        unconditionally -- the loop skips the budget check for them anyway,
        but a client that's honest about its own cost is cheap insurance."""
        ...


@dataclass
class LoopResult:
    final_text: str | None
    iterations_used: int
    stopped_reason: str  # 'end_turn' | 'max_iterations' | 'budget_exceeded'
    total_cost_usd: float = 0.0


def run_bounded_loop(
    session: Session,
    *,
    client: ModelClient,
    user_message: str,
    tool_names: list[str],
    max_iterations: int,
    run_id: str,
    agent_name: str,
    paper_id: int | None = None,
    stage: str | None = None,
    budget_guard: BudgetGuard | None = None,
    tool_registry: dict[str, Tool] | None = None,
) -> LoopResult:
    """`system_prompt` is deliberately not a parameter here -- each agent
    (scout/analyst/ask) owns its own prompt text and passes it as part of
    `user_message` or via its ModelClient's own construction, since prompt
    wording is exactly the kind of per-agent detail this generic runner
    shouldn't need to know about.

    `tool_registry` defaults to agents.tools.READ_ONLY_TOOLS (via
    schemas_for/dispatch's own defaulting) -- pass a custom registry only
    when an agent adds tools beyond the shared read-only library, e.g.
    agents/ask.py's paid `rerun_deep_dive` tool, which must never leak
    into the shared registry other agents draw from."""
    stage = stage or agent_name
    tool_schemas = schemas_for(tool_names, registry=tool_registry)
    messages: list[Message] = [{"role": "user", "content": user_message}]
    total_cost = 0.0

    for iteration in range(1, max_iterations + 1):
        if budget_guard is not None and client.provider != "local":
            projected = client.project_cost_usd(messages, tool_schemas)
            try:
                budget_guard.check(projected_cost_usd=projected, paper_id=paper_id)
            except BudgetExceededError:
                _trace(
                    session, run_id, paper_id, agent_name, iteration, "stop_reason",
                    result_summary="budget_exceeded before turn",
                )
                return LoopResult(
                    final_text=None, iterations_used=iteration - 1,
                    stopped_reason="budget_exceeded", total_cost_usd=total_cost,
                )

        turn = client.send(messages, tool_schemas)
        usage_row = record_usage(
            session,
            run_id=run_id,
            stage=stage,
            provider=client.provider,
            model=client.model,
            paper_id=paper_id,
            request_id=turn.request_id,
            input_tokens=turn.input_tokens,
            output_tokens=turn.output_tokens,
            cache_creation_input_tokens=turn.cache_creation_input_tokens,
            cache_read_input_tokens=turn.cache_read_input_tokens,
            cache_ttl=turn.cache_ttl,
            latency_ms=turn.latency_ms,
        )
        total_cost += usage_row.cost_usd

        if turn.stop_reason != "tool_use" or not turn.tool_calls:
            _trace(
                session, run_id, paper_id, agent_name, iteration, "model_text",
                result_summary=(turn.text or "")[:500],
            )
            return LoopResult(
                final_text=turn.text, iterations_used=iteration,
                stopped_reason="end_turn", total_cost_usd=total_cost,
            )

        messages.append({"role": "assistant", "content": turn.tool_calls})
        tool_results = []
        for call in turn.tool_calls:
            _trace(
                session, run_id, paper_id, agent_name, iteration, "tool_call",
                tool_name=call["name"], tool_args=call["args"],
            )
            result = dispatch(session, call["name"], call["args"], registry=tool_registry)
            _trace(
                session, run_id, paper_id, agent_name, iteration, "tool_result",
                tool_name=call["name"], result_summary=str(result)[:500],
            )
            tool_results.append({"tool_call_id": call["id"], "content": result})
        messages.append({"role": "tool", "content": tool_results})

    # max_iterations reached: force a final answer with tools stripped
    # rather than erroring out. A degraded answer beats silently dropping
    # the paper -- see module docstring step 5.
    final_turn = client.send(messages, [])
    _trace(
        session, run_id, paper_id, agent_name, max_iterations + 1, "stop_reason",
        result_summary="max_iterations reached, forced final answer",
    )
    return LoopResult(
        final_text=final_turn.text, iterations_used=max_iterations,
        stopped_reason="max_iterations", total_cost_usd=total_cost,
    )


def _trace(
    session: Session,
    run_id: str,
    paper_id: int | None,
    agent_name: str,
    iteration: int,
    role: str,
    *,
    tool_name: str | None = None,
    tool_args: dict[str, Any] | None = None,
    result_summary: str | None = None,
) -> None:
    session.add(
        AgentTrace(
            run_id=run_id,
            paper_id=paper_id,
            agent_name=agent_name,
            iteration=iteration,
            role=role,
            tool_name=tool_name,
            tool_args=tool_args,
            result_summary=result_summary,
        )
    )
    session.flush()
