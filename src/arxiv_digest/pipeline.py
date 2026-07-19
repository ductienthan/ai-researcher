"""Orchestration + CLI entrypoint.

    python -m arxiv_digest.pipeline discover [--date YYYY-MM-DD]
    python -m arxiv_digest.pipeline acquire  [--limit N]
    python -m arxiv_digest.pipeline extract  [--limit N]
    python -m arxiv_digest.pipeline scout     [--limit N]
    python -m arxiv_digest.pipeline route
    python -m arxiv_digest.pipeline analyze  [--limit N]
    python -m arxiv_digest.pipeline ask "<question>" [--allow-spend]

discover -> acquire -> extract are still the deterministic ETL stages.
scout -> route -> analyze are the agentic stages (docs/adr/0001-agentic-
pipeline.md): scout replaces local_llm (free, tool-using triage against
Ollama), route replaces the fixed top-N prefilter cutoff + budget guard
(deterministic allocator, not an LLM call), analyze replaces deep_llm
(bounded Haiku evidence-gathering + batched Sonnet synthesis). `ask` is
new -- an on-demand CLI Q&A agent over the DB, not part of the nightly
run. Every stage reads rows in its input status and writes the next,
resumable at any point — the status column is still the queue.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

from arxiv_digest.agents.ask import run_ask
from arxiv_digest.agents.analyst import run_analyst
from arxiv_digest.agents.router import run_router
from arxiv_digest.agents.scout import run_scout
from arxiv_digest.config import get_settings
from arxiv_digest.db import init_db, make_engine, make_session_factory
from arxiv_digest.errors import CircuitBreaker
from arxiv_digest.logging_config import configure_logging, get_logger
from arxiv_digest.stages.acquire import ArxivFetchClient, run_acquire
from arxiv_digest.stages.discover import DEFAULT_CATEGORIES, OAIPMHClient, run_discover
from arxiv_digest.stages.extract import run_extract


def cmd_discover(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="discover")
    settings = get_settings()

    target_date = (
        date.fromisoformat(args.date) if args.date else date.today() - timedelta(days=1)
    )

    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    client = OAIPMHClient(
        base_url=settings.arxiv_oai_base_url,
        user_agent=settings.arxiv_user_agent,
        min_interval_seconds=settings.arxiv_request_interval_seconds,
    )
    try:
        result = run_discover(
            session_factory,
            client,
            target_date,
            category_allowlist=frozenset(settings.arxiv_categories) or DEFAULT_CATEGORIES,
            set_specs=settings.arxiv_oai_sets,
            pdf_base_url=settings.arxiv_pdf_base_url,
        )
    finally:
        client.close()

    log.info(
        "discover.cli.done",
        run_id=result.run_id,
        upserted=result.upserted,
        new_versions=result.new_versions,
        skipped_category=result.skipped_category,
        deleted=result.deleted,
    )
    print(
        f"run {result.run_id}: {result.upserted} upserted "
        f"({result.new_versions} new versions), "
        f"{result.skipped_category} skipped (category), "
        f"{result.deleted} withdrawn"
    )


def cmd_acquire(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="acquire")
    settings = get_settings()

    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    client = ArxivFetchClient(
        user_agent=settings.arxiv_user_agent,
        min_interval_seconds=settings.arxiv_request_interval_seconds,
    )
    try:
        result = run_acquire(
            session_factory,
            client,
            data_dir=Path(settings.data_dir),
            eprint_base_url=settings.arxiv_eprint_base_url,
            pdf_base_url=settings.arxiv_pdf_base_url,
            limit=args.limit,
            circuit_breaker=CircuitBreaker(threshold=settings.acquire_circuit_breaker_threshold),
        )
    finally:
        client.close()

    log.info(
        "acquire.cli.done",
        run_id=result.run_id,
        acquired=result.acquired,
        withdrawn=result.withdrawn,
        failed=result.failed,
    )
    print(
        f"run {result.run_id}: {result.acquired} acquired, "
        f"{result.withdrawn} withdrawn, {result.failed} failed"
    )


def cmd_extract(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="extract")
    settings = get_settings()

    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    result = run_extract(session_factory, limit=args.limit)

    log.info(
        "extract.cli.done",
        run_id=result.run_id,
        extracted=result.extracted,
        deferred=result.deferred,
        failed=result.failed,
    )
    print(
        f"run {result.run_id}: {result.extracted} extracted, "
        f"{result.deferred} deferred (pdf-only/malformed), {result.failed} failed"
    )


def cmd_scout(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="scout")
    settings = get_settings()

    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    result = run_scout(
        session_factory,
        ollama_model=settings.ollama_model,
        ollama_host=settings.ollama_host,
        limit=args.limit,
    )

    log.info(
        "scout.cli.done",
        run_id=result.run_id,
        analyzed=result.analyzed,
        fallback_triage=result.fallback_triage,
        failed=result.failed,
    )
    print(
        f"run {result.run_id}: {result.analyzed} analyzed, "
        f"{result.fallback_triage} fallback triage, {result.failed} failed"
    )


def cmd_route(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="route")
    settings = get_settings()

    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    result = run_router(
        session_factory,
        daily_budget_usd=settings.daily_budget_usd,
        per_paper_ceiling_usd=settings.per_paper_ceiling_usd,
    )

    log.info(
        "route.cli.done",
        run_id=result.run_id,
        selected=result.selected,
        deferred_budget=result.deferred_budget,
        local_only=result.local_only,
    )
    print(
        f"run {result.run_id}: {result.selected} routed for deep dive, "
        f"{result.deferred_budget} deferred (budget), {result.local_only} local-only"
    )


def cmd_analyze(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="analyze")
    settings = get_settings()

    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    result = run_analyst(
        session_factory,
        anthropic_api_key=settings.anthropic_api_key,
        daily_budget_usd=settings.daily_budget_usd,
        per_paper_ceiling_usd=settings.per_paper_ceiling_usd,
        limit=args.limit,
    )

    log.info(
        "analyze.cli.done",
        run_id=result.run_id,
        gathered=result.gathered,
        synthesized=result.synthesized,
        deferred_budget=result.deferred_budget,
        failed=result.failed,
    )
    print(
        f"run {result.run_id}: {result.synthesized} synthesized, "
        f"{result.deferred_budget} deferred (budget), {result.failed} failed"
    )


def cmd_ask(args: argparse.Namespace) -> None:
    configure_logging()
    settings = get_settings()

    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    result = run_ask(
        session_factory,
        question=args.question,
        ollama_model=settings.ollama_model,
        ollama_host=settings.ollama_host,
        anthropic_api_key=settings.anthropic_api_key,
        daily_budget_usd=settings.daily_budget_usd,
        per_paper_ceiling_usd=settings.per_paper_ceiling_usd,
        allow_spend=args.allow_spend,
    )

    print(result.answer or "(no answer -- check logs / try --allow-spend if this needed a rerun)")
    if result.cost_usd:
        print(f"\n[cost: ${result.cost_usd:.4f}, {result.iterations_used} turns]")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="arxiv-digest")
    subparsers = parser.add_subparsers(required=True, dest="command")

    discover_parser = subparsers.add_parser(
        "discover", help="Stage 1 — OAI-PMH harvest for a given date"
    )
    discover_parser.add_argument("--date", help="YYYY-MM-DD, defaults to yesterday (UTC)")
    discover_parser.set_defaults(func=cmd_discover)

    acquire_parser = subparsers.add_parser(
        "acquire", help="Stage 3 — fetch PDF + source for 'discovered' papers"
    )
    acquire_parser.add_argument("--limit", type=int, default=None, help="max papers to fetch")
    acquire_parser.set_defaults(func=cmd_acquire)

    extract_parser = subparsers.add_parser(
        "extract", help="Stage 4 — LaTeX/equation extraction for 'acquired' papers"
    )
    extract_parser.add_argument("--limit", type=int, default=None, help="max papers to process")
    extract_parser.set_defaults(func=cmd_extract)

    scout_parser = subparsers.add_parser(
        "scout", help="Agentic triage + compression (free, local) for 'extracted' papers"
    )
    scout_parser.add_argument("--limit", type=int, default=None, help="max papers to process")
    scout_parser.set_defaults(func=cmd_scout)

    route_parser = subparsers.add_parser(
        "route",
        help="Deterministic budget allocator for 'locally_analyzed' papers (not an LLM call)",
    )
    route_parser.set_defaults(func=cmd_route)

    analyze_parser = subparsers.add_parser(
        "analyze", help="Paid deep dive (Haiku evidence-gather + batched Sonnet synthesis)"
    )
    analyze_parser.add_argument("--limit", type=int, default=None, help="max papers to process")
    analyze_parser.set_defaults(func=cmd_analyze)

    ask_parser = subparsers.add_parser(
        "ask", help="On-demand Q&A agent over the digest DB (not part of the nightly run)"
    )
    ask_parser.add_argument("question", help="what you want to know")
    ask_parser.add_argument(
        "--allow-spend",
        action="store_true",
        help="allow the agent to trigger a paid rerun_deep_dive if it decides one is warranted",
    )
    ask_parser.set_defaults(func=cmd_ask)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
