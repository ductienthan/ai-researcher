"""Orchestration + CLI entrypoint.

    python -m arxiv_digest.pipeline discover  [--date YYYY-MM-DD]
    python -m arxiv_digest.pipeline prefilter [--top-n N] [--limit N]
    python -m arxiv_digest.pipeline acquire   [--limit N]
    python -m arxiv_digest.pipeline extract   [--limit N]
    python -m arxiv_digest.pipeline scout     [--limit N]
    python -m arxiv_digest.pipeline route
    python -m arxiv_digest.pipeline analyze  [--limit N]
    python -m arxiv_digest.pipeline digest   [--date YYYY-MM-DD]
    python -m arxiv_digest.pipeline serve
    python -m arxiv_digest.pipeline ask "<question>" [--allow-spend]

discover -> prefilter -> acquire -> extract are the deterministic ETL
stages. prefilter (Phase 3) is a free embedding-similarity cut on
bandwidth/download cost, run before Acquire ever fetches a PDF. scout ->
route -> analyze are the agentic stages (docs/adr/0001-agentic-pipeline.md):
scout replaces local_llm (free, tool-using triage against Ollama), route
is a *separate* deterministic allocator that budgets which of scout's
survivors can afford a paid deep dive today (a different top-N than
prefilter's -- prefilter cuts on relevance/bandwidth before any LLM has
seen the paper, route cuts on dollars after the scout already has),
analyze replaces deep_llm (bounded Haiku evidence-gathering + batched
Sonnet synthesis). `ask` is new -- an on-demand CLI Q&A agent over the DB,
not part of the nightly run. Every stage reads rows in its input status
and writes the next, resumable at any point — the status column is still
the queue.
"""

from __future__ import annotations

import argparse
import time
from datetime import date, timedelta
from pathlib import Path

from arxiv_digest.agents.ask import run_ask
from arxiv_digest.agents.analyst import run_analyst
from arxiv_digest.agents.router import run_router
from arxiv_digest.agents.scout import run_scout
from arxiv_digest.agents.weekly import run_weekly_synthesis
from arxiv_digest.config import get_settings
from arxiv_digest.db import init_db, make_engine, make_session_factory
from arxiv_digest.errors import CircuitBreaker
from arxiv_digest.feedback import precision_report, record_feedback
from arxiv_digest.logging_config import configure_logging, get_logger
from arxiv_digest.stages.acquire import ArxivFetchClient, run_acquire
from arxiv_digest.stages.digest import run_digest
from arxiv_digest.stages.discover import DEFAULT_CATEGORIES, OAIPMHClient, run_discover
from arxiv_digest.stages.extract import run_extract
from arxiv_digest.stages.prefilter import run_prefilter
from arxiv_digest.stages.reproducibility import run_reproducibility_check, run_verify_code_links
from arxiv_digest.watches import add_watch, list_watches, remove_watch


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


def cmd_prefilter(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="prefilter")
    settings = get_settings()

    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    result = run_prefilter(session_factory, top_n=args.top_n, limit=args.limit)

    log.info(
        "prefilter.cli.done",
        run_id=result.run_id,
        embedded=result.embedded,
        kept=result.kept,
        filtered_out=result.filtered_out,
    )
    print(
        f"run {result.run_id}: {result.embedded} embedded, "
        f"{result.kept} kept (prefiltered), {result.filtered_out} filtered out"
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

    result = run_extract(
        session_factory,
        limit=args.limit,
        ollama_model=settings.ollama_model,
        ollama_host=settings.ollama_host,
    )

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


def cmd_digest(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="digest")
    settings = get_settings()

    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    target_date = date.fromisoformat(args.date) if args.date else None
    result = run_digest(
        session_factory,
        target_date=target_date,
        output_dir=settings.digests_dir,
        slack_webhook_url=settings.slack_webhook_url,
    )

    log.info(
        "digest.cli.done",
        run_id=result.run_id,
        target_date=result.target_date.isoformat(),
        path=result.path,
        delivered=result.delivered,
    )
    print(f"digest for {result.target_date.isoformat()} written to {result.path}")


def cmd_weekly(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="weekly")
    settings = get_settings()

    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    week_end = date.fromisoformat(args.week_end) if args.week_end else None
    result = run_weekly_synthesis(
        session_factory,
        anthropic_api_key=settings.anthropic_api_key,
        daily_budget_usd=settings.daily_budget_usd,
        per_paper_ceiling_usd=settings.per_paper_ceiling_usd,
        week_end=week_end,
    )

    log.info(
        "weekly.cli.done",
        run_id=result.run_id,
        clusters=result.clusters,
        deferred_budget=result.deferred_budget,
        path=result.path,
    )
    print(
        f"weekly digest for {result.week_start.isoformat()}..{result.week_end.isoformat()}: "
        f"{result.clusters} clusters, {result.deferred_budget} deferred (budget), "
        f"written to {result.path}"
    )


def _run_nightly_pipeline() -> None:
    """One full discover -> prefilter -> acquire -> extract -> scout ->
    route -> analyze -> digest pass -- what `serve`'s cron job actually
    runs each night, instead of 8 separate manual CLI invocations. Each
    stage already isolates its own per-item failures (§8.1); a stage that
    raises here (e.g. Ollama down, per agents/scout.py's abort-the-run
    policy) stops the rest of tonight's run, which is the right call --
    there's nothing useful for `analyze` to do if `scout` never ran."""
    log = get_logger(stage="nightly")
    settings = get_settings()

    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    target_date = date.today() - timedelta(days=1)

    oai_client = OAIPMHClient(
        base_url=settings.arxiv_oai_base_url,
        user_agent=settings.arxiv_user_agent,
        min_interval_seconds=settings.arxiv_request_interval_seconds,
    )
    try:
        run_discover(
            session_factory,
            oai_client,
            target_date,
            category_allowlist=frozenset(settings.arxiv_categories) or DEFAULT_CATEGORIES,
            set_specs=settings.arxiv_oai_sets,
            pdf_base_url=settings.arxiv_pdf_base_url,
        )
    finally:
        oai_client.close()

    run_prefilter(session_factory)

    fetch_client = ArxivFetchClient(
        user_agent=settings.arxiv_user_agent,
        min_interval_seconds=settings.arxiv_request_interval_seconds,
    )
    try:
        run_acquire(
            session_factory,
            fetch_client,
            data_dir=Path(settings.data_dir),
            eprint_base_url=settings.arxiv_eprint_base_url,
            pdf_base_url=settings.arxiv_pdf_base_url,
            circuit_breaker=CircuitBreaker(threshold=settings.acquire_circuit_breaker_threshold),
        )
    finally:
        fetch_client.close()

    run_extract(session_factory, ollama_model=settings.ollama_model, ollama_host=settings.ollama_host)
    run_scout(session_factory, ollama_model=settings.ollama_model, ollama_host=settings.ollama_host)
    run_router(
        session_factory,
        daily_budget_usd=settings.daily_budget_usd,
        per_paper_ceiling_usd=settings.per_paper_ceiling_usd,
    )
    run_analyst(
        session_factory,
        anthropic_api_key=settings.anthropic_api_key,
        daily_budget_usd=settings.daily_budget_usd,
        per_paper_ceiling_usd=settings.per_paper_ceiling_usd,
    )
    digest_result = run_digest(
        session_factory,
        target_date=target_date,
        output_dir=settings.digests_dir,
        slack_webhook_url=settings.slack_webhook_url,
    )
    log.info("nightly.complete", target_date=target_date.isoformat(), digest_path=digest_result.path)


def _run_weekly_pipeline() -> None:
    """Phase 12's cron job -- clusters the past week's papers and writes a
    field-level summary distinct from the nightly per-paper digest."""
    log = get_logger(stage="weekly")
    settings = get_settings()
    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    result = run_weekly_synthesis(
        session_factory,
        anthropic_api_key=settings.anthropic_api_key,
        daily_budget_usd=settings.daily_budget_usd,
        per_paper_ceiling_usd=settings.per_paper_ceiling_usd,
    )
    log.info("weekly.scheduled.complete", clusters=result.clusters, path=result.path)


def cmd_serve(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="serve")
    settings = get_settings()

    from apscheduler.schedulers.background import BackgroundScheduler
    from apscheduler.triggers.cron import CronTrigger

    scheduler = BackgroundScheduler(timezone=settings.digest_timezone)
    scheduler.add_job(
        _run_nightly_pipeline,
        trigger=CronTrigger.from_crontab(settings.digest_schedule_cron, timezone=settings.digest_timezone),
        id="nightly",
    )
    scheduler.add_job(
        _run_weekly_pipeline,
        trigger=CronTrigger.from_crontab(settings.weekly_schedule_cron, timezone=settings.digest_timezone),
        id="weekly",
    )
    scheduler.start()
    log.info(
        "serve.scheduler.started",
        nightly_cron=settings.digest_schedule_cron,
        weekly_cron=settings.weekly_schedule_cron,
        timezone=settings.digest_timezone,
    )
    print(
        f"scheduler started (nightly: {settings.digest_schedule_cron}, "
        f"weekly: {settings.weekly_schedule_cron}, tz: {settings.digest_timezone}); Ctrl+C to stop"
    )
    try:
        while True:
            time.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        scheduler.shutdown()
        log.info("serve.scheduler.stopped")


def cmd_feedback(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="feedback")
    settings = get_settings()
    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    with session_factory() as session:
        try:
            feedback = record_feedback(session, args.arxiv_id, args.signal)
        except ValueError as exc:
            print(f"error: {exc}")
            return

    log.info("feedback.cli.done", arxiv_id=args.arxiv_id, signal=args.signal)
    print(f"recorded {feedback.signal} for {args.arxiv_id}")


def cmd_feedback_precision(args: argparse.Namespace) -> None:
    configure_logging()
    settings = get_settings()
    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    with session_factory() as session:
        report = precision_report(session)

    print(
        f"up={report['up_count']} down={report['down_count']} "
        f"mean_prefilter_score_up={report['mean_prefilter_score_up']} "
        f"mean_prefilter_score_down={report['mean_prefilter_score_down']} "
        f"separation={report['separation']}"
    )


def cmd_repro(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="repro")
    settings = get_settings()
    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    result = run_reproducibility_check(session_factory, limit=args.limit)

    log.info("repro.cli.done", run_id=result.run_id, scanned=result.scanned, found=result.found)
    print(f"run {result.run_id}: {result.scanned} scanned, {result.found} code link(s) found")


def cmd_verify_code_links(args: argparse.Namespace) -> None:
    configure_logging()
    log = get_logger(stage="verify_code_links")
    settings = get_settings()
    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    result = run_verify_code_links(session_factory, limit=args.limit)

    log.info(
        "verify_code_links.cli.done",
        run_id=result.run_id,
        checked=result.checked,
        verified_ok=result.verified_ok,
    )
    print(f"run {result.run_id}: {result.checked} checked, {result.verified_ok} resolved OK")


def cmd_watch_add(args: argparse.Namespace) -> None:
    configure_logging()
    settings = get_settings()
    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    with session_factory() as session:
        watch = add_watch(session, args.type, args.value, boost_weight=args.boost_weight)
    print(f"added watch #{watch.id}: {watch.type}={watch.value!r} (boost {watch.boost_weight})")


def cmd_watch_list(args: argparse.Namespace) -> None:
    configure_logging()
    settings = get_settings()
    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    with session_factory() as session:
        watches = list_watches(session)
    if not watches:
        print("no watches configured")
        return
    for watch in watches:
        print(f"#{watch.id} {watch.type}={watch.value!r} boost={watch.boost_weight}")


def cmd_watch_remove(args: argparse.Namespace) -> None:
    configure_logging()
    settings = get_settings()
    engine = make_engine(settings.database_url)
    init_db(engine)
    session_factory = make_session_factory(engine)

    with session_factory() as session:
        removed = remove_watch(session, args.watch_id)
    print(f"removed watch #{args.watch_id}" if removed else f"no watch #{args.watch_id}")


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
        semantic_scholar_base_url=settings.semantic_scholar_base_url,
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

    prefilter_parser = subparsers.add_parser(
        "prefilter", help="Stage 2 — embed + score 'discovered' papers, keep top-N/day"
    )
    prefilter_parser.add_argument("--top-n", type=int, default=40, help="papers to keep per day")
    prefilter_parser.add_argument("--limit", type=int, default=None, help="max papers to process")
    prefilter_parser.set_defaults(func=cmd_prefilter)

    acquire_parser = subparsers.add_parser(
        "acquire", help="Stage 3 — fetch PDF + source for 'prefiltered' papers"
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

    digest_parser = subparsers.add_parser(
        "digest", help="Stage 7 — render + deliver the markdown digest for a date"
    )
    digest_parser.add_argument("--date", help="YYYY-MM-DD, defaults to yesterday (UTC)")
    digest_parser.set_defaults(func=cmd_digest)

    serve_parser = subparsers.add_parser(
        "serve", help="Run the full nightly + weekly pipeline on a cron schedule and block"
    )
    serve_parser.set_defaults(func=cmd_serve)

    weekly_parser = subparsers.add_parser(
        "weekly", help="Phase 12 — cluster the past week's papers and write a theme summary"
    )
    weekly_parser.add_argument("--week-end", help="YYYY-MM-DD, defaults to yesterday (UTC)")
    weekly_parser.set_defaults(func=cmd_weekly)

    repro_parser = subparsers.add_parser(
        "repro", help="Phase 13 — regex scan for code-repo links (free, no LLM call)"
    )
    repro_parser.add_argument("--limit", type=int, default=None, help="max papers to scan")
    repro_parser.set_defaults(func=cmd_repro)

    verify_code_links_parser = subparsers.add_parser(
        "verify-code-links", help="Phase 13 — HEAD-check detected code links (not part of the nightly run)"
    )
    verify_code_links_parser.add_argument("--limit", type=int, default=None, help="max links to check")
    verify_code_links_parser.set_defaults(func=cmd_verify_code_links)

    watch_parser = subparsers.add_parser(
        "watch", help="Phase 11 — manage author/topic watches that boost priority_score"
    )
    watch_subparsers = watch_parser.add_subparsers(required=True, dest="watch_command")

    watch_add_parser = watch_subparsers.add_parser("add", help="add a watch")
    watch_add_parser.add_argument("type", choices=["author", "topic"])
    watch_add_parser.add_argument("value", help="author keyname or topic keyword")
    watch_add_parser.add_argument("--boost-weight", type=float, default=0.2)
    watch_add_parser.set_defaults(func=cmd_watch_add)

    watch_list_parser = watch_subparsers.add_parser("list", help="list watches")
    watch_list_parser.set_defaults(func=cmd_watch_list)

    watch_remove_parser = watch_subparsers.add_parser("remove", help="remove a watch by id")
    watch_remove_parser.add_argument("watch_id", type=int)
    watch_remove_parser.set_defaults(func=cmd_watch_remove)

    feedback_parser = subparsers.add_parser(
        "feedback", help="Phase 14 — record a thumbs-up/down signal for a paper"
    )
    feedback_parser.add_argument("signal", choices=["up", "down"])
    feedback_parser.add_argument("arxiv_id")
    feedback_parser.set_defaults(func=cmd_feedback)

    feedback_precision_parser = subparsers.add_parser(
        "feedback-precision", help="Phase 14 — compare prefilter_score for up- vs down-voted papers"
    )
    feedback_precision_parser.set_defaults(func=cmd_feedback_precision)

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
