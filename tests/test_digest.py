"""Phase 7 tests for the Digest stage."""

from datetime import date, datetime, timezone

from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from arxiv_digest.api import app, get_session
from arxiv_digest.db import init_db, make_session_factory
from arxiv_digest.models import DeepAnalysis, LocalAnalysis, Paper, PipelineError, TokenUsage
from arxiv_digest.stages.digest import health_footer, render_markdown_digest, run_digest

DAY = date(2026, 7, 20)
DAY_START = datetime(2026, 7, 20, 12, tzinfo=timezone.utc)


def make_test_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    return make_session_factory(engine)


def seed_paper(session, arxiv_id: str, title: str) -> Paper:
    paper = Paper(
        arxiv_id=arxiv_id,
        title=title,
        abstract="a",
        authors=[],
        primary_category="cs.AI",
        categories=["cs.AI"],
        datestamp=DAY,
        status="deep_analyzed",
    )
    session.add(paper)
    session.flush()
    return paper


def test_render_markdown_digest_includes_deep_dive_and_local_only():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        deep_paper = seed_paper(session, "2507.00001", "Deep Dive Paper")
        session.add(
            LocalAnalysis(
                paper_id=deep_paper.id, one_line="a quick summary", relevance_score=0.9,
                deep_dive_worthy=True, priority_score=0.9,
            )
        )
        session.add(
            DeepAnalysis(
                paper_id=deep_paper.id,
                algorithm_summary="does X then Y",
                novelty_assessment="new twist on Z",
                equation_explanations=[{"equation_id": "eq_1", "explanation": "the loss term"}],
                what_would_break_it="non-stationary data",
                read_in_full_verdict=True,
                model_used="claude-sonnet-5",
            )
        )

        local_paper = seed_paper(session, "2507.00002", "Local Only Paper")
        local_paper.status = "local_only"
        session.add(
            LocalAnalysis(
                paper_id=local_paper.id, one_line="skippable", relevance_score=0.3,
                deep_dive_worthy=False, priority_score=0.3,
            )
        )
        session.commit()

        markdown = render_markdown_digest(session, DAY)

    assert "Deep Dive Paper" in markdown
    assert "does X then Y" in markdown
    assert "new twist on Z" in markdown
    assert "eq_1" in markdown
    assert "Read in full" in markdown
    assert "Local Only Paper" in markdown
    assert "skippable" in markdown
    assert "Run health for 2026-07-20" in markdown


def test_render_markdown_digest_empty_day_says_so():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        markdown = render_markdown_digest(session, DAY)
    assert "No analyzed papers" in markdown


def test_health_footer_computes_cost_tokens_and_cache_hit_ratio():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        session.add(
            TokenUsage(
                run_id="r1", stage="scout", provider="local", model="gemma4:12b",
                input_tokens=100, output_tokens=50, cost_usd=0.0, created_at=DAY_START,
            )
        )
        session.add(
            TokenUsage(
                run_id="r1", stage="analyst_synthesize", provider="anthropic", model="claude-sonnet-5",
                input_tokens=200, output_tokens=100, cache_read_input_tokens=800,
                cost_usd=0.0123, created_at=DAY_START,
            )
        )
        session.commit()

        footer = health_footer(session, DAY)

    assert "$0.0123" in footer
    assert "150 local" in footer
    assert "300 paid" in footer
    # cache_read=800 / (input_tokens 300 + cache_read 800 = 1100) = 72.73%
    assert "72.73%" in footer
    assert "Unresolved errors: 0" in footer


def test_health_footer_counts_unresolved_errors_only():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        session.add(
            PipelineError(
                run_id="r1", stage="acquire", error_class="RetryableError", error_type="retryable",
                message="boom", resolved=False, created_at=DAY_START,
            )
        )
        session.add(
            PipelineError(
                run_id="r1", stage="acquire", error_class="RetryableError", error_type="retryable",
                message="already fixed", resolved=True, created_at=DAY_START,
            )
        )
        session.commit()

        footer = health_footer(session, DAY)

    assert "Unresolved errors: 1" in footer


def test_run_digest_writes_file_and_run_row(tmp_path):
    session_factory = make_test_session_factory()
    with session_factory() as session:
        paper = seed_paper(session, "2507.00003", "Some Paper")
        session.add(
            LocalAnalysis(
                paper_id=paper.id, one_line="one liner", relevance_score=0.5,
                deep_dive_worthy=False, priority_score=0.5,
            )
        )
        paper.status = "local_only"
        session.commit()

    result = run_digest(session_factory, target_date=DAY, output_dir=tmp_path)

    assert result.delivered is False
    out_path = tmp_path / "2026-07-20.md"
    assert out_path.exists()
    assert "Some Paper" in out_path.read_text()


def test_digest_api_endpoint_returns_rendered_markdown():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        paper = seed_paper(session, "2507.00004", "API Paper")
        session.add(
            LocalAnalysis(
                paper_id=paper.id, one_line="a paper via the API", relevance_score=0.5,
                deep_dive_worthy=False, priority_score=0.5,
            )
        )
        session.commit()

    def override_get_session():
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_session] = override_get_session
    try:
        from fastapi.testclient import TestClient

        client = TestClient(app)
        response = client.get(f"/digest/{DAY.isoformat()}")
        assert response.status_code == 200
        assert "API Paper" in response.json()["markdown"]
    finally:
        app.dependency_overrides.pop(get_session, None)
