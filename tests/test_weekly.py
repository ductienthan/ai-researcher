"""Phase 12 tests for the weekly synthesis agent."""

import json
from datetime import date, timedelta

from sqlalchemy import create_engine, select
from sqlalchemy.pool import StaticPool

import arxiv_digest.agents.weekly as weekly_module
from arxiv_digest.agents.weekly import cluster_week, run_weekly_synthesis, summarize_cluster
from arxiv_digest.db import init_db, make_session_factory
from arxiv_digest.metering.budget import BudgetGuard
from arxiv_digest.models import LocalAnalysis, Paper, TokenUsage, WeeklyDigest

WEEK_END = date(2026, 7, 26)


def make_test_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    return make_session_factory(engine)


def seed_paper(session, arxiv_id: str, day, embedding, title: str = "t") -> Paper:
    paper = Paper(
        arxiv_id=arxiv_id, title=title, abstract="a", authors=[],
        primary_category="cs.AI", categories=["cs.AI"],
        datestamp=day, status="locally_analyzed", embedding=embedding,
    )
    session.add(paper)
    session.flush()
    session.add(
        LocalAnalysis(
            paper_id=paper.id, one_line=f"one-liner for {title}", relevance_score=0.5,
            deep_dive_worthy=False, priority_score=0.5,
        )
    )
    return paper


def seed_three_separated_blobs(session, day) -> None:
    """24 papers in 3 well-separated 2D blobs -- KMeans should trivially
    recover the original groups, and 24 // 8 = 3 matches cluster_week's
    k heuristic exactly."""
    centers = [(100.0, 0.0), (0.0, 100.0), (-100.0, 0.0)]
    for blob_index, (cx, cy) in enumerate(centers):
        for i in range(8):
            seed_paper(
                session,
                f"2507.{blob_index}{i:04d}",
                day,
                [cx + i * 0.001, cy + i * 0.001],
                title=f"blob{blob_index}-paper{i}",
            )


# --------------------------------------------------------------------------
# cluster_week
# --------------------------------------------------------------------------


def test_cluster_week_recovers_separated_blobs():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        seed_three_separated_blobs(session, WEEK_END)
        session.commit()

        clusters = cluster_week(session, WEEK_END)

        assert len(clusters) == 3
        sizes = sorted(len(c) for c in clusters)
        assert sizes == [8, 8, 8]


def test_cluster_week_no_papers_returns_empty():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        assert cluster_week(session, WEEK_END) == []


def test_cluster_week_fewer_than_three_papers_returns_one_cluster():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        seed_paper(session, "2507.00001", WEEK_END, [1.0, 0.0])
        seed_paper(session, "2507.00002", WEEK_END, [2.0, 0.0])
        session.commit()

        clusters = cluster_week(session, WEEK_END)
        assert len(clusters) == 1
        assert len(clusters[0]) == 2


def test_cluster_week_ignores_papers_outside_the_week():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        seed_three_separated_blobs(session, WEEK_END)
        seed_paper(session, "2507.99999", WEEK_END - timedelta(days=30), [999.0, 999.0])
        session.commit()

        clusters = cluster_week(session, WEEK_END)
        total = sum(len(c) for c in clusters)
        assert total == 24


# --------------------------------------------------------------------------
# summarize_cluster
# --------------------------------------------------------------------------


class _FakeContentBlock:
    type = "text"

    def __init__(self, text: str) -> None:
        self.text = text


class _FakeUsage:
    def __init__(self) -> None:
        self.input_tokens = 200
        self.output_tokens = 80


class _FakeMessage:
    def __init__(self, text: str) -> None:
        self.content = [_FakeContentBlock(text)]
        self.usage = _FakeUsage()


def make_fake_anthropic_class(response_text: str):
    class _FakeMessagesAPI:
        def create(self, **kwargs):
            return _FakeMessage(response_text)

    class _FakeAnthropic:
        def __init__(self, api_key=None) -> None:
            self.messages = _FakeMessagesAPI()

    return _FakeAnthropic


def test_summarize_cluster_returns_theme_and_records_usage(monkeypatch):
    session_factory = make_test_session_factory()
    monkeypatch.setattr(
        weekly_module.anthropic,
        "Anthropic",
        make_fake_anthropic_class(json.dumps({"theme_name": "Agentic RAG", "summary": "A busy week for agents."})),
    )

    with session_factory() as session:
        p1 = seed_paper(session, "2507.00010", WEEK_END, [1.0, 0.0], title="Agent paper 1")
        p2 = seed_paper(session, "2507.00011", WEEK_END, [1.0, 0.1], title="Agent paper 2")
        session.commit()

        guard = BudgetGuard(session, daily_budget_usd=1.0, per_paper_ceiling_usd=1.0)
        summary = summarize_cluster(session, "fake-key", guard, "run-1", [p1.id, p2.id])
        session.commit()

        assert summary["theme_name"] == "Agentic RAG"
        assert summary["paper_ids"] == [p1.id, p2.id]

        usage_rows = session.execute(select(TokenUsage)).scalars().all()
        assert len(usage_rows) == 1
        assert usage_rows[0].stage == "weekly_synthesis"


# --------------------------------------------------------------------------
# run_weekly_synthesis end to end
# --------------------------------------------------------------------------


def test_run_weekly_synthesis_end_to_end(tmp_path, monkeypatch):
    session_factory = make_test_session_factory()
    monkeypatch.setattr(
        weekly_module.anthropic,
        "Anthropic",
        make_fake_anthropic_class(json.dumps({"theme_name": "Theme", "summary": "Summary text."})),
    )

    with session_factory() as session:
        seed_three_separated_blobs(session, WEEK_END)
        session.commit()

    result = run_weekly_synthesis(
        session_factory,
        anthropic_api_key="fake-key",
        daily_budget_usd=1.0,
        per_paper_ceiling_usd=1.0,
        week_end=WEEK_END,
        output_dir=tmp_path,
    )

    assert 3 <= result.clusters <= 6
    assert result.deferred_budget == 0

    with session_factory() as session:
        row = session.scalar(select(WeeklyDigest))
        assert row is not None
        assert len(row.clusters) == result.clusters
        assert all(c["theme_name"] == "Theme" for c in row.clusters)

    out_path = tmp_path / f"{WEEK_END.isoformat()}.md"
    assert out_path.exists()
    assert "Theme" in out_path.read_text()


def test_run_weekly_synthesis_defers_on_budget_exceeded(tmp_path, monkeypatch):
    session_factory = make_test_session_factory()
    monkeypatch.setattr(
        weekly_module.anthropic,
        "Anthropic",
        make_fake_anthropic_class(json.dumps({"theme_name": "Theme", "summary": "Summary."})),
    )

    with session_factory() as session:
        seed_paper(session, "2507.00001", WEEK_END, [1.0, 0.0])
        seed_paper(session, "2507.00002", WEEK_END, [1.0, 0.1])
        session.commit()

    result = run_weekly_synthesis(
        session_factory,
        anthropic_api_key="fake-key",
        daily_budget_usd=0.0,
        per_paper_ceiling_usd=0.0,
        week_end=WEEK_END,
        output_dir=tmp_path,
    )

    assert result.clusters == 0
    assert result.deferred_budget == 1
