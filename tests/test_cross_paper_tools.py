"""Phase 10 tests for cross-paper research tools."""

import json
from datetime import date, datetime, timedelta, timezone

import httpx
from sqlalchemy import create_engine, select
from sqlalchemy.pool import StaticPool

import arxiv_digest.agents.cross_paper_tools as cross_paper_tools
from arxiv_digest.agents.cross_paper_tools import build_cross_paper_tools
from arxiv_digest.db import init_db, make_session_factory
from arxiv_digest.logging_config import get_logger
from arxiv_digest.metering.budget import BudgetGuard
from arxiv_digest.models import CitationCache, DeepAnalysis, LocalAnalysis, Paper, TokenUsage


def make_test_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    return make_session_factory(engine)


def seed_paper(session, arxiv_id: str, title: str = "t") -> Paper:
    paper = Paper(
        arxiv_id=arxiv_id, title=title, abstract="a", authors=[],
        primary_category="cs.AI", categories=["cs.AI"],
        datestamp=date(2026, 7, 20), status="deep_analyzed",
    )
    session.add(paper)
    session.flush()
    return paper


# --------------------------------------------------------------------------
# find_citing_papers
# --------------------------------------------------------------------------


def test_find_citing_papers_fetches_and_caches():
    session_factory = make_test_session_factory()

    def handler(request: httpx.Request) -> httpx.Response:
        assert "arXiv:2507.00001" in str(request.url)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"citingPaper": {"title": "Follow-up work", "externalIds": {"ArXiv": "2508.00001"}}}
                ]
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    log = get_logger(stage="test")
    tool = cross_paper_tools._find_citing_papers_tool(
        "https://api.semanticscholar.org/graph/v1", log, http_client=http_client
    )

    with session_factory() as session:
        result = tool.handler(session, arxiv_id="2507.00001")
        session.commit()

        assert result["citing_papers"] == [{"title": "Follow-up work", "arxiv_id": "2508.00001"}]
        cached = session.get(CitationCache, "2507.00001")
        assert cached is not None
        assert cached.payload == result


def test_find_citing_papers_uses_cache_within_ttl():
    session_factory = make_test_session_factory()

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not hit the network -- cache should have been used")

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    log = get_logger(stage="test")
    tool = cross_paper_tools._find_citing_papers_tool(
        "https://api.semanticscholar.org/graph/v1", log, http_client=http_client
    )

    with session_factory() as session:
        session.add(
            CitationCache(
                arxiv_id="2507.00001",
                payload={"arxiv_id": "2507.00001", "citing_papers": []},
                fetched_at=datetime.now(timezone.utc),
            )
        )
        session.commit()

        result = tool.handler(session, arxiv_id="2507.00001")
        assert result == {"arxiv_id": "2507.00001", "citing_papers": []}


def test_find_citing_papers_refetches_after_ttl_expiry():
    session_factory = make_test_session_factory()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": []})

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    log = get_logger(stage="test")
    tool = cross_paper_tools._find_citing_papers_tool(
        "https://api.semanticscholar.org/graph/v1", log, http_client=http_client
    )

    with session_factory() as session:
        stale = datetime.now(timezone.utc) - timedelta(days=8)
        session.add(
            CitationCache(
                arxiv_id="2507.00001",
                payload={"arxiv_id": "2507.00001", "citing_papers": ["stale marker"]},
                fetched_at=stale,
            )
        )
        session.commit()

        result = tool.handler(session, arxiv_id="2507.00001")
        assert result["citing_papers"] == []  # refreshed, not the stale marker


# --------------------------------------------------------------------------
# compare_papers
# --------------------------------------------------------------------------


class _FakeContentBlock:
    type = "text"

    def __init__(self, text: str) -> None:
        self.text = text


class _FakeUsage:
    def __init__(self, input_tokens: int = 100, output_tokens: int = 50) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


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


def test_compare_papers_returns_diff_and_records_usage(monkeypatch):
    session_factory = make_test_session_factory()
    response_json = json.dumps(
        {"approach_diff": "A uses X, B uses Y", "novelty_diff": "A is more novel", "benchmark_diff": "similar"}
    )
    monkeypatch.setattr(
        cross_paper_tools.anthropic, "Anthropic", make_fake_anthropic_class(response_json)
    )

    with session_factory() as session:
        paper_1 = seed_paper(session, "2507.00001", "Paper A")
        session.add(DeepAnalysis(paper_id=paper_1.id, algorithm_summary="X", model_used="claude-sonnet-5"))
        paper_2 = seed_paper(session, "2507.00002", "Paper B")
        session.add(
            LocalAnalysis(
                paper_id=paper_2.id, one_line="does Y", relevance_score=0.5,
                deep_dive_worthy=False, priority_score=0.5,
            )
        )
        session.commit()

        guard = BudgetGuard(session, daily_budget_usd=1.0, per_paper_ceiling_usd=1.0)
        log = get_logger(stage="test")
        tool = cross_paper_tools._compare_papers_tool("fake-key", guard, "run-1", log)

        result = tool.handler(session, arxiv_id_1="2507.00001", arxiv_id_2="2507.00002")
        session.commit()

        assert result["approach_diff"] == "A uses X, B uses Y"
        usage_rows = session.execute(select(TokenUsage)).scalars().all()
        assert len(usage_rows) == 1
        assert usage_rows[0].stage == "ask_compare_papers"


def test_compare_papers_missing_paper_returns_error():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        seed_paper(session, "2507.00001", "Paper A")
        session.commit()

        guard = BudgetGuard(session, daily_budget_usd=1.0, per_paper_ceiling_usd=1.0)
        log = get_logger(stage="test")
        tool = cross_paper_tools._compare_papers_tool("fake-key", guard, "run-1", log)

        result = tool.handler(session, arxiv_id_1="2507.00001", arxiv_id_2="2507.99999")
        assert "error" in result


def test_compare_papers_refuses_when_budget_exceeded():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        seed_paper(session, "2507.00001", "Paper A")
        seed_paper(session, "2507.00002", "Paper B")
        session.commit()

        guard = BudgetGuard(session, daily_budget_usd=0.0, per_paper_ceiling_usd=0.0)
        log = get_logger(stage="test")
        tool = cross_paper_tools._compare_papers_tool("fake-key", guard, "run-1", log)

        result = tool.handler(session, arxiv_id_1="2507.00001", arxiv_id_2="2507.00002")
        assert "error" in result
        assert "refused" in result["error"]


def test_build_cross_paper_tools_returns_both_tools():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        guard = BudgetGuard(session, daily_budget_usd=1.0, per_paper_ceiling_usd=1.0)
        log = get_logger(stage="test")
        tools = build_cross_paper_tools(
            "fake-key", guard, "run-1", "https://api.semanticscholar.org/graph/v1", log
        )
        assert {t.name for t in tools} == {"find_citing_papers", "compare_papers"}
