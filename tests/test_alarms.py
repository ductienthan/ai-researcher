"""Phase 8 tests for data-quality alarms."""

from datetime import date

from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from arxiv_digest.alarms import check_alarms
from arxiv_digest.db import init_db, make_session_factory
from arxiv_digest.models import Extraction, LocalAnalysis, Paper

DAY = date(2026, 7, 20)


def make_test_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    return make_session_factory(engine)


def seed_paper(session, arxiv_id: str, status: str = "locally_analyzed") -> Paper:
    paper = Paper(
        arxiv_id=arxiv_id,
        title="t",
        abstract="a",
        authors=[],
        primary_category="cs.AI",
        categories=["cs.AI"],
        datestamp=DAY,
        status=status,
    )
    session.add(paper)
    session.flush()
    return paper


def seed_many_papers(session, n: int) -> None:
    for i in range(n):
        seed_paper(session, f"2507.{i:05d}")


def test_check_alarms_silent_on_healthy_day():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        seed_many_papers(session, 50)
        # A within-bounds deep-dive rate: 10% routed, rest local_only.
        papers = session.query(Paper).all()
        for i, paper in enumerate(papers):
            paper.status = "routed_for_deep_dive" if i < 5 else "local_only"
            session.add(
                LocalAnalysis(
                    paper_id=paper.id, one_line="x", relevance_score=0.5,
                    deep_dive_worthy=(i < 5), priority_score=0.5,
                )
            )
        session.commit()

        alarms = check_alarms(session, DAY, min_daily_discovery_count=10)

    assert alarms == []


def test_low_discovery_count_alarm_triggers_below_floor():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        seed_many_papers(session, 3)
        session.commit()

        alarms = check_alarms(session, DAY, min_daily_discovery_count=50)

    names = {a.name for a in alarms}
    assert "low_discovery_count" in names


def test_low_discovery_count_alarm_silent_at_or_above_floor():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        seed_many_papers(session, 50)
        session.commit()

        alarms = check_alarms(session, DAY, min_daily_discovery_count=50)

    names = {a.name for a in alarms}
    assert "low_discovery_count" not in names


def test_compression_ratio_alarm_triggers_when_condensed_doc_too_long():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        paper = seed_paper(session, "2507.00001")
        session.add(
            LocalAnalysis(
                paper_id=paper.id,
                one_line="x",
                relevance_score=0.5,
                deep_dive_worthy=False,
                priority_score=0.5,
                condensed_doc="x" * 900,  # ~0.9 ratio, way above 0.35 bound
            )
        )
        session.add(Extraction(paper_id=paper.id, method="latex_source", body_text="x" * 1000))
        session.commit()

        alarms = check_alarms(session, DAY, min_daily_discovery_count=1)

    names = {a.name for a in alarms}
    assert "compression_ratio" in names


def test_compression_ratio_alarm_silent_in_band():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        paper = seed_paper(session, "2507.00001")
        session.add(
            LocalAnalysis(
                paper_id=paper.id,
                one_line="x",
                relevance_score=0.5,
                deep_dive_worthy=False,
                priority_score=0.5,
                condensed_doc="x" * 150,  # 0.15 ratio, within [0.05, 0.35]
            )
        )
        session.add(Extraction(paper_id=paper.id, method="latex_source", body_text="x" * 1000))
        session.commit()

        alarms = check_alarms(session, DAY, min_daily_discovery_count=1)

    names = {a.name for a in alarms}
    assert "compression_ratio" not in names


def test_empty_equations_alarm_triggers_when_markers_present_but_no_equations():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        paper = seed_paper(session, "2507.00001")
        session.add(
            Extraction(
                paper_id=paper.id,
                method="latex_source",
                body_text="derivation follows \\begin{equation} x = y \\end{equation} done",
                equations=[],
            )
        )
        session.commit()

        alarms = check_alarms(session, DAY, min_daily_discovery_count=1)

    names = {a.name for a in alarms}
    assert "empty_equations" in names


def test_empty_equations_alarm_silent_when_equations_present():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        paper = seed_paper(session, "2507.00001")
        session.add(
            Extraction(
                paper_id=paper.id,
                method="latex_source",
                body_text="derivation follows \\begin{equation} x = y \\end{equation} done",
                equations=[{"id": 1, "env": "equation", "latex": "x = y"}],
            )
        )
        session.commit()

        alarms = check_alarms(session, DAY, min_daily_discovery_count=1)

    names = {a.name for a in alarms}
    assert "empty_equations" not in names


def test_deep_dive_rate_alarm_triggers_when_too_high():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        for i in range(10):
            paper = seed_paper(session, f"2507.{i:05d}", status="routed_for_deep_dive")
            session.add(
                LocalAnalysis(
                    paper_id=paper.id, one_line="x", relevance_score=0.9,
                    deep_dive_worthy=True, priority_score=0.9,
                )
            )
        session.commit()

        alarms = check_alarms(session, DAY, min_daily_discovery_count=1)

    names = {a.name for a in alarms}
    assert "deep_dive_rate" in names
