"""Phase 14 tests for the personalization feedback loop."""

from datetime import date

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.pool import StaticPool

from arxiv_digest.db import init_db, make_session_factory
from arxiv_digest.feedback import count_upvotes, precision_report, record_feedback
from arxiv_digest.models import Feedback, Paper
from arxiv_digest.stages.prefilter import compute_centroid, compute_prefilter_score, run_prefilter


def make_test_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    return make_session_factory(engine)


def seed_paper(session, arxiv_id: str, embedding=None, prefilter_score: float | None = None) -> Paper:
    paper = Paper(
        arxiv_id=arxiv_id, title="t", abstract="a", authors=[],
        primary_category="cs.AI", categories=["cs.AI"],
        datestamp=date(2026, 7, 20), status="discovered",
        embedding=embedding, prefilter_score=prefilter_score,
    )
    session.add(paper)
    session.flush()
    return paper


# --------------------------------------------------------------------------
# record_feedback / count_upvotes
# --------------------------------------------------------------------------


def test_record_feedback_success():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        seed_paper(session, "2507.00001")
        session.commit()

        feedback = record_feedback(session, "2507.00001", "up")
        assert feedback.signal == "up"
        assert count_upvotes(session) == 1


def test_record_feedback_invalid_signal_raises():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        seed_paper(session, "2507.00001")
        session.commit()
        with pytest.raises(ValueError):
            record_feedback(session, "2507.00001", "sideways")


def test_record_feedback_unknown_paper_raises():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        with pytest.raises(ValueError):
            record_feedback(session, "9999.99999", "up")


# --------------------------------------------------------------------------
# precision_report
# --------------------------------------------------------------------------


def test_precision_report_computes_mean_separation():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        up1 = seed_paper(session, "2507.00001", prefilter_score=0.8)
        up2 = seed_paper(session, "2507.00002", prefilter_score=0.6)
        down1 = seed_paper(session, "2507.00003", prefilter_score=0.1)
        session.add(Feedback(paper_id=up1.id, signal="up"))
        session.add(Feedback(paper_id=up2.id, signal="up"))
        session.add(Feedback(paper_id=down1.id, signal="down"))
        session.commit()

        report = precision_report(session)

    assert report["up_count"] == 2
    assert report["down_count"] == 1
    assert report["mean_prefilter_score_up"] == pytest.approx(0.7)
    assert report["mean_prefilter_score_down"] == pytest.approx(0.1)
    assert report["separation"] == pytest.approx(0.6)


def test_precision_report_empty_feedback_returns_none_separation():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        report = precision_report(session)
    assert report == {
        "up_count": 0, "down_count": 0,
        "mean_prefilter_score_up": None, "mean_prefilter_score_down": None,
        "separation": None,
    }


# --------------------------------------------------------------------------
# compute_centroid
# --------------------------------------------------------------------------


def test_compute_centroid_below_threshold_returns_none():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        for i in range(49):
            paper = seed_paper(session, f"2507.{i:05d}", embedding=[1.0, 0.0])
            session.add(Feedback(paper_id=paper.id, signal="up"))
        session.commit()

        assert compute_centroid(session, min_upvotes=50) is None


def test_compute_centroid_at_threshold_returns_mean_vector():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        for i in range(25):
            paper = seed_paper(session, f"2507.a{i:05d}", embedding=[2.0, 0.0])
            session.add(Feedback(paper_id=paper.id, signal="up"))
        for i in range(25):
            paper = seed_paper(session, f"2507.b{i:05d}", embedding=[0.0, 2.0])
            session.add(Feedback(paper_id=paper.id, signal="up"))
        session.commit()

        centroid = compute_centroid(session, min_upvotes=50)

    assert centroid == pytest.approx([1.0, 1.0])


def test_compute_centroid_ignores_downvotes():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        for i in range(50):
            paper = seed_paper(session, f"2507.{i:05d}", embedding=[1.0, 0.0])
            session.add(Feedback(paper_id=paper.id, signal="down"))
        session.commit()

        assert compute_centroid(session, min_upvotes=50) is None


# --------------------------------------------------------------------------
# compute_prefilter_score blending / run_prefilter no-regression
# --------------------------------------------------------------------------


def test_compute_prefilter_score_without_centroid_matches_phase3_behavior():
    embedding = [1.0, 0.0]
    profiles = [[1.0, 0.0]]
    without_centroid_param = compute_prefilter_score(embedding, profiles, "t", [])
    with_none_centroid = compute_prefilter_score(embedding, profiles, "t", [], centroid=None)
    assert without_centroid_param == with_none_centroid


def test_compute_prefilter_score_blends_centroid_when_present():
    embedding = [1.0, 0.0]
    profiles = [[1.0, 0.0]]  # profile_sim = 1.0
    centroid = [0.0, 1.0]  # centroid_sim = 0.0
    score = compute_prefilter_score(embedding, profiles, "t", [], centroid=centroid)
    # 0.5 * 1.0 + 0.5 * 0.0 = 0.5
    assert score == pytest.approx(0.5)


def test_run_prefilter_below_threshold_behaves_like_no_feedback():
    """Below 50 upvotes, run_prefilter's scoring must be unaffected by
    feedback -- no regression from Phase 3's pure hand-written-profile
    behavior."""
    session_factory = make_test_session_factory()
    with session_factory() as session:
        # A few upvotes, well under the 50-vote threshold.
        for i in range(5):
            paper = seed_paper(session, f"2507.fb{i:05d}", embedding=[5.0, 5.0])
            session.add(Feedback(paper_id=paper.id, signal="up"))
        target = Paper(
            arxiv_id="2507.target", title="t", abstract="a", authors=[],
            primary_category="cs.AI", categories=["cs.AI"],
            datestamp=date(2026, 7, 20), status="discovered",
        )
        session.add(target)
        session.commit()

    def fake_embedder(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    run_prefilter(session_factory, embedder=fake_embedder, top_n=40)

    with session_factory() as session:
        target_after = session.scalar(select(Paper).where(Paper.arxiv_id == "2507.target"))
        # profile_embeddings are also [1.0, 0.0] via fake_embedder -- pure
        # cosine similarity of 1.0, no keyword/author boost, no centroid
        # blend (below threshold) -- score should be exactly 1.0.
        assert target_after.prefilter_score == pytest.approx(1.0)
