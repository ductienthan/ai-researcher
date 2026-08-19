"""Phase 11 tests for author/topic watches."""

from datetime import date

from sqlalchemy import create_engine, select
from sqlalchemy.pool import StaticPool

from arxiv_digest.agents.router import run_router
from arxiv_digest.db import init_db, make_session_factory
from arxiv_digest.models import LocalAnalysis, Paper, WatchMatch
from arxiv_digest.stages.prefilter import run_prefilter
from arxiv_digest.watches import add_watch, list_watches, remove_watch

DAY = date(2026, 7, 20)


def make_test_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    return make_session_factory(engine)


def flat_embedder(texts: list[str]) -> list[list[float]]:
    return [[1.0, 0.0] for _ in texts]


# --------------------------------------------------------------------------
# CRUD
# --------------------------------------------------------------------------


def test_add_list_remove_watch():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        watch = add_watch(session, "author", "Bengio", boost_weight=0.3)
        assert watch.id is not None

        watches = list_watches(session)
        assert len(watches) == 1
        assert watches[0].value == "Bengio"

        assert remove_watch(session, watch.id) is True
        assert list_watches(session) == []
        assert remove_watch(session, watch.id) is False


def test_add_watch_rejects_invalid_type():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        try:
            add_watch(session, "bogus", "x")
            assert False, "expected ValueError"
        except ValueError:
            pass


# --------------------------------------------------------------------------
# prefilter applies the boost
# --------------------------------------------------------------------------


def test_run_prefilter_applies_author_watch_boost():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        add_watch(session, "author", "Bengio", boost_weight=0.3)
        session.add(
            Paper(
                arxiv_id="2507.00001", title="t", abstract="a",
                authors=[{"keyname": "Bengio", "forenames": "Yoshua"}],
                primary_category="cs.AI", categories=["cs.AI"],
                datestamp=DAY, status="discovered",
            )
        )
        session.add(
            Paper(
                arxiv_id="2507.00002", title="t2", abstract="a2", authors=[{"keyname": "Nobody"}],
                primary_category="cs.AI", categories=["cs.AI"],
                datestamp=DAY, status="discovered",
            )
        )
        session.commit()

    run_prefilter(session_factory, embedder=flat_embedder, top_n=40)

    with session_factory() as session:
        watched = session.scalar(select(Paper).where(Paper.arxiv_id == "2507.00001"))
        unwatched = session.scalar(select(Paper).where(Paper.arxiv_id == "2507.00002"))
        assert watched.watch_boost == 0.3
        assert unwatched.watch_boost == 0.0

        matches = session.execute(select(WatchMatch).where(WatchMatch.paper_id == watched.id)).scalars().all()
        assert len(matches) == 1


def test_run_prefilter_applies_topic_watch_boost():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        add_watch(session, "topic", "diffusion", boost_weight=0.15)
        session.add(
            Paper(
                arxiv_id="2507.00003", title="A diffusion model for X", abstract="a",
                authors=[], primary_category="cs.AI", categories=["cs.AI"],
                datestamp=DAY, status="discovered",
            )
        )
        session.commit()

    run_prefilter(session_factory, embedder=flat_embedder, top_n=40)

    with session_factory() as session:
        paper = session.scalar(select(Paper).where(Paper.arxiv_id == "2507.00003"))
        assert paper.watch_boost == 0.15


def test_run_prefilter_no_watches_leaves_boost_at_zero():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        session.add(
            Paper(
                arxiv_id="2507.00004", title="t", abstract="a", authors=[],
                primary_category="cs.AI", categories=["cs.AI"],
                datestamp=DAY, status="discovered",
            )
        )
        session.commit()

    run_prefilter(session_factory, embedder=flat_embedder, top_n=40)

    with session_factory() as session:
        paper = session.scalar(select(Paper).where(Paper.arxiv_id == "2507.00004"))
        assert paper.watch_boost == 0.0


# --------------------------------------------------------------------------
# router folds the boost into ranking
# --------------------------------------------------------------------------


def test_router_folds_watch_boost_into_ranking():
    """A watched paper with a low priority_score should still outrank an
    unwatched paper with a higher priority_score once the boost is folded
    in, and reach the analyst even under a tight budget."""
    session_factory = make_test_session_factory()
    with session_factory() as session:
        watched = Paper(
            arxiv_id="2507.00005", title="t", abstract="a", authors=[],
            primary_category="cs.AI", categories=["cs.AI"],
            datestamp=DAY, status="locally_analyzed", watch_boost=0.5,
        )
        unwatched = Paper(
            arxiv_id="2507.00006", title="t2", abstract="a2", authors=[],
            primary_category="cs.AI", categories=["cs.AI"],
            datestamp=DAY, status="locally_analyzed", watch_boost=0.0,
        )
        session.add_all([watched, unwatched])
        session.flush()
        session.add(
            LocalAnalysis(
                paper_id=watched.id, one_line="x", relevance_score=0.2,
                deep_dive_worthy=True, priority_score=0.2,
            )
        )
        session.add(
            LocalAnalysis(
                paper_id=unwatched.id, one_line="y", relevance_score=0.6,
                deep_dive_worthy=True, priority_score=0.6,
            )
        )
        session.commit()

    # Budget for exactly one paper (estimated cost 0.01/paper, daily budget 0.01).
    result = run_router(
        session_factory,
        daily_budget_usd=0.01,
        per_paper_ceiling_usd=0.05,
        estimated_cost_per_paper_usd=0.01,
    )

    assert result.selected == 1
    with session_factory() as session:
        watched_after = session.scalar(select(Paper).where(Paper.arxiv_id == "2507.00005"))
        unwatched_after = session.scalar(select(Paper).where(Paper.arxiv_id == "2507.00006"))
        # 0.2 + 0.5 = 0.7 beats 0.6 -- the watched paper wins the one slot.
        assert watched_after.status == "routed_for_deep_dive"
        assert unwatched_after.status == "deferred_budget"
