"""Phase 3 tests for the Pre-filter stage.

A real sentence-transformers model is never loaded in tests -- `run_prefilter`
takes an `embedder` param (same DI pattern as OAIPMHClient/ArxivFetchClient)
so these tests inject a deterministic fake instead.
"""

from datetime import date

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.pool import StaticPool

from arxiv_digest.db import init_db, make_session_factory
from arxiv_digest.models import Paper
from arxiv_digest.stages.prefilter import (
    AUTHOR_ALLOWLIST_BOOST,
    KEYWORD_BOOSTS,
    compute_prefilter_score,
    cosine_similarity,
    run_prefilter,
)


def make_test_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    return make_session_factory(engine)


def seed_paper(session_factory, arxiv_id: str, title: str, day: date, authors=None) -> int:
    with session_factory() as session:
        paper = Paper(
            arxiv_id=arxiv_id,
            title=title,
            abstract="a",
            authors=authors or [],
            primary_category="cs.AI",
            categories=["cs.AI"],
            datestamp=day,
            status="discovered",
        )
        session.add(paper)
        session.commit()
        return paper.id


# --------------------------------------------------------------------------
# cosine_similarity / compute_prefilter_score
# --------------------------------------------------------------------------


def test_cosine_similarity_identical_vectors_is_one():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0


def test_cosine_similarity_orthogonal_vectors_is_zero():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_cosine_similarity_zero_vector_is_zero_not_nan():
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_compute_prefilter_score_keyword_boost_applied():
    embedding = [1.0, 0.0]
    profiles = [[1.0, 0.0]]
    base = compute_prefilter_score(embedding, profiles, "A paper about widgets", [])
    boosted = compute_prefilter_score(embedding, profiles, "An LLM agent for widgets", [])
    assert boosted - base == pytest.approx(KEYWORD_BOOSTS["agent"])


def test_compute_prefilter_score_author_allowlist_boost(monkeypatch):
    import arxiv_digest.stages.prefilter as prefilter_module

    monkeypatch.setattr(prefilter_module, "AUTHOR_ALLOWLIST", {"Bengio"})
    embedding = [1.0, 0.0]
    profiles = [[1.0, 0.0]]
    without = compute_prefilter_score(embedding, profiles, "t", [{"keyname": "Nobody"}])
    with_allowlisted = compute_prefilter_score(embedding, profiles, "t", [{"keyname": "Bengio"}])
    assert with_allowlisted - without == pytest.approx(AUTHOR_ALLOWLIST_BOOST)


# --------------------------------------------------------------------------
# run_prefilter -- top-N/day split
# --------------------------------------------------------------------------


def test_run_prefilter_keeps_top_n_per_day_and_stores_embedding():
    session_factory = make_test_session_factory()
    day = date(2026, 7, 20)
    # Five papers, ranked a..e by descending intended cosine similarity to
    # the (single-paragraph) fake profile vector (1, 0): vectors of the
    # form (x, 1) have cosine similarity x / sqrt(x^2 + 1), monotonically
    # increasing in x for x > 0 -- so ranking by x reproduces the intended
    # ranking regardless of the exact similarity values.
    ranked_ids = ["p-a", "p-b", "p-c", "p-d", "p-e"]
    for i, arxiv_id in enumerate(ranked_ids):
        seed_paper(session_factory, arxiv_id, title=f"paper {arxiv_id}", day=day)

    vector_by_arxiv_id = {
        "p-a": [50.0, 1.0],
        "p-b": [40.0, 1.0],
        "p-c": [30.0, 1.0],
        "p-d": [20.0, 1.0],
        "p-e": [10.0, 1.0],
    }

    def fake_embedder(texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            match = next((aid for aid in ranked_ids if aid in text), None)
            out.append(vector_by_arxiv_id[match] if match else [1.0, 0.0])
        return out

    result = run_prefilter(session_factory, embedder=fake_embedder, top_n=2)

    assert (result.embedded, result.kept, result.filtered_out) == (5, 2, 3)

    with session_factory() as session:
        papers = {
            p.arxiv_id: p for p in session.execute(select(Paper)).scalars().all()
        }
        assert papers["p-a"].status == "prefiltered"
        assert papers["p-b"].status == "prefiltered"
        assert papers["p-c"].status == "prefiltered_out"
        assert papers["p-d"].status == "prefiltered_out"
        assert papers["p-e"].status == "prefiltered_out"
        # Embedding is stored for every paper, kept or not.
        assert papers["p-e"].embedding == [10.0, 1.0]
        assert papers["p-a"].prefilter_score > papers["p-e"].prefilter_score


def test_run_prefilter_splits_independently_per_day():
    session_factory = make_test_session_factory()
    day1, day2 = date(2026, 7, 20), date(2026, 7, 21)
    for day in (day1, day2):
        for i in range(3):
            seed_paper(session_factory, f"{day.isoformat()}-{i}", title=f"paper {i}", day=day)

    def fake_embedder(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    result = run_prefilter(session_factory, embedder=fake_embedder, top_n=1)

    # 1 kept per day x 2 days = 2 kept, 4 filtered out.
    assert (result.kept, result.filtered_out) == (2, 4)
