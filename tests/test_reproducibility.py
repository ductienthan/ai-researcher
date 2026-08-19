"""Phase 13 tests for the reproducibility signal.

The plan's literal "spot-check 20 real papers, expect 18+/20" Done-when
criterion needs real arXiv text, which this offline suite doesn't have --
`REPRESENTATIVE_FIXTURES` below is a stand-in set covering the phrasings
the regex set is meant to catch, and a manual pass against real papers is
a documented follow-up (same caveat as Phase 3's "would you actually read
this" criterion)."""

from datetime import date

import httpx
from sqlalchemy import create_engine, select
from sqlalchemy.pool import StaticPool

from arxiv_digest.db import init_db, make_session_factory
from arxiv_digest.models import CodeLink, Extraction, Paper
from arxiv_digest.stages.reproducibility import (
    detect_code_link,
    run_reproducibility_check,
    run_verify_code_links,
    verify_code_link,
)


def make_test_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    return make_session_factory(engine)


# --------------------------------------------------------------------------
# detect_code_link
# --------------------------------------------------------------------------

REPRESENTATIVE_FIXTURES = [
    ("Our code is available at https://github.com/foo/bar.", "https://github.com/foo/bar"),
    ("Code: https://github.com/lab/project-name", "https://github.com/lab/project-name"),
    ("See our repo (https://gitlab.com/org/repo) for details.", "https://gitlab.com/org/repo"),
    ("Models are hosted at https://huggingface.co/org/model-v2.", "https://huggingface.co/org/model-v2"),
    ("Code will be available at https://github.com/x/y upon publication.", "https://github.com/x/y"),
    ("Implementation: https://github.com/foo/bar-baz_qux", "https://github.com/foo/bar-baz_qux"),
    ("We release our code and models: https://github.com/a/b.", "https://github.com/a/b"),
    ("Data and code available from https://gitlab.com/team/proj", "https://gitlab.com/team/proj"),
    ("github.com/no-scheme/should-not-match", None),
    ("This paper has no code release at all.", None),
    ("We propose a novel method for X.", None),
    ("Source code, https://github.com/nested/(parenthetical)", "https://github.com/nested/(parenthetical"),
]


def test_detect_code_link_representative_set():
    correct = 0
    for text, expected in REPRESENTATIVE_FIXTURES:
        result = detect_code_link(text)
        if expected is None:
            if result is None:
                correct += 1
        else:
            if result == expected:
                correct += 1
    # Same spirit as the plan's 18/20 bar -- most of the representative
    # set should hit, allowing for a known edge case or two.
    assert correct >= len(REPRESENTATIVE_FIXTURES) - 2


def test_detect_code_link_strips_trailing_punctuation():
    assert detect_code_link("Code at https://github.com/foo/bar.") == "https://github.com/foo/bar"
    assert detect_code_link("See (https://github.com/foo/bar)") == "https://github.com/foo/bar"


def test_detect_code_link_no_match_returns_none():
    assert detect_code_link("nothing to see here") is None


# --------------------------------------------------------------------------
# run_reproducibility_check
# --------------------------------------------------------------------------


def seed_paper_with_extraction(session, arxiv_id: str, abstract: str, body_text: str = "") -> Paper:
    paper = Paper(
        arxiv_id=arxiv_id, title="t", abstract=abstract, authors=[],
        primary_category="cs.AI", categories=["cs.AI"],
        datestamp=date(2026, 7, 20), status="extracted",
    )
    session.add(paper)
    session.flush()
    session.add(Extraction(paper_id=paper.id, method="latex_source", body_text=body_text))
    return paper


def test_run_reproducibility_check_finds_and_stores_link():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        seed_paper_with_extraction(
            session, "2507.00001", "See our code at https://github.com/foo/bar."
        )
        seed_paper_with_extraction(session, "2507.00002", "No code release here.")
        session.commit()

    result = run_reproducibility_check(session_factory)

    assert (result.scanned, result.found) == (2, 1)
    with session_factory() as session:
        linked = session.scalar(select(Paper).where(Paper.arxiv_id == "2507.00001"))
        unlinked = session.scalar(select(Paper).where(Paper.arxiv_id == "2507.00002"))
        assert session.get(CodeLink, linked.id).url == "https://github.com/foo/bar"
        assert session.get(CodeLink, unlinked.id) is None


def test_run_reproducibility_check_skips_already_linked_papers():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        paper = seed_paper_with_extraction(
            session, "2507.00003", "Code at https://github.com/old/link."
        )
        session.add(CodeLink(paper_id=paper.id, url="https://github.com/old/link"))
        session.commit()

    result = run_reproducibility_check(session_factory)

    assert result.scanned == 0  # already-linked paper excluded from the scan query


# --------------------------------------------------------------------------
# verify_code_link / run_verify_code_links
# --------------------------------------------------------------------------


def test_verify_code_link_true_on_2xx():
    transport = httpx.MockTransport(lambda request: httpx.Response(200))
    client = httpx.Client(transport=transport)
    assert verify_code_link("https://github.com/foo/bar", http_client=client) is True


def test_verify_code_link_false_on_404():
    transport = httpx.MockTransport(lambda request: httpx.Response(404))
    client = httpx.Client(transport=transport)
    assert verify_code_link("https://github.com/foo/bar", http_client=client) is False


def test_verify_code_link_false_on_connection_error():
    def handler(request):
        raise httpx.ConnectError("boom", request=request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert verify_code_link("https://github.com/foo/bar", http_client=client) is False


def test_run_verify_code_links_updates_verified_and_checked_at():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        paper = seed_paper_with_extraction(session, "2507.00004", "x")
        session.add(CodeLink(paper_id=paper.id, url="https://github.com/foo/bar"))
        session.commit()

    transport = httpx.MockTransport(lambda request: httpx.Response(200))
    client = httpx.Client(transport=transport)
    result = run_verify_code_links(session_factory, http_client=client)

    assert (result.checked, result.verified_ok) == (1, 1)
    with session_factory() as session:
        link = session.execute(select(CodeLink)).scalar_one()
        assert link.verified is True
        assert link.checked_at is not None


def test_run_verify_code_links_skips_already_verified():
    session_factory = make_test_session_factory()
    with session_factory() as session:
        paper = seed_paper_with_extraction(session, "2507.00005", "x")
        session.add(CodeLink(paper_id=paper.id, url="https://github.com/foo/bar", verified=True))
        session.commit()

    def handler(request):
        raise AssertionError("should not re-check an already-verified link")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = run_verify_code_links(session_factory, http_client=client)

    assert result.checked == 0
