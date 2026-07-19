"""Phase 1 tests for the Discover stage.

Network is never touched — arXiv's OAI-PMH responses are faked via
httpx.MockTransport over static fixtures in tests/fixtures/. This proves
the parsing, filtering, upsert, and watermark logic deterministically,
without depending on arXiv being up or on real request timing.
"""

from datetime import date
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.pool import StaticPool

from arxiv_digest.db import init_db, make_session_factory
from arxiv_digest.models import HarvestState, Paper
from arxiv_digest.stages.discover import (
    DEFAULT_CATEGORIES,
    OAIPMHClient,
    extract_resumption_token,
    parse_list_records,
    run_discover,
)

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


def make_test_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    return make_session_factory(engine)


def build_transport(pages_by_key: dict[str, bytes]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        key = params.get("resumptionToken") or f"set:{params.get('set')}"
        assert key in pages_by_key, f"unexpected OAI-PMH request params={params}"
        return httpx.Response(200, content=pages_by_key[key])

    return httpx.MockTransport(handler)


def make_client(pages_by_key: dict[str, bytes]) -> OAIPMHClient:
    http_client = httpx.Client(transport=build_transport(pages_by_key))
    return OAIPMHClient(
        base_url="https://export.arxiv.org/oai2",
        user_agent="arxiv-digest-tests/0.1",
        http_client=http_client,
        sleep_fn=lambda _seconds: None,  # don't actually wait in tests
    )


DAY1_PAGES = {
    "set:cs": load("day1_cs_page1.xml"),
    "CS_DAY1_TOK2": load("day1_cs_page2.xml"),
    "set:stat": load("day1_stat_page1.xml"),
}
DAY2_PAGES = {
    "set:cs": load("day2_cs_page1.xml"),
    "set:stat": load("day2_stat_page1.xml"),
}


# --------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------


def test_extract_resumption_token_present():
    assert extract_resumption_token(DAY1_PAGES["set:cs"]) == "CS_DAY1_TOK2"


def test_extract_resumption_token_absent_or_empty():
    assert extract_resumption_token(DAY1_PAGES["set:stat"]) is None
    assert extract_resumption_token(DAY1_PAGES["CS_DAY1_TOK2"]) is None  # empty element


def test_parse_list_records_extracts_fields_and_filters_nothing_itself():
    records, token = parse_list_records(DAY1_PAGES["set:cs"])
    assert token == "CS_DAY1_TOK2"
    assert [r.arxiv_id for r in records] == ["2507.00001", "2507.00002"]

    paper = records[0]
    assert paper.title == "Sparse Memory for Efficient Transformers"
    assert paper.categories == ["cs.AI", "cs.LG"]
    assert paper.primary_category == "cs.AI"
    assert paper.created == date(2026, 7, 15)
    assert paper.datestamp == date(2026, 7, 15)
    assert paper.authors == [
        {"keyname": "Nguyen", "forenames": "Anh", "affiliation": "Fake University"}
    ]
    assert paper.license == "http://creativecommons.org/licenses/by/4.0/"
    assert not paper.deleted


def test_parse_list_records_handles_deleted_header():
    records, token = parse_list_records(DAY1_PAGES["CS_DAY1_TOK2"])
    assert token is None
    assert len(records) == 1
    assert records[0].arxiv_id == "2507.00003"
    assert records[0].deleted is True


def test_parse_list_records_empty_page():
    records, token = parse_list_records(DAY2_PAGES["set:stat"])
    assert records == []
    assert token is None


# --------------------------------------------------------------------------
# Full run: category filter, deleted handling, idempotency, versioning
# --------------------------------------------------------------------------


def test_run_discover_day1_upserts_only_in_scope_records():
    session_factory = make_test_session_factory()
    client = make_client(DAY1_PAGES)

    result = run_discover(session_factory, client, date(2026, 7, 15))

    assert result.upserted == 2  # 2507.00001, 2507.00004
    assert result.new_versions == 2  # both newly inserted
    assert result.skipped_category == 1  # 2507.00002 (math.CO / cs.NA)
    assert result.deleted == 1  # 2507.00003

    with session_factory() as session:
        arxiv_ids = set(session.execute(select(Paper.arxiv_id)).scalars().all())
        assert arxiv_ids == {"2507.00001", "2507.00004"}

        cs_watermark = session.get(HarvestState, "cs")
        stat_watermark = session.get(HarvestState, "stat")
        assert cs_watermark.last_successful_harvest_date == date(2026, 7, 15)
        assert stat_watermark.last_successful_harvest_date == date(2026, 7, 15)


def test_rerunning_same_day_produces_no_duplicates():
    session_factory = make_test_session_factory()

    run_discover(session_factory, make_client(DAY1_PAGES), date(2026, 7, 15))
    result2 = run_discover(session_factory, make_client(DAY1_PAGES), date(2026, 7, 15))

    # Same datestamp on rerun -> upserted counts still reported, but no new
    # rows and no version bump (that's the "run twice = no dupes" guarantee).
    assert result2.upserted == 2
    assert result2.new_versions == 0

    with session_factory() as session:
        assert session.execute(select(func.count()).select_from(Paper)).scalar_one() == 2
        paper = session.execute(
            select(Paper).where(Paper.arxiv_id == "2507.00001")
        ).scalar_one()
        assert paper.version == 1


def test_new_version_bumps_version_without_new_row():
    session_factory = make_test_session_factory()

    run_discover(session_factory, make_client(DAY1_PAGES), date(2026, 7, 15))
    result2 = run_discover(session_factory, make_client(DAY2_PAGES), date(2026, 7, 16))

    assert result2.upserted == 1
    assert result2.new_versions == 1

    with session_factory() as session:
        assert session.execute(select(func.count()).select_from(Paper)).scalar_one() == 2
        paper = session.execute(
            select(Paper).where(Paper.arxiv_id == "2507.00001")
        ).scalar_one()
        assert paper.version == 2
        assert paper.title == "Sparse Memory for Efficient Transformers (v2, revised)"
        assert paper.status == "discovered"  # re-entered the pipeline

        cs_watermark = session.get(HarvestState, "cs")
        assert cs_watermark.last_successful_harvest_date == date(2026, 7, 16)


def test_out_of_allowlist_category_is_never_stored():
    session_factory = make_test_session_factory()
    run_discover(session_factory, make_client(DAY1_PAGES), date(2026, 7, 15))

    with session_factory() as session:
        exists = session.execute(
            select(Paper).where(Paper.arxiv_id == "2507.00002")
        ).scalar_one_or_none()
        assert exists is None


# --------------------------------------------------------------------------
# Failure isolation: partial failure must not commit partial state or
# advance the watermark.
# --------------------------------------------------------------------------


class _FailingAfterCsClient:
    """Duck-types OAIPMHClient: 'cs' succeeds, 'stat' raises. Used to prove
    that a mid-run failure rolls back everything from that run and leaves
    the watermark untouched, per design doc §8.2 ('abort run without
    advancing watermark')."""

    def list_records(self, metadata_prefix, from_date, set_spec, until_date=None):
        if set_spec == "cs":
            yield DAY1_PAGES["set:cs"]
            yield DAY1_PAGES["CS_DAY1_TOK2"]
            return
        raise RuntimeError("simulated OAI-PMH outage on the stat set")

    def close(self):
        pass


def test_partial_failure_rolls_back_and_does_not_advance_watermark():
    session_factory = make_test_session_factory()
    client = _FailingAfterCsClient()

    with pytest.raises(RuntimeError):
        run_discover(session_factory, client, date(2026, 7, 15))

    with session_factory() as session:
        assert session.execute(select(func.count()).select_from(Paper)).scalar_one() == 0
        assert session.get(HarvestState, "cs") is None
        assert session.get(HarvestState, "stat") is None


# --------------------------------------------------------------------------
# Throttling
# --------------------------------------------------------------------------


def test_client_throttles_between_paged_requests():
    sleeps: list[float] = []
    clock = {"t": 0.0}

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock["t"] += seconds  # simulate time passing while "asleep"

    def fake_time() -> float:
        return clock["t"]

    http_client = httpx.Client(transport=build_transport(DAY1_PAGES))
    client = OAIPMHClient(
        base_url="https://export.arxiv.org/oai2",
        user_agent="arxiv-digest-tests/0.1",
        min_interval_seconds=3.0,
        http_client=http_client,
        sleep_fn=fake_sleep,
        time_fn=fake_time,
    )

    pages = list(client.list_records("arXiv", "2026-07-15", "cs", until_date="2026-07-15"))
    assert len(pages) == 2  # two pages for the cs set (resumptionToken paging)

    # First request: no prior request, no sleep. Second request (the paged
    # continuation): must wait ~3s since no simulated time passed between.
    assert sleeps == [3.0]


def test_default_categories_match_design_doc():
    assert DEFAULT_CATEGORIES == frozenset(
        {"cs.AI", "cs.LG", "cs.CL", "cs.CV", "cs.MA", "stat.ML"}
    )
