"""Stage 1 — Discover: OAI-PMH ListRecords harvest.

    GET https://oaipmh.arxiv.org/oai
        ?verb=ListRecords&metadataPrefix=arXiv&from=YYYY-MM-DD&set=cs

- Single-threaded, globally throttled to 1 request / 3s (§2 — exceeding it
  gets you 503s, and reportedly 429s even at nominal compliance).
- Pages via resumptionToken. Also run set=stat to reach stat.ML (there's no
  OAI set per sub-category; 'cs' and 'stat' are filtered client-side against
  ARXIV_CATEGORIES).
- Upserts into `papers`, primary key on the *base* arxiv_id, `version`
  tracked separately — see `upsert_paper` for how a version bump is
  detected without an explicit version field (metadataPrefix=arXiv doesn't
  expose one; arXivRaw does, if exact "v3" labels are ever needed).
- Watermark (`harvest_state.last_successful_harvest_date`) only advances if
  every set finishes without error, so a failed run is automatically
  re-covered by the next one — no separate retry bookkeeping needed.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Callable
from uuid import uuid4

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.errors import RetryableError, discover_retry
from arxiv_digest.logging_config import get_logger
from arxiv_digest.models import HarvestState, Paper

OAI_NS = "http://www.openarchives.org/OAI/2.0/"
ARXIV_NS = "http://arxiv.org/OAI/arXiv/"
NS = {"oai": OAI_NS, "arxiv": ARXIV_NS}

DEFAULT_CATEGORIES = frozenset(
    {"cs.AI", "cs.LG", "cs.CL", "cs.CV", "cs.MA", "stat.ML"}
)
DEFAULT_SET_SPECS = ("cs", "stat")


# --------------------------------------------------------------------------
# HTTP client
# --------------------------------------------------------------------------


class OAIPMHClient:
    """Single-threaded, globally-throttled OAI-PMH client.

    Never fan this out across threads/tasks — arXiv's rate limit (1 req/3s)
    is enforced *here*, per client instance, not per logical fetch. Use one
    client for an entire run.
    """

    def __init__(
        self,
        base_url: str,
        user_agent: str,
        min_interval_seconds: float = 3.0,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._base_url = base_url
        self._client = http_client or httpx.Client(
            headers={"User-Agent": user_agent}, timeout=30.0, follow_redirects=True
        )
        self._min_interval = min_interval_seconds
        self._sleep_fn = sleep_fn
        self._time_fn = time_fn
        self._last_request_at: float | None = None

    def _throttle(self) -> None:
        now = self._time_fn()
        if self._last_request_at is not None:
            remaining = self._min_interval - (now - self._last_request_at)
            if remaining > 0:
                self._sleep_fn(remaining)
        self._last_request_at = self._time_fn()

    @discover_retry
    def _get(self, params: dict[str, str]) -> httpx.Response:
        self._throttle()
        response = self._client.get(self._base_url, params=params)
        if response.status_code in (429, 503):
            raise RetryableError(
                f"OAI-PMH {response.status_code} for params={params}"
            )
        response.raise_for_status()
        return response

    def list_records(
        self,
        metadata_prefix: str,
        from_date: str,
        set_spec: str,
        until_date: str | None = None,
    ) -> Iterator[bytes]:
        """Yields raw response bodies for a ListRecords request, paging via
        resumptionToken until the list is exhausted."""
        params: dict[str, str] = {
            "verb": "ListRecords",
            "metadataPrefix": metadata_prefix,
            "from": from_date,
            "set": set_spec,
        }
        if until_date:
            params["until"] = until_date

        while True:
            response = self._get(params)
            content = response.content
            yield content
            token = extract_resumption_token(content)
            if not token:
                return
            params = {"verb": "ListRecords", "resumptionToken": token}

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OAIPMHClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


# --------------------------------------------------------------------------
# XML parsing
# --------------------------------------------------------------------------


@dataclass
class HarvestedRecord:
    arxiv_id: str
    datestamp: date
    deleted: bool = False
    title: str = ""
    abstract: str = ""
    authors: list[dict[str, str]] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    primary_category: str = ""
    created: date | None = None
    license: str | None = None


def extract_resumption_token(xml_bytes: bytes) -> str | None:
    root = ET.fromstring(xml_bytes)
    token_el = root.find(f".//{{{OAI_NS}}}resumptionToken")
    if token_el is None or not token_el.text or not token_el.text.strip():
        return None
    return token_el.text.strip()


def _text(el: ET.Element | None) -> str:
    return (el.text or "").strip() if el is not None else ""


def _parse_date(text: str) -> date:
    # OAI datestamps/created/updated are YYYY-MM-DD.
    return datetime.strptime(text[:10], "%Y-%m-%d").date()


def _parse_authors(record_metadata: ET.Element) -> list[dict[str, str]]:
    authors: list[dict[str, str]] = []
    authors_el = record_metadata.find("arxiv:authors", NS)
    if authors_el is None:
        return authors
    for author_el in authors_el.findall("arxiv:author", NS):
        authors.append(
            {
                "keyname": _text(author_el.find("arxiv:keyname", NS)),
                "forenames": _text(author_el.find("arxiv:forenames", NS)),
                "affiliation": _text(author_el.find("arxiv:affiliation", NS)),
            }
        )
    return authors


def parse_record(record_el: ET.Element) -> HarvestedRecord:
    header = record_el.find("oai:header", NS)
    if header is None:
        raise ValueError("OAI record missing <header>")

    identifier = _text(header.find("oai:identifier", NS))
    # 'oai:arXiv.org:2507.12345' -> '2507.12345'
    arxiv_id = identifier.rsplit(":", 1)[-1]
    datestamp = _parse_date(_text(header.find("oai:datestamp", NS)))

    if header.get("status") == "deleted":
        return HarvestedRecord(arxiv_id=arxiv_id, datestamp=datestamp, deleted=True)

    metadata = record_el.find("oai:metadata", NS)
    arxiv_meta = (
        metadata.find("arxiv:arXiv", NS) if metadata is not None else None
    )
    if arxiv_meta is None:
        raise ValueError(f"OAI record {identifier} has no <arXiv> metadata")

    categories_raw = _text(arxiv_meta.find("arxiv:categories", NS))
    categories = categories_raw.split() if categories_raw else []
    primary_category = categories[0] if categories else ""

    created_text = _text(arxiv_meta.find("arxiv:created", NS))

    return HarvestedRecord(
        arxiv_id=arxiv_id,
        datestamp=datestamp,
        deleted=False,
        title=_text(arxiv_meta.find("arxiv:title", NS)),
        abstract=_text(arxiv_meta.find("arxiv:abstract", NS)),
        authors=_parse_authors(arxiv_meta),
        categories=categories,
        primary_category=primary_category,
        created=_parse_date(created_text) if created_text else None,
        license=_text(arxiv_meta.find("arxiv:license", NS)) or None,
    )


def parse_list_records(xml_bytes: bytes) -> tuple[list[HarvestedRecord], str | None]:
    root = ET.fromstring(xml_bytes)
    list_records_el = root.find(f"{{{OAI_NS}}}ListRecords")
    records: list[HarvestedRecord] = []
    if list_records_el is not None:
        for record_el in list_records_el.findall("oai:record", NS):
            records.append(parse_record(record_el))
    return records, extract_resumption_token(xml_bytes)


# --------------------------------------------------------------------------
# Upsert + watermark
# --------------------------------------------------------------------------


def in_category_allowlist(record: HarvestedRecord, allowlist: frozenset[str]) -> bool:
    return any(cat in allowlist for cat in record.categories)


def upsert_paper(session: Session, record: HarvestedRecord, pdf_base_url: str) -> tuple[Paper, bool]:
    """Insert a new paper, or update an existing one in place.

    Returns (paper, changed) where `changed` is True only if this harvest
    represents a new version of a paper we'd already seen (detected by a
    newer OAI datestamp) — that's what re-triggers downstream processing
    without duplicating the row.
    """
    existing = session.execute(
        select(Paper).where(Paper.arxiv_id == record.arxiv_id)
    ).scalar_one_or_none()

    if existing is None:
        paper = Paper(
            arxiv_id=record.arxiv_id,
            version=1,
            title=record.title,
            abstract=record.abstract,
            authors=record.authors,
            primary_category=record.primary_category,
            categories=record.categories,
            submitted_at=record.created,
            datestamp=record.datestamp,
            pdf_url=f"{pdf_base_url}/{record.arxiv_id}",
            license=record.license,
            status="discovered",
        )
        session.add(paper)
        return paper, True

    changed = record.datestamp > existing.datestamp
    existing.title = record.title
    existing.abstract = record.abstract
    existing.authors = record.authors
    existing.primary_category = record.primary_category
    existing.categories = record.categories
    existing.datestamp = record.datestamp
    existing.license = record.license
    if changed:
        existing.version += 1
        existing.status = "discovered"  # re-enter the pipeline
    return existing, changed


def get_watermark(session: Session, set_spec: str) -> date | None:
    state = session.get(HarvestState, set_spec)
    return state.last_successful_harvest_date if state else None


def _advance_watermark(session: Session, set_spec: str, harvested_through: date) -> None:
    state = session.get(HarvestState, set_spec)
    if state is None:
        session.add(
            HarvestState(set_name=set_spec, last_successful_harvest_date=harvested_through)
        )
    else:
        state.last_successful_harvest_date = max(
            state.last_successful_harvest_date, harvested_through
        )


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


@dataclass
class DiscoverResult:
    run_id: str
    upserted: int = 0
    new_versions: int = 0
    skipped_category: int = 0
    deleted: int = 0


def run_discover(
    session_factory: sessionmaker[Session],
    client: OAIPMHClient,
    target_date: date,
    category_allowlist: frozenset[str] = DEFAULT_CATEGORIES,
    set_specs: tuple[str, ...] = DEFAULT_SET_SPECS,
    pdf_base_url: str = "https://export.arxiv.org/pdf",
) -> DiscoverResult:
    run_id = str(uuid4())
    log = get_logger(stage="discover", run_id=run_id)
    result = DiscoverResult(run_id=run_id)
    from_str = target_date.isoformat()

    session = session_factory()
    try:
        for set_spec in set_specs:
            log.info("discover.set.start", set=set_spec, from_date=from_str)
            for page in client.list_records(
                "arXiv", from_str, set_spec, until_date=from_str
            ):
                records, _ = parse_list_records(page)
                for record in records:
                    if record.deleted:
                        result.deleted += 1
                        continue
                    if not in_category_allowlist(record, category_allowlist):
                        result.skipped_category += 1
                        continue
                    _, changed = upsert_paper(session, record, pdf_base_url)
                    result.upserted += 1
                    if changed:
                        result.new_versions += 1
            log.info("discover.set.done", set=set_spec)

        # Only advance the watermark once every set has fully succeeded.
        for set_spec in set_specs:
            _advance_watermark(session, set_spec, target_date)

        session.commit()
    except Exception:
        session.rollback()
        log.error("discover.failed", exc_info=True)
        raise
    finally:
        session.close()

    log.info(
        "discover.complete",
        upserted=result.upserted,
        new_versions=result.new_versions,
        skipped_category=result.skipped_category,
        deleted=result.deleted,
    )
    return result
