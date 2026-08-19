"""Stage 3 — Acquire: throttled artifact fetch from export.arxiv.org.

    GET https://export.arxiv.org/e-print/{id}   -> tar.gz | gzipped .tex | pdf
    GET https://export.arxiv.org/pdf/{id}        -> pdf

Single-threaded, 1 req/3s — the same throttling shape as Stage 1's
OAIPMHClient (§2: design for a single-threaded, globally-throttled
fetcher, not a worker pool). Payload type is detected by magic bytes, never
by extension or URL (§3). A 404 means the paper was withdrawn: terminal,
mark it dead. `circuit_breaker.threshold` consecutive failures aborts the
whole stage -- arXiv is telling us to stop, not to keep retrying (§8.2).
"""

from __future__ import annotations

import gzip
import hashlib
import io
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from uuid import uuid4

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.errors import (
    CircuitBreaker,
    RetryableError,
    http_retry,
    log_pipeline_error,
)
from arxiv_digest.logging_config import get_logger
from arxiv_digest.models import Artifact, Paper

GZIP_MAGIC = b"\x1f\x8b"
PDF_MAGIC = b"%PDF"

SOURCE_FILENAMES = {
    "tar": "source.tar.gz",
    "gz_tex": "source.tex.gz",
    "unknown": "source.bin",
}


# --------------------------------------------------------------------------
# HTTP client
# --------------------------------------------------------------------------


class ArxivFetchClient:
    """Single-threaded, globally-throttled fetcher for e-print/pdf
    artifacts. One client per run — never fan this out across threads."""

    def __init__(
        self,
        user_agent: str,
        min_interval_seconds: float = 3.0,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client = http_client or httpx.Client(
            headers={"User-Agent": user_agent}, timeout=60.0, follow_redirects=True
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

    @http_retry
    def fetch(self, url: str) -> bytes:
        self._throttle()
        response = self._client.get(url)
        if response.status_code in (429, 503):
            raise RetryableError(f"{response.status_code} for {url}")
        response.raise_for_status()  # 404 etc. propagate as HTTPStatusError, not retried
        return response.content

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ArxivFetchClient":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


# --------------------------------------------------------------------------
# Payload detection + persistence
# --------------------------------------------------------------------------


def detect_source_kind(raw: bytes) -> str:
    """Detect by magic bytes, never by extension/URL (§3). Returns one of
    'tar', 'gz_tex', 'pdf_only', 'unknown'."""
    if raw.startswith(PDF_MAGIC):
        return "pdf_only"
    if raw.startswith(GZIP_MAGIC):
        try:
            with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz"):
                pass
            return "tar"
        except tarfile.ReadError:
            pass
        try:
            gzip.decompress(raw)
            return "gz_tex"
        except OSError:
            return "unknown"
    return "unknown"


def extract_tar_members(raw: bytes) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            files[member.name] = extracted.read()
    return files


def artifact_dir(data_dir: Path, arxiv_id: str, as_of) -> Path:
    return data_dir / f"{as_of.year:04d}" / f"{as_of.month:02d}" / arxiv_id


def save_bytes(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


@dataclass
class AcquireResult:
    run_id: str
    acquired: int = 0
    withdrawn: int = 0
    failed: int = 0


def run_acquire(
    session_factory: sessionmaker[Session],
    client: ArxivFetchClient,
    data_dir: Path,
    eprint_base_url: str = "https://export.arxiv.org/e-print",
    pdf_base_url: str = "https://export.arxiv.org/pdf",
    limit: int | None = None,
    circuit_breaker: CircuitBreaker | None = None,
) -> AcquireResult:
    run_id = str(uuid4())
    log = get_logger(stage="acquire", run_id=run_id)
    breaker = circuit_breaker or CircuitBreaker(threshold=10)
    result = AcquireResult(run_id=run_id)

    session = session_factory()
    try:
        # Phase 3's prefilter runs before acquire in the production pipeline
        # order ("Discover -> Pre-filter -> Acquire") and gates papers to
        # 'prefiltered' before any bandwidth is spent on them.
        query = select(Paper).where(Paper.status == "prefiltered")
        if limit:
            query = query.limit(limit)
        papers = session.execute(query).scalars().all()

        for paper in papers:
            try:
                _acquire_one(session, client, paper, data_dir, eprint_base_url, pdf_base_url)
                session.commit()
                result.acquired += 1
                breaker.record_success()
                log.info("acquire.paper.ok", arxiv_id=paper.arxiv_id)

            except httpx.HTTPStatusError as exc:
                session.rollback()
                if exc.response.status_code == 404:
                    paper.status = "dead"
                    log_pipeline_error(
                        session,
                        run_id=run_id,
                        paper_id=paper.id,
                        stage="acquire",
                        error=exc,
                        error_type="terminal",
                        context={"url": str(exc.request.url), "status": 404},
                    )
                    session.commit()
                    result.withdrawn += 1
                    breaker.record_success()  # not an arXiv-is-down signal
                    log.info("acquire.paper.withdrawn", arxiv_id=paper.arxiv_id)
                else:
                    paper.status = "failed_acquire"
                    log_pipeline_error(
                        session,
                        run_id=run_id,
                        paper_id=paper.id,
                        stage="acquire",
                        error=exc,
                        error_type="retryable",
                        context={
                            "url": str(exc.request.url),
                            "status": exc.response.status_code,
                        },
                    )
                    session.commit()
                    result.failed += 1
                    log.error(
                        "acquire.paper.failed", arxiv_id=paper.arxiv_id, status=exc.response.status_code
                    )
                    breaker.record_failure()  # may raise CircuitOpenError, aborting the run

            except (RetryableError, httpx.TransportError, httpx.TimeoutException) as exc:
                session.rollback()
                paper.status = "failed_acquire"
                log_pipeline_error(
                    session,
                    run_id=run_id,
                    paper_id=paper.id,
                    stage="acquire",
                    error=exc,
                    error_type="retryable",
                    context={"arxiv_id": paper.arxiv_id},
                )
                session.commit()
                result.failed += 1
                log.error("acquire.paper.failed", arxiv_id=paper.arxiv_id, error=str(exc))
                breaker.record_failure()  # may raise CircuitOpenError, aborting the run

    finally:
        session.close()

    log.info(
        "acquire.complete",
        acquired=result.acquired,
        withdrawn=result.withdrawn,
        failed=result.failed,
    )
    return result


def _acquire_one(
    session: Session,
    client: ArxivFetchClient,
    paper: Paper,
    data_dir: Path,
    eprint_base_url: str,
    pdf_base_url: str,
) -> None:
    source_raw = client.fetch(f"{eprint_base_url}/{paper.arxiv_id}")
    pdf_raw = client.fetch(f"{pdf_base_url}/{paper.arxiv_id}")

    source_kind = detect_source_kind(source_raw)
    out_dir = artifact_dir(data_dir, paper.arxiv_id, paper.submitted_at or paper.datestamp)

    pdf_path = out_dir / "paper.pdf"
    save_bytes(pdf_path, pdf_raw)

    source_path: Path | None = None
    filename = SOURCE_FILENAMES.get(source_kind)
    if filename:
        source_path = out_dir / filename
        save_bytes(source_path, source_raw)

    artifact = session.get(Artifact, paper.id)
    fields = dict(
        pdf_path=str(pdf_path),
        source_path=str(source_path) if source_path else None,
        pdf_sha256=hashlib.sha256(pdf_raw).hexdigest(),
        source_kind=source_kind,
        bytes=len(pdf_raw) + len(source_raw),
    )
    if artifact is None:
        session.add(Artifact(paper_id=paper.id, **fields))
    else:
        for key, value in fields.items():
            setattr(artifact, key, value)

    paper.status = "acquired"
