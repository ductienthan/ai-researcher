"""Phase 2 tests for the Acquire stage.

Network is never touched — same approach as test_discover.py. The
circuit-breaker test uses a duck-typed fake client rather than routing
through the real tenacity retry decorator, since that decorator's backoff
sleeps go through the real `time.sleep` (only the throttle's sleep is
injectable) -- we're testing run_acquire's per-item handling and circuit
breaker wiring here, not tenacity's own backoff timing.
"""

import gzip
import hashlib
import io
import tarfile
from datetime import date
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.pool import StaticPool

from arxiv_digest.db import init_db, make_session_factory
from arxiv_digest.errors import CircuitBreaker, CircuitOpenError, RetryableError
from arxiv_digest.models import Artifact, Paper, PipelineError
from arxiv_digest.stages.acquire import ArxivFetchClient, detect_source_kind, run_acquire


def make_test_session_factory():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    return make_session_factory(engine)


def make_tar_gz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def seed_paper(session_factory, arxiv_id: str = "2507.00001", status: str = "prefiltered") -> int:
    with session_factory() as session:
        paper = Paper(
            arxiv_id=arxiv_id,
            title="t",
            abstract="a",
            authors=[],
            primary_category="cs.AI",
            categories=["cs.AI"],
            datestamp=date(2026, 7, 15),
            submitted_at=date(2026, 7, 15),
            status=status,
        )
        session.add(paper)
        session.commit()
        return paper.id


def build_transport(routes: dict[str, bytes]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        for suffix, content in routes.items():
            if url.endswith(suffix):
                return httpx.Response(200, content=content)
        return httpx.Response(404, content=b"not found")

    return httpx.MockTransport(handler)


# --------------------------------------------------------------------------
# Magic-byte detection
# --------------------------------------------------------------------------


def test_detect_source_kind_tar():
    raw = make_tar_gz({"main.tex": b"\\documentclass{article}"})
    assert detect_source_kind(raw) == "tar"


def test_detect_source_kind_gz_tex():
    raw = gzip.compress(b"\\documentclass{article}")
    assert detect_source_kind(raw) == "gz_tex"


def test_detect_source_kind_pdf():
    assert detect_source_kind(b"%PDF-1.4 rest of a pdf...") == "pdf_only"


def test_detect_source_kind_unknown():
    assert detect_source_kind(b"neither gzip nor pdf") == "unknown"


# --------------------------------------------------------------------------
# Successful acquire, end to end via MockTransport
# --------------------------------------------------------------------------


def test_run_acquire_success_stores_artifact_and_updates_status(tmp_path):
    session_factory = make_test_session_factory()
    paper_id = seed_paper(session_factory)

    source_raw = make_tar_gz(
        {"main.tex": b"\\documentclass{article}\\begin{document}x\\end{document}"}
    )
    pdf_raw = b"%PDF-1.4 fake pdf bytes"
    transport = build_transport(
        {"/e-print/2507.00001": source_raw, "/pdf/2507.00001": pdf_raw}
    )
    client = ArxivFetchClient(
        user_agent="tests/0.1",
        http_client=httpx.Client(transport=transport),
        sleep_fn=lambda s: None,
    )

    result = run_acquire(session_factory, client, data_dir=tmp_path)

    assert (result.acquired, result.withdrawn, result.failed) == (1, 0, 0)

    with session_factory() as session:
        paper = session.get(Paper, paper_id)
        assert paper.status == "acquired"

        artifact = session.get(Artifact, paper_id)
        assert artifact.source_kind == "tar"
        assert artifact.pdf_sha256 == hashlib.sha256(pdf_raw).hexdigest()
        assert Path(artifact.pdf_path).read_bytes() == pdf_raw
        assert Path(artifact.source_path).read_bytes() == source_raw
        assert Path(artifact.pdf_path).parent == tmp_path / "2026" / "07" / "2507.00001"


def test_run_acquire_404_marks_paper_dead_and_logs_terminal_error(tmp_path):
    session_factory = make_test_session_factory()
    paper_id = seed_paper(session_factory, arxiv_id="2507.00002")

    transport = build_transport({})  # everything 404s
    client = ArxivFetchClient(
        user_agent="tests/0.1",
        http_client=httpx.Client(transport=transport),
        sleep_fn=lambda s: None,
    )

    result = run_acquire(session_factory, client, data_dir=tmp_path)

    assert (result.acquired, result.withdrawn, result.failed) == (0, 1, 0)

    with session_factory() as session:
        paper = session.get(Paper, paper_id)
        assert paper.status == "dead"

        errors = session.execute(
            select(PipelineError).where(PipelineError.paper_id == paper_id)
        ).scalars().all()
        assert len(errors) == 1
        assert errors[0].error_type == "terminal"
        assert errors[0].context["status"] == 404


# --------------------------------------------------------------------------
# Circuit breaker
# --------------------------------------------------------------------------


class _AlwaysFailingClient:
    """Duck-types ArxivFetchClient: every fetch raises immediately, as if
    retries had already been exhausted upstream."""

    def __init__(self) -> None:
        self.calls = 0

    def fetch(self, url: str) -> bytes:
        self.calls += 1
        raise RetryableError("simulated persistent 503")

    def close(self) -> None:
        pass


def test_circuit_breaker_trips_and_aborts_remaining_papers(tmp_path):
    session_factory = make_test_session_factory()
    with session_factory() as session:
        for i in range(5):
            session.add(
                Paper(
                    arxiv_id=f"2507.0010{i}",
                    title="t",
                    abstract="a",
                    authors=[],
                    primary_category="cs.AI",
                    categories=["cs.AI"],
                    datestamp=date(2026, 7, 15),
                    status="prefiltered",
                )
            )
        session.commit()

    client = _AlwaysFailingClient()
    breaker = CircuitBreaker(threshold=3)

    with pytest.raises(CircuitOpenError):
        run_acquire(session_factory, client, data_dir=tmp_path, circuit_breaker=breaker)

    # Aborted after the 3rd consecutive failure -- never touched papers 4/5.
    assert client.calls == 3

    with session_factory() as session:
        failed_count = session.execute(
            select(func.count()).select_from(Paper).where(Paper.status == "failed_acquire")
        ).scalar_one()
        still_prefiltered = session.execute(
            select(func.count()).select_from(Paper).where(Paper.status == "prefiltered")
        ).scalar_one()
    assert failed_count == 3
    assert still_prefiltered == 2


def test_withdrawn_paper_does_not_count_toward_circuit_breaker(tmp_path):
    """A 404 means 'this paper was withdrawn', not 'arXiv is struggling' --
    it shouldn't push the breaker toward tripping."""
    session_factory = make_test_session_factory()
    with session_factory() as session:
        session.add(
            Paper(
                arxiv_id="2507.00020",
                title="t",
                abstract="a",
                authors=[],
                primary_category="cs.AI",
                categories=["cs.AI"],
                datestamp=date(2026, 7, 15),
                status="prefiltered",
            )
        )
        session.commit()

    transport = build_transport({})  # 404s
    client = ArxivFetchClient(
        user_agent="tests/0.1",
        http_client=httpx.Client(transport=transport),
        sleep_fn=lambda s: None,
    )
    breaker = CircuitBreaker(threshold=1)

    result = run_acquire(session_factory, client, data_dir=tmp_path, circuit_breaker=breaker)

    assert result.withdrawn == 1
    assert breaker.consecutive_failures == 0
