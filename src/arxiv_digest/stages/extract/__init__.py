"""Stage 4 — Extract: orchestrates the LaTeX-source path (latex.py) and,
for papers without usable LaTeX source, the vision-OCR fallback
(vision.py, Phase 8). If the vision path itself fails (e.g. a PDF that
also fails to rasterize), the paper lands on `failed_extract` rather than
`dead` -- nothing is permanently wrong with it, a later reprocessing pass
can pick it back up.

`dead` stays reserved for withdrawn papers (404 at Acquire, Phase 1/2).
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.errors import TerminalError, log_pipeline_error
from arxiv_digest.logging_config import get_logger
from arxiv_digest.models import Artifact, Extraction, Paper
from arxiv_digest.stages.acquire import extract_tar_members
from arxiv_digest.stages.extract.latex import ExtractionResult, extract_from_source
from arxiv_digest.stages.extract.vision import VisionOCRClient, vision_ocr_extract


@dataclass
class ExtractRunResult:
    run_id: str
    extracted: int = 0
    deferred: int = 0  # routed to failed_extract: pdf-only or malformed source
    failed: int = 0  # unexpected/bug-shaped failure


def load_source_files(source_kind: str, source_path: Path, arxiv_id: str) -> dict[str, bytes]:
    raw = source_path.read_bytes()
    if source_kind == "tar":
        return extract_tar_members(raw)
    if source_kind == "gz_tex":
        # The original filename is lost -- arXiv serves a bare gzipped .tex
        # for this case -- so synthesize one ending in .tex, which is what
        # find_main_tex matches against.
        return {f"{arxiv_id}.tex": gzip.decompress(raw)}
    raise TerminalError(f"unsupported source_kind for LaTeX extraction: {source_kind!r}")


def _extract_one(
    artifact: Artifact | None,
    paper: Paper,
    inline_threshold: int,
    ocr_client: VisionOCRClient | None,
    ollama_model: str,
    ollama_host: str,
) -> ExtractionResult:
    if artifact is None or not artifact.source_kind:
        raise TerminalError("no artifact/source_kind recorded for this paper")

    if artifact.source_kind in ("pdf_only", "unknown"):
        return vision_ocr_extract(artifact, ocr_client, ollama_model, ollama_host)

    files = load_source_files(artifact.source_kind, Path(artifact.source_path), paper.arxiv_id)
    try:
        return extract_from_source(files, inline_threshold=inline_threshold)
    except TerminalError:
        # Malformed LaTeX archive, but we still have the PDF -- same
        # fallback path as pdf_only.
        return vision_ocr_extract(artifact, ocr_client, ollama_model, ollama_host)


def _write_extraction(session: Session, paper: Paper, extraction: ExtractionResult) -> None:
    existing = session.get(Extraction, paper.id)
    fields = dict(
        method=extraction.method,
        sections=extraction.sections,
        equations=extraction.equations,
        body_text=extraction.body_text,
        raw_token_est=extraction.raw_token_est,
    )
    if existing is None:
        session.add(Extraction(paper_id=paper.id, **fields))
    else:
        for key, value in fields.items():
            setattr(existing, key, value)


def run_extract(
    session_factory: sessionmaker[Session],
    inline_threshold: int = 8,
    limit: int | None = None,
    ocr_client: VisionOCRClient | None = None,
    ollama_model: str = "gemma4:12b",
    ollama_host: str = "http://localhost:11434",
) -> ExtractRunResult:
    run_id = str(uuid4())
    log = get_logger(stage="extract", run_id=run_id)
    result = ExtractRunResult(run_id=run_id)

    session = session_factory()
    try:
        query = select(Paper).where(Paper.status == "acquired")
        if limit:
            query = query.limit(limit)
        papers = session.execute(query).scalars().all()

        for paper in papers:
            artifact = session.get(Artifact, paper.id)
            try:
                extraction = _extract_one(
                    artifact, paper, inline_threshold, ocr_client, ollama_model, ollama_host
                )
                _write_extraction(session, paper, extraction)
                paper.status = "extracted"
                session.commit()
                result.extracted += 1
                log.info("extract.paper.ok", arxiv_id=paper.arxiv_id, method=extraction.method)

            except TerminalError as exc:
                session.rollback()
                paper.status = "failed_extract"
                log_pipeline_error(
                    session,
                    run_id=run_id,
                    paper_id=paper.id,
                    stage="extract",
                    error=exc,
                    error_type="terminal",
                    context={
                        "arxiv_id": paper.arxiv_id,
                        "source_kind": artifact.source_kind if artifact else None,
                    },
                )
                session.commit()
                result.deferred += 1
                log.error("extract.paper.deferred", arxiv_id=paper.arxiv_id, reason=str(exc))

            except Exception as exc:  # isolate this paper, never kill the run (§8.1)
                session.rollback()
                paper.status = "failed_extract"
                log_pipeline_error(
                    session,
                    run_id=run_id,
                    paper_id=paper.id,
                    stage="extract",
                    error=exc,
                    error_type="terminal",
                    context={"arxiv_id": paper.arxiv_id},
                )
                session.commit()
                result.failed += 1
                log.error("extract.paper.failed", arxiv_id=paper.arxiv_id, error=str(exc))

    finally:
        session.close()

    log.info(
        "extract.complete",
        extracted=result.extracted,
        deferred=result.deferred,
        failed=result.failed,
    )
    return result
