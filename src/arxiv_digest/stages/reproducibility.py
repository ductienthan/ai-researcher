"""Reproducibility signal (Phase 13) -- a free, heuristic-only signal, no
LLM call, flagging whether a paper has an available code repo.

Two decoupled passes, on purpose:
1. `run_reproducibility_check` -- regex scan of abstract + extracted body
   text, part of the normal pipeline (cheap, no network).
2. `run_verify_code_links` -- a HEAD request per detected URL, NOT part of
   the nightly run, so a slow or dead link can never block discovery
   (per the plan: "decoupled from the nightly run so it can't block
   discovery"). Run it manually via `verify-code-links`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.logging_config import get_logger
from arxiv_digest.models import CodeLink, Extraction, Paper

BODY_TEXT_SCAN_CHARS = 2000

# URL-shaped patterns first (no capture group -- match.group(0) is the
# URL); the phrase-based pattern last, with a capture group for the URL
# it introduces. Order matters only in that a paper matching multiple
# patterns reports the first one found, which is fine -- detecting *a*
# code link is the goal, not picking the canonical one.
CODE_LINK_PATTERNS: list[re.Pattern] = [
    re.compile(r"https?://github\.com/[^\s\)\]}>,\"']+", re.IGNORECASE),
    re.compile(r"https?://(?:www\.)?gitlab\.com/[^\s\)\]}>,\"']+", re.IGNORECASE),
    re.compile(r"https?://huggingface\.co/[^\s\)\]}>,\"']+", re.IGNORECASE),
    re.compile(
        r"code\s+(?:is\s+|will\s+be\s+)?available\s+(?:at|from)\s*:?\s*(https?://\S+)",
        re.IGNORECASE,
    ),
]

_TRAILING_PUNCTUATION = ").,;:'\""


def detect_code_link(text: str) -> str | None:
    for pattern in CODE_LINK_PATTERNS:
        match = pattern.search(text)
        if match:
            url = match.group(1) if match.groups() else match.group(0)
            return url.rstrip(_TRAILING_PUNCTUATION)
    return None


@dataclass
class ReproRunResult:
    run_id: str
    scanned: int = 0
    found: int = 0


def run_reproducibility_check(
    session_factory: sessionmaker[Session], limit: int | None = None
) -> ReproRunResult:
    run_id = str(uuid4())
    log = get_logger(stage="repro", run_id=run_id)
    result = ReproRunResult(run_id=run_id)

    session = session_factory()
    try:
        already_linked = select(CodeLink.paper_id)
        query = (
            select(Paper, Extraction)
            .join(Extraction, Extraction.paper_id == Paper.id)
            .where(Paper.id.not_in(already_linked))
        )
        if limit:
            query = query.limit(limit)
        rows = session.execute(query).all()

        for paper, extraction in rows:
            haystack = f"{paper.abstract}\n{(extraction.body_text or '')[:BODY_TEXT_SCAN_CHARS]}"
            result.scanned += 1
            url = detect_code_link(haystack)
            if url:
                session.add(CodeLink(paper_id=paper.id, url=url))
                result.found += 1
                log.info("repro.paper.code_link_found", arxiv_id=paper.arxiv_id, url=url)
        session.commit()
    finally:
        session.close()

    log.info("repro.complete", scanned=result.scanned, found=result.found)
    return result


def verify_code_link(url: str, http_client: httpx.Client | None = None) -> bool:
    client = http_client or httpx
    try:
        response = client.head(url, timeout=5.0, follow_redirects=True)
        return 200 <= response.status_code < 400
    except httpx.HTTPError:
        return False


@dataclass
class VerifyRunResult:
    run_id: str
    checked: int = 0
    verified_ok: int = 0


def run_verify_code_links(
    session_factory: sessionmaker[Session],
    http_client: httpx.Client | None = None,
    limit: int | None = None,
) -> VerifyRunResult:
    run_id = str(uuid4())
    log = get_logger(stage="verify_code_links", run_id=run_id)
    result = VerifyRunResult(run_id=run_id)

    session = session_factory()
    try:
        query = select(CodeLink).where(CodeLink.verified.is_(None))
        if limit:
            query = query.limit(limit)
        code_links = session.execute(query).scalars().all()

        for code_link in code_links:
            ok = verify_code_link(code_link.url, http_client)
            code_link.verified = ok
            code_link.checked_at = datetime.now(timezone.utc)
            result.checked += 1
            if ok:
                result.verified_ok += 1
        session.commit()
    finally:
        session.close()

    log.info("verify_code_links.complete", checked=result.checked, verified_ok=result.verified_ok)
    return result
