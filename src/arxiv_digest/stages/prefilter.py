"""Stage 2 — Pre-filter: no LLM, no download. The highest-leverage stage.

Runs on 'discovered' papers, before Acquire ever spends bandwidth on them
(production pipeline order: Discover -> Pre-filter -> Acquire — see
pipeline.py). Embeds `title + " " + abstract` with bge-small-en-v1.5
(CPU, sentence-transformers), scores cosine similarity against a
hand-written interest profile plus keyword/author boosts, keeps the top
`top_n` papers per day as 'prefiltered' (Acquire's input status) and marks
the rest 'prefiltered_out'.

Deliberately does NOT know about Phase 11's watch boosts or Phase 14's
feedback centroid here in `compute_prefilter_score` -- those are added
additively in `run_prefilter` itself (Phase 11 folds in `Paper.watch_boost`
via a Watch lookup; Phase 14 blends in a centroid similarity), so this
module's core scoring stays testable in isolation.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import Any, Protocol
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.logging_config import get_logger
from arxiv_digest.models import Feedback, Paper, Watch, WatchMatch

MIN_UPVOTES_FOR_CENTROID = 50

# Hand-written topic paragraphs -- replaced by a centroid of thumbed-up
# papers once ~50 are labeled (Phase 14), used alongside (not instead of)
# this profile even then. Edit this list directly to retune interests;
# there is no DB-backed profile in v1.
INTEREST_PROFILE: list[str] = [
    "Autonomous LLM agents that plan, use tools, and take multi-step "
    "actions, including agent architectures, tool-use benchmarks, and "
    "agentic reasoning loops.",
    "Efficient LLM inference and training: KV cache compression, "
    "quantization, distillation, retrieval-augmented generation, long "
    "context methods, and mixture-of-experts routing.",
    "Novel training methods, optimizers, and scaling laws for large "
    "language models, including reinforcement learning from human or AI "
    "feedback.",
    "Multi-agent systems and coordination among multiple LLM-driven "
    "agents, including debate, negotiation, and emergent collaboration.",
    "Vision-language models and multimodal reasoning, including "
    "document understanding and grounding language in images or video.",
]

# Flat additive boosts for keyword hits in the title (case-insensitive
# substring match) -- deliberately small relative to a typical cosine
# similarity range so they nudge borderline papers rather than dominate.
KEYWORD_BOOSTS: dict[str, float] = {
    "agent": 0.05,
    "agentic": 0.05,
    "memory": 0.04,
    "retrieval": 0.04,
    "kv cache": 0.08,
    "distillation": 0.04,
    "reasoning": 0.04,
    "long context": 0.05,
    "tool use": 0.05,
    "tool-use": 0.05,
}

# Known-lab / known-author allowlist -- populate by editing this file
# directly (same hand-written spirit as INTEREST_PROFILE). Matched against
# Paper.authors[*]['keyname'].
AUTHOR_ALLOWLIST: set[str] = set()

AUTHOR_ALLOWLIST_BOOST = 0.2


class Embedder(Protocol):
    def __call__(self, texts: list[str]) -> list[list[float]]: ...


@lru_cache(maxsize=1)
def _load_sentence_transformer():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")


def default_embedder(texts: list[str]) -> list[list[float]]:
    """CPU sentence-transformers embedder, lazily loaded once per process.
    Tests should inject a deterministic fake instead (same DI pattern as
    OAIPMHClient/ArxivFetchClient) rather than downloading a real model."""
    model = _load_sentence_transformer()
    vectors = model.encode(list(texts))
    return [[float(x) for x in vector] for vector in vectors]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_centroid(session: Session, min_upvotes: int = MIN_UPVOTES_FOR_CENTROID) -> list[float] | None:
    """Mean embedding of up-voted papers (Phase 14) -- returns None below
    `min_upvotes`, so run_prefilter's blend stays a no-op (pure
    hand-written profile) until there's enough signal to trust, per the
    plan's "alongside, not replacing, until proven out"."""
    rows = session.execute(
        select(Paper.embedding)
        .join(Feedback, Feedback.paper_id == Paper.id)
        .where(Feedback.signal == "up", Paper.embedding.is_not(None))
    ).scalars().all()
    if len(rows) < min_upvotes:
        return None
    dims = len(rows[0])
    centroid = [0.0] * dims
    for vector in rows:
        for i, value in enumerate(vector):
            centroid[i] += value
    return [value / len(rows) for value in centroid]


def compute_prefilter_score(
    embedding: list[float],
    profile_embeddings: list[list[float]],
    title: str,
    authors: list[dict[str, Any]],
    centroid: list[float] | None = None,
) -> float:
    """Max cosine similarity against any interest-profile paragraph, plus
    keyword and author-allowlist boosts. Watch boosts (Phase 11) are NOT
    applied here -- see module docstring. `centroid` (Phase 14) is None by
    default -- once compute_centroid returns a real centroid, it's blended
    50/50 with the hand-written profile's similarity, alongside (not
    replacing) INTEREST_PROFILE."""
    profile_similarity = max(
        (cosine_similarity(embedding, profile) for profile in profile_embeddings),
        default=0.0,
    )
    similarity = (
        profile_similarity
        if centroid is None
        else 0.5 * profile_similarity + 0.5 * cosine_similarity(embedding, centroid)
    )
    title_lower = title.lower()
    keyword_boost = sum(boost for keyword, boost in KEYWORD_BOOSTS.items() if keyword in title_lower)
    author_boost = (
        AUTHOR_ALLOWLIST_BOOST
        if any(author.get("keyname") in AUTHOR_ALLOWLIST for author in authors)
        else 0.0
    )
    return similarity + keyword_boost + author_boost


def _apply_watch_boosts(session: Session, papers: list[Paper], run_id: str) -> None:
    """Additive to prefilter_score (Phase 11) -- does not replace it. Writes
    one WatchMatch row per hit so the boost is auditable, same debuggability
    requirement docs/adr/0001 applies to agent tool calls via AgentTrace."""
    watches = session.execute(select(Watch)).scalars().all()
    if not watches:
        return
    author_watches = [w for w in watches if w.type == "author"]
    topic_watches = [w for w in watches if w.type == "topic"]

    for paper in papers:
        boost = 0.0
        author_keynames = {author.get("keyname") for author in paper.authors}
        for watch in author_watches:
            if watch.value in author_keynames:
                boost += watch.boost_weight
                session.add(WatchMatch(paper_id=paper.id, watch_id=watch.id, run_id=run_id))
        haystack = f"{paper.title} {paper.abstract}".lower()
        for watch in topic_watches:
            if watch.value.lower() in haystack:
                boost += watch.boost_weight
                session.add(WatchMatch(paper_id=paper.id, watch_id=watch.id, run_id=run_id))
        paper.watch_boost = boost


@dataclass
class PrefilterRunResult:
    run_id: str
    embedded: int = 0
    kept: int = 0
    filtered_out: int = 0


def run_prefilter(
    session_factory: sessionmaker[Session],
    embedder: Embedder | None = None,
    top_n: int = 40,
    limit: int | None = None,
) -> PrefilterRunResult:
    run_id = str(uuid4())
    log = get_logger(stage="prefilter", run_id=run_id)
    embed = embedder or default_embedder
    result = PrefilterRunResult(run_id=run_id)

    session = session_factory()
    try:
        query = select(Paper).where(Paper.status == "discovered")
        if limit:
            query = query.limit(limit)
        papers = session.execute(query).scalars().all()
        if not papers:
            log.info("prefilter.complete", embedded=0, kept=0, filtered_out=0)
            return result

        profile_embeddings = embed(INTEREST_PROFILE)
        embeddings = embed([f"{paper.title} {paper.abstract}" for paper in papers])
        centroid = compute_centroid(session)

        by_day: dict[date, list[Paper]] = defaultdict(list)
        for paper, embedding in zip(papers, embeddings):
            paper.embedding = embedding
            paper.prefilter_score = compute_prefilter_score(
                embedding, profile_embeddings, paper.title, paper.authors, centroid=centroid
            )
            result.embedded += 1
            by_day[paper.datestamp].append(paper)

        _apply_watch_boosts(session, papers, run_id)

        for day, day_papers in by_day.items():
            day_papers.sort(key=lambda p: p.prefilter_score, reverse=True)
            for rank, paper in enumerate(day_papers):
                if rank < top_n:
                    paper.status = "prefiltered"
                    result.kept += 1
                else:
                    paper.status = "prefiltered_out"
                    result.filtered_out += 1
            log.info(
                "prefilter.day.done",
                datestamp=day.isoformat(),
                kept=min(top_n, len(day_papers)),
                total=len(day_papers),
            )

        session.commit()
    finally:
        session.close()

    log.info(
        "prefilter.complete",
        embedded=result.embedded,
        kept=result.kept,
        filtered_out=result.filtered_out,
    )
    return result
