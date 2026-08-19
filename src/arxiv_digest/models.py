"""SQLAlchemy models.

Phase 1 implements `papers` and `harvest_state`. Phase 2 adds `artifacts`,
`extractions`, and `pipeline_errors` (the audit table -- introduced now
because Acquire is the first stage with genuine per-item failures worth
tracking, e.g. "which stage fails most" per design doc §8.1). Remaining
tables arrive with their stages:
- local_analysis                  (Phase 4 -- scout agent output)
- deep_analysis, token_usage       (Phase 5 -- analyst agent output + ledger)
- runs                             (run-summary row, §8.4 -- add once a
                                     multi-stage run is actually being
                                     scheduled end-to-end)
- agent_traces                     (Phase 4/5 -- see docs/adr/0001, this is
                                     the debugging tool for agentic stages:
                                     with no fixed code path per paper, the
                                     trace is what answers "why did it do
                                     that" three weeks later)

Status machine (papers.status):
discovered -> acquired -> extracted -> locally_analyzed
    -> local_only -> digested                          (scout: not deep_dive_worthy)
    -> routed_for_deep_dive -> deep_analyzed -> digested (router: selected, within budget)
    -> deferred_budget                                  (router: selected, budget exhausted)
any -> failed_{stage} (retryable)
any -> dead (exhausted retries / withdrawn)
any -> skipped_ratelimited

`routed_for_deep_dive` and `deferred_budget` are written by the router
(agents/router.py, docs/adr/0001) rather than a fixed prefilter/budget
stage -- see that module's docstring for the allocation logic.

Note on `papers.embedding`: added in Phase 3 via `EmbeddingType` (below) --
a real pgvector VECTOR(384) on Postgres, plain JSON list[float] on every
other dialect, so SQLite-backed tests keep working with no extension
dependency while Phase 3's own scoring (computed in Python) works
identically on both.
"""

from datetime import date, datetime, timezone

from sqlalchemy import Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import JSON, TypeDecorator


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class EmbeddingType(TypeDecorator):
    """384-dim embedding column (Phase 3). Resolves to a real pgvector
    `Vector(384)` on Postgres (so `get_similar_papers`'s cosine_distance
    query works), and to a plain JSON list[float] on every other dialect --
    which is what the SQLite in-memory engine every test in this repo uses
    (`db.init_db` via `create_engine("sqlite:///:memory:")`) needs, since
    pgvector's type has no SQLite implementation. Phase 3's own scoring
    (stages/prefilter.py) never relies on SQL-side vector ops -- it computes
    cosine similarity in Python -- specifically so it works identically on
    both backends; only agents/tools.py's ANN lookup is Postgres-only, and
    that already degrades gracefully off-Postgres."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            from pgvector.sqlalchemy import Vector

            return dialect.type_descriptor(Vector(384))
        return dialect.type_descriptor(JSON())


class Paper(Base):
    __tablename__ = "papers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    arxiv_id: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    title: Mapped[str] = mapped_column(Text, nullable=False)
    abstract: Mapped[str] = mapped_column(Text, nullable=False)
    authors: Mapped[list] = mapped_column(JSON, nullable=False, default=list)  # [{"keyname","forenames","affiliation"}]

    primary_category: Mapped[str] = mapped_column(String(32), nullable=False)
    categories: Mapped[list] = mapped_column(JSON, nullable=False, default=list)  # list[str]

    submitted_at: Mapped[date | None] = mapped_column(Date, nullable=True)  # OAI <created>
    datestamp: Mapped[date] = mapped_column(Date, nullable=False, index=True)  # OAI header datestamp

    pdf_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    license: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Populated in Phase 3.
    prefilter_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    embedding: Mapped[list[float] | None] = mapped_column(EmbeddingType, nullable=True)
    # Additive boost from Phase 11 author/topic watches, folded into the
    # router's ranking key alongside priority_score -- see agents/router.py
    # and stages/prefilter.py. Lives here (not a Phase 11 migration) since
    # Phase 3 already touches every discovered paper once.
    watch_boost: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    status: Mapped[str] = mapped_column(String(32), nullable=False, default="discovered", index=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Paper(arxiv_id={self.arxiv_id!r}, version={self.version}, status={self.status!r})"


class HarvestState(Base):
    """One row per OAI set (`cs`, `stat`, ...). Tracks the last date the
    Discover stage *fully* completed for that set, so a failed run never
    advances the watermark and the next run re-covers the gap — the whole
    job is idempotent and self-healing without extra queue infrastructure.
    """

    __tablename__ = "harvest_state"

    set_name: Mapped[str] = mapped_column(String(32), primary_key=True)
    last_successful_harvest_date: Mapped[date] = mapped_column(Date, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )


class Artifact(Base):
    """One row per paper, written by Stage 3 (Acquire). `source_kind` is
    detected by magic bytes, never by extension/URL (§3)."""

    __tablename__ = "artifacts"

    paper_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True
    )
    pdf_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    source_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    pdf_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source_kind: Mapped[str | None] = mapped_column(String(16), nullable=True)  # 'tar'|'gz_tex'|'pdf_only'|'unknown'
    bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class Extraction(Base):
    """One row per paper, written by Stage 4 (Extract). `sections` and
    `equations` mirror the structures described in design doc §3."""

    __tablename__ = "extractions"

    paper_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True
    )
    method: Mapped[str] = mapped_column(String(16), nullable=False)  # 'latex_source' | 'vision_ocr'
    sections: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [{title, level, text_with_placeholders}]
    equations: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [{id, env, latex, label, section}]
    body_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    raw_token_est: Mapped[int | None] = mapped_column(Integer, nullable=True)
    extracted_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class PipelineError(Base):
    """Structured error audit log (§8.3). Errors are data, not just log
    lines -- "which stage fails most" should be a query, not an archaeology
    project."""

    __tablename__ = "pipeline_errors"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    paper_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("papers.id", ondelete="SET NULL"), nullable=True
    )
    stage: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    error_class: Mapped[str] = mapped_column(String(128), nullable=False)
    error_type: Mapped[str] = mapped_column(String(16), nullable=False)  # 'retryable' | 'terminal'
    message: Mapped[str] = mapped_column(Text, nullable=False)
    context: Mapped[dict | None] = mapped_column(JSON, nullable=True)  # url, status, attempt_no, request_id
    traceback: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempt: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    resolved: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class LocalAnalysis(Base):
    """One row per paper, written by the scout agent (agents/scout.py,
    docs/adr/0001). Same output shape the original fixed-prompt Phase 4
    design specified (§5.3) — `priority_score` is the one addition, and it
    exists so the router (Phase 5) can rank survivors without spending a
    paid call to do it."""

    __tablename__ = "local_analysis"

    paper_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True
    )
    is_novel_method: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    contribution_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    named_method: Mapped[str | None] = mapped_column(String(256), nullable=True)
    one_line: Mapped[str | None] = mapped_column(Text, nullable=True)
    topics: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    relevance_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    # Scout's own judgment of investigation payoff, folded with relevance_score
    # and prefilter_score by the router; NOT an LLM-priced call (see ADR §2).
    priority_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    deep_dive_worthy: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    condensed_doc: Mapped[str | None] = mapped_column(Text, nullable=True)
    # How many tool calls the scout used before scoring -- a bounded-loop
    # diagnostic, not business data. Watch its average: a jump means a
    # prompt regression is making the loop over-explore easy cases.
    iterations_used: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    analyzed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class DeepAnalysis(Base):
    """One row per paper, written by the analyst agent's synthesis call
    (agents/analyst.py). `evidence_gathered` denormalizes which tools the
    Haiku gathering loop used, so a digest reader (or `ask`) can see what
    grounded the writeup without joining agent_traces."""

    __tablename__ = "deep_analysis"

    paper_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True
    )
    algorithm_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    novelty_assessment: Mapped[str | None] = mapped_column(Text, nullable=True)
    equation_explanations: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [{equation_id, explanation}]
    what_would_break_it: Mapped[str | None] = mapped_column(Text, nullable=True)
    read_in_full_verdict: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    evidence_gathered: Mapped[list | None] = mapped_column(JSON, nullable=True)  # [{tool, args}]
    model_used: Mapped[str] = mapped_column(String(64), nullable=False)
    is_batch: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    analyzed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class TokenUsage(Base):
    """token_usage ledger (§6.3). Every model call — local or paid,
    success or failure, tool-orchestration turn or final synthesis — writes
    one row here. This is the only source of truth the budget guard and
    `daily_spend` are allowed to trust; nothing estimates spend from
    memory mid-run."""

    __tablename__ = "token_usage"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    paper_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("papers.id", ondelete="SET NULL"), nullable=True
    )
    stage: Mapped[str] = mapped_column(String(32), nullable=False, index=True)  # scout|analyst_gather|analyst_synthesize|ask
    provider: Mapped[str] = mapped_column(String(16), nullable=False)  # 'local' | 'anthropic'
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    # Additive to input_tokens, not a breakdown of it (opposite of OTel convention) -- see rates.py.
    cache_creation_input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cache_read_input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cache_ttl: Mapped[str | None] = mapped_column(String(8), nullable=True)  # '5m' | '1h'
    is_batch: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="ok")  # 'ok' | 'error'
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class Run(Base):
    """Run-summary row (§8.4), one per CLI invocation. `counts` and
    `cost_usd` are filled in as the run progresses so a crashed run still
    leaves a partial, honest record rather than nothing."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)  # uuid4, matches run_id elsewhere
    stage: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    counts: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    error_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="running")  # running|completed|failed


class CitationCache(Base):
    """Cache for Semantic Scholar citation lookups (Phase 10,
    agents/cross_paper_tools.py's `find_citing_papers` tool) -- avoids
    re-hitting the external, rate-limited API for repeat `ask` questions
    about the same paper within the tool's own TTL check (done in code,
    not enforced by this table)."""

    __tablename__ = "citation_cache"

    arxiv_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    payload: Mapped[dict] = mapped_column(JSON, nullable=False)
    fetched_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class Watch(Base):
    """Author/topic watch (Phase 11) -- boosts `Paper.watch_boost` during
    prefilter so specific authors/topics reach the analyst even when
    embedding similarity alone wouldn't have made the cut."""

    __tablename__ = "watches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    type: Mapped[str] = mapped_column(String(16), nullable=False, index=True)  # 'author' | 'topic'
    value: Mapped[str] = mapped_column(Text, nullable=False)
    boost_weight: Mapped[float] = mapped_column(Float, nullable=False, default=0.2)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class WatchMatch(Base):
    """One row per paper/watch hit (Phase 11) -- the auditability trail for
    "why did this paper get boosted", parallel to how AgentTrace answers
    "why did the agent do that" for the agentic stages."""

    __tablename__ = "watch_matches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(Integer, ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    watch_id: Mapped[int] = mapped_column(Integer, ForeignKey("watches.id", ondelete="CASCADE"))
    run_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class WeeklyDigest(Base):
    """One row per weekly synthesis run (Phase 12) -- `clusters` is a list
    of {theme_name, summary, paper_ids}, written once per week alongside
    (not replacing) the nightly per-paper digest."""

    __tablename__ = "weekly_digests"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    week_start: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    week_end: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    clusters: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class CodeLink(Base):
    """One row per paper with a detected code repo (Phase 13) -- a
    separate one-row-per-paper table, matching the Artifact/Extraction
    pattern rather than bloating `Paper` with an optional column."""

    __tablename__ = "code_links"

    paper_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("papers.id", ondelete="CASCADE"), primary_key=True
    )
    url: Mapped[str] = mapped_column(Text, nullable=False)
    verified: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    checked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class Feedback(Base):
    """Thumbs-up/down signal (Phase 14) -- once >=50 up-votes accumulate,
    stages/prefilter.py's `compute_centroid` blends a centroid of liked
    papers into prefilter scoring, alongside (not replacing) the
    hand-written INTEREST_PROFILE."""

    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    paper_id: Mapped[int] = mapped_column(Integer, ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    signal: Mapped[str] = mapped_column(String(8), nullable=False)  # 'up' | 'down'
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)


class AgentTrace(Base):
    """Turn-by-turn record of every bounded agent loop (scout, analyst
    gathering, ask). This is the debugging tool that replaces "read the
    code path" once behavior varies per paper — see docs/adr/0001
    Consequences. Keep `result_summary` short (truncate large tool
    results); this table is for reconstructing *decisions*, not for
    re-deriving full tool payloads (those live in their own tables)."""

    __tablename__ = "agent_traces"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(String(36), nullable=False, index=True)
    paper_id: Mapped[int | None] = mapped_column(
        Integer, ForeignKey("papers.id", ondelete="SET NULL"), nullable=True, index=True
    )
    agent_name: Mapped[str] = mapped_column(String(32), nullable=False, index=True)  # scout|analyst_gather|ask
    iteration: Mapped[int] = mapped_column(Integer, nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)  # tool_call|tool_result|model_text|stop_reason
    tool_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    tool_args: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    result_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
