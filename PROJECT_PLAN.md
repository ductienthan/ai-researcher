# arXiv Daily AI Research Digest — Project Plan

Derived from the architecture design (v1.0, 2026-07-15). This turns §10's build order into concrete, sequenced tasks with dependencies and exit criteria. Follow the phases in order — each one deliberately proves the pipeline works before spending money on the next.

Phases 4-6 below are superseded by [docs/adr/0001-agentic-pipeline.md](docs/adr/0001-agentic-pipeline.md) (2026-07-18): the two LLM stages are now bounded, tool-using agents rather than fixed prompts, and there's a new Phase 9 for an on-demand `ask` CLI agent. Phase numbers and Done-when criteria are kept so this still reads as a build order; the Tasks lists point at `src/arxiv_digest/agents/` instead of `src/arxiv_digest/stages/local_llm.py` / `deep_llm.py`.

Phases 10-14 (added 2026-07-26) are capability extensions on top of a working Phase 1-9 core — don't start any of them before the nightly pipeline and `ask` agent are trustworthy. They elevate two stubs already listed under Phase 8 (weekly clustering → Phase 12, feedback loop → Phase 14) into fully scoped phases, and add three genuinely new capabilities (Phase 10, 11, 13).

## Prerequisites (Phase 0)

- Python 3.12, PostgreSQL 16 with `pgvector` extension, Docker + Docker Compose installed.
- Ollama installed with `gemma4:12b` pulled (`ollama pull gemma4:12b`).
- Anthropic API key.
- Decide where this runs (see Open Decision below) — a personal machine or GPU VM, not a company-managed laptop, since it's a nightly local-inference daemon.
- `uv` or `poetry` for dependency management; initialize `pyproject.toml`.

Done when: `docker compose up` brings up Postgres with pgvector enabled, and `ollama run gemma4:12b "hello"` returns a response.

## Phase 1 — Discovery ingestion

Scope: OAI-PMH harvester, `papers` table, throttled HTTP client, structured logging.

Tasks:
- Implement `httpx`-based client wrapping arXiv's `export.arxiv.org/oai2`, single-threaded, 3s sleep between requests, `tenacity` backoff on 503/429.
- Implement `ListRecords` paging via `resumptionToken` for `set=cs` and `set=stat`.
- Parse `<categories>` and keep only cs.AI, cs.LG, cs.CL, cs.CV, cs.MA, stat.ML.
- Create `papers` table (§7 schema) and upsert logic keyed on base arxiv_id, with `version` tracked separately.
- Persist `last_successful_harvest_date` watermark; only advance on full success.
- Wire up `structlog` JSON logging with `run_id`/`stage` context on every line.

Done when: metadata for yesterday lands in Postgres; running the job twice produces zero duplicate rows.

## Phase 2 — Acquire + LaTeX extraction

Scope: throttled artifact fetcher, LaTeX AST parsing, equation capture. This is the phase with the most real engineering risk.

Tasks:
- Fetch `/e-print/{id}` and `/pdf/{id}` from `export.arxiv.org`, detect payload type by magic bytes (tar / gzip / pdf).
- Store artifacts under `/data/papers/{yyyy}/{mm}/{arxiv_id}/`; record path + sha256 in `artifacts` table.
- Find main `.tex` (via `\documentclass`), flatten `\input`/`\include` recursively using `pylatexenc`.
- Strip bibliography, comments, acknowledgments.
- Extract equation environments (`equation`, `align`, `gather`, `multline`, `eqnarray`, `displaymath`, `$$...$$`, long inline math) into a structured list with stable placeholder IDs; write `extractions` table (sections, equations, body_text).
- Handle terminal failures (malformed tar, no `\documentclass`) by routing to the vision-OCR fallback stub (full implementation deferred to Phase 8).

Done when: on 5 known math-heavy papers, extracted equations round-trip to valid, renderable LaTeX by eyeball check.

## Phase 3 — Pre-filter

Scope: embedding-based relevance filter, run before any download in the live pipeline (Phase 2 dev order is fine, but note the production pipeline order is Discover → Pre-filter → Acquire).

Tasks:
- Embed `title + abstract` with `bge-small-en-v1.5` (CPU, sentence-transformers), store in `pgvector` column on `papers`.
- Define an initial interest profile (hand-written topic paragraphs).
- Compute cosine similarity → `prefilter_score`; add keyword boosts and author allowlist.
- Keep top ~40/day; mark the rest `prefiltered_out`.

Done when: the top-40 list for a real day looks like papers you'd actually want to read.

## Phase 4 — Scout agent (Gemma 4, agentic triage + compression)

Scope: a bounded tool-call loop per paper, not two fixed calls. See `src/arxiv_digest/agents/scout.py` and docs/adr/0001 §1.

Tasks:
- Wire `agents/loop.run_bounded_loop` with an `OllamaClient` (agents/scout.py), `SCOUT_TOOL_NAMES` (get_full_text, get_section, get_equations, get_similar_papers), `MAX_ITERATIONS = 6`.
- Output schema unchanged from the original §5.3 design plus `priority_score` (investigation payoff, used by the router — not a new paid signal).
- Retry policy: invalid JSON twice → fall back to abstract-only heuristic triage (`_fallback_triage`); Ollama connection error 3x/30s → abort the run.
- Write `local_analysis` (now includes `iterations_used` — watch its average as a loop-health diagnostic); every turn — tool or model — logs to `token_usage` (`cost_usd = 0`, `provider = 'local'`) via `agents/loop.py`, and to `agent_traces` for debugging (docs/adr/0001 Consequences).

Done when: compression ratio lands around 0.15; triage JSON parses successfully 100% of the time across a full day's batch; `avg_tool_calls_per_paper` is stable run over run (a jump signals a prompt regression making the loop over-explore).

## Phase 5 — Router + analyst agent (deep dive) + token ledger + budget guard

Scope: a deterministic allocator (`agents/router.py`) followed by a paid, budget-guarded agent (`agents/analyst.py`), restricted to Phase 4 survivors. Don't start this before Phase 4 is solid — the whole point is proving relevance for free first. See docs/adr/0001 §2-3.

Tasks:
- **Router** (`run_router`, not an LLM call): rank `deep_dive_worthy` survivors by `priority_score` + `prefilter_score`, spend a fixed per-paper cost estimate against `daily_budget_usd`, mark the cut as `deferred_budget`. Not-worthy papers go straight to `local_only`.
- **Analyst evidence-gathering** (`run_analyst`, Haiku, `MAX_GATHER_ITERATIONS = 3`, budget-guarded *per turn* via `agents/loop.py` — not just once before the paper): tools get_equations, get_section, get_similar_papers, filling in whatever the scout's `condensed_doc` left open.
- **Analyst synthesis** (Sonnet 5, one call per paper): algorithm steps, novelty vs. prior work, plain-language equation explanation, what would break it, read-in-full verdict — JSON per `SYNTHESIS_SYSTEM_PROMPT`.
- Implement `token_usage` ledger (`metering/ledger.py`, §6.3 schema) — every turn writes a row, including failures and local ($0) calls.
- Implement `rates.yaml`-driven cost calculation (`metering/rates.py`), correctly treating `cache_creation_input_tokens` and `cache_read_input_tokens` as additive to `input_tokens`, not overlapping.
- Implement `/v1/messages/count_tokens` pre-flight (currently a fixed estimate in `AnthropicHaikuClient.project_cost_usd` — swap for the real call) and `BudgetGuard` (`DAILY_BUDGET_USD`, `PER_PAPER_CEILING_USD`); on breach, mark the paper `deferred_budget` and still produce a digest from local-only summaries.
- Model routing unchanged in spirit: Haiku 4.5 for the gathering loop, Sonnet 5 for synthesis, Opus 4.8 only on manual demand (not wired into any agent yet — add as an `ask` `--model opus` override if needed).

Done when: ledgered cost matches the Anthropic console invoice within a few percent.

## Phase 6 — Caching + Batch API (synthesis only)

Scope: cost optimization layer on top of a working Phase 5. **Changed by the agentic redesign**: only the analyst's *synthesis* call is batchable — the evidence-gathering loop needs a synchronous round-trip to decide its next tool call, so it can't go through the async Batch API. This is a deliberate tradeoff (docs/adr/0001 Consequences), not an oversight: batch the expensive call (Sonnet), keep the cheap one (Haiku) synchronous.

Tasks:
- Mark the synthesis system prompt with `cache_control: ephemeral`, 1-hour TTL (amortizes across a whole night's batch) — already wired in `AnthropicBatchClient.submit`.
- Submit all of a run's evidence-gathered papers as one Batch API request (`AnthropicBatchClient.submit`/`poll_until_complete`); poll for results instead of synchronous calls.
- Add `cache_hit_ratio` to the `daily_spend` view and alert if it doesn't climb above ~0.5 within a run.

Done when: `cache_hit_ratio > 0.5` on synthesis calls and daily cost roughly halves versus Phase 5's synthesis-call baseline (evidence-gathering cost doesn't change — it was never batchable).

## Phase 7 — Digest + delivery

Scope: the thing you actually read every morning.

Tasks:
- FastAPI endpoints: `/digest/{date}`, `/papers/{id}`, `/runs/{id}`, `/health`.
- Markdown digest renderer combining deep-dive results + local-only summaries, with the run health footer (§8.4 format).
- Optional email or Slack webhook delivery.
- Wire up `APScheduler` for the daily 06:00 PT run.

Done when: you read a real digest at breakfast, generated end-to-end by the scheduler with no manual steps.

## Phase 8 — Fallback path + refinements

Scope: everything explicitly deferred until the core loop is trustworthy.

Tasks:
- Vision-OCR fallback for PDF-only papers (Gemma 4 multimodal, or Marker/Nougat if quality disappoints); tag `extraction_method = 'vision_ocr'`.
- Weekly topic clustering using stored embeddings.
- Thumbs-up feedback loop → replace hand-written interest profile with a centroid of liked papers once ~50 are labeled.
- Data quality alarms (§8.5): compression ratio bounds, empty-equations-when-source-has-equations, deep-dive-rate bounds, low-discovery-count alert.

## Phase 9 — Ask agent (new, docs/adr/0001 §4)

Scope: on-demand CLI Q&A over the digest DB — not part of the nightly run, triggered explicitly by `python -m arxiv_digest.pipeline ask "<question>"`.

Tasks:
- `agents/ask.run_ask`: free by default (same local Ollama client the scout uses), read-only tools (query_digest, search_papers, get_paper_detail, get_spend_summary), `MAX_ITERATIONS = 8`.
- `rerun_deep_dive` tool (paid, side-effecting) only added to the tool set behind `--allow-spend`; still budget-guarded regardless of the flag — the flag grants permission to try, not to ignore budget.
- `agents/analyst.run_single_deep_dive`: synchronous (non-batched) version of the Phase 5 analyst for one paper, since an interactive question can't wait for tonight's batch.

Done when: `ask "what got flagged yesterday"` answers correctly against a populated DB with zero spend, and `ask "give me a deep dive on <arxiv_id>" --allow-spend` produces a `deep_analysis` row and reports its cost.

## Phase 10 — Ask agent: cross-paper research tools

Scope: extend `agents/ask.py`'s tool set beyond the local DB lookups already in Phase 9, so `ask` can answer comparative/citation questions instead of only "what got flagged yesterday."

Tasks:
- `find_citing_papers(arxiv_id)`: check newly discovered papers' abstracts/references for mentions of a given arxiv_id or title (Semantic Scholar API lookup, cached) — flag papers that appear to build on or contradict a given one.
- `compare_papers(id1, id2)` tool: pull both papers' `deep_analysis` (or `local_analysis` if no deep dive exists) rows and produce a structured diff (approach, claimed novelty, benchmarks) — a Haiku call, budget-guarded like `rerun_deep_dive`.
- Add both to the `ask` tool set behind `--allow-spend` where they touch a paid model or an external, rate-limited API — consistent with the existing rule that the flag grants permission to try, not to ignore budget.

Done when: `ask "what's cited paper X since it came out"` and `ask "compare 2601.xxxxx and 2601.yyyyy" --allow-spend` produce coherent structured answers against a populated DB.

## Phase 11 — Author/topic watch (priority boosting)

Scope: a `watches` table + CLI subcommands so specific authors or topics get boosted before the router allocates budget, instead of relying on embedding similarity alone.

Tasks:
- `watches` table: `type` (author|topic), `value`, `boost_weight`.
- CLI: `python -m arxiv_digest.pipeline watch add author "Author Name"` / `watch add topic "..."` / `watch list` / `watch remove`.
- Apply the boost during Phase 3 pre-filter (author exact-match on parsed author list) and fold it into Phase 4's `priority_score` alongside `prefilter_score` — additive, not a replacement for embedding similarity.
- Log which papers were boosted and why (`agent_traces` or a lighter `watch_matches` table) so router allocation stays auditable, per the debuggability constraint in docs/adr/0001.

Done when: adding a watched author causes their next paper to reach the analyst even if its embedding score alone wouldn't have made the top-40 cut, and the reason is visible in the trace.

## Phase 12 — Weekly synthesis agent

Scope: elevate Phase 8's "weekly topic clustering" stub into a scheduled agent turn that writes a short field-level summary, distinct from the nightly per-paper digest.

Tasks:
- Cluster the week's `papers` embeddings (existing pgvector column) with a lightweight method (k-means or HDBSCAN over ~7 days of vectors) — free, no LLM call.
- One Haiku call per cluster (not per paper) summarizing the theme and which papers belong to it — bounded and budget-guarded like the analyst.
- Render as a `/digest/weekly/{week}` endpoint and markdown file, delivered via the same channel as Phase 7's daily digest.
- Wire into `APScheduler` for a weekly run (e.g. Sunday) alongside the nightly job.

Done when: a real week's papers produce 3-6 clusters with human-readable theme names that match what you'd label them yourself.

## Phase 13 — Reproducibility signal

Scope: a free, heuristic-only signal — no LLM call — flagging whether a paper has an available code repo.

Tasks:
- Regex/heuristic scan of abstract + first-page text (already extracted in Phase 2) for GitHub/GitLab/HuggingFace URLs or phrases like "code available at."
- Store `has_code_link: bool` + extracted URL on `papers` (or `extractions`); surface it in the digest render (Phase 7) as a badge.
- Optional: a background check that the linked repo actually resolves (HEAD request, cached) — decoupled from the nightly run so it can't block discovery.

Done when: a spot check of 20 known papers-with-code correctly flags 18+ as `has_code_link = true` with zero paid calls.

## Phase 14 — Personalization feedback loop

Scope: elevate Phase 8's "thumbs-up feedback loop" stub into the mechanism that actually replaces the hand-written interest profile from Phase 3.

Tasks:
- `feedback` table: `paper_id`, `signal` (up|down), `timestamp`; CLI capture at minimum for v1 (`ask feedback up <arxiv_id>`) — webhook/email-reply parsing is a stretch goal, not required for Done.
- Once ≥50 up-votes accumulate, compute a centroid embedding of liked papers; use it alongside (not replacing, until proven out) the hand-written profile in Phase 3's cosine-similarity scoring.
- Track prefilter precision before/after the switch (did the top-40 list get more relevant, judged by your own subsequent feedback) to decide whether to fully cut over.

Done when: after 50 labeled papers, the centroid-based `prefilter_score` correlates at least as well with your feedback as the hand-written profile did, measured over a week of runs.

## Cross-cutting, build alongside every phase

- Error handling: per-item try/except at every stage, retryable vs. terminal classification (§8.2), `pipeline_errors` table, circuit-breaker after 10 consecutive acquire failures.
- Status machine (§7) as the queue — no separate queue infra needed at this scale. Extended per docs/adr/0001: `locally_analyzed -> local_only | routed_for_deep_dive -> deep_analyzed`, `routed_for_deep_dive -> deferred_budget` (see models.py's status machine docstring for the full diagram).
- `runs` summary row per execution (counts per stage, cost, errors, duration).
- `agent_traces` row per tool call / model turn for the three agentic stages (scout, analyst evidence-gathering, ask) — the debugging tool that replaces "read the code path" once behavior varies per paper (docs/adr/0001 Consequences). Non-negotiable, not a nice-to-have.

## Open decisions to resolve before/during Phase 1

- Where this runs (personal machine vs. GPU VM) — not a company-managed laptop.
- Retention policy: keep artifacts only for `deep_analyzed` papers, drop the rest after extraction; keep extracted text indefinitely.
- v2 paper handling: re-run only if already `deep_analyzed`, and diff against the prior version.

## Reference: cost sanity target

~300 papers/day discovered, ~40 pre-filtered, ~7 reach the analyst → roughly $0.03–$0.06/day, ~$1–2/month, with >95% of tokens handled locally. This target is unchanged by the agentic redesign (docs/adr/0001 Consequences) — the extra Haiku evidence-gathering turns are small relative to Sonnet's per-token cost, and the router still enforces `daily_budget_usd` before any of those 7 papers get their agent loop started. Verify against the `daily_spend` view rather than trusting the estimate once Phase 5 is live; also watch `avg_tool_calls_per_paper` across scout and analyst runs as a second signal — a prompt regression that makes either loop over-explore will show up there before it shows up in `daily_spend`.
