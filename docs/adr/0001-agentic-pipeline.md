# ADR 0001 — Convert the fixed-stage pipeline to bounded agentic loops

Status: proposed (Phase 4/5 not yet implemented — no working code to migrate)
Date: 2026-07-18

## Context

The pipeline as designed (PROJECT_PLAN.md) is a linear ETL sequence with a
status-column state machine: `discover -> prefilter -> acquire -> extract ->
local_llm -> deep_llm -> digest`. Two stages touch an LLM, and both were
specified as single fixed prompts:

- **local_llm** (Phase 4): one triage call + one compression call per paper,
  against a pre-built condensed doc. Free (Ollama/Gemma).
- **deep_llm** (Phase 5): one deep-dive call per survivor, against a fixed
  1.5-2k token condensed doc. Paid (Claude), budget-guarded, batched, cached.

Neither stage decides anything about *how* to investigate a paper — the
condensation happens once, upstream, the same way for every paper, and the
model just writes about whatever it was handed. There's no path for "this
paper's central claim hinges on equation 7, go re-read section 4 before
scoring it" — the model gets one shot at whatever text arrived in the
prompt.

The ask: make the LLM-touching stages agentic — let the model decide what
to look at — and add a way to ask the system questions on demand instead of
only reading a nightly digest.

Constraints that shaped this decision, in priority order:

1. **Budget: ~$1-2/month.** The original cost target (§ PROJECT_PLAN
   "Reference: cost sanity target") was $0.03-0.06/day, ~$1-2/month, at
   >95% of tokens handled locally. Going agentic must not blow through
   that by turning every deep-dive into an open-ended, multi-turn Claude
   conversation.
2. **CLI-only query surface.** No web UI or chat server needed yet — `ask`
   is a new subcommand on the existing `python -m arxiv_digest.pipeline`
   entrypoint.
3. **Debuggability.** The existing design leans hard on the status column
   as a resumable queue and `pipeline_errors` as an audit trail (§8). An
   agent whose behavior varies paper-to-paper needs the same property —
   you must be able to reconstruct *why* it made a call three weeks later,
   not just that it made one.

## Decision

Split "agentic" into three different mechanisms rather than one generic
"give the model tools and let it loop" pattern, because the three stages
have wildly different cost profiles:

### 1. Scout agent (was `local_llm.py`) — free, loops freely

Runs on Ollama/Gemma, so extra tool calls cost nothing but wall-clock time.
Gets real tools instead of a pre-built condensed doc:
`get_full_text`, `get_section(name)`, `get_equations`, `get_similar_papers`
(pgvector lookup). It decides how deep to read before scoring — title +
abstract only for the obvious pass/fail cases, full text + equations for
borderline ones. Bounded at `max_iterations=6` purely to stop a
misbehaving local model from looping forever, not for cost reasons.
Output shape is unchanged from the original design: `local_analysis` row
with novelty flag, relevance score, deep_dive_worthy, condensed doc, plus
a new `priority_score` (see router, below).

### 2. Budget-aware router (new — `router.py`) — free, not an LLM at all

The original design's "top-N prefilter cutoff" and the Phase 5 budget
guard are merged into one allocator that runs between scout and analyst:
sort scout survivors by `priority_score` (scout's novelty/relevance
judgment, an existing signal — not a new paid call), walk the list
spending against `daily_budget_usd` using a fixed per-paper cost estimate,
and mark the rest `deferred_budget` the moment the running total would
exceed budget.

This is deliberately **not** an LLM call. Spending a Claude call just to
decide *whether* to spend more Claude calls is the kind of self-defeating
agentic pattern that would eat the $1-2/month target on accounting
overhead alone. The judgment (which papers matter) is agentic — it comes
from the scout's investigation. The allocation (how many can we afford
today) is arithmetic and stays deterministic, auditable, and free. If this
turns out to leave money on the table (e.g., budget underspent most days
because scores cluster), revisit with a cheap Haiku tie-breaker only among
papers within a narrow score band — not a general-purpose ranking agent.

### 3. Analyst agent (was `deep_llm.py`) — paid, split into a cheap loop + one batched call

The only stage where a genuine multi-turn tool loop touches the paid API,
so it gets the tightest bounds:

- **Evidence-gathering (Haiku, synchronous, max 3 tool round-trips).**
  Same read tools as the scout (`get_equation`, `get_section`,
  `get_similar_papers`), plus nothing else — no web search, no new paid
  calls inside the loop itself, since the tools only read data already in
  Postgres/the filesystem. Haiku is $1/$5 per Mtok vs. Sonnet's $2/$10, so
  three orchestration turns cost roughly what one Sonnet turn would.
- **Synthesis (Sonnet 5, one call, submitted via Batch API).** Once
  evidence-gathering finishes for a paper, the actual deep-dive writeup is
  a single call with everything the loop found — no further tool use
  needed. That means it can still go through the Batch API (50% off) and
  prompt caching exactly as Phase 6 planned, because batching only breaks
  for calls that need a *synchronous* round-trip to decide the next tool
  call. All of a night's synthesis calls get queued together after every
  paper's evidence-gathering loop has finished.

This is the one place the budget guard has to change shape: pre-flight
`count_tokens` before a single call becomes pre-flight *plus* a per-turn
check inside the Haiku loop (bail to "local-only summary" if the loop
alone is about to blow the per-paper ceiling before synthesis even runs).

### 4. Ask agent (new — CLI `ask` subcommand)

`python -m arxiv_digest.pipeline ask "<question>"`. Haiku by default,
read-only tools over the DB (`query_digest`, `search_papers`,
`get_paper_detail`, `get_spend_summary`). This is the one place an
open-ended loop is acceptable, because the user is triggering it
consciously and it doesn't run unattended — but `rerun_deep_dive` (the
only tool that spends money) requires an explicit `--allow-spend`
CLI flag plus a printed cost estimate before it fires, so a curious
question can't silently trigger a paid Sonnet call.

## Consequences

- **Every agent call — tool or model — writes an `AgentTrace` row**
  (new table: run_id, paper_id, agent_name, iteration, tool_name, args,
  result_summary, model_turn tokens). This is what replaces "read the
  code path" as the debugging tool, since the code path is no longer
  fixed per paper. Without this, "why did it defer paper X" becomes
  unanswerable three weeks later — this is non-negotiable, not a nice-to-have.
- Cost profile should stay close to the original estimate: scout is still
  free, router is still free, and the analyst's extra Haiku turns are
  small relative to Sonnet's per-token cost — the dominant cost is still
  one Sonnet call per survivor, same as the original one-shot design, just
  better-informed. Verify against `daily_spend` once Phase 5 is live,
  exactly as the original plan already says to do — the agentic change
  doesn't remove that obligation, it adds a second thing to watch
  (`avg_tool_calls_per_paper`, to catch a prompt regression that makes the
  loop want to explore everything).
- The status machine and `pipeline_errors` audit table are **not**
  replaced — they're still the resumable queue and the failure log. Only
  the *decision* logic that used to be hardcoded per stage (fixed top-40,
  fixed one-shot prompt) becomes agent-driven. Resumability doesn't
  change: a paper stuck mid-loop on a crash re-enters at its `status`
  exactly like today.
- Batch API discount is preserved for the expensive call (Sonnet
  synthesis) and deliberately given up for the cheap one (Haiku
  evidence-gathering), which is the opposite of what you'd do if cost
  were the only axis — it's a debuggability/cost tradeoff: the
  evidence-gathering loop has to be synchronous because a batch job can't
  hold a conversation with itself.

## Alternatives considered

- **Single ReAct-style agent for both triage and deep-dive, no separate
  router.** Rejected — collapses two very different cost regimes (free
  local vs. paid) into one loop, making it hard to bound worst-case spend
  per paper without an awkward mid-loop provider switch.
- **LLM-based router (Haiku ranks/allocates).** Rejected for now per
  above — spending money to decide whether to spend more money is the
  wrong default; revisit only if the deterministic allocator measurably
  underspends budget.
- **Fully open-ended deep-dive agent (no iteration cap).** Rejected —
  directly conflicts with the $1-2/month constraint; an uncapped loop on
  a paper with many equations could run indefinitely.
