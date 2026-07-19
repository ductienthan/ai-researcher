"""Stage 2 — Pre-filter: no LLM, no download. The highest-leverage stage.

Phase 3 TODO:
- Embed title + " " + abstract with bge-small-en-v1.5 (sentence-transformers,
  CPU), store in pgvector column on `papers`.
- Maintain an interest profile: hand-written paragraphs initially, migrate to
  centroid of thumbed-up papers once ~50 are labeled.
- Cosine similarity -> prefilter_score.
- Hard boosts: keyword hits in title (agent, memory, retrieval, KV cache,
  distillation), author allowlist, known-lab affiliations.
- Hard drops: pure-benchmark papers, position papers, category-mismatch.
- Keep top N (start N=40, tune).
"""
