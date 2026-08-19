"""Pydantic-settings config, loaded from environment / .env.

See .env.example for the full variable list.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Anthropic
    anthropic_api_key: str = ""

    # Database
    database_url: str = (
        "postgresql+psycopg://arxiv_digest:arxiv_digest@localhost:5432/arxiv_digest"
    )

    # Local LLM
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "gemma4:12b"

    # arXiv fetch etiquette (§2 of the design doc — not suggestions)
    arxiv_user_agent: str = "arxiv-digest/0.1 (contact: unset — set ARXIV_USER_AGENT)"
    arxiv_oai_base_url: str = "https://oaipmh.arxiv.org/oai"
    arxiv_pdf_base_url: str = "https://export.arxiv.org/pdf"
    arxiv_eprint_base_url: str = "https://export.arxiv.org/e-print"
    arxiv_request_interval_seconds: float = 3.0
    arxiv_categories: tuple[str, ...] = (
        "cs.AI",
        "cs.LG",
        "cs.CL",
        "cs.CV",
        "cs.MA",
        "stat.ML",
    )
    # OAI sets to harvest to reach the categories above (no per-subcategory
    # OAI set exists — 'cs' is coarse and gets filtered client-side; 'stat'
    # is needed to reach stat.ML).
    arxiv_oai_sets: tuple[str, ...] = ("cs", "stat")

    # Where acquired PDFs/source archives are written (§9 repo layout).
    data_dir: str = "data/papers"
    acquire_circuit_breaker_threshold: int = 10

    # Cost controls
    daily_budget_usd: float = 0.50
    per_paper_ceiling_usd: float = 0.05

    # Scheduling
    digest_schedule_cron: str = "0 6 * * *"
    digest_timezone: str = "America/Los_Angeles"
    weekly_schedule_cron: str = "0 7 * * 0"  # Sunday 07:00, after the daily digest

    # Digest delivery (Phase 7) -- Slack only for now; email needs real SMTP
    # credentials to test against, so it's a documented follow-up, not built.
    slack_webhook_url: str = ""

    # Digest output
    digests_dir: str = "data/digests"

    # Data-quality alarm thresholds (Phase 8, alarms.py) -- §8.5 in the
    # design doc isn't present in this repo, so these are reasonable
    # defaults derived from the tables actually queryable, not a transcription.
    min_daily_discovery_count: int = 50

    # Cross-paper research tools (Phase 10, agents/cross_paper_tools.py)
    semantic_scholar_base_url: str = "https://api.semanticscholar.org/graph/v1"


@lru_cache
def get_settings() -> Settings:
    return Settings()
