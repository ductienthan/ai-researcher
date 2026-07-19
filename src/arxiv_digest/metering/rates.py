"""Loads rates.yaml (versioned config, not hardcoded) and computes call cost.

cost = input_tokens * rate_input
     + cache_creation_input_tokens * rate_input * ttl_multiplier
     + cache_read_input_tokens * rate_input * cache_read_multiplier
     + output_tokens * rate_output
   (then * batch_multiplier if is_batch)

Remember: input_tokens counts only UNCACHED input; cache fields are
additive, not a breakdown of input_tokens (opposite of OTel convention).
rates.yaml rates are USD per million tokens.

Sonnet 5 intro pricing expires 2026-08-31 -> $3/$15. rates.yaml carries a
comment about this; this module doesn't try to guess the date and swap
rates automatically -- update the file and redeploy, so a rate change is
always a reviewable diff, not silent drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

DEFAULT_RATES_PATH = Path(__file__).resolve().parents[3] / "rates.yaml"

_VALID_CACHE_TTLS = ("5m", "1h")


class UnknownModelError(Exception):
    """Raised when a model isn't in rates.yaml -- fail loud rather than
    silently reporting $0 spend for a model someone forgot to price."""


@dataclass(frozen=True)
class ModelRate:
    input: float  # USD per Mtok, uncached
    output: float  # USD per Mtok


@dataclass(frozen=True)
class Multipliers:
    cache_write_5m: float
    cache_write_1h: float
    cache_read: float
    batch: float


@dataclass(frozen=True)
class RateTable:
    models: dict[str, ModelRate]
    multipliers: Multipliers

    def rate_for(self, model: str) -> ModelRate:
        try:
            return self.models[model]
        except KeyError as exc:
            raise UnknownModelError(
                f"{model!r} not in rates.yaml -- add it before routing calls to it"
            ) from exc


@lru_cache(maxsize=8)
def _load_rates_cached(path_str: str) -> RateTable:
    raw = yaml.safe_load(Path(path_str).read_text())
    models = {name: ModelRate(**fields) for name, fields in raw["models"].items()}
    multipliers = Multipliers(**raw["multipliers"])
    return RateTable(models=models, multipliers=multipliers)


def load_rates(path: Path | str = DEFAULT_RATES_PATH) -> RateTable:
    """Cached per path -- rates.yaml is read once per process, not once
    per call. Tests that swap rates.yaml content should pass a distinct
    path rather than relying on cache invalidation."""
    return _load_rates_cached(str(path))


def compute_cost_usd(
    *,
    model: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cache_creation_input_tokens: int = 0,
    cache_read_input_tokens: int = 0,
    cache_ttl: str | None = None,
    is_batch: bool = False,
    rates: RateTable | None = None,
) -> float:
    rates = rates or load_rates()
    rate = rates.rate_for(model)
    m = rates.multipliers

    if cache_creation_input_tokens and cache_ttl not in _VALID_CACHE_TTLS:
        raise ValueError(
            f"cache_ttl must be one of {_VALID_CACHE_TTLS} when "
            f"cache_creation_input_tokens > 0, got {cache_ttl!r}"
        )
    cache_write_multiplier = {"5m": m.cache_write_5m, "1h": m.cache_write_1h}.get(cache_ttl, 0.0)

    cost_per_token_unit = (
        input_tokens * rate.input
        + cache_creation_input_tokens * rate.input * cache_write_multiplier
        + cache_read_input_tokens * rate.input * m.cache_read
        + output_tokens * rate.output
    )
    cost_usd = cost_per_token_unit / 1_000_000

    if is_batch:
        cost_usd *= m.batch

    return cost_usd
