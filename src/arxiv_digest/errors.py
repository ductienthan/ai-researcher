"""Error taxonomy + retry decorators + circuit breaker + error ledger.

Shared backoff policy (design doc §8.2), used by both Discover and Acquire:
exponential 5s -> 10s -> 20s -> 40s, 5 attempts, then give up. Acquire
additionally circuit-breaks the whole stage after N consecutive per-item
failures ("arXiv is telling you to stop"), and every failure -- retryable
or terminal -- is written to `pipeline_errors` via `log_pipeline_error`.

| Stage    | Failure mode | Policy                                                         |
|----------|--------------|------------------------------------------------------------------|
| Discover | 503 / 429    | backoff, 5 attempts, then abort run *without* advancing watermark |
| Acquire  | 503 / 429    | same backoff; circuit-break after 10 consecutive failures         |
| Acquire  | 404          | terminal -- paper withdrawn, mark dead                            |
"""

import traceback as traceback_module

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential


class RetryableError(Exception):
    """Transient failure — 503/429/timeout/connection reset. Safe to retry."""


class TerminalError(Exception):
    """Permanent failure for this request/item — 404, malformed payload,
    etc. Retrying will not help; fail fast."""


def is_retryable_http_error(exc: BaseException) -> bool:
    if isinstance(exc, RetryableError):
        return True
    if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 503)
    return False


def http_retry(func):
    """5 attempts total, exponential backoff 5s -> 10s -> 20s -> 40s between
    them. Anything not classified as retryable (e.g. a 404, or a
    TerminalError) propagates immediately -- no wasted attempts."""
    return retry(
        reraise=True,
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=5, min=5, max=40),
        retry=retry_if_exception(is_retryable_http_error),
    )(func)


# Kept as an explicit alias at the Discover call site for readability --
# same policy as http_retry, just named for what's calling it.
discover_retry = http_retry


class CircuitOpenError(Exception):
    """Raised when a stage's consecutive-failure circuit breaker trips."""


class CircuitBreaker:
    """Trips after `threshold` consecutive failures, per design doc §8.2's
    Acquire row: "circuit-break the whole stage after 10 consecutive
    failures -- arXiv is telling you to stop." Any success resets the
    counter."""

    def __init__(self, threshold: int = 10) -> None:
        self.threshold = threshold
        self.consecutive_failures = 0

    def record_success(self) -> None:
        self.consecutive_failures = 0

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= self.threshold:
            raise CircuitOpenError(
                f"{self.consecutive_failures} consecutive failures "
                f"(threshold={self.threshold}) -- aborting stage"
            )


def log_pipeline_error(
    session,
    *,
    run_id: str,
    paper_id: int | None,
    stage: str,
    error: BaseException,
    error_type: str,
    context: dict | None = None,
    attempt: int = 1,
) -> None:
    """Every failure is data, not just a log line (§8.1) -- always paired
    with a structlog call at the caller, but this is what makes "which
    stage fails most" a query instead of a grep-and-guess exercise."""
    from arxiv_digest.models import PipelineError  # local import: avoid import-time cycle

    session.add(
        PipelineError(
            run_id=run_id,
            paper_id=paper_id,
            stage=stage,
            error_class=type(error).__name__,
            error_type=error_type,
            message=str(error),
            context=context,
            traceback="".join(
                traceback_module.format_exception(type(error), error, error.__traceback__)
            ),
            attempt=attempt,
        )
    )
