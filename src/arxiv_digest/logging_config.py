"""structlog setup — structured JSON logs to stdout.

Every log line should carry run_id/paper_id/stage context so that, per the
design doc's guidance (§8.1), a failure three weeks from now can be
reconstructed with `jq 'select(.paper_id==4471)'` against the log file.
"""

import logging

import structlog


def configure_logging(level: int = logging.INFO) -> None:
    """Idempotent — safe to call multiple times (e.g. once per CLI command)."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(**initial_context: object) -> structlog.stdlib.BoundLogger:
    return structlog.get_logger().bind(**initial_context)
