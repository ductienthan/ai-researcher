"""CRUD helpers for author/topic watches (Phase 11) -- see
stages/prefilter.py for how these boost Paper.watch_boost, and
agents/router.py for how that boost is folded into ranking."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from arxiv_digest.models import Watch

VALID_TYPES = ("author", "topic")


def add_watch(session: Session, watch_type: str, value: str, boost_weight: float = 0.2) -> Watch:
    if watch_type not in VALID_TYPES:
        raise ValueError(f"watch type must be one of {VALID_TYPES}, got {watch_type!r}")
    watch = Watch(type=watch_type, value=value, boost_weight=boost_weight)
    session.add(watch)
    session.commit()
    return watch


def list_watches(session: Session) -> list[Watch]:
    return list(session.execute(select(Watch)).scalars().all())


def remove_watch(session: Session, watch_id: int) -> bool:
    watch = session.get(Watch, watch_id)
    if watch is None:
        return False
    session.delete(watch)
    session.commit()
    return True
