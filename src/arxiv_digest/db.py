"""Engine / session helpers.

Kept thin and separate from config.py so tests can build an engine against
an in-memory SQLite database without touching Settings/.env at all.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from arxiv_digest.models import Base


def make_engine(database_url: str, **kwargs: object) -> Engine:
    return create_engine(database_url, **kwargs)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create all tables. Fine for this project's scale — a single-operator
    nightly batch job doesn't need Alembic-managed migrations yet. Revisit
    if the schema needs to evolve under existing production data without a
    full rebuild."""
    Base.metadata.create_all(engine)


@contextmanager
def session_scope(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
