import logging
import os
from contextlib import contextmanager

import sqlite3

from sqlalchemy import MetaData, create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, sessionmaker

from config import DATABASE_URL, DATA_DIR

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


@event.listens_for(Engine, "connect")
def _set_sqlite_pragma(dbapi_connection, connection_record):
    """Enable foreign key enforcement on every SQLite connection.

    SQLite disables foreign key constraints by default, which means the
    ``ON DELETE CASCADE`` rules declared on our tables are silently ignored.
    Without this, deleting a dataset/image/label/mask leaves orphaned rows
    (images, labels, masks, contours) behind. The check keeps this a no-op for
    non-SQLite backends.
    """
    if isinstance(dbapi_connection, sqlite3.Connection):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


#: Names for constraints a model does not name itself. They copy PostgreSQL's own
#: defaults, which is what every such constraint in a database built before Alembic
#: already carries -- so a migration can refer to an existing constraint by name (to
#: drop or alter it) and hit. There is deliberately no "ck" entry: a convention that
#: uses ``%(constraint_name)s`` is applied on top of explicit names as well, and would
#: rename ``ck_embeddings_one_subject``.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "%(table_name)s_%(column_0_N_name)s_key",
    "fk": "%(table_name)s_%(column_0_N_name)s_fkey",
    "pk": "%(table_name)s_pkey",
}

# Define the declarative general
database = declarative_base(metadata=MetaData(naming_convention=NAMING_CONVENTION))

engine = create_engine(DATABASE_URL,
                       pool_size=20,  # Default is usually 5
                       max_overflow=50,  # Increase from default 10
                       pool_pre_ping=True,  # Validate connections
                       pool_recycle=3600,  # Recycle after 1 hour
                       )

# Create a configured "Session" class
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def import_models():
    """Import every model module so the metadata describes every table.

    Tables referenced only by string in relationships (e.g. ``dataset_members``)
    are otherwise never imported, which leaves SQLAlchemy unable to resolve the
    mapper, ``create_all`` without the table, and Alembic's autogenerate proposing
    to drop it.
    """
    from app.database import (  # noqa: F401  (imported for their side effects)
        ai_suggestions,
        account_invites,
        annotation_actions,
        annotation_queues,
        completeness,
        contour_metrics,
        contours,
        credentials,
        dataset_calibration_defaults,
        dataset_members,
        dataset_metadata_keys,
        datasets,
        derived_metrics,
        embeddings,
        image_calibrations,
        image_metadata,
        image_scores,
        image_vectors,
        images,
        instance_settings,
        dataset_model_routing_configs,
        inference_jobs,
        labels,
        llm_calls,
        masks,
        model_favorites,
        model_label_mappings,
        object_selections,
        organizations,
        quantification_profiles,
        queue_prep_jobs,
        rejections,
        scene_graph,
        setup_chat,
        stacks,
        activity_log_settings,
        user_events,
        users,
    )


#: Columns added to existing tables after their first release, as
#: (table, column, DDL type). ``create_all`` creates missing *tables* but never
#: ALTERs an existing one, so a nullable column added to a shipped model has to be
#: patched in here for databases that predate it. Each entry is idempotent — it is
#: only applied when the column is absent.
#:
#: Frozen: this only serves the SQLite path of :func:`init_db`. PostgreSQL schema
#: changes are Alembic revisions under ``migrations/versions``.
_ADDED_COLUMNS = [
    # Feature-specific counterpart of Alembic 0012 for existing SQLite workspaces.
    ("contours", "hierarchy_enabled", "BOOLEAN NOT NULL DEFAULT 1"),
    ("annotation_rejections", "resolution", "VARCHAR(16)"),
    # Added with the metadata type system; a dev database that ran the untyped
    # first cut of image_metadata has the table but not this column.
    ("image_metadata", "value_num", "FLOAT"),
    # Dataset activity summary: who finished a mask and when an approval was given.
    ("masks", "fully_annotated_by", "VARCHAR"),
    ("masks", "fully_annotated_at", "TIMESTAMP"),
    ("reviewer_contour_association", "reviewed_at", "TIMESTAMP"),
    # Counterpart of Alembic 0020.
    ("datasets", "llm_images_allowed", "BOOLEAN NOT NULL DEFAULT 0"),
]


def _ensure_columns(target_engine: Engine | None = None):
    """Add late-arriving columns to already-created tables.

    Mirrors ``scripts/migrate_roles.py`` but runs on every boot so a dev database
    stays in step with the models without a manual migration step. Safe on a fresh
    database: ``create_all`` has already made the columns, so every check is a hit.
    """
    db_engine = target_engine or engine
    inspector = inspect(db_engine)
    existing_tables = set(inspector.get_table_names())
    with db_engine.begin() as connection:
        for table, column, ddl in _ADDED_COLUMNS:
            if table not in existing_tables:
                continue
            columns = {col["name"] for col in inspector.get_columns(table)}
            if column in columns:
                continue
            logger.info("Adding missing column %s.%s", table, column)
            connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}"))


def _ensure_dataset_name_uniqueness(target_engine: Engine | None = None):
    """Ensure dataset names are unique across existing databases.

    Deduplicates pre-existing identical names (by suffixing duplicates with
    their id) and creates a unique index so concurrent creations/imports fail
    fast with IntegrityError rather than corrupting dataset directories or queries.
    """
    db_engine = target_engine or engine
    inspector = inspect(db_engine)
    existing_tables = set(inspector.get_table_names())
    if "datasets" not in existing_tables:
        return

    with db_engine.begin() as connection:
        rows = connection.execute(text("SELECT id, name FROM datasets ORDER BY id ASC")).fetchall()
        seen_names = set()
        for ds_id, ds_name in rows:
            ds_name = ds_name or ""
            if ds_name in seen_names:
                suffix = f" (dup {ds_id})"
                base = ds_name[: 50 - len(suffix)]
                new_name = f"{base}{suffix}"
                counter = 1
                while new_name in seen_names:
                    suffix = f" (dup {ds_id}_{counter})"
                    base = ds_name[: 50 - len(suffix)]
                    new_name = f"{base}{suffix}"
                    counter += 1

                logger.warning(
                    "Deduplicating dataset id=%s: renaming duplicate '%s' to '%s'",
                    ds_id,
                    ds_name,
                    new_name,
                )
                connection.execute(
                    text("UPDATE datasets SET name = :new_name WHERE id = :id"),
                    {"new_name": new_name, "id": ds_id},
                )
                seen_names.add(new_name)
            else:
                seen_names.add(ds_name)

        connection.execute(text("CREATE UNIQUE INDEX IF NOT EXISTS uq_datasets_name ON datasets (name)"))


def init_db(target_engine: Engine | None = None):
    """Bring the schema in line with the models.

    PostgreSQL -- every real deployment -- is migrated by Alembic: the database is
    upgraded to the newest revision under ``migrations/versions``, and a database
    from before Alembic is adopted on the way (see the baseline revision).

    Anything else is the SQLite used by tests and throwaway dev databases, which
    keeps building its schema straight from the models. Revisions are written for
    PostgreSQL only, so a SQLite database never gets later ALTERs; delete it and
    let it be recreated instead.
    """
    logger.debug("\tInitializing database")
    import_models()
    db_engine = target_engine or engine
    if db_engine.dialect.name == "postgresql":
        from app.database.migrate import upgrade_to_head
        upgrade_to_head(db_engine)
        return
    build_schema_from_models(db_engine)


def build_schema_from_models(target_engine: Engine | None = None):
    """The pre-Alembic schema path: ``create_all`` plus the hand-written patches.

    What ``init_db`` does for SQLite, and what ``scripts/migrate_roles.py`` needs on
    a PostgreSQL database too old for the baseline revision to adopt. Refused on a
    database Alembic already manages, where ``create_all`` would create tables
    ahead of the revisions that are meant to create them.
    """
    import_models()
    db_engine = target_engine or engine
    if db_engine.dialect.name == "postgresql" and inspect(db_engine).has_table("alembic_version"):
        raise RuntimeError("This database is managed by Alembic; use init_db() instead.")
    database.metadata.create_all(bind=db_engine)
    _ensure_columns(db_engine)
    _ensure_dataset_name_uniqueness(db_engine)


def get_session():
    session = SessionLocal()
    logging.info(f"DB connections: {engine.pool.checkedout()}")
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def get_context_session():
    session = SessionLocal()
    logging.info(f"DB connections: {engine.pool.checkedout()}")
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
