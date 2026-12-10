"""Checks for the Alembic migrations and the boot-time upgrade.

Revisions are written for PostgreSQL, so these run against a real server: each test
gets a throwaway database there, created and dropped around it. The server comes
from ``MIGRATION_TEST_DATABASE_URL``, or ``DATABASE_URL`` when that is PostgreSQL;
without one the tests skip, which keeps the usual SQLite run of the suite working.

The first test is the one that catches a model change without a revision: a fresh
database upgraded to head has to match the models exactly.
"""
import logging
import os
import uuid

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.pool import NullPool

from alembic import command

from app.database import build_schema_from_models, init_db
from app.database import migrate
from app.database.migrate import alembic_config, current_revision, head_revision, schema_drift
from config import DATABASE_URL


def _server_url():
    url = make_url(os.getenv("MIGRATION_TEST_DATABASE_URL") or DATABASE_URL)
    return url if url.get_backend_name() == "postgresql" else None


@pytest.fixture
def pg_engine():
    """An engine on a fresh, empty PostgreSQL database that is dropped afterwards."""
    server = _server_url()
    if server is None:
        pytest.skip("Migrations are PostgreSQL-only; set MIGRATION_TEST_DATABASE_URL to run them.")
    name = f"iquana_migration_test_{uuid.uuid4().hex[:12]}"
    admin = create_engine(server.set(database="postgres"), isolation_level="AUTOCOMMIT",
                          connect_args={"connect_timeout": 5})
    try:
        with admin.connect() as connection:
            connection.execute(text(f'CREATE DATABASE "{name}"'))
    except OperationalError as exc:
        admin.dispose()
        pytest.skip(f"PostgreSQL is not reachable: {exc}")

    engine = create_engine(server.set(database=name), poolclass=NullPool)
    try:
        yield engine
    finally:
        engine.dispose()
        with admin.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        admin.dispose()


def _make_legacy(engine, through: str = "0001"):
    """Turn a database into what the pre-Alembic boot path left.

    Built from the revisions rather than from the models, so the shape stays that of
    2026-09-25 however far the models move on. ``through`` is the last revision
    whose schema the old boot path had already created: "0001" for a database that
    predates the activity log, "0002" for one that booted #130/#131 before Alembic.
    The quirks are the ones real databases were found with: no revision stamp,
    ``create_all``'s unique constraint next to ``uq_datasets_name``, and a column
    patched in by ALTER without its index.
    """
    with engine.begin() as connection:
        command.upgrade(alembic_config(connection), through)
        connection.execute(text("DROP TABLE alembic_version"))
        connection.execute(text("ALTER TABLE datasets ADD CONSTRAINT datasets_name_key UNIQUE (name)"))
        connection.execute(text("DROP INDEX ix_image_metadata_value_num"))
        connection.execute(text("ALTER TABLE image_metadata DROP COLUMN value_num"))
        connection.execute(text(
            "INSERT INTO users (username, hashed_password, global_role, is_active) "
            "VALUES ('alice', 'x', 'admin', true)"))
        connection.execute(text(
            "INSERT INTO datasets (name, dataset_type, folder_path, created_by, "
            "require_independent_review) VALUES ('Reef', 'image', '/tmp/reef', 'alice', false)"))


def test_fresh_database_reaches_head_matching_the_models(pg_engine):
    init_db(target_engine=pg_engine)

    with pg_engine.connect() as connection:
        assert current_revision(connection) == head_revision()
        # A difference here means a model changed without a revision to match.
        assert schema_drift(connection) == []


def test_second_boot_changes_nothing(pg_engine):
    init_db(target_engine=pg_engine)
    init_db(target_engine=pg_engine)

    with pg_engine.connect() as connection:
        assert current_revision(connection) == head_revision()


def test_baseline_downgrades_to_nothing_and_back(pg_engine):
    init_db(target_engine=pg_engine)
    with pg_engine.begin() as connection:
        command.downgrade(alembic_config(connection), "base")
    assert set(inspect(pg_engine).get_table_names()) == {"alembic_version"}

    init_db(target_engine=pg_engine)
    with pg_engine.connect() as connection:
        assert schema_drift(connection) == []


@pytest.mark.parametrize("through", ["0001", "0002"])
def test_adopts_a_database_from_before_alembic(pg_engine, through):
    _make_legacy(pg_engine, through)

    init_db(target_engine=pg_engine)

    inspector = inspect(pg_engine)
    assert "datasets_name_key" not in {c["name"] for c in inspector.get_unique_constraints("datasets")}
    assert "ix_image_metadata_value_num" in {i["name"] for i in inspector.get_indexes("image_metadata")}
    with pg_engine.connect() as connection:
        assert current_revision(connection) == head_revision()
        assert schema_drift(connection) == []
        assert connection.execute(text("SELECT name FROM datasets")).scalars().all() == ["Reef"]


def _seed_alice_with_a_dataset(connection):
    """An account that created a dataset and granted itself on it -- rows in several
    tables that point back at the username. The new users columns are left to their
    server defaults, as a row written before 0004 would have them."""
    connection.execute(text(
        "INSERT INTO users (username, hashed_password, global_role, is_active) "
        "VALUES ('alice', 'x', 'admin', true)"))
    dataset_id = connection.execute(text(
        "INSERT INTO datasets (name, dataset_type, folder_path, created_by, "
        "require_independent_review) VALUES ('Reef', 'image', '/tmp/reef', 'alice', false) "
        "RETURNING id")).scalar()
    connection.execute(text(
        "INSERT INTO dataset_members (dataset_id, username, role, extra_permissions, "
        "denied_permissions, granted_by, granted_at) "
        "VALUES (:id, 'alice', 'owner', '[]', '[]', 'alice', now())"), {"id": dataset_id})


def test_renaming_a_user_carries_their_rows_along(pg_engine):
    init_db(target_engine=pg_engine)
    with pg_engine.begin() as connection:
        _seed_alice_with_a_dataset(connection)
        connection.execute(text("UPDATE users SET username = 'alice2' WHERE username = 'alice'"))

    with pg_engine.connect() as connection:
        assert connection.execute(text("SELECT created_by FROM datasets")).scalar() == "alice2"
        assert connection.execute(text(
            "SELECT username, granted_by FROM dataset_members")).one() == ("alice2", "alice2")
        assert connection.execute(text(
            "SELECT preferences::text, must_change_password FROM users")).one() == ("{}", False)


def test_deleting_a_user_never_deletes_their_datasets(pg_engine):
    init_db(target_engine=pg_engine)
    with pg_engine.begin() as connection:
        _seed_alice_with_a_dataset(connection)

    with pytest.raises(IntegrityError), pg_engine.begin() as connection:
        connection.execute(text("DELETE FROM users WHERE username = 'alice'"))

    with pg_engine.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM datasets")).scalar() == 1


def test_existing_accounts_and_datasets_land_in_one_default_organisation(pg_engine):
    with pg_engine.begin() as connection:
        command.upgrade(alembic_config(connection), "0004")
        _seed_alice_with_a_dataset(connection)
        connection.execute(text(
            "INSERT INTO users (username, hashed_password, global_role, is_active) "
            "VALUES ('bob', 'x', 'member', true)"))

    init_db(target_engine=pg_engine)

    with pg_engine.connect() as connection:
        organization_id, name = connection.execute(text(
            "SELECT id, name FROM organizations WHERE is_default")).one()
        assert name  # named after the instance, or generically
        assert connection.execute(text(
            "SELECT username, role FROM organization_members ORDER BY username")).all() == [
            ("alice", "admin"), ("bob", "member")]
        assert connection.execute(text("SELECT organization_id FROM datasets")).scalar() == organization_id


def test_refuses_a_database_that_needs_the_roles_migration(pg_engine):
    with pg_engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE users (username VARCHAR PRIMARY KEY, "
            "hashed_password VARCHAR NOT NULL, is_admin BOOLEAN NOT NULL)"))
        connection.execute(text("INSERT INTO users VALUES ('alice', 'x', true)"))

    with pytest.raises(RuntimeError, match="migrate_roles"):
        init_db(target_engine=pg_engine)

    # The refusal rolled the whole upgrade back: nothing created, nothing stamped.
    assert set(inspect(pg_engine).get_table_names()) == {"users"}


def test_auto_migrate_off_only_warns(pg_engine, monkeypatch, caplog):
    monkeypatch.setattr(migrate, "AUTO_MIGRATE", False)

    with caplog.at_level(logging.WARNING, logger="app.database.migrate"):
        init_db(target_engine=pg_engine)

    assert "IQUANA_AUTO_MIGRATE is off" in caplog.text
    assert inspect(pg_engine).get_table_names() == []


def test_schema_from_models_is_refused_once_alembic_manages_the_database(pg_engine):
    init_db(target_engine=pg_engine)

    with pytest.raises(RuntimeError, match="managed by Alembic"):
        build_schema_from_models(pg_engine)


def _insert(connection, table: str, **values) -> int:
    """Insert a row, filling every other NOT NULL column without a default with a dummy
    of its type, so the test does not depend on the table's full shape at a revision."""
    dummies = {"integer": 0, "bigint": 0, "double precision": 0.0, "real": 0.0, "boolean": False,
               "json": "{}", "jsonb": "{}", "timestamp without time zone": "2026-01-01",
               "timestamp with time zone": "2026-01-01", "date": "2026-01-01"}
    for name, data_type in connection.execute(text(
            "SELECT column_name, data_type FROM information_schema.columns WHERE table_name = :t "
            "AND is_nullable = 'NO' AND column_default IS NULL"), {"t": table}):
        values.setdefault(name, dummies.get(data_type, "x"))
    columns = ", ".join(f'"{name}"' for name in values)
    params = ", ".join(f":{name}" for name in values)
    has_id = connection.execute(text(
        "SELECT 1 FROM information_schema.columns WHERE table_name = :t AND column_name = 'id'"),
        {"t": table}).first() is not None
    returning = " RETURNING id" if has_id and "id" not in values else ""
    row = connection.execute(text(f"INSERT INTO {table} ({columns}) VALUES ({params}){returning}"), values)
    return values.get("id") or (row.scalar() if returning else None)


def test_edges_move_into_relationships_with_their_ids(pg_engine):
    with pg_engine.begin() as connection:
        command.upgrade(alembic_config(connection), "0022")
        _insert(connection, "users", username="alice", hashed_password="x")
        dataset = _insert(connection, "datasets", name="Reef", dataset_type="image",
                          folder_path="/tmp/reef", created_by="alice")
        image = _insert(connection, "images", dataset_id=dataset, file_name="a.png")
        mask = _insert(connection, "masks", image_id=image)
        a, b = (_insert(connection, "contours", mask_id=mask, x="[0]", y="[0]") for _ in range(2))
        rel_type = _insert(connection, "relationship_types", dataset_id=dataset, name="attached_to")
        _insert(connection, "object_relationships", id=41, dataset_id=dataset, type_id=rel_type,
                subject_id=a, object_id=b, source="user", status="confirmed")
        command.upgrade(alembic_config(connection), "head")

        assert connection.execute(text("SELECT id, type_id FROM relationships")).all() == [(41, rel_type)]
        assert sorted(connection.execute(text(
            "SELECT contour_id, role FROM relationship_members WHERE relationship_id = 41")).all()) == \
            sorted([(a, "subject"), (b, "object")])
        # New rows continue after the copied ids.
        new_id = _insert(connection, "relationships", dataset_id=dataset, type_id=rel_type,
                         source="user", status="confirmed")
        assert new_id > 41

        command.downgrade(alembic_config(connection), "0022")
        assert connection.execute(text(
            "SELECT id, subject_id, object_id FROM object_relationships")).all() == [(41, a, b)]
