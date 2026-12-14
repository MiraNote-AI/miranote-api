"""Alembic up and down against real Postgres, and models.py and
sharing_models.py kept in step with the migrations."""

from __future__ import annotations

import asyncio

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import text
from sqlalchemy.pool import NullPool

import db
import models
import sharing_models  # noqa: F401 -- puts the shared_* tables on models.Base.metadata
from tests.conftest import ACCOUNTS_TABLES, SHARING_TABLES, TABLES, TEST_URL, run_sql


def _tables():
    rows = run_sql(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
    )
    return {r[0] for r in rows}


def test_upgrade_creates_exactly_the_accounts_and_sharing_tables(migrated):
    assert _tables() == set(TABLES) | {"alembic_version"}
    assert run_sql("SELECT version_num FROM alembic_version") == [("0007",)]


def test_downgrade_to_base_drops_everything_and_upgrade_restores_it(migrated):
    command.downgrade(migrated, "base")
    assert _tables() == {"alembic_version"}
    assert run_sql("SELECT version_num FROM alembic_version") == []

    command.upgrade(migrated, "head")
    assert _tables() == set(TABLES) | {"alembic_version"}


def test_downgrade_below_0006_drops_only_the_sharing_tables_and_keeps_accounts_rows(migrated):
    # 0006 on a database that already holds accounts: down below it and up
    # again, as an operator would roll it back on Neon.
    user = run_sql("INSERT INTO users (apple_sub, apple_team_id) VALUES ('mig-1', 'T') RETURNING id")[0][0]
    try:
        command.downgrade(migrated, "0005")
        assert _tables() == set(ACCOUNTS_TABLES) | {"alembic_version"}
        assert run_sql("SELECT version_num FROM alembic_version") == [("0005",)]
        assert run_sql("SELECT id FROM users") == [(user,)]

        command.upgrade(migrated, "head")
        assert _tables() == set(TABLES) | {"alembic_version"}
        assert run_sql("SELECT version_num FROM alembic_version") == [("0007",)]
        assert run_sql("SELECT id FROM users") == [(user,)]
    finally:
        command.upgrade(migrated, "head")
        run_sql("DELETE FROM users WHERE id = :u", u=user)


def _columns(table):
    return {
        r[0]: r[1]
        for r in run_sql(
            "SELECT column_name, is_nullable FROM information_schema.columns WHERE table_name = :t", t=table
        )
    }


def test_0007_down_and_up_keeps_reports_and_named_profiles(migrated):
    # api #178: shared_reports.posted_at, and a profile that only holds a
    # suspension. Down one step drops both; up again marks the reports
    # already there as posted, so they are not posted a second time.
    named, unnamed = (
        run_sql("INSERT INTO users (apple_sub, apple_team_id) VALUES (:s, 'T') RETURNING id", s=s)[0][0]
        for s in ("mig-7a", "mig-7b")
    )
    try:
        run_sql("INSERT INTO shared_profiles (user_id, display_name, suspended_at) VALUES (:u, 'Ann', now())", u=named)
        run_sql("INSERT INTO shared_profiles (user_id, suspended_at) VALUES (:u, now())", u=unnamed)
        report = run_sql(
            "INSERT INTO shared_reports (collection_id, reason) VALUES (gen_random_uuid(), 'spam') RETURNING id"
        )[0][0]
        assert _columns("shared_reports")["posted_at"] == "YES"
        assert _columns("shared_profiles")["display_name"] == "YES"

        command.downgrade(migrated, "-1")
        assert run_sql("SELECT version_num FROM alembic_version") == [("0006",)]
        assert "posted_at" not in _columns("shared_reports")
        assert _columns("shared_profiles")["display_name"] == "NO"
        assert run_sql("SELECT user_id, display_name FROM shared_profiles") == [(named, "Ann")]
        assert run_sql("SELECT id FROM shared_reports") == [(report,)]

        command.upgrade(migrated, "head")
        assert run_sql("SELECT version_num FROM alembic_version") == [("0007",)]
        assert run_sql("SELECT id, posted_at = created_at FROM shared_reports") == [(report, True)]
        assert _columns("shared_profiles")["display_name"] == "YES"
    finally:
        command.upgrade(migrated, "head")
        run_sql("DELETE FROM shared_reports")
        run_sql("DELETE FROM users WHERE id IN (:a, :b)", a=named, b=unnamed)


def _plan(sql):
    """EXPLAIN with sequential scans priced out: the tables are empty, so the
    plan shows whether an index fits the query, not what the planner would
    pick on real data. (On empty tables the per-user and per-device windows
    tie between indexes, so they are not pinned here.)"""

    async def _run():
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            async with engine.begin() as conn:
                await conn.execute(text("SET LOCAL enable_seqscan = off"))
                rows = await conn.execute(text("EXPLAIN " + sql))
                return "\n".join(r[0] for r in rows)
        finally:
            await engine.dispose()

    return asyncio.run(_run())


# Queries that run across every user, and the index each one needs: the
# cost kill switch (design 6.3), revoking one sign-in (3.2), and the two
# deletes of taste events: retention and the switch turned off (4.2). Then
# the four indexes of the collaboration design 4.1: a user's collections
# (sync), a collection's pages, a user's storage quota, a page's files; and
# the two 0006 adds: the collections a user owns (route 3's count, the
# foreign key check on every delete from users, the sharing purge) and a
# collection's files (the collection-delete cascade, queueing R2 deletes).
_INDEXED_QUERIES = [
    (
        "cost kill switch",
        "SELECT sum(cost_usd) FROM ai_usage WHERE feature = 'image_generate' "
        "AND status <> 'failed' AND created_at > now() - interval '24 hours'",
        "ix_ai_usage_feature_created_at",
    ),
    (
        "revoke a sign-in",
        "UPDATE sessions SET revoked_at = now() "
        "WHERE family_id = '00000000-0000-0000-0000-000000000002' AND revoked_at IS NULL",
        "ix_sessions_family_id",
    ),
    (
        "taste events retention",
        "DELETE FROM taste_events WHERE occurred_at < now() - interval '18 months'",
        "ix_taste_events_occurred_at",
    ),
    (
        "taste switch turned off",
        "DELETE FROM taste_events WHERE user_id = '00000000-0000-0000-0000-000000000003'",
        "ix_taste_events_user_id",
    ),
    (
        "a user's shared collections",
        "SELECT collection_id, role FROM shared_members WHERE user_id = '00000000-0000-0000-0000-000000000004'",
        "ix_shared_members_user_id",
    ),
    (
        "a collection's pages",
        "SELECT id, version FROM shared_pages WHERE collection_id = '00000000-0000-0000-0000-000000000005'",
        "ix_shared_pages_collection_id",
    ),
    (
        "shared storage quota",
        "SELECT sum(byte_size) FROM shared_assets WHERE uploader_id = '00000000-0000-0000-0000-000000000006'",
        "ix_shared_assets_uploader_id",
    ),
    (
        "a page's files",
        "UPDATE shared_assets SET unreferenced_since = now() "
        "WHERE page_id = '00000000-0000-0000-0000-000000000007'",
        "ix_shared_assets_page_id",
    ),
    (
        "the collections a user owns",
        "SELECT count(*) FROM shared_collections WHERE owner_id = '00000000-0000-0000-0000-000000000008'",
        "ix_shared_collections_owner_id",
    ),
    (
        "a collection's files",
        "SELECT id FROM shared_assets WHERE collection_id = '00000000-0000-0000-0000-000000000009'",
        "ix_shared_assets_collection_id",
    ),
]


def test_the_cross_user_queries_have_an_index(migrated):
    for name, sql, index in _INDEXED_QUERIES:
        plan = _plan(sql)
        assert index in plan and "Index Cond" in plan, (name, plan)


def test_every_id_is_uuid_and_every_time_is_timestamptz(migrated):
    rows = run_sql(
        "SELECT table_name, column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name <> 'alembic_version'"
    )
    for table, column, data_type in rows:
        if column.endswith("_at") or column == "signed_date" or column == "last_signed_date":
            assert data_type == "timestamp with time zone", (table, column)
        if column in ("id", "user_id", "family_id", "request_id"):
            assert data_type == "uuid", (table, column)


def test_every_sharing_id_is_uuid_and_every_sharing_time_is_timestamptz(migrated):
    rows = run_sql(
        "SELECT table_name, column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name LIKE 'shared\\_%'"
    )
    assert {r[0] for r in rows} == set(SHARING_TABLES)
    times = ("at", "until", "unreferenced_since", "memory_date")
    for table, column, data_type in rows:
        if column == "id" or column.endswith("_id") or column in ("created_by", "updated_by"):
            assert data_type == "uuid", (table, column)
        if column.endswith("_at") or column in times:
            assert data_type == "timestamp with time zone", (table, column)


def test_models_match_the_migrations(migrated):
    async def _diff():
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            async with engine.connect() as conn:
                return await conn.run_sync(
                    lambda sync_conn: compare_metadata(
                        MigrationContext.configure(sync_conn), models.Base.metadata
                    )
                )
        finally:
            await engine.dispose()

    assert asyncio.run(_diff()) == []


# compare_metadata above does not compare CHECK constraints, server defaults
# or a foreign key's ON DELETE, so models.py could, say, cascade ai_usage on
# user deletion (the purge in 7.2 must keep those rows) and still pass. Here
# models.py builds its own copy of the schema in a scratch schema, and the
# two are compared as Postgres reports them.
_MODELS_SCHEMA = "models_probe"


def _catalog(schema):
    """Columns (exact type, NOT NULL, default), constraints and indexes of the
    tables in `schema`, with the schema name taken out so that two schemas
    compare equal."""
    columns = run_sql(
        "SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod), a.attnotnull, "
        "pg_get_expr(d.adbin, d.adrelid) FROM pg_attribute a "
        "JOIN pg_class c ON c.oid = a.attrelid JOIN pg_namespace n ON n.oid = c.relnamespace "
        "LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum "
        "WHERE n.nspname = :s AND c.relkind = 'r' AND c.relname <> 'alembic_version' "
        "AND a.attnum > 0 AND NOT a.attisdropped",
        s=schema,
    )
    constraints = run_sql(
        "SELECT t.relname, c.conname, pg_get_constraintdef(c.oid) FROM pg_constraint c "
        "JOIN pg_class t ON t.oid = c.conrelid JOIN pg_namespace n ON n.oid = t.relnamespace "
        "WHERE n.nspname = :s AND t.relname <> 'alembic_version'",
        s=schema,
    )
    indexes = run_sql(
        "SELECT tablename, indexname, indexdef FROM pg_indexes "
        "WHERE schemaname = :s AND tablename <> 'alembic_version'",
        s=schema,
    )

    def unqualified(rows):
        return {tuple(str(v).replace(schema + ".", "") for v in row) for row in rows}

    return unqualified(columns), unqualified(constraints), unqualified(indexes)


def test_models_build_the_same_schema_as_the_migrations(migrated):
    async def _create_models_schema():
        engine = db.create_engine(TEST_URL, poolclass=NullPool)
        try:
            async with engine.begin() as conn:
                await conn.execute(text("DROP SCHEMA IF EXISTS {} CASCADE".format(_MODELS_SCHEMA)))
                await conn.execute(text("CREATE SCHEMA {}".format(_MODELS_SCHEMA)))
                await conn.run_sync(
                    lambda sync_conn: models.Base.metadata.create_all(
                        sync_conn.execution_options(schema_translate_map={None: _MODELS_SCHEMA})
                    )
                )
        finally:
            await engine.dispose()

    asyncio.run(_create_models_schema())
    try:
        from_migrations = _catalog("public")
        from_models = _catalog(_MODELS_SCHEMA)
    finally:
        run_sql("DROP SCHEMA {} CASCADE".format(_MODELS_SCHEMA))

    for what, migrated_part, models_part in zip(
        ("columns", "constraints", "indexes"), from_migrations, from_models
    ):
        assert migrated_part, what
        assert sorted(migrated_part - models_part) == [], "only in the migrations: " + what
        assert sorted(models_part - migrated_part) == [], "only in models.py: " + what
