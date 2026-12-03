"""Prove retention, `memory.retain_events()` (issue #84, ARCHITECTURE.md 4.3, OPERATIONS.md section 4).

Ported from the previous repository's tests (C9). The `db` fixture (conftest.py) applies every migration as a
superuser. Supabase's `postgres` role is not one, so one case applies the migrations as a role with
CREATEROLE alone, as Supabase's documentation describes `postgres`. pg_cron, which runs the function daily
on the project, is not in the test server, and the migration does not schedule the job: a maintainer does,
afterwards (OPERATIONS.md section 4). The tests call the function the way that job does, as the role that
applied the migration.
"""

import uuid

import psycopg
import pytest
from conftest import AGENT, MIGRATIONS
from psycopg import sql

RETENTION = next((m for m in MIGRATIONS if m.name == "0003_memory_events_retention.sql"), None)
RUN = {"job": "retention", "input": 0, "output": 0}  # what a run that found nothing records


def seed(db, *events):
    """Insert (code, days ago) rows as the owner, who alone can place a row in the past."""
    with psycopg.connect(db["owner"], autocommit=True) as conn:
        for code, days in events:
            conn.execute(
                "insert into memory.events (at, source, code, result)"
                " values (now() - %s * interval '1 day', %s, %s, 'failed')",
                (days, AGENT, code),
            )


def retain(db):
    with psycopg.connect(db["owner"], autocommit=True) as conn:
        conn.execute("select memory.retain_events()")


def events(db):
    with psycopg.connect(db["owner"]) as conn:
        return conn.execute("select code, source, result, detail from memory.events order by at").fetchall()


def as_maintenance(db):
    """A connection acting as memory_maintenance, which cannot log in: the owner switches to it."""
    conn = psycopg.connect(db["owner"], autocommit=True)
    conn.execute("set role memory_maintenance")
    return conn


def test_retention_deletes_an_event_91_days_old_and_keeps_one_89_days_old(db):
    seed(db, ("db.query", 91), ("job.failed", 89))
    retain(db)
    assert [code for code, *_ in events(db)] == ["job.failed", "job.succeeded"]


def test_retention_keeps_a_guard_bypassed_event_91_days_old(db):
    # The heartbeat would record a session that still exists again (ARCHITECTURE.md 4.3, 5.6).
    seed(db, ("guard.bypassed", 91))
    retain(db)
    assert [code for code, *_ in events(db)] == ["guard.bypassed", "job.succeeded"]


def test_retention_records_its_run_from_the_database_with_what_it_found_and_deleted(db):
    # The job-health check reads job, input and output, and counts retention only from `database` (6.1, 6.3).
    seed(db, ("db.query", 120), ("job.failed", 91), ("guard.bypassed", 200), ("db.query", 1))
    retain(db)
    assert events(db)[-1] == ("job.succeeded", "database", "ok", {"job": "retention", "input": 2, "output": 2})


def test_a_machine_login_cannot_run_retention(db):
    with psycopg.connect(db["agent"]) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute("select memory.retain_events()")


def test_a_machine_login_keeps_exactly_the_rights_on_events_it_had(db):
    # C10: the plugin deployed before this migration inserts events under its login's name and nothing more.
    seed(db, ("db.query", 91))
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        conn.execute("insert into memory.events (source, code, result) values (current_user, 'db.query', 'failed')")
        assert conn.execute("select count(*) from memory.events").fetchone() == (2,)
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute("delete from memory.events")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "insert into memory.events (source, code, result, detail) values"
                " ('database', 'job.succeeded', 'ok', '{\"job\": \"retention\"}')"
            )
    with psycopg.connect(db["owner"]) as conn:
        rights = conn.execute(
            "select privilege_type from information_schema.role_table_grants where grantee = 'memory_agent'"
            " and table_schema = 'memory' and table_name = 'events' order by 1"
        ).fetchall()
        policies = conn.execute(
            "select policyname, cmd, with_check from pg_policies where schemaname = 'memory'"
            " and tablename = 'events' and roles = '{memory_agent}' order by 1"
        ).fetchall()
        member = conn.execute("select pg_has_role(%s, 'memory_maintenance', 'member')", (AGENT,)).fetchone()
    assert rights == [("INSERT",), ("SELECT",)]
    assert policies == [
        ("events_agent_insert", "INSERT", "(source = CURRENT_USER)"),
        ("events_agent_select", "SELECT", None),
    ]
    assert member == (False,)  # no host's login joins the maintenance role


def test_the_maintenance_role_cannot_log_in(db):
    with psycopg.connect(db["owner"]) as conn:
        assert conn.execute("select rolcanlogin from pg_roles where rolname = 'memory_maintenance'").fetchone() == (
            False,
        )


@pytest.mark.parametrize(
    "statement",
    [
        "select * from memory.facts",
        "insert into memory.facts (body, basis, source) values ('x is y', 'user_stated', 'database')",
        "update memory.facts set body = 'changed'",
        "delete from memory.facts",
        "select * from memory.schema_level",
        "update memory.events set reason = 'changed'",
        "truncate memory.events",
        "create table memory.extra (id int)",
    ],
)
def test_the_maintenance_role_has_no_right_beyond_retention(db, statement):
    with as_maintenance(db) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute(statement)


@pytest.mark.parametrize(
    "source, code, detail",
    [
        ("database", "job.succeeded", '{"job": "report"}'),  # another job's success
        ("database", "job.failed", '{"job": "retention"}'),  # another code
        ("database", "job.succeeded", "{}"),  # no job named
        (AGENT, "job.succeeded", '{"job": "retention"}'),  # a machine's name
    ],
)
def test_the_maintenance_role_inserts_no_event_but_retentions_own_success(db, source, code, detail):
    with as_maintenance(db) as conn:
        conn.execute(
            "insert into memory.events (source, code, result, detail) values"
            " ('database', 'job.succeeded', 'ok', '{\"job\": \"retention\"}')"
        )
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(
                "insert into memory.events (source, code, result, detail) values (%s, %s, 'ok', %s)",
                (source, code, detail),
            )


def test_retention_runs_as_the_maintenance_role_with_a_fixed_search_path(db):
    with psycopg.connect(db["owner"]) as conn:
        assert conn.execute(
            "select pg_get_userbyid(proowner), prosecdef, proconfig from pg_proc"
            " where oid = 'memory.retain_events()'::regprocedure"
        ).fetchone() == ("memory_maintenance", True, ["search_path=pg_catalog, pg_temp"])


def test_the_maintenance_role_has_a_policy_for_each_right_and_row_level_security_stays_on(db):
    with psycopg.connect(db["owner"]) as conn:
        rights = conn.execute(
            "select table_name, privilege_type from information_schema.role_table_grants"
            " where grantee = 'memory_maintenance' order by 1, 2"
        ).fetchall()
        policies = conn.execute(
            "select tablename, cmd from pg_policies where roles = '{memory_maintenance}' order by 1, 2"
        ).fetchall()
        secured = conn.execute("select relrowsecurity from pg_class where oid = 'memory.events'::regclass").fetchone()
    assert rights == policies == [("events", "DELETE"), ("events", "INSERT"), ("events", "SELECT")]
    assert secured == (True,)


def test_a_role_like_supabases_postgres_applies_retention_runs_it_and_keeps_no_extra_right(db):
    # Supabase's postgres has CREATEROLE but is no superuser: to hand the function over it must be able to
    # SET ROLE to memory_maintenance, which needs create on the schema, and neither may be kept (4.3). The
    # migrations are renamed, because the fixture's roles and schema already exist on this server.
    tag = uuid.uuid4().hex[:8]
    applier, agent, maint, schema = f"apply_{tag}", f"agent_{tag}", f"maint_{tag}", f"mem_{tag}"
    password = uuid.uuid4().hex

    def renamed(migration):
        text = migration.read_text(encoding="utf-8")
        for old, new in (
            ("memory_agent", agent),
            ("memory_maintenance", maint),
            ("memory.", schema + "."),
            ("schema memory", "schema " + schema),
        ):
            text = text.replace(old, new)
        return text

    dbname = psycopg.conninfo.conninfo_to_dict(db["owner"])["dbname"]
    with psycopg.connect(db["owner"], autocommit=True) as admin:
        admin.execute(
            sql.SQL("create role {} login createrole password {}").format(
                sql.Identifier(applier), sql.Literal(password)
            )
        )
        admin.execute(
            sql.SQL("grant create on database {} to {}").format(sql.Identifier(dbname), sql.Identifier(applier))
        )
        try:
            as_applier = psycopg.conninfo.make_conninfo(db["owner"], user=applier, password=password)
            # Each migration in a session of its own, as it reaches a store: one that leans on what an
            # earlier one left loaded in its session, as pgvector's library is, fails here.
            for migration in MIGRATIONS:
                with psycopg.connect(as_applier, autocommit=True) as conn:
                    conn.execute(renamed(migration))
            with psycopg.connect(as_applier, autocommit=True) as conn:
                conn.execute(sql.SQL("select {}.retain_events()").format(sql.Identifier(schema)))
                ran = conn.execute(
                    sql.SQL("select detail from {}.events where code = 'job.succeeded'").format(sql.Identifier(schema))
                ).fetchall()
                kept = conn.execute(
                    "select pg_has_role(current_user, %s, 'set'), pg_has_role(current_user, %s, 'usage'),"
                    " has_schema_privilege(%s, %s, 'create')",
                    (maint, maint, maint, schema),
                ).fetchone()
                owner = conn.execute(
                    "select pg_get_userbyid(proowner) from pg_proc where proname = 'retain_events'"
                    " and pronamespace = %s::regnamespace",
                    (schema,),
                ).fetchone()
        finally:
            admin.execute(sql.SQL("drop schema if exists {} cascade").format(sql.Identifier(schema)))
            admin.execute(
                sql.SQL("revoke create on database {} from {}").format(sql.Identifier(dbname), sql.Identifier(applier))
            )
            for role in (agent, maint, applier):
                admin.execute(sql.SQL("drop role if exists {}").format(sql.Identifier(role)))
    assert ran == [(RUN,)]
    assert owner == (maint,)
    assert kept == (False, False, False)  # the applier cannot act as the role, nor the role create, afterwards


def test_retention_refuses_to_apply_under_a_switched_role(db):
    # The hand-over grants and revokes by current_user and session_user. Applied after SET ROLE, the right to
    # run the function would go to the wrong role and the switched-to role would stay able to act as
    # memory_maintenance, so the migration refuses before it changes anything.
    assert RETENTION, "migrations/0003_memory_events_retention.sql is missing"
    tag = uuid.uuid4().hex[:8]
    applier, login = f"apply_{tag}", f"login_{tag}"
    password = uuid.uuid4().hex
    with psycopg.connect(db["owner"], autocommit=True) as admin:
        admin.execute(sql.SQL("create role {} nologin createrole").format(sql.Identifier(applier)))
        admin.execute(
            sql.SQL("create role {} login password {} in role {}").format(
                sql.Identifier(login), sql.Literal(password), sql.Identifier(applier)
            )
        )
        try:
            with psycopg.connect(
                psycopg.conninfo.make_conninfo(db["owner"], user=login, password=password), autocommit=True
            ) as conn:
                conn.execute(sql.SQL("set role {}").format(sql.Identifier(applier)))
                with pytest.raises(psycopg.errors.RaiseException, match="SET ROLE"):
                    conn.execute(RETENTION.read_text(encoding="utf-8"))
        finally:
            for role in (login, applier):
                admin.execute(sql.SQL("drop role if exists {}").format(sql.Identifier(role)))
