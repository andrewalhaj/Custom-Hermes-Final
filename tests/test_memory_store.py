"""Prove the migrations in migrations/ (issues #7 and #25, ARCHITECTURE.md sections 4.2 and 4.3).

Each refusal is the failing case of CONTRIBUTING.md section 8's "Separate database roles" row (C6): with a
machine's role, deleting a row or altering a table is refused.
"""

import math
import os
import re

import psycopg
import pytest
from conftest import AGENT, MIGRATIONS, refuse_existing_roles
from psycopg import sql

TABLES = ("facts", "events", "schema_level")


def test_the_fixture_refuses_a_server_that_already_has_the_roles():
    # Roles are server-wide: a server that already has them is not a throwaway one, and its roles are not ours
    # to drop (C7).
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.fail("TEST_DATABASE_URL is not set: these tests need a Postgres 17 superuser connection")
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute("create role memory_agent nologin")
        try:
            with pytest.raises(pytest.fail.Exception, match="memory_agent"):
                refuse_existing_roles(admin)
        finally:
            admin.execute("drop role memory_agent")


def test_row_level_security_hides_rows_the_role_has_no_policy_for(db):
    # A grant without a policy must still reach no rows, so a later migration's stray grant changes nothing.
    with psycopg.connect(db["agent"]) as conn:
        fact = add_fact(conn)
    with psycopg.connect(db["owner"]) as conn:
        conn.execute("grant delete on memory.facts to memory_agent")
    with psycopg.connect(db["agent"]) as conn:
        assert conn.execute("delete from memory.facts").rowcount == 0
    with psycopg.connect(db["agent"]) as conn:
        assert conn.execute("select count(*) from memory.facts where id = %s", (fact,)).fetchone() == (1,)


def add_fact(conn, body="The disposable store is Postgres 17.", source=AGENT):
    return conn.execute(
        "insert into memory.facts (body, basis, source) values (%s, 'user_stated', %s) returning id",
        (body, source),
    ).fetchone()[0]


# A vector as the plugin sends one: text, which the column's type reads.
VECTOR = str([0.0] * 2560)
BUILD = "a-model@sha256:" + "0" * 64


def test_a_fact_has_a_vector_and_the_build_that_made_it_or_neither(db):
    with psycopg.connect(db["agent"]) as conn:
        without = add_fact(conn)  # as a build from before the vector columns stores one
        conn.execute(
            "insert into memory.facts (body, basis, source, embedding, embedding_model)"
            " values ('The store keeps each vector with its build.', 'user_stated', %s, %s, %s)",
            (AGENT, VECTOR, BUILD),
        )
        assert conn.execute(
            "select id = %s, vector_dims(embedding), embedding_model from memory.facts order by created_at", (without,)
        ).fetchall() == [(True, None, None), (False, 2560, BUILD)]


@pytest.mark.parametrize(("column", "value"), [("embedding", VECTOR), ("embedding_model", BUILD)])
def test_a_vector_without_its_build_or_a_build_without_its_vector_is_refused(db, column, value):
    statement = sql.SQL(
        "insert into memory.facts (body, basis, source, {}) values ('Half of a pair.', 'user_stated', %s, %s)"
    ).format(sql.Identifier(column))
    with psycopg.connect(db["agent"]) as conn, pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(statement, (AGENT, value))


def test_a_vector_of_another_models_size_is_refused(db):
    with psycopg.connect(db["agent"]) as conn, pytest.raises(psycopg.errors.DataException):
        conn.execute(
            "insert into memory.facts (body, basis, source, embedding, embedding_model)"
            " values ('A vector of three numbers.', 'user_stated', %s, %s, %s)",
            (AGENT, str([0.0] * 3), BUILD),
        )


def test_the_vectors_have_an_index_for_the_search_by_meaning(db):
    with psycopg.connect(db["owner"]) as conn:
        (definition,) = conn.execute(
            "select indexdef from pg_indexes where schemaname = 'memory' and indexname = 'facts_embedding_idx'"
        ).fetchone()
    assert "USING hnsw (embedding halfvec_cosine_ops)" in definition


SEARCH = "select count(*) from memory.search_facts(%s, 'store', null, 15, 20)"


def test_a_machines_login_may_run_the_facts_search_and_no_other_login_may(db):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        # The outsider gets everything short of the function itself, so that it is the function that refuses.
        owner.execute(sql.SQL("grant usage on schema memory to {}").format(sql.Identifier(outsider_of(db))))
    with psycopg.connect(db["agent"]) as conn:
        add_fact(conn)
        assert conn.execute(SEARCH, (VECTOR,)).fetchone() == (1,)
    with psycopg.connect(db["outsider"]) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege) as refused:
        conn.execute(SEARCH, (VECTOR,))
    assert "function search_facts" in str(refused.value)


def test_the_search_by_meaning_finds_a_fact_in_scope_behind_many_nearer_ones_out_of_it(db):
    # Through the index, whose scan gives up after its nearest 40 unless the function tells it to go on:
    # here the 60 facts nearest the query are another project's, and the scope's filter drops every one.
    def at(angle):
        """A vector at `angle` from the query's, all of them in one plane, so each has near neighbours."""
        return str([math.cos(angle), math.sin(angle)] + [0.0] * 2558)

    with psycopg.connect(db["owner"], autocommit=True) as conn:
        for number in range(1, 61):
            conn.execute(
                "insert into memory.facts (body, basis, project, source, embedding, embedding_model)"
                " values (%s, 'user_stated', 'another-project', %s, %s, %s)",
                (f"Fact {number} of another project.", AGENT, at(number / 100), BUILD),
            )
        conn.execute(
            "insert into memory.facts (body, basis, source, embedding, embedding_model)"
            " values ('The one fact with no project.', 'user_stated', %s, %s, %s)",
            (AGENT, at(0.8), BUILD),
        )
        conn.execute("analyze memory.facts")
        # The vector index alone: a table this small is otherwise read whole, or by project, and sorted.
        for way in ("seqscan", "bitmapscan", "sort"):
            conn.execute(f"set enable_{way} = off")
        found = conn.execute(
            "select body, by_meaning from memory.search_facts(%s, 'nothing', null, 15, 20)", (at(0),)
        ).fetchall()
    assert found == [("The one fact with no project.", 1)]


def test_the_facts_search_runs_with_its_callers_rights(db):
    with psycopg.connect(db["owner"]) as conn:
        assert conn.execute("select prosecdef from pg_proc where proname = 'search_facts'").fetchall() == [(False,)]


def outsider_of(db):
    return psycopg.conninfo.conninfo_to_dict(db["outsider"])["user"]


def add_event(conn, source=AGENT):
    return conn.execute(
        "insert into memory.events (source, code, result) values (%s, 'db.unreachable', 'failed') returning id",
        (source,),
    ).fetchone()[0]


def test_a_new_connection_reads_a_fact_another_committed(db):
    with psycopg.connect(db["agent"]) as conn:
        fact = add_fact(conn)
    with psycopg.connect(db["agent"]) as conn:
        assert conn.execute(
            "select body, basis, source, project from memory.facts where id = %s", (fact,)
        ).fetchone() == ("The disposable store is Postgres 17.", "user_stated", AGENT, None)


def test_the_agent_cannot_save_a_fact_under_another_name(db):
    # 0002 (#25): a fact's source is the login that wrote it, as an event's is.
    with psycopg.connect(db["agent"]) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
        add_fact(conn, source="host-b")


def test_the_agent_records_an_event_under_its_own_name(db):
    with psycopg.connect(db["agent"]) as conn:
        event = add_event(conn)
        assert conn.execute("select code, result, detail from memory.events where id = %s", (event,)).fetchone() == (
            "db.unreachable",
            "failed",
            {},
        )


def test_the_agent_cannot_record_an_event_under_another_name(db):
    with psycopg.connect(db["agent"]) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
        add_event(conn, source="host-b")


def test_a_fact_needs_one_of_the_three_bases(db):
    with psycopg.connect(db["agent"]) as conn, pytest.raises(psycopg.errors.CheckViolation):
        conn.execute("insert into memory.facts (body, basis, source) values ('x is y', 'guessed', current_user)")


def test_an_event_needs_one_of_the_four_results(db):
    with psycopg.connect(db["agent"]) as conn, pytest.raises(psycopg.errors.CheckViolation):
        conn.execute(f"insert into memory.events (source, code, result) values ('{AGENT}', 'db.query', 'error')")


@pytest.mark.parametrize(
    "statement",
    [
        "delete from memory.facts",
        "update memory.facts set body = 'changed'",
        "truncate memory.facts",
        "delete from memory.events",
        "update memory.events set reason = 'changed'",
        "truncate memory.events",
        "update memory.schema_level set level = 99",
        "delete from memory.schema_level",
        "truncate memory.schema_level",  # truncate is not subject to row level security (#57)
        "insert into memory.schema_level (only_row, level) values (false, 99)",
        "alter table memory.facts add column extra text",
        "alter table memory.events drop column detail",
        "drop table memory.facts",
        "create table memory.extra (id int)",
        "drop schema memory cascade",
    ],
)
def test_the_agent_cannot_change_or_remove_what_is_stored(db, statement):
    with psycopg.connect(db["agent"]) as conn:
        add_fact(conn)
        add_event(conn)
        conn.commit()
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(statement)


@pytest.mark.parametrize("table", TABLES)
def test_a_login_outside_memory_agent_reads_nothing(db, table):
    with psycopg.connect(db["outsider"]) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
        conn.execute(f"select * from memory.{table}")


@pytest.mark.parametrize("table", TABLES)
def test_row_level_security_is_on(db, table):
    with psycopg.connect(db["owner"]) as conn:
        assert conn.execute(
            "select relrowsecurity from pg_class where oid = %s::regclass", (f"memory.{table}",)
        ).fetchone() == (True,)


def test_the_group_role_cannot_log_in(db):
    with psycopg.connect(db["owner"]) as conn:
        assert conn.execute("select rolcanlogin from pg_roles where rolname = 'memory_agent'").fetchone() == (False,)


def test_the_agent_reads_the_store_level(db):
    with psycopg.connect(db["agent"]) as conn:
        assert conn.execute("select level from memory.schema_level").fetchall() == [(len(MIGRATIONS),)]


def migration_number(path):
    return int(re.match(r"(\d{4})_", path.name).group(1))


def test_migrations_are_numbered_from_one_without_gaps():
    # With test_the_agent_reads_the_store_level, this fails the newest migration when it forgets to set the level.
    assert [migration_number(p) for p in MIGRATIONS] == list(range(1, len(MIGRATIONS) + 1))


def test_without_a_database_url_the_store_tests_fail_and_do_not_skip(monkeypatch, request):
    # #57: a skip here would let the whole file pass with no database. Drives the fixture itself, which
    # fails before it connects to anything. A skip raised by the fixture would skip this test too, so both
    # outcomes are expected by name and only the failure passes.
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    with pytest.raises((pytest.fail.Exception, pytest.skip.Exception)) as outcome:
        request.getfixturevalue("db")
    assert isinstance(outcome.value, pytest.fail.Exception), "the db fixture skipped where it must fail"
    assert "TEST_DATABASE_URL is not set" in str(outcome.value)
