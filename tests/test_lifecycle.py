"""What the store holds for a fact's lifecycle: the hash of its text, the pointer to the fact that replaced
it, the indexes over live facts, and the two functions that read them.

Run against the throwaway Postgres of the store tests, with every migration applied. A live fact is one
that no other has superseded.
"""

import math

import psycopg
import pytest
from conftest import AGENT
from psycopg import sql

BUILD = "a-model@sha256:" + "0" * 64
STAGING = "The staging database runs Postgres 17."
SEARCH = "(%s, 'postgres', null, 15, 20)"
NEAREST = "select id::text, body, similarity from memory.nearest_fact(%s, %s)"


def at(angle):
    """A vector at `angle` from `at(0)`, all of them in one plane, so that each has near neighbours."""
    return str([math.cos(angle), math.sin(angle)] + [0.0] * 2558)


def keep(conn, body, *, project=None, angle=None):
    """Store one fact as the connection's login, and return its id. With `angle`, it has that vector."""
    return conn.execute(
        "insert into memory.facts (body, basis, project, source, embedding, embedding_model)"
        " values (%s, 'user_stated', %s, %s, %s, %s) returning id::text",
        (body, project, AGENT, None if angle is None else at(angle), None if angle is None else BUILD),
    ).fetchone()[0]


def only_the_vector_index(conn):
    """Leave the planner the vector index alone for the nearest rows. On a table this small it otherwise
    reads every row, or the rows of one project, and sorts them, which is exact and tests nothing of the
    index's scan."""
    for way in ("seqscan", "bitmapscan", "sort"):
        conn.execute(f"set enable_{way} = off")


def outsider_of(db):
    return psycopg.conninfo.conninfo_to_dict(db["outsider"])["user"]


# The hash of a fact's text


def test_texts_that_differ_in_case_and_spacing_alone_have_one_hash(db):
    with psycopg.connect(db["agent"]) as conn:
        same = [  # each in a project of its own: a project holds one live fact of a text
            keep(conn, STAGING),
            keep(conn, "  the STAGING   database runs\npostgres 17. ", project="a-project"),
            keep(conn, "\t" + STAGING + "\n", project="another-project"),  # whitespace that is not a space
        ]
        other = keep(conn, "The staging database runs Postgres 16.")
        hashes = dict(conn.execute("select id::text, body_hash from memory.facts").fetchall())
    assert hashes[same[0]] == hashes[same[1]] == hashes[same[2]] != hashes[other]
    assert all(len(value) == 32 for value in hashes.values())


def test_the_store_makes_the_hash_and_no_login_writes_it(db):
    with psycopg.connect(db["agent"]) as conn, pytest.raises(psycopg.errors.GeneratedAlways):
        conn.execute(
            "insert into memory.facts (body, basis, source, body_hash) values (%s, 'user_stated', %s, 'mine')",
            (STAGING, AGENT),
        )


def test_a_project_holds_one_live_fact_of_a_text(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        keep(conn, STAGING)
        keep(conn, STAGING, project="a-project")
        for project in (None, "a-project"):  # no project counts as one project
            with pytest.raises(psycopg.errors.UniqueViolation):
                keep(conn, "the  STAGING database runs postgres 17.", project=project)
        assert keep(conn, STAGING, project="another-project")


def test_a_superseded_fact_does_not_stop_its_text_being_stored_again(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        old, new = keep(conn, STAGING), keep(conn, "The staging database runs Postgres 18.")
        conn.execute("update memory.facts set superseded_by = %s where id = %s", (new, old))
        assert keep(conn, STAGING) != old


HASH_INDEXES = "select indexname, indexdef from pg_indexes where schemaname = 'memory' and indexdef like '%body_hash%'"


def test_live_facts_have_one_index_by_project_and_hash_and_it_is_unique(db):
    with psycopg.connect(db["owner"]) as conn:
        indexes = dict(conn.execute(HASH_INDEXES).fetchall())
    # Beside it, the index over current facts, which has tests of its own below.
    assert set(indexes) == {"facts_live_body_hash", "facts_current_body_hash"}
    definition = indexes["facts_live_body_hash"]
    assert definition.startswith("CREATE UNIQUE INDEX ") and "(project, body_hash) NULLS NOT DISTINCT" in definition
    assert definition.endswith("WHERE (superseded_by IS NULL)")


# The pointer to the fact that replaced this one


def test_a_machines_login_may_point_a_fact_at_its_replacement_and_change_nothing_else(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        old, new = keep(conn, STAGING), keep(conn, "The staging database runs Postgres 18.")
        conn.execute("update memory.facts set superseded_by = %s where id = %s", (new, old))
        assert conn.execute("select superseded_by::text from memory.facts where id = %s", (old,)).fetchone() == (new,)
        for column, value in (("body", "Another text."), ("basis", "tool_observed"), ("embedding_model", BUILD)):
            statement = sql.SQL("update memory.facts set {} = %s where id = %s").format(sql.Identifier(column))
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                conn.execute(statement, (value, new))


def test_a_fact_is_superseded_only_by_a_fact_that_exists(db):
    with psycopg.connect(db["agent"]) as conn:
        old = keep(conn, STAGING)
        with pytest.raises(psycopg.errors.ForeignKeyViolation):
            conn.execute(
                "update memory.facts set superseded_by = '00000000-0000-0000-0000-000000000000' where id = %s", (old,)
            )


def test_a_login_outside_the_group_supersedes_nothing(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        old, new = keep(conn, STAGING), keep(conn, "The staging database runs Postgres 18.")
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        # The outsider gets into the schema, so that it is the table that refuses.
        owner.execute(sql.SQL("grant usage on schema memory to {}").format(sql.Identifier(outsider_of(db))))
    with psycopg.connect(db["outsider"]) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege) as refused:
        conn.execute("update memory.facts set superseded_by = %s where id = %s", (new, old))
    assert "table facts" in str(refused.value)


# The search over live facts


def found(conn, function, vector=None):
    return sorted(body for (body,) in conn.execute(f"select body from memory.{function}" + SEARCH, (vector or at(0),)))


def test_the_search_over_live_facts_leaves_a_superseded_fact_out(db):
    newer = "The staging database runs Postgres 18."
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        old, new = keep(conn, STAGING, angle=0.1), keep(conn, newer, angle=0.2)
        assert found(conn, "search_live_facts") == sorted([STAGING, newer])
        conn.execute("update memory.facts set superseded_by = %s where id = %s", (new, old))
        assert found(conn, "search_live_facts") == [newer]


def test_the_vectors_of_live_facts_have_an_index_of_their_own(db):
    with psycopg.connect(db["owner"]) as conn:
        (definition,) = conn.execute(
            "select indexdef from pg_indexes where schemaname = 'memory' and indexname = 'facts_live_embedding_idx'"
        ).fetchone()
    assert "USING hnsw (embedding halfvec_cosine_ops)" in definition
    assert definition.endswith("WHERE (superseded_by IS NULL)")


def test_the_search_over_live_facts_finds_one_in_scope_behind_many_nearer_ones_out_of_it(db):
    # Through the index, whose scan gives up after its nearest 40 unless the function tells it to go on.
    with psycopg.connect(db["owner"], autocommit=True) as conn:
        for number in range(1, 61):
            keep(conn, f"Fact {number} of another project.", project="another-project", angle=number / 100)
        keep(conn, "The one fact with no project.", angle=0.8)
        conn.execute("analyze memory.facts")
        only_the_vector_index(conn)
        rows = conn.execute(
            "select body, by_meaning from memory.search_live_facts(%s, 'nothing', null, 15, 20)", (at(0),)
        ).fetchall()
    assert rows == [("The one fact with no project.", 1)]


# The one nearest fact, for the write path


def test_the_nearest_fact_is_the_nearest_live_one_of_exactly_the_project_asked_for(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        keep(conn, "Nearer, and another project's.", project="another-project", angle=0.01)
        keep(conn, "Nearer, and no project's.", angle=0.02)
        replaced = keep(conn, "Nearer, and superseded.", project="this-project", angle=0.03)
        mine = keep(conn, "The nearest live fact of this project.", project="this-project", angle=0.2)
        keep(conn, "Further, in this project.", project="this-project", angle=0.5)
        keep(conn, "No vector, in this project.", project="this-project")
        conn.execute("update memory.facts set superseded_by = %s where id = %s", (mine, replaced))
        ((found_id, body, similarity),) = conn.execute(NEAREST, (at(0), "this-project")).fetchall()
        assert (found_id, body) == (mine, "The nearest live fact of this project.")
        assert similarity == pytest.approx(math.cos(0.2), abs=1e-3)
        # A fact with no project is compared with the facts that have none, and with no others.
        ((_, body, _),) = conn.execute(NEAREST, (at(0), None)).fetchall()
        assert body == "Nearer, and no project's."


def test_a_project_with_no_fact_that_has_a_vector_has_no_nearest_fact(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        keep(conn, "No vector, in this project.", project="this-project")
        keep(conn, "Another project's.", project="another-project", angle=0.1)
        assert conn.execute(NEAREST, (at(0), "this-project")).fetchall() == []


def test_the_nearest_fact_is_found_behind_many_nearer_ones_of_another_project(db):
    # Through the index, with the scan told to go on in the true order of distance: the write path acts
    # on the one row it is given, so it has to be the nearest.
    with psycopg.connect(db["owner"], autocommit=True) as conn:
        for number in range(1, 61):
            keep(conn, f"Fact {number} of another project.", project="another-project", angle=number / 100)
        keep(conn, "Further, in this project.", project="this-project", angle=0.9)
        keep(conn, "The nearest of this project.", project="this-project", angle=0.8)
        conn.execute("analyze memory.facts")
        only_the_vector_index(conn)
        ((_, body, _),) = conn.execute(NEAREST, (at(0), "this-project")).fetchall()
    assert body == "The nearest of this project."


# Who may run the two functions


@pytest.mark.parametrize(
    ("function", "call"),
    [
        ("search_live_facts", "select count(*) from memory.search_live_facts" + SEARCH),
        ("nearest_fact", "select count(*) from memory.nearest_fact(%s, null)"),
        ("search_current_facts", "select count(*) from memory.search_current_facts" + SEARCH),
        ("nearest_current_fact", "select count(*) from memory.nearest_current_fact(%s, null)"),
    ],
)
def test_a_machines_login_may_run_each_function_and_no_other_login_may(db, function, call):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        # The outsider gets everything short of the function itself, so that it is the function that refuses.
        owner.execute(sql.SQL("grant usage on schema memory to {}").format(sql.Identifier(outsider_of(db))))
        assert owner.execute("select prosecdef from pg_proc where proname = %s", (function,)).fetchall() == [(False,)]
    with psycopg.connect(db["agent"]) as conn:
        keep(conn, STAGING, angle=0.1)
        assert conn.execute(call, (at(0),)).fetchone() == (1,)
    with psycopg.connect(db["outsider"]) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege) as refused:
        conn.execute(call, (at(0),))
    assert f"function {function}" in str(refused.value)


# Retiring a fact: the two columns, who may set them, and what reads only facts that are neither
# superseded nor retired, which are the current ones

RETIRE = "update memory.facts set retired_at = now(), retired_reason = %s where id = %s"
NEAREST_CURRENT = "select id::text, body, similarity from memory.nearest_current_fact(%s, %s)"
CURRENT = "WHERE ((superseded_by IS NULL) AND (retired_at IS NULL))"


def test_a_machines_login_may_retire_a_fact_with_a_reason(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        fact = keep(conn, STAGING)
        assert conn.execute("select retired_at, retired_reason from memory.facts").fetchone() == (None, None)
        conn.execute(RETIRE, ("removed from built-in memory", fact))
        retired = conn.execute("select retired_at is not null, retired_reason from memory.facts").fetchone()
    assert retired == (True, "removed from built-in memory")


@pytest.mark.parametrize("only", ["retired_at = now()", "retired_reason = 'a reason'"])
def test_a_fact_is_retired_with_a_time_and_a_reason_or_with_neither(db, only):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        fact = keep(conn, STAGING)
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute(f"update memory.facts set {only} where id = %s", (fact,))


def test_a_login_outside_the_group_retires_nothing(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        fact = keep(conn, STAGING)
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute(sql.SQL("grant usage on schema memory to {}").format(sql.Identifier(outsider_of(db))))
    with psycopg.connect(db["outsider"]) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege) as refused:
        conn.execute(RETIRE, ("a reason", fact))
    assert "table facts" in str(refused.value)


def test_the_search_over_current_facts_leaves_out_a_superseded_fact_and_a_retired_one(db):
    newer, gone = "The staging database runs Postgres 18.", "The staging database has a Postgres replica."
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        old, new, retired = keep(conn, STAGING, angle=0.1), keep(conn, newer, angle=0.2), keep(conn, gone, angle=0.3)
        assert found(conn, "search_current_facts") == sorted([STAGING, newer, gone])
        conn.execute("update memory.facts set superseded_by = %s where id = %s", (new, old))
        conn.execute(RETIRE, ("removed from built-in memory", retired))
        assert found(conn, "search_current_facts") == [newer]
        # The search the plugin before this migration calls is as it was: it knows nothing of retiring.
        assert found(conn, "search_live_facts") == sorted([newer, gone])


def test_the_nearest_current_fact_is_neither_superseded_nor_retired(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        keep(conn, "Nearer, and another project's.", project="another-project", angle=0.01)
        retired = keep(conn, "Nearer, and retired.", project="this-project", angle=0.02)
        replaced = keep(conn, "Nearer, and superseded.", project="this-project", angle=0.03)
        mine = keep(conn, "The nearest current fact of this project.", project="this-project", angle=0.2)
        keep(conn, "No vector, in this project.", project="this-project")
        conn.execute("update memory.facts set superseded_by = %s where id = %s", (mine, replaced))
        conn.execute(RETIRE, ("removed from built-in memory", retired))
        ((found_id, body, similarity),) = conn.execute(NEAREST_CURRENT, (at(0), "this-project")).fetchall()
        assert (found_id, body) == (mine, "The nearest current fact of this project.")
        assert similarity == pytest.approx(math.cos(0.2), abs=1e-3)
        # The lookup the plugin before this migration calls is as it was.
        ((found_id, _, _),) = conn.execute(NEAREST, (at(0), "this-project")).fetchall()
        assert found_id == retired


def test_the_search_over_current_facts_finds_one_in_scope_behind_many_nearer_ones_out_of_it(db):
    # As for the search over live facts: through the index, and by meaning alone, since no fact holds the word.
    with psycopg.connect(db["owner"], autocommit=True) as conn:
        for number in range(1, 61):
            keep(conn, f"Fact {number} of another project.", project="another-project", angle=number / 100)
        keep(conn, "The one fact with no project.", angle=0.8)
        conn.execute("analyze memory.facts")
        only_the_vector_index(conn)
        rows = conn.execute(
            "select body, by_meaning from memory.search_current_facts(%s, 'nothing', null, 15, 20)", (at(0),)
        ).fetchall()
    assert rows == [("The one fact with no project.", 1)]


def test_current_facts_have_a_unique_index_by_project_and_hash_and_a_vector_index(db):
    with psycopg.connect(db["owner"]) as conn:
        indexes = dict(
            conn.execute(
                "select indexname, indexdef from pg_indexes where schemaname = 'memory' and indexname like 'facts_current_%'"
            )
        )
    assert set(indexes) == {"facts_current_body_hash", "facts_current_embedding_idx"}
    by_hash, by_vector = indexes["facts_current_body_hash"], indexes["facts_current_embedding_idx"]
    assert by_hash.startswith("CREATE UNIQUE INDEX ") and "(project, body_hash) NULLS NOT DISTINCT" in by_hash
    assert "USING hnsw (embedding halfvec_cosine_ops)" in by_vector
    assert by_hash.endswith(CURRENT) and by_vector.endswith(CURRENT)


def test_a_retired_facts_text_is_refused_again_while_the_index_over_live_facts_stands(db):
    # Known, until that index is dropped: it counts a retired fact as live, so the text is still taken.
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        conn.execute(RETIRE, ("removed from built-in memory", keep(conn, STAGING)))
        with pytest.raises(psycopg.errors.UniqueViolation) as refused:
            keep(conn, STAGING)
    assert refused.value.diag.constraint_name == "facts_live_body_hash"
