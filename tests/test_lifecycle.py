"""What the store holds for a fact's lifecycle.

The hash of its text, the pointer to the fact that replaced it, the columns that retire it, the indexes
over current facts, the functions that read them, who wrote a fact and in which turn, and what tells a
session's digest from a single fact and holds a session to one current digest.

Run against the throwaway Postgres of the store tests, with every migration applied. A current fact is
one that is neither superseded nor retired.
"""

import math

import psycopg
import pytest
from conftest import AGENT, MIGRATIONS
from psycopg import sql

BUILD = "a-model@sha256:" + "0" * 64
STAGING = "The staging database runs Postgres 17."
SEARCH = "(%s, 'postgres', null, 15, 20)"
NEAREST = "select id::text, body, similarity from memory.nearest_current_fact(%s, %s)"
NEAREST_NOT_DIGEST = "select id::text, body, similarity from memory.nearest_current_fact_not_digest(%s, %s)"


@pytest.fixture(params=[NEAREST, NEAREST_NOT_DIGEST], ids=["any row", "not a digest"])
def nearest(request):
    """Each nearest-fact lookup in turn: the second is the first with one more condition, and keeps the rest."""
    return request.param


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
    """Leave the planner the vector index alone for the nearest rows.

    On a table this small it otherwise reads every row, or the rows of one project, and sorts them, which is
    exact and tests nothing of the index's scan.
    """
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


def found(conn, function, vector=None):
    return sorted(body for (body,) in conn.execute(f"select body from memory.{function}" + SEARCH, (vector or at(0),)))


# What the functions and indexes over current facts replaced


def test_the_store_has_these_functions_and_indexes_and_none_of_those_over_live_facts(db):
    with psycopg.connect(db["owner"]) as conn:
        functions = [
            name
            for (name,) in conn.execute(
                "select p.proname from pg_proc p join pg_namespace n on n.oid = p.pronamespace"
                " where n.nspname = 'memory' and (p.proname like 'search%' or p.proname like 'nearest%')"
                " order by p.proname"
            )
        ]
        indexes = [
            name
            for (name,) in conn.execute(
                "select indexname from pg_indexes where schemaname = 'memory' and tablename = 'facts' order by indexname"
            )
        ]
    assert functions == ["nearest_current_fact", "nearest_current_fact_not_digest", "search_current_facts"]
    assert indexes == [
        "facts_current_body_hash",
        "facts_current_embedding_idx",
        "facts_one_live_digest_per_session",  # the rule's own index, and no index on the session alone
        "facts_pkey",
        "facts_search_text_idx",
    ]


# The one nearest fact, for the write path


def test_the_nearest_fact_is_the_nearest_live_one_of_exactly_the_project_asked_for(db, nearest):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        keep(conn, "Nearer, and another project's.", project="another-project", angle=0.01)
        keep(conn, "Nearer, and no project's.", angle=0.02)
        replaced = keep(conn, "Nearer, and superseded.", project="this-project", angle=0.03)
        mine = keep(conn, "The nearest live fact of this project.", project="this-project", angle=0.2)
        keep(conn, "Further, in this project.", project="this-project", angle=0.5)
        keep(conn, "No vector, in this project.", project="this-project")
        conn.execute("update memory.facts set superseded_by = %s where id = %s", (mine, replaced))
        ((found_id, body, similarity),) = conn.execute(nearest, (at(0), "this-project")).fetchall()
        assert (found_id, body) == (mine, "The nearest live fact of this project.")
        assert similarity == pytest.approx(math.cos(0.2), abs=1e-3)
        # A fact with no project is compared with the facts that have none, and with no others.
        ((_, body, _),) = conn.execute(nearest, (at(0), None)).fetchall()
        assert body == "Nearer, and no project's."


def test_a_project_with_no_fact_that_has_a_vector_has_no_nearest_fact(db, nearest):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        keep(conn, "No vector, in this project.", project="this-project")
        keep(conn, "Another project's.", project="another-project", angle=0.1)
        assert conn.execute(nearest, (at(0), "this-project")).fetchall() == []


def test_the_nearest_fact_is_found_behind_many_nearer_ones_of_another_project(db, nearest):
    # Through the index, with the scan told to go on in the true order of distance: the write path acts
    # on the one row it is given, so it has to be the nearest.
    with psycopg.connect(db["owner"], autocommit=True) as conn:
        for number in range(1, 61):
            keep(conn, f"Fact {number} of another project.", project="another-project", angle=number / 100)
        keep(conn, "Further, in this project.", project="this-project", angle=0.9)
        keep(conn, "The nearest of this project.", project="this-project", angle=0.8)
        conn.execute("analyze memory.facts")
        only_the_vector_index(conn)
        ((_, body, _),) = conn.execute(nearest, (at(0), "this-project")).fetchall()
    assert body == "The nearest of this project."


# Who may run the two functions


@pytest.mark.parametrize(
    ("function", "call"),
    [
        ("search_current_facts", "select count(*) from memory.search_current_facts" + SEARCH),
        ("nearest_current_fact", "select count(*) from memory.nearest_current_fact(%s, null)"),
        (
            "nearest_current_fact_not_digest",
            "select count(*) from memory.nearest_current_fact_not_digest(%s, null)",
        ),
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


def test_the_nearest_current_fact_is_neither_superseded_nor_retired(db, nearest):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        keep(conn, "Nearer, and another project's.", project="another-project", angle=0.01)
        retired = keep(conn, "Nearer, and retired.", project="this-project", angle=0.02)
        replaced = keep(conn, "Nearer, and superseded.", project="this-project", angle=0.03)
        mine = keep(conn, "The nearest current fact of this project.", project="this-project", angle=0.2)
        keep(conn, "No vector, in this project.", project="this-project")
        conn.execute("update memory.facts set superseded_by = %s where id = %s", (mine, replaced))
        conn.execute(RETIRE, ("removed from built-in memory", retired))
        ((found_id, body, similarity),) = conn.execute(nearest, (at(0), "this-project")).fetchall()
        assert (found_id, body) == (mine, "The nearest current fact of this project.")
        assert similarity == pytest.approx(math.cos(0.2), abs=1e-3)


def test_the_search_over_current_facts_finds_one_in_scope_behind_many_nearer_ones_out_of_it(db):
    # Through the index, whose scan gives up after its nearest 40 unless the function tells it to go on,
    # and by meaning alone, since no fact holds the word.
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


def test_a_retired_facts_text_can_be_stored_again_and_is_then_held_once(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        gone = keep(conn, STAGING)
        conn.execute(RETIRE, ("removed from built-in memory", gone))
        assert keep(conn, STAGING) != gone
        with pytest.raises(psycopg.errors.UniqueViolation) as refused:
            keep(conn, STAGING)
    assert refused.value.diag.constraint_name == "facts_current_body_hash"


# Who wrote a fact, and the turn it came from

WRITTEN = "select origin, source_turn from memory.facts"
WITH_ORIGIN = (
    "insert into memory.facts (body, basis, source, origin, source_turn) values (%s, 'tool_observed', %s, %s, %s)"
)


def test_a_fact_stored_with_no_origin_named_is_one_stored_on_purpose_with_no_turn(db):
    # What a build from before the columns stores: it names neither.
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        keep(conn, STAGING)
        assert conn.execute(WRITTEN).fetchall() == [("explicit", None)]


# A digest's origin is stored with its kind, further down.
@pytest.mark.parametrize("origin", ["explicit", "extracted", "imported"])
def test_a_machines_login_stores_a_fact_with_its_origin_and_its_turn(db, origin):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        conn.execute(WITH_ORIGIN, (STAGING, AGENT, origin, 7))
        assert conn.execute(WRITTEN).fetchall() == [(origin, 7)]


@pytest.mark.parametrize(
    ("origin", "refusal"),
    [
        ("guessed", psycopg.errors.CheckViolation),
        ("", psycopg.errors.CheckViolation),
        (None, psycopg.errors.NotNullViolation),
    ],
)
def test_the_store_refuses_an_origin_that_is_not_one_of_the_four(db, origin, refusal):
    with psycopg.connect(db["agent"]) as conn, pytest.raises(refusal):
        conn.execute(WITH_ORIGIN, (STAGING, AGENT, origin, None))


@pytest.mark.parametrize(("column", "value"), [("origin", "explicit"), ("source_turn", 1), ("kind", "fact")])
def test_no_machines_login_rewrites_who_wrote_a_fact_its_turn_or_its_kind(db, column, value):
    # An extracted fact never replaces one stored on purpose, which holds only while neither can be relabelled.
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        conn.execute(WITH_ORIGIN, (STAGING, AGENT, "extracted", 7))
        statement = sql.SQL("update memory.facts set {} = %s").format(sql.Identifier(column))
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(statement, (value,))


# A session's digest: its kind, and one current digest for a session

KINDS = "select kind, origin from memory.facts order by created_at, kind"
WITH_KIND = (
    "insert into memory.facts (body, basis, project, source, session_id, kind, origin, embedding, embedding_model)"
    " values (%s, 'assistant_inferred', %s, %s, %s, %s, %s, %s, %s) returning id::text"
)
ONE_DIGEST = "facts_one_live_digest_per_session"


def summed(conn, body, session="s1", *, kind="digest", origin="digest", project=None, angle=None):
    """Store one row with its kind named, a session's digest unless told otherwise, and return its id."""
    vector, build = (None, None) if angle is None else (at(angle), BUILD)
    return conn.execute(WITH_KIND, (body, project, AGENT, session, kind, origin, vector, build)).fetchone()[0]


def test_a_fact_stored_with_no_kind_named_is_a_single_fact(db):
    # What a build from before the column stores: it names no kind.
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        keep(conn, STAGING)
        assert conn.execute(KINDS).fetchall() == [("fact", "explicit")]


def test_a_machines_login_stores_a_digest_with_its_kind_and_its_origin(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        summed(conn, "The session moved staging to Postgres 18.")
        assert conn.execute(KINDS).fetchall() == [("digest", "digest")]


@pytest.mark.parametrize(
    ("kind", "refusal", "check"),
    [("summary", psycopg.errors.CheckViolation, "facts_kind_known"), (None, psycopg.errors.NotNullViolation, None)],
)
def test_the_store_refuses_a_kind_that_is_not_one_of_the_two(db, kind, refusal, check):
    with psycopg.connect(db["agent"]) as conn, pytest.raises(refusal) as refused:
        summed(conn, STAGING, kind=kind, origin="explicit")
    assert refused.value.diag.constraint_name == check


@pytest.mark.parametrize(("kind", "origin"), [("digest", "explicit"), ("digest", "extracted"), ("fact", "digest")])
def test_a_row_is_a_digest_by_kind_exactly_when_it_is_one_by_origin(db, kind, origin):
    with psycopg.connect(db["agent"]) as conn, pytest.raises(psycopg.errors.CheckViolation) as refused:
        summed(conn, STAGING, kind=kind, origin=origin)
    assert refused.value.diag.constraint_name == "facts_digest_by_kind_and_origin"


def test_rows_stored_before_the_newest_migration_get_the_kind_their_origin_says(db_before_newest):
    # 0011 let a row be stored with the origin `digest` before there was a kind to say so.
    assert MIGRATIONS[-1].name == "0012_memory_facts_kind.sql", (
        "this proves what 0012 does to stored rows only while 0012 is the newest file: remove it with the next"
    )
    db = db_before_newest
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        keep(conn, STAGING)
        conn.execute(WITH_ORIGIN, ("The session moved staging to Postgres 18.", AGENT, "digest", 7))
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute(MIGRATIONS[-1].read_text(encoding="utf-8"))
        assert sorted(owner.execute(KINDS).fetchall()) == [("digest", "digest"), ("fact", "explicit")]


def test_a_session_holds_one_current_digest(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        first = summed(conn, "The session moved staging to Postgres 18.")
        with pytest.raises(psycopg.errors.ExclusionViolation) as refused:
            summed(conn, "The session moved staging to Postgres 18, and its replica too.")
        assert refused.value.diag.constraint_name == ONE_DIGEST
        # Another session's digest, a fact of the same session, and digests with no session are held to
        # nothing by it.
        summed(conn, "Another session set the retention to 90 days.", "s2")
        summed(conn, "The replica runs Postgres 18.", kind="fact", origin="extracted")
        summed(conn, "A session with no name set the pool to 15.", None)
        summed(conn, "A session with no name set the floor to 0.30.", None)
        current = "select id::text from memory.facts where session_id = 's1' and kind = 'digest'"
        assert conn.execute(current).fetchall() == [(first,)]


def test_a_new_digest_and_the_mark_on_the_one_it_replaces_pass_in_one_transaction(db):
    # The rule is checked at commit: between the two statements the session holds two current digests.
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        old = summed(conn, "The session moved staging to Postgres 18.")
        with conn.transaction():
            new = summed(conn, "The session moved staging to Postgres 18, and its replica too.")
            conn.execute("update memory.facts set superseded_by = %s where id = %s", (new, old))
        current = "select id::text from memory.facts where session_id = 's1' and superseded_by is null"
        assert conn.execute(current).fetchall() == [(new,)]


def test_a_second_current_digest_is_refused_when_its_transaction_commits(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        summed(conn, "The session moved staging to Postgres 18.")
        with pytest.raises(psycopg.errors.ExclusionViolation) as refused, conn.transaction():
            summed(conn, "The session moved staging to Postgres 18, and its replica too.")
            # Not refused yet: a mark on the first digest could still follow.
            assert conn.execute("select count(*) from memory.facts").fetchone() == (2,)
        assert refused.value.diag.constraint_name == ONE_DIGEST
        assert conn.execute("select count(*) from memory.facts").fetchone() == (1,)


def test_a_retired_digest_does_not_hold_its_session(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        gone = summed(conn, "The session moved staging to Postgres 18.")
        conn.execute(RETIRE, ("withdrawn", gone))
        assert summed(conn, "The session moved staging to Postgres 18, and its replica too.") != gone


def test_the_lookup_that_leaves_digests_out_passes_a_nearer_digest_by(db):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        digest = summed(conn, "The session moved staging to Postgres 18.", project="this-project", angle=0.01)
        fact = keep(conn, "The nearest fact of this project.", project="this-project", angle=0.2)
        # The lookup a build from before the column calls is left as it was.
        ((found_id, _, _),) = conn.execute(NEAREST, (at(0), "this-project")).fetchall()
        assert found_id == digest
        ((found_id, body, similarity),) = conn.execute(NEAREST_NOT_DIGEST, (at(0), "this-project")).fetchall()
        assert (found_id, body) == (fact, "The nearest fact of this project.")
        assert similarity == pytest.approx(math.cos(0.2), abs=1e-3)


def test_the_nearest_fact_is_found_behind_many_nearer_digests(db):
    # Through the index, as for the rows of another project: the scan goes on past the digests in the
    # true order of distance.
    with psycopg.connect(db["owner"], autocommit=True) as conn:
        for number in range(1, 61):
            summed(conn, f"Digest {number} of this project.", f"s{number}", project="this-project", angle=number / 100)
        keep(conn, "Further, and a fact.", project="this-project", angle=0.9)
        keep(conn, "The nearest fact of this project.", project="this-project", angle=0.8)
        conn.execute("analyze memory.facts")
        only_the_vector_index(conn)
        ((_, body, _),) = conn.execute(NEAREST_NOT_DIGEST, (at(0), "this-project")).fetchall()
    assert body == "The nearest fact of this project."
