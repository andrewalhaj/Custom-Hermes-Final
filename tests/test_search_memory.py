"""The `search_memory` tool and the word search under it: what is found, in which order, by which session,
and how each failure is answered and recorded.

Run against the throwaway Postgres of the store tests, with every migration applied. The session's
workspace is declared through Hermes v0.23.1's own `agent.runtime_cwd`, in a throwaway directory or
repository, so that no case reads the project of the checkout the tests run in.
"""

import contextvars
import hashlib
import json
import logging
import os
import pathlib
import subprocess
import threading
import time

import psycopg
import psycopg.conninfo
import pytest
from agent.runtime_cwd import reset_session_cwd, set_session_cwd
from conftest import AGENT

import custom_build
from custom_build import failures, search, tool

MIGRATION = pathlib.Path(__file__).resolve().parent.parent / "migrations" / "0004_memory_facts_search_text.sql"
STAGING = "The staging database runs Postgres 17."
RESTART = "Postgres needs a restart after a change to shared_buffers."
COFFEE = "Andrew takes his coffee without sugar."
PROJECT = hashlib.sha256(b"github.com/team/project").hexdigest()
OTHER = hashlib.sha256(b"github.com/team/other").hexdigest()
# Stands for the secret part of a connection string. Not shaped like a credential.
MARKER = "marker7Qx"
# Shaped like Supabase's documented keys. A fake value, put together at run time so that no key-shaped
# literal sits in the repository for a secret scanner to flag.
FAKE_SECRET = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"


@pytest.fixture(autouse=True)
def patterns():
    """What Hermes does with the patterns `register()` hands it. Registering twice changes nothing."""
    from agent.redact import register_redaction_patterns

    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    """Declare a directory outside any repository as the session's workspace; returns what declares a repository."""
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    plain = tmp_path / "plain"
    plain.mkdir()
    tokens = [set_session_cwd(str(plain))]

    def in_repository():
        repo = tmp_path / "repo"
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        origin = "https://github.com/Team/Project.git"
        subprocess.run(["git", "-C", str(repo), "config", "remote.origin.url", origin], check=True)
        tokens.append(set_session_cwd(str(repo)))

    yield in_repository
    for token in reversed(tokens):
        reset_session_cwd(token)


@pytest.fixture
def lines(caplog):
    """(level name, the JSON object) for each line the failure module logged."""
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    return lambda: [(r.levelname, json.loads(r.getMessage())) for r in caplog.records if r.name == failures.__name__]


def keep(db, body, *, project=None, basis="user_stated", days_ago=0):
    """Put one fact in the store as its owner, and return its id."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        (fact_id,) = owner.execute(
            "insert into memory.facts (body, basis, project, source, session_id, created_at)"
            " values (%s, %s, %s, %s, 's0', now() - make_interval(days => %s)) returning id::text",
            (body, basis, project, AGENT, days_ago),
        ).fetchone()
        return fact_id


def find(db, query="postgres", *, url=None):
    return tool.search_memory({"query": query}, session_id="s1", read_settings=lambda: (AGENT, url or db["agent"]))


def found(db, query="postgres"):
    return [result["fact"] for result in find(db, query)["results"]]


def events(db):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute("select source, code, result, session_id from memory.events order by id").fetchall()


# What is found


def test_a_fact_is_found_by_one_of_its_words_and_answered_with_what_a_note_needs(db, lines):
    fact_id = keep(db, STAGING, basis="tool_observed")
    keep(db, COFFEE)
    (result,) = find(db, "postgres")["results"]
    assert (result["id"], result["fact"], result["basis"]) == (fact_id, STAGING, "tool_observed")
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        (today,) = owner.execute("select current_date::text").fetchone()
    assert result["stored"] == today
    assert lines() == [] and events(db) == []  # a search that ran is not an event


@pytest.mark.parametrize("query", ["databases", "RUNNING on staging?", "which postgres version does production use"])
def test_any_word_of_the_query_finds_a_fact_in_any_form_of_the_word(db, query):
    keep(db, STAGING)
    assert found(db, query) == [STAGING]


@pytest.mark.parametrize("query", ["kubernetes cluster", "the of and to"])
def test_a_query_that_shares_no_word_with_any_fact_finds_nothing(db, lines, query):
    keep(db, STAGING)
    assert find(db, query) == {"results": []}
    assert lines() == []


def test_the_fact_that_matches_more_of_the_query_comes_first(db):
    keep(db, RESTART)
    keep(db, STAGING)
    assert found(db, "staging postgres") == [STAGING, RESTART]


def test_the_newer_of_two_equal_matches_comes_first(db):
    keep(db, "Postgres is at version 16.", days_ago=30)
    keep(db, "Postgres is at version 17.")
    assert found(db, "postgres") == ["Postgres is at version 17.", "Postgres is at version 16."]


def test_no_more_than_five_results_come_back(db):
    for number in range(7):
        keep(db, f"Postgres replica {number} is healthy.", days_ago=number)
    assert len(found(db, "postgres")) == search.RESULTS == 5


def test_a_fact_the_tool_stored_is_found_by_the_tool(db, ollama):
    stored = tool.store_fact(
        {"fact": STAGING, "basis": "tool_observed"},
        session_id="s1",
        read_settings=lambda: (AGENT, db["agent"]),
        read_ollama_url=lambda: ollama.url,
    )
    assert [result["id"] for result in find(db, "staging")["results"]] == [stored["stored"]]


def test_a_key_in_the_query_never_reaches_the_store(db, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    keep(db, STAGING)
    sent = []
    facts = search.facts

    def seeing(conn, query, project):
        sent.append(query)
        return facts(conn, query, project)

    monkeypatch.setattr(search, "facts", seeing)
    assert found(db, f"is {FAKE_SECRET} the staging key") == [STAGING]
    (query,) = sent
    assert FAKE_SECRET not in query and query.startswith("is ") and query.endswith(" the staging key")
    assert FAKE_SECRET not in caplog.text


# Which session reads what


def test_a_session_in_a_project_reads_its_own_facts_and_those_with_no_project(db, workspace):
    keep(db, "Postgres 17 runs this project's staging.", project=PROJECT)
    keep(db, "Postgres 15 runs another project's staging.", project=OTHER)
    keep(db, "Andrew prefers Postgres to MySQL.")
    workspace()
    assert sorted(found(db)) == ["Andrew prefers Postgres to MySQL.", "Postgres 17 runs this project's staging."]


def test_a_session_with_no_project_reads_only_the_facts_with_no_project(db):
    keep(db, "Postgres 17 runs this project's staging.", project=PROJECT)
    keep(db, "Andrew prefers Postgres to MySQL.")
    assert found(db) == ["Andrew prefers Postgres to MySQL."]


# The model's misuse: answered in words, with no code, and not recorded.


@pytest.mark.parametrize("args", [{}, {"query": 17}, {"query": ""}, {"query": "  \n "}, {"query": ["postgres"]}])
def test_a_query_that_is_missing_blank_or_not_text_is_answered_as_an_error_and_not_recorded(db, lines, args):
    answer = tool.search_memory(args, session_id="s1", read_settings=lambda: (AGENT, db["agent"]))
    assert answer == {"error": "query must be text that is not blank"}
    assert lines() == []


# The failures the tool expects: answered with their code, and recorded.


def test_a_store_that_refuses_the_login_is_answered_and_recorded_as_db_auth(db, lines):
    url = psycopg.conninfo.make_conninfo(db["agent"], user="memory_agent", password=MARKER)
    assert find(db, url=url) == {"error": "db.auth"}
    assert [line["code"] for _, line in lines()] == ["db.auth", "events.write_failed"]


def test_a_store_nothing_answers_for_is_answered_and_recorded_as_db_unreachable(db, lines):
    url = psycopg.conninfo.make_conninfo(db["agent"], host="127.0.0.1", port=1, password=MARKER)
    assert find(db, url=url) == {"error": "db.unreachable"}
    assert [line["code"] for _, line in lines()] == ["db.unreachable", "events.write_failed"]


def test_a_search_the_store_does_not_answer_in_time_is_answered_and_recorded_as_recall_timeout(db, lines, monkeypatch):
    keep(db, STAGING)
    monkeypatch.setattr(search, "DEADLINE_MS", 200)
    with psycopg.connect(db["owner"]) as locker:
        locker.execute("lock table memory.facts in access exclusive mode")
        assert find(db) == {"error": "recall.timeout"}
        locker.rollback()
    ((level, event),) = lines()
    assert (level, event["code"], event["result"], event["session_id"]) == ("WARNING", "recall.timeout", "failed", "s1")
    # The connection outlives the cancelled statement, so the event's row is written through it.
    assert events(db) == [(AGENT, "recall.timeout", "failed", "s1")]


def test_a_store_lost_while_the_search_waits_is_answered_and_recorded_as_db_unreachable(db, lines):
    keep(db, STAGING)
    answers = []
    here = contextvars.copy_context()  # the thread below needs the session's declared workspace
    with psycopg.connect(db["owner"]) as locker, psycopg.connect(db["owner"], autocommit=True) as server:
        locker.execute("lock table memory.facts in access exclusive mode")
        searching = threading.Thread(target=lambda: answers.append(here.run(find, db)), daemon=True)
        searching.start()
        waiting = "select pid from pg_stat_activity where usename = %s and wait_event_type = 'Lock'"
        deadline = time.monotonic() + 10
        while not (pids := server.execute(waiting, (AGENT,)).fetchall()) and time.monotonic() < deadline:
            time.sleep(0.05)
        ((pid,),) = pids
        server.execute("select pg_terminate_backend(%s)", (pid,))
        searching.join(10)
        locker.rollback()
    assert answers == [{"error": "db.unreachable"}]
    assert [line["code"] for _, line in lines()] == ["db.unreachable", "events.write_failed"]


def test_a_failure_the_store_answers_with_is_a_crash_and_not_a_lost_connection(db, lines, monkeypatch):
    def failing(conn, query, project):
        raise psycopg.OperationalError("the store answered, with a failure nobody expects here")

    monkeypatch.setattr(search, "facts", failing)
    with pytest.raises(psycopg.OperationalError):
        find(db)
    assert lines() == []


def test_a_store_without_the_column_is_a_crash_and_not_an_answer(db, lines):
    # A store that is behind the build is a bug to crash on. The startup check that names it is not built.
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute("alter table memory.facts drop column search_text")
    with pytest.raises(psycopg.errors.UndefinedColumn):
        find(db)
    assert lines() == []


@pytest.mark.parametrize("deadline_ms", [6000, 200])
def test_the_tool_closes_the_connection_it_opened(db, monkeypatch, deadline_ms):
    opened = []
    connect = failures.connect

    def keeping(machine_name, database_url):
        opened.append(connect(machine_name, database_url)[0])
        return opened[-1], None

    monkeypatch.setattr(failures, "connect", keeping)
    monkeypatch.setattr(search, "DEADLINE_MS", deadline_ms)
    with psycopg.connect(db["owner"]) as locker:
        if deadline_ms == 200:
            locker.execute("lock table memory.facts in access exclusive mode")
        find(db)
        locker.rollback()
    (conn,) = opened
    assert conn.closed


# The migration, on a store that already holds facts


def test_the_migration_makes_facts_stored_before_it_searchable(db):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        # Back to the store as migration 0003 left it, with a fact in it.
        owner.execute("drop index memory.facts_search_text_idx")
        owner.execute("alter table memory.facts drop column search_text")
        owner.execute("update memory.schema_level set level = 3")
    keep(db, STAGING)
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute(MIGRATION.read_text(encoding="utf-8"))
        assert owner.execute("select level from memory.schema_level").fetchall() == [(4,)]
    assert found(db, "staging") == [STAGING]


# The provider


def test_the_provider_offers_both_tools():
    schemas = {schema["name"]: schema for schema in custom_build.CustomBuildProvider().get_tool_schemas()}
    assert sorted(schemas) == ["search_memory", "store_fact"]
    assert schemas["search_memory"]["parameters"]["required"] == ["query"]


def test_the_provider_runs_the_search_with_the_session_hermes_last_named(monkeypatch):
    from agent.memory_manager import MemoryManager

    calls = []

    def run(args, *, session_id, read_settings):
        calls.append((args, session_id))
        return {"results": []}

    monkeypatch.setattr(tool, "search_memory", run)
    manager = MemoryManager()
    manager.add_provider(custom_build.CustomBuildProvider())
    manager.initialize_all("s1", platform="cli")
    assert json.loads(manager.handle_tool_call("search_memory", {"query": "postgres"})) == {"results": []}
    assert calls == [({"query": "postgres"}, "s1")]
