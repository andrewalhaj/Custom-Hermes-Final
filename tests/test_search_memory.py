"""The `search_memory` tool and the search under it, by meaning and by words.

What is found, in which order, by which session, and how each failure is answered and recorded.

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
from conftest import AGENT, DIGEST, judge_at, point

import custom_build
from custom_build import embedding, failures, judge, search, settings, tool, write_path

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
BUILD = f"{embedding.MODEL}@sha256:{DIGEST}"
OTHER_BUILD = f"{embedding.MODEL}@sha256:{'1' * 64}"
# Where the stand-in Ollama of the test that is running listens: every search embeds its query through it.
OLLAMA = {}
JUDGE = {}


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


@pytest.fixture(autouse=True)
def model(ollama):
    """The stand-in Ollama every search embeds its query through."""
    OLLAMA["url"] = ollama.url
    return ollama


@pytest.fixture(autouse=True)
def judged(judge):
    """The stand-in judge every search reranks through.

    It gives each fact 0.5 unless a case says otherwise, which leaves the fused order as it is.
    """
    JUDGE["at"] = judge_at(judge)
    return judge


@pytest.fixture
def lines(caplog):
    """(level name, the JSON object) for each line the failure module logged."""
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    return lambda: [(r.levelname, json.loads(r.getMessage())) for r in caplog.records if r.name == failures.__name__]


def keep(db, body, *, project=None, basis="user_stated", days_ago=0, vector=None, build=BUILD):
    """Put one fact in the store as its owner, and return its id. With `vector`, it has that vector, from `build`."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        (fact_id,) = owner.execute(
            "insert into memory.facts"
            " (body, basis, project, source, session_id, created_at, embedding, embedding_model)"
            " values (%s, %s, %s, %s, 's0', now() - make_interval(days => %s), %s, %s) returning id::text",
            (body, basis, project, AGENT, days_ago, vector and str(vector), vector and build),
        ).fetchone()
        return fact_id


def find(db, query="postgres", *, url=None):
    return tool.search_memory(
        {"query": query},
        session_id="s1",
        read_settings=lambda: (AGENT, url or db["agent"]),
        read_ollama_url=lambda: OLLAMA["url"],
        read_judge=lambda: JUDGE["at"],
    )


def embedded(model):
    """The texts the stand-in Ollama was asked to embed."""
    return [text for path, body in model.sent if path == "/api/embed" for text in body["input"]]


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
    # Found by its word, at the first place; it has no vector, so the search by meaning cannot find it.
    assert (result["by_words"], result["by_meaning"]) == (1, None)
    assert lines() == [] and events(db) == []  # a search that ran is not an event


# By meaning. The stand-in gives each query the vector a case chooses, and each fact has the one it is kept with.

DRINK = "how does he like his hot drink in the morning"


def test_a_fact_is_found_by_its_meaning_when_it_shares_no_word_with_the_query(db, model):
    coffee = keep(db, COFFEE, vector=point({1: 1}))
    keep(db, STAGING, vector=point({2: 1}))
    model.vectors[DRINK] = point({1: 1, 2: 0.2})
    first, second = find(db, DRINK)["results"]
    assert (first["id"], first["fact"], first["by_meaning"], first["by_words"]) == (coffee, COFFEE, 1, None)
    # The stand-in judge finds each as likely as the other to help, so the nearest facts come in their order.
    assert (second["fact"], second["by_meaning"], second["by_words"]) == (STAGING, 2, None)


def test_a_fact_found_both_ways_comes_before_one_found_one_way(db, model):
    keep(db, COFFEE, vector=point({1: 1}))
    keep(db, STAGING, vector=point({2: 1}))
    model.vectors["hot drink or postgres"] = point({1: 1, 2: 0.2})
    first, second = find(db, "hot drink or postgres")["results"]
    # The coffee fact is the nearer; the staging fact is second by meaning and first by words.
    assert (first["fact"], first["by_meaning"], first["by_words"]) == (STAGING, 2, 1)
    assert (second["fact"], second["by_meaning"], second["by_words"]) == (COFFEE, 1, None)


def test_nearness_in_meaning_lifts_a_fact_over_one_that_matches_the_words_better(db, model):
    keep(db, STAGING, vector=point({1: 1}), days_ago=1)
    keep(db, RESTART)  # the newer of two equal matches, so first by words; it has no vector
    model.vectors["postgres"] = point({1: 1})
    first, second = find(db)["results"]
    assert (first["fact"], first["by_meaning"], first["by_words"]) == (STAGING, 1, 2)
    assert (second["fact"], second["by_meaning"], second["by_words"]) == (RESTART, None, 1)


def test_the_search_by_meaning_reads_only_the_sessions_scope(db, model):
    keep(db, COFFEE, vector=point({1: 1}), project=OTHER)
    keep(db, STAGING, vector=point({2: 1}))
    model.vectors[DRINK] = point({1: 1})
    assert found(db, DRINK) == [STAGING]


def test_the_start_of_a_long_query_is_embedded_and_all_of_it_is_searched_by_words(db, model):
    keep(db, STAGING)
    long = "tell me " * 200 + "postgres"
    assert len(long) > search.QUERY_CHARS == 1200
    assert found(db, long) == [STAGING]
    assert embedded(model) == [long[:1200]]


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
        read_judge=lambda: JUDGE["at"],
    )
    assert [result["id"] for result in find(db, "staging")["results"]] == [stored["stored"]]


def test_a_key_in_the_query_never_reaches_the_store_or_the_ollama(db, monkeypatch, caplog, model):
    caplog.set_level(logging.DEBUG)
    keep(db, STAGING)
    sent = []
    facts = search.facts

    def seeing(conn, query, vector, project):
        sent.append(query)
        return facts(conn, query, vector, project)

    monkeypatch.setattr(search, "facts", seeing)
    assert found(db, f"is {FAKE_SECRET} the staging key") == [STAGING]
    (query,) = sent
    assert FAKE_SECRET not in query and query.startswith("is ") and query.endswith(" the staging key")
    assert FAKE_SECRET not in caplog.text
    assert embedded(model) == [query]  # the Ollama is sent the same masked text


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
def test_a_query_that_is_missing_blank_or_not_text_is_answered_as_an_error_and_not_recorded(db, lines, model, args):
    answer = tool.search_memory(
        args,
        session_id="s1",
        read_settings=lambda: (AGENT, db["agent"]),
        read_ollama_url=lambda: OLLAMA["url"],
        read_judge=lambda: JUDGE["at"],
    )
    assert model.sent == []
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


@pytest.mark.parametrize("answer", ["error", "hangs up", "not vectors"])
def test_an_ollama_that_cannot_embed_the_query_fails_the_search(db, lines, model, answer):
    # The fact shares a word with the query: there is no falling back to the search by words.
    keep(db, STAGING)
    model.answer = answer
    assert find(db) == {"error": "embed.unavailable"}
    assert [(level, event["code"], event["result"]) for level, event in lines()] == [
        ("WARNING", "embed.unavailable", "failed")
    ]
    assert events(db) == [(AGENT, "embed.unavailable", "failed", "s1")]


def test_a_store_that_holds_another_builds_vectors_refuses_the_search(db, lines, model):
    keep(db, STAGING, vector=point({1: 1}), build=OTHER_BUILD)
    assert find(db) == {"error": "embed.model_mismatch"}
    assert embedded(model) == []  # refused before the query is sent to be embedded
    ((level, event),) = lines()
    assert (level, event["code"], event["result"]) == ("WARNING", "embed.model_mismatch", "failed")
    assert BUILD in event["reason"] and OTHER_BUILD in event["reason"]
    assert events(db) == [(AGENT, "embed.model_mismatch", "failed", "s1")]


def test_a_model_replaced_while_the_query_is_embedded_refuses_the_search(db, model):
    # The query's vector is the old build's or the new one's, and nothing says which.
    keep(db, STAGING, vector=point({1: 1}))
    model.replaced_by = "2" * 64
    assert find(db) == {"error": "embed.model_mismatch"}
    assert events(db) == [(AGENT, "embed.model_mismatch", "failed", "s1")]


def test_a_query_vector_of_another_size_refuses_the_search(db, model):
    keep(db, STAGING)
    model.answer = "short vectors"
    assert find(db) == {"error": "embed.model_mismatch"}
    assert events(db) == [(AGENT, "embed.model_mismatch", "failed", "s1")]


def test_an_ollama_slower_than_the_limit_fails_the_search(db, monkeypatch, model):
    keep(db, STAGING)
    monkeypatch.setattr(embedding, "EMBED_SECONDS", 0.5)
    model.answer = "slow"
    assert find(db) == {"error": "embed.unavailable"}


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


def test_a_search_the_store_cancels_once_the_build_is_checked_is_recorded_as_recall_timeout(db, lines, monkeypatch):
    # The cases above stop at the first statement that waits on the store, which is the check of its build.
    def cancelled(conn, query, vector, project):
        conn.execute("select set_config('statement_timeout', '50', false)")
        conn.execute("select pg_sleep(5)")

    monkeypatch.setattr(search, "facts", cancelled)
    assert find(db) == {"error": "recall.timeout"}
    assert events(db) == [(AGENT, "recall.timeout", "failed", "s1")]


def test_a_store_lost_once_the_build_is_checked_is_recorded_as_db_unreachable(db, lines, monkeypatch):
    def lost(conn, query, vector, project):
        conn.close()
        conn.execute("select 1")

    monkeypatch.setattr(search, "facts", lost)
    assert find(db) == {"error": "db.unreachable"}
    assert [line["code"] for _, line in lines()] == ["db.unreachable", "events.write_failed"]


def test_a_failure_the_store_answers_with_is_a_crash_and_not_a_lost_connection(db, lines, monkeypatch):
    def failing(conn, query, vector, project):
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

    def run(args, *, session_id, read_settings, read_ollama_url, read_judge):
        assert read_ollama_url is custom_build._read_ollama_url and read_judge is custom_build._read_judge
        calls.append((args, session_id))
        return {"results": []}

    monkeypatch.setattr(tool, "search_memory", run)
    manager = MemoryManager()
    manager.add_provider(custom_build.CustomBuildProvider())
    manager.initialize_all("s1", platform="cli")
    assert json.loads(manager.handle_tool_call("search_memory", {"query": "postgres"})) == {"results": []}
    assert calls == [({"query": "postgres"}, "s1")]


# The rerank: the judge reads each candidate against the message, and a fact it finds unhelpful is dropped.


def test_the_judge_orders_what_the_search_found(db, judged):
    keep(db, STAGING)
    keep(db, RESTART)
    judged.scores = {STAGING: 0.4, RESTART: 0.9}
    first, second = find(db, "postgres")["results"]
    assert (first["fact"], first["ranked_by"], first["score"]) == (RESTART, "judge", 0.9)
    assert (second["fact"], second["ranked_by"], second["score"]) == (STAGING, "judge", 0.4)


def test_the_judge_is_asked_once_with_the_message_and_every_candidate(db, judged):
    keep(db, STAGING)
    keep(db, RESTART)
    find(db, "which postgres?")
    ((path, body, _),) = judged.sent
    assert path == "/v1/systemone" and body["model"] == JUDGE["at"].model
    assert body["state"] == {"message": "which postgres?"}
    assert sorted(
        note for q in body["questions"].values() for note in (STAGING, RESTART) if note in q["instructions"]
    ) == [
        RESTART,
        STAGING,
    ]


def test_a_fact_under_the_floor_is_dropped_and_one_on_it_is_kept(db, judged):
    keep(db, STAGING)
    keep(db, RESTART)
    assert write_path.RERANK_FLOOR == 0.3
    judged.scores = {STAGING: 0.3, RESTART: 0.29}
    assert found(db) == [STAGING]


def test_the_whole_pool_is_judged_and_not_only_the_first_results(db, judged):
    # Seven facts share the query's word; the newest five would be the results by words alone.
    for number in range(1, 8):
        keep(db, f"Postgres note {number}.", days_ago=number)
    judged.scores = {"Postgres note 7.": 0.95}
    results = find(db)["results"]
    assert len(results) == search.RESULTS == 5 and results[0]["fact"] == "Postgres note 7."
    ((_, body, _),) = judged.sent
    assert len(body["questions"]) == 7


def test_a_search_that_finds_nothing_asks_the_judge_nothing(db, judged):
    keep(db, COFFEE)
    assert find(db) == {"results": []} and judged.sent == []


@pytest.mark.parametrize(
    ("answer", "reason"), [("error", "judge.error"), ("not json", "judge.error"), ("slow", "judge.timeout")]
)
def test_a_judge_that_fails_leaves_the_fused_order_and_is_recorded_as_degraded(
    db, judged, lines, monkeypatch, answer, reason
):
    monkeypatch.setattr(judge, "DEADLINE", 0.3)
    for number in range(1, 8):
        keep(db, f"Postgres note {number}.", days_ago=number)
    judged.answer = answer
    results = find(db)["results"]
    assert [result["fact"] for result in results] == [f"Postgres note {number}." for number in range(1, 6)]
    assert all(result["ranked_by"] == "fusion" and result["score"] is None for result in results)
    assert [(level, line["code"], line["result"], line["reason"], line["detail"]) for level, line in lines()] == [
        ("WARNING", "rerank.fallback", "degraded", reason, {"asked": True})
    ]
    assert events(db) == [(AGENT, "rerank.fallback", "degraded", "s1")]


def test_a_rerank_with_no_time_left_is_not_asked_for(db, judged, lines, monkeypatch):
    monkeypatch.setattr(search, "RERANK_MARGIN", search.DEADLINE_MS / 1000)
    keep(db, STAGING)
    assert found(db) == [STAGING] and judged.sent == []
    # The judge was not asked, which the event says: its reason alone would point at the judge.
    assert [(line["code"], line["result"], line["reason"], line["detail"]) for _, line in lines()] == [
        ("rerank.fallback", "degraded", "judge.timeout", {"asked": False})
    ]


def test_a_judge_whose_settings_are_unusable_is_a_crash_and_nothing_is_sent(db, judged):
    keep(db, STAGING)

    def unusable():
        raise settings.Unusable("config.missing", ["TYPESAFE_API_KEY"])

    with pytest.raises(settings.Unusable):
        tool.search_memory(
            {"query": "postgres"},
            session_id="s1",
            read_settings=lambda: (AGENT, db["agent"]),
            read_ollama_url=lambda: OLLAMA["url"],
            read_judge=unusable,
        )
    assert judged.sent == []
