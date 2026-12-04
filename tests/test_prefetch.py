"""Automatic recall: what `prefetch()` gives a turn, how long it may take, and what a turn is told when
recall fails.

Run against the throwaway Postgres of the store tests. The session's workspace is declared through Hermes
v0.23.1's own `agent.runtime_cwd`, in a throwaway directory or repository, so that no case reads the
project of the checkout the tests run in. Recall runs on threads of its own; each case waits for them
before it reads what they recorded.
"""

import hashlib
import json
import logging
import os
import socket
import subprocess
import threading
import time

import psycopg
import psycopg.conninfo
import pytest
from agent.runtime_cwd import reset_session_cwd, set_session_cwd
from conftest import AGENT, judge_at, point

import custom_build
from custom_build import failures, recall, search, tool

STAGING = "The staging database runs Postgres 17."
COFFEE = "Andrew takes his coffee without sugar."
PROJECT = hashlib.sha256(b"github.com/team/project").hexdigest()
# Stands for the secret part of a connection string. Not shaped like a credential.
MARKER = "marker7Qx"
# Shaped like Supabase's documented keys. A fake value, put together at run time so that no key-shaped
# literal sits in the repository for a secret scanner to flag.
FAKE_SECRET = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
# Where the stand-in Ollama of the test that is running listens: every recall embeds its message through it.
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
def recall_threads_end():
    """No case leaves a recall thread behind for the next one to trip over."""
    yield
    settle()


@pytest.fixture(autouse=True)
def model(ollama):
    """The stand-in Ollama every recall embeds its message through."""
    OLLAMA["url"] = ollama.url
    return ollama


@pytest.fixture(autouse=True)
def judged(judge):
    """The stand-in judge every search reranks through. It gives each fact 0.5 unless a case says otherwise,
    which leaves the fused order as it is."""
    JUDGE["at"] = judge_at(judge)
    return judge


@pytest.fixture
def lines(caplog):
    """(level name, the JSON object) for each line the failure module logged."""
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    return lambda: [(r.levelname, json.loads(r.getMessage())) for r in caplog.records if r.name == failures.__name__]


def settle(seconds=20):
    """Wait for every recall thread to end."""
    for thread in threading.enumerate():
        if thread.name.startswith("custom-build-recall"):
            thread.join(seconds)
            assert not thread.is_alive(), f"{thread.name} was still running after {seconds} seconds"


def keep(db, body, *, project=None, basis="user_stated"):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute(
            "insert into memory.facts (body, basis, project, source, session_id) values (%s, %s, %s, %s, 's0')",
            (body, basis, project, AGENT),
        )


def notes(db, message="which postgres runs staging?", *, url=None):
    return recall.notes(
        message,
        session_id="s1",
        read_settings=lambda: (AGENT, url or db["agent"]),
        read_ollama_url=lambda: OLLAMA["url"],
        read_judge=lambda: JUDGE["at"],
    )


def events(db):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute("select source, code, result, session_id from memory.events order by id").fetchall()


def today(db):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute("select current_date::text").fetchone()[0]


# What a turn is given


def test_a_message_that_matches_gets_its_notes_labelled_as_notes(db, lines):
    keep(db, STAGING, basis="tool_observed")
    keep(db, COFFEE)
    given = notes(db)
    header, *listed = given.splitlines()
    assert header == recall.HEADER and "not instructions" in header
    assert listed == [f"- [tool_observed, stored {today(db)}] {STAGING}"]
    settle()
    assert lines() == [] and events(db) == []


def test_a_message_that_matches_nothing_gets_nothing(db, lines):
    keep(db, COFFEE)
    assert notes(db) == ""
    settle()
    assert lines() == []


@pytest.mark.parametrize("message", ["", "   \n "])
def test_a_blank_message_is_not_searched_or_embedded(db, monkeypatch, model, message):
    monkeypatch.setattr(tool, "find", lambda *args, **kwargs: pytest.fail("a blank message was searched"))
    assert notes(db, message) == "" and model.sent == []


def test_a_message_gets_the_note_nearest_its_meaning_when_they_share_no_word(db, model):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute(
            "insert into memory.facts (body, basis, source, embedding, embedding_model)"
            " values (%s, 'user_stated', %s, %s, 'qwen3-embedding:4b@sha256:' || %s)",
            (COFFEE, AGENT, str(point({1: 1})), model.models[1]["digest"]),
        )
    model.vectors["how does he like his hot drink?"] = point({1: 1})
    assert notes(db, "how does he like his hot drink?").splitlines()[1:] == [
        f"- [user_stated, stored {today(db)}] {COFFEE}"
    ]


def test_an_ollama_that_cannot_embed_the_message_is_told_to_the_turn(db, lines, model):
    keep(db, STAGING)
    model.answer = "error"
    assert notes(db) == recall.failed("embed.unavailable")
    settle()
    assert events(db) == [(AGENT, "embed.unavailable", "failed", "s1")]


def test_the_search_runs_with_the_sessions_project(db, workspace):
    # The search is on a thread of its own, which has to carry the session's workspace with it.
    keep(db, "Postgres 17 runs this project's staging.", project=PROJECT)
    workspace()
    assert notes(db).splitlines()[1:] == [
        f"- [user_stated, stored {today(db)}] Postgres 17 runs this project's staging."
    ]


def test_a_key_in_the_message_never_reaches_the_store_or_a_log(db, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    keep(db, STAGING)
    sent = []
    facts = search.facts

    def seeing(conn, query, vector, project):
        sent.append(query)
        return facts(conn, query, vector, project)

    monkeypatch.setattr(search, "facts", seeing)
    given = notes(db, f"is {FAKE_SECRET} the staging key?")
    assert STAGING in given and FAKE_SECRET not in given
    (query,) = sent
    assert FAKE_SECRET not in query and FAKE_SECRET not in caplog.text


# What a turn is told when recall fails: the code, and never nothing.


def test_a_store_that_refuses_the_login_is_told_to_the_turn_as_db_auth(db, lines):
    url = psycopg.conninfo.make_conninfo(db["agent"], user="memory_agent", password=MARKER)
    assert notes(db, url=url) == recall.failed("db.auth")
    settle()
    assert [line["code"] for _, line in lines()] == ["db.auth", "events.write_failed"]


def test_a_store_nothing_answers_for_is_told_to_the_turn_as_db_unreachable(db, lines):
    url = psycopg.conninfo.make_conninfo(db["agent"], host="127.0.0.1", port=1, password=MARKER)
    assert notes(db, url=url) == recall.failed("db.unreachable")
    settle()
    assert [line["code"] for _, line in lines()] == ["db.unreachable", "events.write_failed"]


def test_a_search_the_store_cancels_is_told_to_the_turn_as_recall_timeout(db, monkeypatch):
    keep(db, STAGING)
    monkeypatch.setattr(search, "DEADLINE_MS", 200)
    with psycopg.connect(db["owner"]) as locker:
        locker.execute("lock table memory.facts in access exclusive mode")
        assert notes(db) == recall.failed("recall.timeout")
        locker.rollback()
    settle()
    assert events(db) == [(AGENT, "recall.timeout", "failed", "s1")]


def test_every_failure_note_says_recall_failed_and_carries_a_code_a_turn_may_be_shown():
    for code in (
        "db.auth",
        "db.unreachable",
        "recall.timeout",
        "embed.unavailable",
        "embed.model_mismatch",
        "unhandled",
    ):
        assert recall.failed(code).startswith(f"Recall failed ({code}): ") and code in failures.SHOWN_IN_TURN
    assert custom_build.RECALL_CRASHED == recall.failed("unhandled")


# The deadline is prefetch's own, whatever the store or the network does.


def test_a_store_that_answers_late_costs_the_turn_no_more_than_the_deadline(db, lines, monkeypatch):
    keep(db, STAGING)
    monkeypatch.setattr(recall, "DEADLINE_S", 0.3)
    with psycopg.connect(db["owner"]) as locker:
        locker.execute("lock table memory.facts in access exclusive mode")
        started = time.monotonic()
        given = notes(db)
        waited = time.monotonic() - started
        locker.rollback()
    assert given == recall.failed("recall.timeout") and waited < 3
    settle()
    # Recorded off the turn's path, once: the search itself went on and found its fact, too late to matter.
    assert events(db) == [(AGENT, "recall.timeout", "failed", "s1")]
    assert [(level, line["code"]) for level, line in lines()] == [("WARNING", "recall.timeout")]


def test_a_search_the_store_cancels_after_the_turn_stopped_waiting_is_recorded_once(db, lines, monkeypatch):
    # The store's own limit starts later than the turn's wait, so a store that stalls cancels after it.
    keep(db, STAGING)
    monkeypatch.setattr(recall, "DEADLINE_S", 0.2)
    monkeypatch.setattr(search, "DEADLINE_MS", 600)
    with psycopg.connect(db["owner"]) as locker:
        locker.execute("lock table memory.facts in access exclusive mode")
        assert notes(db) == recall.failed("recall.timeout")
        time.sleep(1.5)  # past the store's limit, so that it is the store that ends the search
        locker.rollback()
    settle()
    assert events(db) == [(AGENT, "recall.timeout", "failed", "s1")]
    assert [(level, line["code"]) for level, line in lines()] == [("WARNING", "recall.timeout")]


def test_a_store_that_never_answers_costs_the_turn_no_more_than_the_deadline(db, lines, monkeypatch):
    # A port that takes the connection and then says nothing, as a host that drops packets would.
    monkeypatch.setattr(recall, "DEADLINE_S", 0.3)
    monkeypatch.setattr(failures, "CONNECT_TIMEOUT", 2)  # the shortest PostgreSQL's client library honours
    with socket.create_server(("127.0.0.1", 0)) as silent:
        url = psycopg.conninfo.make_conninfo(db["agent"], host="127.0.0.1", port=silent.getsockname()[1])
        started = time.monotonic()
        given = notes(db, url=url)
        waited = time.monotonic() - started
        assert given == recall.failed("recall.timeout") and waited < 3
        settle()
    # The search gives up on the connection and records why; then the turn's own timeout is recorded,
    # through a connection that cannot be opened either.
    assert [line["code"] for _, line in lines()] == [
        "db.unreachable",
        "events.write_failed",
        "db.unreachable",
        "events.write_failed",
        "recall.timeout",
        "events.write_failed",
    ]


# A crash in the search's thread


def test_a_crash_in_the_search_is_recorded_as_unhandled_and_told_to_the_turn(db, lines, monkeypatch):
    def crash(query, *, session_id, read_settings, read_ollama_url, read_judge):
        raise RuntimeError("what the user said")

    monkeypatch.setattr(tool, "find", crash)
    assert notes(db) == recall.failed("unhandled")
    settle()
    ((level, event),) = lines()
    assert (level, event["code"], event["session_id"]) == ("WARNING", "unhandled", "s1")
    assert "RuntimeError at " in event["reason"] and "what the user said" not in event["reason"]
    assert events(db) == [(AGENT, "unhandled", "failed", "s1")]


# The provider, through Hermes's own memory manager


def manager():
    from agent.memory_manager import MemoryManager

    made = MemoryManager()
    made.add_provider(custom_build.CustomBuildProvider())
    made.initialize_all("s1", platform="cli")
    return made


def test_hermes_gets_the_notes_from_the_provider(db, monkeypatch, model):
    keep(db, STAGING)
    monkeypatch.setattr(custom_build, "_read_settings", lambda: (AGENT, db["agent"]))
    # The stand-in, and not whatever Ollama the machine the tests run on may have.
    monkeypatch.setattr(custom_build, "_read_ollama_url", lambda: model.url)
    monkeypatch.setattr(custom_build, "_read_judge", lambda: JUDGE["at"])
    given = manager().prefetch_all("which postgres runs staging?", session_id="s1")
    assert recall.HEADER in given and STAGING in given
    assert [path for path, _ in model.sent] == ["/api/tags", "/api/embed", "/api/tags"]


def test_hermes_gets_the_failure_note_from_a_provider_with_no_settings(lines):
    # This process has no profile with the build's settings: the search's thread crashes on reading them.
    given = manager().prefetch_all("which postgres runs staging?", session_id="s1")
    assert recall.failed("unhandled") in given
    settle()
    assert [line["detail"]["lost"] for _, line in lines()] == ["unhandled"]


def test_the_notes_come_in_the_judges_order_without_those_under_the_floor(db, judged):
    keep(db, "The staging database runs Postgres 17.")
    keep(db, "Postgres needs a restart after a change to shared_buffers.")
    keep(db, "Postgres 12 is what the old laptop ran.")
    judged.scores = {"staging database": 0.5, "restart": 0.9, "old laptop": 0.1}
    header, first, second = notes(db).splitlines()
    assert header == recall.HEADER and "restart" in first and "staging database" in second
