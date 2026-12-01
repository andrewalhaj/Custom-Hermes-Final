"""The store connection the recorder writes through, and what is recorded when it cannot be opened.

`failures.connect` opens a new connection for each use. These tests run it, and the boundary wrapper that
uses it, against the throwaway Postgres of the store tests: a login the server accepts, one it refuses, and
a port nothing listens on. Hermes v0.23.1's own redactor is used, with the build's key patterns registered
the way `register()` registers them.
"""

import json
import logging
import time

import psycopg
import psycopg.conninfo
import pytest
from conftest import AGENT

import custom_build
from custom_build import failures

NOTE = "Recall failed (unhandled)"
# Stands for the secret part of a connection string, which no line may carry. Not shaped like a credential,
# so that no secret scanner flags it.
MARKER = "marker7Qx"


@pytest.fixture(autouse=True)
def patterns():
    """What Hermes does with the patterns `register()` hands it. Registering twice changes nothing."""
    from agent.redact import register_redaction_patterns

    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")


@pytest.fixture
def lines(caplog):
    """(level name, the JSON object) for each line the failure module logged."""
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    return lambda: [(r.levelname, json.loads(r.getMessage())) for r in caplog.records if r.name == failures.__name__]


def changed(url, **parts):
    return psycopg.conninfo.make_conninfo(url, **parts)


def refused(db):
    """A connection string the server answers and refuses: the migrations' group role cannot log in."""
    return changed(db["agent"], user="memory_agent", password=MARKER)


def unreachable(db):
    """A connection string nothing answers: no server listens on port 1."""
    return changed(db["agent"], host="127.0.0.1", port=1, password=MARKER)


def events(db):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute("select source, code, result, session_id from memory.events order by id").fetchall()


def open_connections(db):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        (count,) = owner.execute("select count(*) from pg_stat_activity where usename = %s", (AGENT,)).fetchone()
        return count


def crashing(url, **kw):
    """A stand-in provider method that raises, wrapped with settings that name `url` as the store."""

    @failures.boundary(lambda: (AGENT, url), **kw)
    def method(query, *, session_id=""):
        raise RuntimeError("what the user said")

    return method


# The connection


def test_a_store_that_answers_gives_a_connection_the_recorder_writes_through(db, lines):
    conn = failures.connect(AGENT, db["agent"])
    try:
        assert conn.autocommit
        assert failures.record(conn, "host.heartbeat", "ok", source=AGENT)
    finally:
        conn.close()
    assert events(db) == [(AGENT, "host.heartbeat", "ok", None)]
    assert [line["code"] for _, line in lines()] == ["host.heartbeat"]


def test_a_refused_login_gives_no_connection_and_is_recorded_as_db_auth(db, lines):
    assert failures.connect(AGENT, refused(db)) is None
    (level, event), (lost_level, lost) = lines()
    assert (level, event["code"], event["result"], event["source"]) == ("WARNING", "db.auth", "failed", AGENT)
    # there is no store to write the event to
    assert (lost_level, lost["code"], lost["detail"]) == ("ERROR", "events.write_failed", {"lost": "db.auth"})


def test_a_store_nothing_answers_for_gives_no_connection_and_is_recorded_as_db_unreachable(db, lines):
    assert failures.connect(AGENT, unreachable(db)) is None
    assert [(level, line["code"]) for level, line in lines()] == [
        ("WARNING", "db.unreachable"),
        ("ERROR", "events.write_failed"),
    ]


@pytest.mark.parametrize("broken", [refused, unreachable])
def test_no_line_carries_the_connection_string_or_the_servers_message(db, caplog, broken):
    caplog.set_level(logging.DEBUG)
    assert failures.connect(AGENT, broken(db)) is None
    # psycopg's message names the host, the port and the user, and quotes the server
    for private in (MARKER, "127.0.0.1", "memory_agent", "FATAL", "connection to server"):
        assert private not in caplog.text


# The boundary wrapper, with a store


@pytest.mark.parametrize(("kw", "raises"), [({"note": NOTE}, False), ({}, True)])
def test_a_crash_writes_its_unhandled_row_under_the_machines_name(db, lines, kw, raises):
    method = crashing(db["agent"], **kw)
    if raises:
        with pytest.raises(RuntimeError):
            method("q", session_id="s1")
    else:
        assert method("q", session_id="s1") == NOTE
    assert events(db) == [(AGENT, "unhandled", "failed", "s1")]
    # the row was written, so nothing is logged as lost
    assert [(level, line["code"]) for level, line in lines()] == [("WARNING", "unhandled")]


def test_the_wrapper_closes_the_connection_it_opened(db):
    assert crashing(db["agent"], note=NOTE)("q") == NOTE
    deadline = time.monotonic() + 5  # the server takes a moment to drop a closed session from its list
    while open_connections(db) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert open_connections(db) == 0


@pytest.mark.parametrize("broken", [refused, unreachable])
@pytest.mark.parametrize(("kw", "raises"), [({"note": NOTE}, False), ({}, True)])
def test_a_store_that_cannot_be_opened_does_not_change_what_the_entry_point_does(db, lines, broken, kw, raises):
    method = crashing(broken(db), **kw)
    if raises:
        with pytest.raises(RuntimeError):
            method("q", session_id="s1")
    else:
        assert method("q", session_id="s1") == NOTE
    code = "db.auth" if broken is refused else "db.unreachable"
    assert [(level, line["code"]) for level, line in lines()] == [
        ("WARNING", code),
        ("ERROR", "events.write_failed"),
        ("WARNING", "unhandled"),
        ("ERROR", "events.write_failed"),
    ]
    assert events(db) == []
