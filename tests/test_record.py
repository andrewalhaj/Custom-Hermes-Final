"""The recording helper (issue #67; ARCHITECTURE.md sections 6.1, 6.2 and 7; rules F1 to F6 and L3 to L5).

`failures.record` logs an event as one JSON line and writes the matching memory.events row. These tests
run it against a throwaway Postgres (the `db` fixture) and Hermes v0.23.1's own redactor, with the build's
key patterns registered the way `register()` registers them. Each handler in the helper has a test here
that drives its failure and checks the code it emits (F6).
"""

import ast
import json
import logging
import pathlib
import re

import psycopg
import pytest
from conftest import AGENT

import custom_build
from custom_build import failures

ROOT = pathlib.Path(__file__).resolve().parent.parent
# Shaped like Supabase's documented keys. Fake values, put together at run time so that no key-shaped
# literal sits in the repository for a secret scanner to flag.
FAKE_BODY = "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
FAKE_SECRET = "sb_" + "secret_" + FAKE_BODY
FAKE_PUBLISHABLE = "sb_" + "publishable_" + FAKE_BODY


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


def rows(db):
    with psycopg.connect(db["agent"]) as conn:
        found = conn.execute(
            "select source, project, session_id, turn, code, result, reason, detail from memory.events order by id"
        ).fetchall()
    keys = ("source", "project", "session_id", "turn", "code", "result", "reason", "detail")
    return [dict(zip(keys, row, strict=True)) for row in found]


def record(db, *args, **kw):
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        return failures.record(conn, *args, **{"source": AGENT, **kw})


# The line and the row


def test_an_event_is_logged_as_one_json_line_and_written_as_the_same_row(db, lines):
    assert (
        record(
            db,
            "recall.timeout",
            "failed",
            reason="deadline of 2 s",
            project="p1",
            session_id="s1",
            turn=3,
            detail={"elapsed_ms": 2100},
        )
        is True
    )
    expected = {
        "code": "recall.timeout",
        "source": AGENT,
        "project": "p1",
        "session_id": "s1",
        "turn": 3,
        "result": "failed",
        "reason": "deadline of 2 s",
        "detail": {"elapsed_ms": 2100},
    }
    assert lines() == [("WARNING", expected)]
    assert rows(db) == [expected]


@pytest.mark.parametrize(
    "code, result, level",
    [
        ("job.succeeded", "ok", "INFO"),
        ("action.skipped", "empty", "INFO"),  # events that are not failures
        ("job.succeeded", "failed", "WARNING"),
        ("job.succeeded", "degraded", "WARNING"),
        ("rerank.fallback", "ok", "WARNING"),
        ("db.query", "empty", "WARNING"),  # a failure code, whatever its result
    ],
)
def test_a_failure_is_logged_at_warning_and_other_events_at_info(db, lines, code, result, level):
    record(db, code, result)
    assert [found for found, _ in lines()] == [level]


def test_a_code_outside_the_catalog_is_refused_before_anything_is_logged_or_written(db, lines):
    with pytest.raises(failures.UnknownCode, match="db.unreachabel"):
        record(db, "db.unreachabel", "failed")
    assert lines() == [] and rows(db) == []


def test_a_result_outside_the_four_is_refused_before_anything_is_logged_or_written(db, lines):
    with pytest.raises(ValueError, match="skipped"):
        record(db, "db.query", "skipped")
    assert lines() == [] and rows(db) == []


def test_a_connection_with_a_transaction_of_its_own_is_refused_before_anything_is_logged(db, lines):
    # In a caller's transaction the row would live or die with it, and True would not mean "written".
    with psycopg.connect(db["agent"]) as conn, pytest.raises(ValueError, match="autocommit"):
        failures.record(conn, "db.query", "failed", source=AGENT)
    assert lines() == [] and rows(db) == []


def test_a_transaction_opened_on_an_autocommit_connection_is_refused_too(db, lines):
    with (
        psycopg.connect(db["agent"], autocommit=True) as conn,
        conn.transaction(),
        pytest.raises(ValueError, match="transaction"),
    ):
        failures.record(conn, "db.query", "failed", source=AGENT)
    assert lines() == [] and rows(db) == []


def test_a_transaction_that_has_already_failed_is_refused_too(db, lines):
    # A caller recording its own failed query from inside its transaction: the commonest way to get here.
    with psycopg.connect(db["agent"], autocommit=True) as conn, conn.transaction():
        with pytest.raises(psycopg.errors.UndefinedTable):
            conn.execute("select 1 from memory.no_such_table")
        assert conn.info.transaction_status == psycopg.pq.TransactionStatus.INERROR
        with pytest.raises(ValueError, match="transaction"):
            failures.record(conn, "db.query", "failed", source=AGENT)
        raise psycopg.Rollback  # leaves the failed block quietly
    assert lines() == [] and rows(db) == []


class Busy:
    """A connection another thread is running a command on: psycopg makes the insert wait its turn."""

    autocommit = True
    info = type("Info", (), {"transaction_status": psycopg.pq.TransactionStatus.ACTIVE})()

    def __init__(self):
        self.ran = []

    def execute(self, query, params):
        self.ran.append(params)


def test_a_connection_that_is_busy_is_not_refused(lines):
    conn = Busy()
    assert failures.record(conn, "db.query", "failed", source=AGENT) is True and len(conn.ran) == 1


# A row that cannot be written (F5)


def test_without_a_connection_the_failure_and_its_lost_write_are_both_in_the_log(lines):
    # The store is down, so the caller has no connection to give: the first milestone's own case.
    assert failures.record(None, "db.unreachable", "failed", source=AGENT, reason="connect timed out") is False
    (first, original), (second, lost) = lines()
    assert (first, original["code"], original["reason"]) == ("WARNING", "db.unreachable", "connect timed out")
    assert (second, lost["code"], lost["result"], lost["detail"]) == (
        "ERROR",
        "events.write_failed",
        "failed",
        {"lost": "db.unreachable"},
    )
    assert lost["reason"] == "no connection to the store"


def test_a_row_the_store_refuses_is_logged_as_a_lost_write_without_the_rows_text(db, lines):
    # The store admits an event only under the login's own name (ARCHITECTURE.md 4.3).
    assert record(db, "judge.error", "failed", source="host-b", reason="the judge said: private text") is False
    (_, original), (level, lost) = lines()
    assert original["code"] == "judge.error"
    # psycopg's message can quote the failing row; only the error's type and SQL state are kept (L5)
    assert (level, lost["code"]) == ("ERROR", "events.write_failed")
    assert (
        lost["detail"] == {"lost": "judge.error", "error.type": "InsufficientPrivilege"}
        and lost["reason"] == "SQL state 42501"
    )
    assert "private text" not in json.dumps(lost)
    assert rows(db) == []


def test_a_connection_that_has_closed_is_a_lost_write(db, lines):
    conn = psycopg.connect(db["agent"], autocommit=True)
    conn.close()
    assert failures.record(conn, "db.query", "failed", source=AGENT) is False
    (_, original), (level, lost) = lines()
    assert original["code"] == "db.query" and (level, lost["code"]) == ("ERROR", "events.write_failed")
    assert lost["detail"] == {"lost": "db.query", "error.type": "OperationalError"}


class WrongQuery:
    """A connection whose insert fails the way a bug in the helper's own SQL would."""

    autocommit = True
    info = type("Info", (), {"transaction_status": psycopg.pq.TransactionStatus.IDLE})()

    def execute(self, *args):
        raise psycopg.errors.UndefinedColumn("column does not exist")


def test_a_bug_in_the_helpers_own_query_is_not_recorded_as_a_lost_write(lines):
    # Only what a store that is down or refusing can raise is expected; a wrong query must crash (C4).
    with pytest.raises(psycopg.errors.UndefinedColumn):
        failures.record(WrongQuery(), "db.query", "failed", source=AGENT)
    assert [line["code"] for _, line in lines()] == ["db.query"]


@pytest.mark.parametrize(
    "kw, error",
    [
        ({"turn": 2**31}, psycopg.DataError),  # past the column's range
        ({"detail": {"score": float("nan")}}, psycopg.DataError),  # not a number jsonb takes
    ],
)
def test_a_callers_malformed_argument_is_not_recorded_as_a_lost_write(db, lines, kw, error):
    with pytest.raises(error):
        record(db, "db.query", "failed", **kw)
    assert "events.write_failed" not in [line["code"] for _, line in lines()] and rows(db) == []


# Forced redaction (L4), and the secret-leak test of CONTRIBUTING.md section 8


def everything_written(db, caplog):
    return json.dumps(rows(db)) + "\n".join(r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("key", [FAKE_SECRET, FAKE_PUBLISHABLE])
def test_a_key_in_any_text_field_reaches_neither_the_log_nor_the_row(db, caplog, key):
    caplog.set_level(logging.DEBUG)
    assert (
        record(
            db,
            "judge.error",
            "failed",
            reason=f"refused {key}",
            project=f"p/{key}",
            session_id=f"s {key}",
            detail={"note": f"sent {key}", "nested": {"list": [f"again {key}", 7]}, f"under {key}": 1},
        )
        is True
    )
    written = everything_written(db, caplog)
    assert FAKE_BODY not in written and "sb_" in written  # masked, not dropped
    assert rows(db)[0]["detail"]["nested"]["list"][1] == 7  # what is not text is left as it is


@pytest.mark.parametrize("conn_given", [True, False])
def test_a_key_in_the_source_does_not_reach_the_lost_write_line(db, caplog, conn_given):
    # The store refuses a row whose source is not the login's name, so this event goes to the fallback.
    caplog.set_level(logging.DEBUG)
    kw = {"source": f"h {FAKE_SECRET}", "reason": f"refused {FAKE_SECRET}"}
    written = (
        record(db, "judge.error", "failed", **kw)
        if conn_given
        else failures.record(None, "judge.error", "failed", **kw)
    )
    assert written is False and "events.write_failed" in caplog.text
    assert FAKE_BODY not in everything_written(db, caplog)


def test_the_leak_test_can_fail(db, caplog, monkeypatch):
    # The failing case for the test above: with redaction switched off, the key is written.
    monkeypatch.setattr(failures, "redact", lambda text: text)
    caplog.set_level(logging.DEBUG)
    record(db, "judge.error", "failed", reason=f"refused {FAKE_SECRET}")
    assert FAKE_BODY in everything_written(db, caplog)


def test_redaction_is_forced_on_a_host_that_switched_redaction_off(db, caplog, monkeypatch):
    import agent.redact

    monkeypatch.setattr(agent.redact, "_redact_enabled", lambda: False)
    assert agent.redact.redact_sensitive_text(FAKE_SECRET) == FAKE_SECRET  # the host's switch is off
    caplog.set_level(logging.DEBUG)
    record(db, "judge.error", "failed", reason=f"refused {FAKE_SECRET}")
    assert FAKE_BODY not in everything_written(db, caplog)


def test_text_is_redacted_before_it_is_cut(db, caplog):
    # A key that straddles the cut would otherwise leave its first half behind, unmasked.
    caplog.set_level(logging.DEBUG)
    record(db, "judge.error", "failed", reason="x" * (failures.TEXT_LIMIT - 21) + " " + FAKE_SECRET)
    (row,) = rows(db)
    assert len(row["reason"]) <= failures.TEXT_LIMIT and FAKE_BODY[:8] not in everything_written(db, caplog)


@pytest.mark.parametrize("before", ["x", "-", "_", "9"])
def test_hermes_leaves_a_key_that_follows_a_word_character_unmasked(before):
    # A limit of Hermes v0.23.1's redactor that the build inherits: it masks a key only where the key
    # starts a word. Recorded so an upgrade that changes it is noticed; re-check on every Hermes upgrade.
    assert FAKE_BODY in failures.redact(before + FAKE_SECRET) and FAKE_BODY not in failures.redact(" " + FAKE_SECRET)


def test_long_text_is_cut_in_every_field(db):
    record(db, "judge.error", "failed", reason="r" * 5000, detail={"note": "n" * 5000, "k" * 5000: 1})
    (row,) = rows(db)
    assert (len(row["reason"]), len(row["detail"]["note"])) == (failures.TEXT_LIMIT, failures.TEXT_LIMIT)
    assert sorted(map(len, row["detail"])) == [4, failures.TEXT_LIMIT]


# The redactor fails (redact.failed)


class NoRedactor(ImportError):
    """Stands for Hermes's redactor not being importable."""


def test_when_the_redactor_is_missing_nothing_of_the_event_is_stored_and_the_log_says_so(db, lines, monkeypatch):
    error = NoRedactor("agent.redact")

    def broken(text):
        raise error

    monkeypatch.setattr(failures, "redact", broken)
    assert (
        record(
            db,
            "judge.error",
            "failed",
            source=f"h {FAKE_SECRET}",
            reason=f"refused {FAKE_SECRET}",
            detail={"note": "private text"},
        )
        is False
    )
    ((level, line),) = lines()
    # no caller text at all: the source is unredacted here, so it is left out too
    assert (level, line["code"], line["result"], line["source"]) == ("ERROR", "redact.failed", "failed", None)
    assert line["detail"] == {"lost": "judge.error", "error.type": "NoRedactor"}
    assert FAKE_BODY not in json.dumps(line) and rows(db) == []


@pytest.mark.parametrize("error", [RuntimeError("not expected"), re.error("not expected")])
def test_an_error_the_helper_does_not_expect_from_the_redactor_is_not_caught(db, lines, monkeypatch, error):
    # Only the two wrappers may catch everything (rule C2). Nothing was written, so nothing leaks.
    # Hermes v0.23.1 compiles its patterns when they are registered, so its redactor has no pattern error to raise.
    def broken(text):
        raise error

    monkeypatch.setattr(failures, "redact", broken)
    with pytest.raises(type(error), match="not expected"):
        record(db, "judge.error", "failed", reason="text")
    assert lines() == [] and rows(db) == []


# Every handler emits a code from the catalog (ARCHITECTURE.md 6.1, rule F6)

CODE_SHAPE = re.compile(r"[a-z_]+\.[a-z_]+|unhandled")


def handler_faults(source, catalog):
    """What is wrong with the `except` handlers in a module's source: one line of text for each fault."""
    faults = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ExceptHandler):
            texts = [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
            codes = [text for text in texts if CODE_SHAPE.fullmatch(text)]
            faults += [
                f"line {node.lineno}: emits {code!r}, which is not in the catalog"
                for code in codes
                if code not in catalog
            ]
            if not codes:
                faults.append(f"line {node.lineno}: emits no code")
    return faults


def test_every_handler_in_the_plugin_emits_a_code_from_the_catalog():
    sources = sorted((ROOT / "custom_build").rglob("*.py"))
    assert sources and any("except " in path.read_text(encoding="utf-8") for path in sources)
    assert {
        str(path.relative_to(ROOT)): handler_faults(path.read_text(encoding="utf-8"), failures.CATALOG)
        for path in sources
        if handler_faults(path.read_text(encoding="utf-8"), failures.CATALOG)
    } == {}


def test_a_handler_with_an_unknown_code_or_none_is_found():
    # The failing cases for the test above.
    source = (
        "try:\n    work()\nexcept ValueError:\n    record(conn, 'db.unreachabel', 'failed')\n"
        "try:\n    work()\nexcept KeyError:\n    return None\n"
        "try:\n    work()\nexcept OSError:\n    record(conn, 'db.query', 'failed')\n"
    )
    assert handler_faults(source, failures.CATALOG) == [
        "line 3: emits 'db.unreachabel', which is not in the catalog",
        "line 7: emits no code",
    ]
