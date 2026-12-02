"""The job wrapper, and its first job, the heartbeat.

`failures.job` runs a scheduled job on a host and gives the process's exit status. These tests run
stand-in jobs through it against the throwaway Postgres of the store tests, and the heartbeat as a host
runs it: `hermes custom-build heartbeat`, through Hermes v0.23.1's own command line in a throwaway home.
"""

import json
import logging

import psycopg
import pytest
from conftest import AGENT
from test_plugin_load import DATABASE_URL, DOCTOR, copy_plugin, hermes

import custom_build
from custom_build import failures, settings

# Shaped like Supabase's documented keys. A fake value, put together at run time so that no key-shaped
# literal sits in the repository for a secret scanner to flag.
FAKE_SECRET = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
PRIVATE = "what the user said"
MACHINE_NAME = "plugins.entries.custom_build.settings.machine_name"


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


def events(db):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute("select source, code, result, reason, detail from memory.events order by id").fetchall()


def crash(conn, machine_name):
    raise RuntimeError(f"{PRIVATE} {FAKE_SECRET}")


def crash_in_a_transaction(conn, machine_name):
    conn.execute("begin")
    crash(conn, machine_name)


def beat(conn, machine_name):
    return failures.record(conn, "host.heartbeat", "ok", source=machine_name)


# The wrapper


def test_a_job_that_finishes_exits_0_and_says_nothing(db, capsys):
    assert failures.job("nightly", lambda: (AGENT, db["agent"]), beat) == 0
    assert capsys.readouterr() == ("", "")
    assert [(source, code, result) for source, code, result, _, _ in events(db)] == [(AGENT, "host.heartbeat", "ok")]


@pytest.mark.parametrize("job", [crash, crash_in_a_transaction])
def test_a_crash_is_recorded_as_unhandled_and_job_failed_and_exits_non_zero(db, capsys, caplog, job):
    assert failures.job("nightly", lambda: (AGENT, db["agent"]), job) == 1
    assert capsys.readouterr() == ("", "custom-build nightly failed: unhandled and job.failed\n")
    (unhandled, failed) = events(db)
    assert unhandled[:3] == (AGENT, "unhandled", "failed") and unhandled[4] == {"job": "nightly"}
    assert failed[:3] == (AGENT, "job.failed", "failed") and failed[4] == {"job": "nightly"}
    # The sanitized diagnostic: the type and where it was raised, innermost frame first, in both rows.
    assert unhandled[3] == failed[3] and unhandled[3].startswith(f"RuntimeError at {__file__}:")
    assert " in crash" in unhandled[3].split(";")[0]
    everything = repr(events(db)) + "\n".join(r.getMessage() for r in caplog.records)
    assert PRIVATE not in everything and FAKE_SECRET not in everything


def test_a_job_whose_row_was_not_written_exits_non_zero(db, capsys):
    assert failures.job("nightly", lambda: (AGENT, db["agent"]), lambda conn, machine_name: False) == 1
    assert capsys.readouterr() == ("", "custom-build nightly failed: events.write_failed\n")
    assert events(db) == []


@pytest.mark.parametrize(("job", "status"), [(beat, 0), (crash, 1)])
def test_the_wrapper_closes_the_connection_it_opened(db, monkeypatch, job, status):
    opened = []
    connect = failures.connect

    def keeping(machine_name, database_url):
        opened.append(connect(machine_name, database_url)[0])
        return opened[-1], None

    monkeypatch.setattr(failures, "connect", keeping)
    assert failures.job("nightly", lambda: (AGENT, db["agent"]), job) == status
    (conn,) = opened
    assert conn.closed


def test_a_store_that_cannot_be_opened_exits_non_zero_with_its_code_and_the_job_does_not_run(capsys, lines):
    ran = []
    nowhere = "postgresql://host-a@127.0.0.1:1/postgres"  # no server listens on port 1
    assert failures.job("nightly", lambda: (AGENT, nowhere), lambda conn, machine_name: ran.append(1)) == 1
    assert capsys.readouterr() == ("", "custom-build nightly failed: db.unreachable\n") and ran == []
    assert [(level, line["code"]) for level, line in lines()] == [
        ("WARNING", "db.unreachable"),
        ("ERROR", "events.write_failed"),
    ]


def test_unusable_settings_exit_non_zero_naming_each_and_the_job_does_not_run(capsys, lines):
    ran = []

    def no_machine_name():
        raise settings.Unusable("config.missing", [MACHINE_NAME])

    assert failures.job("nightly", no_machine_name, lambda conn, machine_name: ran.append(1)) == 1
    assert capsys.readouterr() == ("", f"custom-build nightly failed: config.missing: {MACHINE_NAME}\n") and ran == []
    # There is no machine to record under, so the one line says what was lost and which settings are at fault.
    ((level, line),) = lines()
    assert (level, line["code"], line["source"]) == ("ERROR", "events.write_failed", None)
    assert line["detail"] == {"lost": "config.missing", "error.type": "Unusable"} and MACHINE_NAME in line["reason"]


# The heartbeat, as a host runs it


def heartbeat(tmp_path, database_url, *, enabled=True):
    """Run `hermes custom-build heartbeat` in a throwaway home whose profile names `database_url` as the store."""
    home = tmp_path / "home"
    copy_plugin(home / "plugins" / "custom_build")
    names = "\n    - custom_build\n" if enabled else " []\n"
    setting = f"  entries:\n    custom_build:\n      settings:\n        machine_name: {AGENT}\n"
    (home / "config.yaml").write_text(f"plugins:\n  enabled:{names}{setting}", encoding="utf-8")
    (home / ".env").write_text(f"CUSTOM_BUILD_DATABASE_URL='{database_url}'\n", encoding="utf-8")
    return hermes(tmp_path, home, DOCTOR, "custom-build", "heartbeat")


def test_the_heartbeat_records_one_event_under_the_machines_name_and_exits_0(tmp_path, db):
    result = heartbeat(tmp_path, db["agent"])
    assert (result.returncode, result.stderr) == (0, ""), result.stderr[-2000:]
    assert events(db) == [(AGENT, "host.heartbeat", "ok", None, {})]


def test_the_heartbeat_exits_non_zero_and_names_the_code_when_the_store_cannot_be_reached(tmp_path):
    result = heartbeat(tmp_path, DATABASE_URL)
    assert result.returncode == 1 and "custom-build heartbeat failed: db.unreachable\n" in result.stderr


def test_without_the_plugin_enabled_there_is_no_heartbeat_command_and_hermes_exits_non_zero(tmp_path, db):
    result = heartbeat(tmp_path, db["agent"], enabled=False)
    assert result.returncode != 0 and events(db) == []
