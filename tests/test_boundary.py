"""The boundary wrapper: what happens after a crash.

Each entry point's answer, what the diagnostic holds, and that recording never replaces the failure.

`failures.boundary` wraps a method Hermes calls on the memory provider. These tests wrap stand-in methods
and read what the failure module logged, with Hermes v0.23.1's own redactor and the build's key patterns
registered the way `register()` registers them. No store is involved: the wrapper is given no connection,
so what would be bound for the store is read from the helper's arguments. The wrapper with a store, and
with one that cannot be opened, is in test_store_connection.py.
"""

import json
import logging

import pytest
from conftest import AGENT

import custom_build
from custom_build import failures, settings

# Shaped like Supabase's documented keys. Fake values, put together at run time so that no key-shaped
# literal sits in the repository for a secret scanner to flag.
FAKE_BODY = "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
FAKE_SECRET = "sb_" + "secret_" + FAKE_BODY
PRIVATE = "what the user said"
NOTE = "Recall failed (unhandled)"
MACHINE_NAME = "plugins.entries.custom_build.settings.machine_name"


@pytest.fixture(autouse=True)
def patterns():
    """What Hermes does with the patterns `register()` hands it. Registering twice changes nothing."""
    from agent.redact import register_redaction_patterns

    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")


@pytest.fixture(autouse=True)
def no_store(monkeypatch):
    """The wrapper gets no connection and nothing is recorded about why: the store is another file's subject."""
    monkeypatch.setattr(failures, "connect", lambda machine_name, database_url: (None, "db.unreachable"))


@pytest.fixture
def lines(caplog):
    """(level name, the JSON object) for each line the failure module logged."""
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    return lambda: [(r.levelname, json.loads(r.getMessage())) for r in caplog.records if r.name == failures.__name__]


def read_settings():
    return AGENT, "postgresql://host-a@db.example.test/postgres"


def no_machine_name():
    raise settings.Unusable("config.missing", [MACHINE_NAME])


class Crash(RuntimeError):
    """The unexpected exception a provider method raises. Its message stands for content and a secret."""


def crashing(read=read_settings, **kw):
    """A stand-in provider method that raises, wrapped, and the exception it raises."""
    crash = Crash(f"{PRIVATE} {FAKE_SECRET}")

    @failures.boundary(read, **kw)
    def method(query, *, session_id=""):
        raise crash

    return method, crash


def outcome(method, crash):
    """What the entry point did: ("returned", the value), or ("raised", whether it was the method's own crash)."""
    try:
        return "returned", method("q", session_id="s1")
    except Crash as raised:
        return "raised", raised is crash


# What each entry point does


def test_a_crash_in_prefetch_returns_the_note_and_records_unhandled(lines):
    assert outcome(*crashing(note=NOTE)) == ("returned", NOTE)
    (level, event), (lost_level, lost) = lines()
    assert (level, event["code"], event["result"], event["source"], event["session_id"]) == (
        "WARNING",
        "unhandled",
        "failed",
        AGENT,
        "s1",
    )
    # no connection to the store exists yet, so the helper logs the lost write beside the event's line
    assert (lost_level, lost["code"], lost["detail"]) == ("ERROR", "events.write_failed", {"lost": "unhandled"})


def test_a_crash_in_any_other_method_is_raised_again_and_records_unhandled(lines):
    assert outcome(*crashing()) == ("raised", True)
    assert [(level, line["code"]) for level, line in lines()] == [
        ("WARNING", "unhandled"),
        ("ERROR", "events.write_failed"),
    ]


def test_a_method_that_does_not_raise_is_untouched(lines):
    @failures.boundary(read_settings, note=NOTE)
    def prefetch(query, *, session_id=""):
        """The recalled notes."""
        return f"notes for {query} in {session_id}"

    assert prefetch("q", session_id="s1") == "notes for q in s1" and lines() == []
    assert (prefetch.__name__, prefetch.__doc__) == ("prefetch", "The recalled notes.")


# The sanitized diagnostic


def test_the_diagnostic_holds_the_type_and_the_stack_locations(lines):
    outcome(*crashing(note=NOTE))
    reason = lines()[0][1]["reason"]
    # the innermost frame first: the stand-in method above, by file, line and function
    assert reason.startswith("Crash at ") and __file__ in reason.split(";")[0] and " in method" in reason.split(";")[0]


def everything(caplog, calls):
    return "\n".join(r.getMessage() for r in caplog.records) + repr(calls)


@pytest.fixture
def recorded(monkeypatch):
    """The arguments of each call to the recording helper: what the store would be sent."""
    calls, record = [], failures.record

    def spy(*args, **kw):
        calls.append((args, kw))
        return record(*args, **kw)

    monkeypatch.setattr(failures, "record", spy)
    return calls


@pytest.mark.parametrize("kw", [{"note": NOTE}, {}], ids=["prefetch", "another method"])
def test_the_exceptions_message_reaches_neither_the_log_nor_the_recorder(caplog, recorded, kw):
    caplog.set_level(logging.DEBUG)
    outcome(*crashing(**kw))
    written = everything(caplog, recorded)
    assert len(recorded) == 1 and "Crash at " in written
    assert PRIVATE not in written and FAKE_BODY not in written and "sb_" not in written


def test_the_message_test_can_fail(caplog, recorded, monkeypatch):
    # The failing case for the test above: a diagnostic that carried the message would put its content in
    # both places. The key is masked even then, because the diagnostic goes through the forced redaction.
    monkeypatch.setattr(failures, "_locations", lambda exc: f"{type(exc).__name__}: {exc}")
    caplog.set_level(logging.DEBUG)
    outcome(*crashing(note=NOTE))
    written = everything(caplog, recorded)
    assert PRIVATE in written and "sb_" in written and FAKE_BODY not in written


def test_the_diagnostic_is_redacted_before_it_is_logged(caplog, recorded, monkeypatch):
    # The failing case for the masking above: with the redaction switched off, the key is written.
    monkeypatch.setattr(failures, "_locations", lambda exc: f"{type(exc).__name__}: {exc}")
    monkeypatch.setattr(failures, "redact", lambda text: text)
    caplog.set_level(logging.DEBUG)
    outcome(*crashing(note=NOTE))
    assert FAKE_BODY in everything(caplog, recorded)


# Recording must not replace the failure

ENTRY_POINTS = [({"note": NOTE}, ("returned", NOTE)), ({}, ("raised", True))]
ENTRY_IDS = ["prefetch", "another method"]


def only_line(lines):
    """The one line logged when the helper could not be given the event: an ERROR that names what was lost."""
    ((level, line),) = lines()
    assert (level, line["code"], line["result"], line["source"]) == ("ERROR", "events.write_failed", "failed", None)
    assert line["detail"]["lost"] == "unhandled" and "Crash at " in line["reason"] and " in method" in line["reason"]
    assert PRIVATE not in json.dumps(line) and FAKE_BODY not in json.dumps(line)
    return line


@pytest.mark.parametrize("kw, expected", ENTRY_POINTS, ids=ENTRY_IDS)
@pytest.mark.parametrize("written", [True, False])
def test_what_the_helper_returns_does_not_change_what_the_entry_point_does(lines, monkeypatch, kw, expected, written):
    monkeypatch.setattr(failures, "record", lambda *args, **kwargs: written)
    assert outcome(*crashing(**kw)) == expected and lines() == []


@pytest.mark.parametrize("kw, expected", ENTRY_POINTS, ids=ENTRY_IDS)
@pytest.mark.parametrize("error", [ValueError("a caller's bug"), TypeError("not JSON"), KeyError("anything else")])
def test_a_helper_that_raises_does_not_replace_the_failure(lines, monkeypatch, kw, expected, error):
    def broken(*args, **kwargs):
        raise error

    monkeypatch.setattr(failures, "record", broken)
    assert outcome(*crashing(**kw)) == expected
    assert only_line(lines)["detail"]["error.type"] == type(error).__name__


@pytest.mark.parametrize("kw, expected", ENTRY_POINTS, ids=ENTRY_IDS)
@pytest.mark.parametrize("error", [ImportError("agent.redact"), RuntimeError("the redactor broke")])
def test_a_redactor_that_raises_does_not_replace_the_failure(lines, monkeypatch, kw, expected, error):
    def broken(text):
        raise error

    monkeypatch.setattr(failures, "redact", broken)
    assert outcome(*crashing(**kw)) == expected
    # the type and the stack locations are kept, unredacted: they hold nothing of the message
    assert only_line(lines)["detail"]["error.type"] == type(error).__name__


@pytest.mark.parametrize("kw, expected", ENTRY_POINTS, ids=ENTRY_IDS)
def test_unusable_settings_do_not_replace_the_failure(lines, kw, expected):
    assert outcome(*crashing(no_machine_name, **kw)) == expected
    line = only_line(lines)
    # no machine's name, so no source; the line names the setting at fault instead
    assert line["detail"]["error.type"] == "Unusable" and f"config.missing: {MACHINE_NAME}" in line["reason"]


@pytest.mark.parametrize("kw, expected", ENTRY_POINTS, ids=ENTRY_IDS)
def test_settings_that_cannot_be_read_at_all_do_not_replace_the_failure(lines, kw, expected):
    def unreadable():
        raise AttributeError("get_config")

    assert outcome(*crashing(unreadable, **kw)) == expected
    assert only_line(lines)["detail"]["error.type"] == "AttributeError"


@pytest.mark.parametrize("kw, expected", ENTRY_POINTS, ids=ENTRY_IDS)
def test_a_diagnostic_that_cannot_be_built_does_not_replace_the_failure(lines, monkeypatch, kw, expected):
    def broken(exc):
        raise OSError("the source file could not be read")

    monkeypatch.setattr(failures, "_locations", broken)
    assert outcome(*crashing(**kw)) == expected
    ((level, line),) = lines()
    # only the crash's type is left to say what it was
    assert (level, line["code"], line["detail"]) == (
        "ERROR",
        "events.write_failed",
        {"lost": "unhandled", "error.type": "OSError"},
    )
    assert line["reason"].endswith("the crash was: Crash")


def test_a_deep_stack_gives_a_diagnostic_no_longer_than_any_other_text():
    def deeper():
        deeper()

    with pytest.raises(RecursionError) as caught:
        deeper()
    where = failures._locations(caught.value)
    # the cut keeps the innermost frames, where it was raised
    assert len(where) <= failures.TEXT_LIMIT and where.startswith("RecursionError at ") and " in deeper" in where


# What the provider and the catalog owe the wrapper


def test_the_code_the_recall_note_carries_is_listed_as_shown_in_a_turn():
    carried = {code for code in failures.CATALOG if f"({code})" in custom_build.RECALL_CRASHED}
    assert carried == {"unhandled"} and carried <= failures.SHOWN_IN_TURN


def test_every_method_the_provider_defines_goes_through_the_wrapper():
    assert unwrapped(custom_build.CustomBuildProvider) == []

    class Bare:
        @failures.boundary(read_settings)
        def prefetch(self): ...

        def sync_turn(self): ...

    # the failing case: a method added without the wrapper
    assert unwrapped(Bare) == ["sync_turn"]


def unwrapped(cls):
    """The public methods `cls` defines that do not go through a wrapper."""
    return sorted(
        n for n, m in vars(cls).items() if callable(m) and not n.startswith("_") and "__wrapped__" not in vars(m)
    )
