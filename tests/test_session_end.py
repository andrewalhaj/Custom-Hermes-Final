"""The provider's `on_session_end`: a long session's digest is written, judged and stored.

Each case starts where Hermes does: its own memory manager, v0.23.1's, hands the session's messages to the
provider. The digest model, the judge and the Ollama are each a stand-in server on this machine, the first
reached through Hermes's real auxiliary client, and the store is the throwaway Postgres of the store tests.
"""

import datetime
import fcntl
import json
import logging
import os
import pathlib
import subprocess
import sys
import threading
import time

import psycopg
import pytest
from agent.memory_manager import MemoryManager
from agent.redact import register_redaction_patterns
from agent.runtime_cwd import reset_session_cwd, set_session_cwd
from conftest import AGENT, judge_at
from plugins.plugin_storage import plugin_data_dir, plugin_db
from test_digest import ANSWER, DIGEST
from test_extraction import Model, route
from test_store_fact import replaced

import custom_build
from custom_build import digest, embedding, fact_store, failures, write_path
from custom_build import judge as judge_client
from custom_build import store_queue as queue

# Words of the digest's question, which the stand-in judge knows it by.
WORTH = "record of this session"
LATER = {"summary": "The replica was moved to Postgres 18 too.", "open_items": []}
# Shaped like a Supabase key. A fake value, put together at run time so that no key-shaped literal sits in
# the repository for a secret scanner to flag.
FAKE = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
# A time a session's end read from the store.
READ = datetime.datetime(2026, 12, 1, 9, 0, tzinfo=datetime.UTC)


def session(count=write_path.LONG_SESSION, *, said="Move staging to Postgres 18, step {number}."):
    """A session of `count` messages, the user's and the assistant's in turn, after its system prompt."""
    rows = [{"role": "system", "content": "You are an agent with a terminal."}]
    for number in range(count):
        role = "assistant" if number % 2 else "user"
        rows.append({"role": role, "content": said.format(number=number)})
    return rows


@pytest.fixture
def model(tmp_path, monkeypatch):
    """The stand-in digest model, which the profile's digest task is routed to."""
    # A key or a proxy from the environment of whoever runs the tests must not come into a request, and
    # Hermes must find no provider of theirs to fall back on with a test's transcript.
    for name in list(os.environ):
        if name.upper().endswith(("_API_KEY", "_TOKEN", "_PROXY")):
            monkeypatch.delenv(name)
    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    server = Model()
    server.content = ANSWER
    route(tmp_path / "hermes-home", server, task=digest.TASK)
    yield server
    server.close()


@pytest.fixture
def host(db, model, ollama, judge, tmp_path, monkeypatch):
    """What a session's end passes through on a host, each of it stood in.

    The settings a provider reads, and the session's workspace, a directory outside any repository.
    """
    monkeypatch.setattr(custom_build, "_read_settings", lambda: (AGENT, db["agent"]))
    monkeypatch.setattr(custom_build, "_read_ollama_url", lambda: ollama.url)
    monkeypatch.setattr(custom_build, "_read_judge", lambda: judge_at(judge))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    plain = tmp_path / "plain"
    plain.mkdir()
    token = set_session_cwd(str(plain))
    yield db
    reset_session_cwd(token)


@pytest.fixture
def manager(host):
    """Hermes's own memory manager, with the provider started in a primary session."""
    started = MemoryManager()
    started.add_provider(custom_build.CustomBuildProvider())
    started.initialize_all("s1", platform="cli")
    yield started
    started.shutdown_all()


def rows(db):
    """(text, kind, origin, basis, project, session, turn) of each stored row, the oldest first."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute(
            "select body, kind, origin, basis, project, session_id, source_turn from memory.facts order by created_at"
        ).fetchall()


def ends(db):
    """(result, detail) of each event that sums up a session's end."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute(
            "select result, detail from memory.events where code = 'digest.session' order by id"
        ).fetchall()


def others(db):
    """(code, result, reason) of every other event."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute(
            "select code, result, reason from memory.events where code <> 'digest.session' order by id"
        ).fetchall()


def waiting():
    """(the digest, its tries) of each digest that waits for the judge."""
    return [(kept, tries) for _, kept, tries in queue.waiting_digests()]


def nothing_was_sent(model, judge, ollama):
    return model.sent == [] and judge.sent == [] and ollama.sent == []


# When a digest is written


def test_a_long_sessions_digest_is_stored_as_its_sessions(host, manager, model, judge):
    manager.on_turn_start(3, "Move staging to Postgres 18.")
    manager.on_session_end(session())
    assert rows(host) == [(DIGEST, "digest", "digest", "assistant_inferred", None, "s1", None)]
    assert others(host) == [] and [result for result, _ in ends(host)] == ["ok"]
    # The model read the session without its system prompt, and the judge was asked about what it wrote.
    ((_, sent, _),) = model.sent
    assert json.loads(sent["messages"][1]["content"]) == session()[1:]
    assert [body["state"] for _, body, _ in judge.sent] == [{"digest": DIGEST}]


def test_the_digest_is_stored_in_the_project_of_the_sessions_workspace(host, manager, tmp_path):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "remote.origin.url", "https://github.com/Team/Project.git"], check=True
    )
    token = set_session_cwd(str(repo))
    try:
        manager.on_session_end(session())
    finally:
        reset_session_cwd(token)
    ((_, _, _, _, key, _, _),) = rows(host)
    assert key is not None and len(key) == 64
    with psycopg.connect(host["owner"], autocommit=True) as owner:
        assert owner.execute("select project from memory.events").fetchall() == [(key,)]


def test_no_event_of_a_sessions_end_carries_a_turn(host, manager):
    manager.on_turn_start(3, "Move staging to Postgres 18.")
    manager.on_session_end(session())
    with psycopg.connect(host["owner"], autocommit=True) as owner:
        assert owner.execute("select code, turn from memory.events").fetchall() == [("digest.session", None)]


def test_a_short_session_with_no_digest_sends_nothing_and_records_nothing(host, manager, model, judge, ollama):
    manager.on_session_end(session(write_path.LONG_SESSION - 1))
    assert nothing_was_sent(model, judge, ollama) and rows(host) == []
    assert ends(host) == [] and others(host) == []


def test_a_session_that_has_a_digest_gets_a_new_one_though_it_is_short_again(host, manager, model):
    manager.on_session_end(session())
    # After an in-place compression the same session's transcript is a few messages.
    model.content = json.dumps(LATER)
    manager.on_session_end(session(4))
    (first, *_), (second, *_) = rows(host)
    assert (first, second) == (DIGEST, LATER["summary"])
    assert len(replaced(host)) == 1 and [result for result, _ in ends(host)] == ["ok", "ok"]


def test_a_digest_that_is_no_longer_current_does_not_make_a_short_session_get_one(host, manager, model):
    manager.on_session_end(session())
    with psycopg.connect(host["owner"], autocommit=True) as owner:
        owner.execute("update memory.facts set retired_at = now(), retired_reason = 'withdrawn by a maintainer'")
    sent = len(model.sent)
    manager.on_session_end(session(4))
    assert len(model.sent) == sent and len(rows(host)) == 1


def test_another_sessions_digest_does_not_make_a_short_session_get_one(host, manager, model):
    manager.on_session_end(session())
    manager.on_session_switch("s2", reset=True)
    sent = len(model.sent)
    manager.on_session_end(session(4))
    assert len(model.sent) == sent and len(rows(host)) == 1


# The time a digest is written


def test_a_digests_time_is_the_stores_clock_read_before_the_model_is_asked(host, manager, monkeypatch):
    def store_clock():
        with psycopg.connect(host["owner"], autocommit=True) as owner:
            return owner.execute("select clock_timestamp()").fetchone()[0]

    asked = []
    write = digest.write

    def timed(transcript):
        asked.append(store_clock())
        return write(transcript)

    monkeypatch.setattr(digest, "write", timed)
    before = store_clock()
    manager.on_session_end(session())
    with psycopg.connect(host["owner"], autocommit=True) as owner:
        ((written,),) = owner.execute("select created_at from memory.facts").fetchall()
    assert before <= written <= asked[0]


def test_an_end_that_began_before_the_sessions_current_digest_was_written_stores_nothing(
    host, manager, model, monkeypatch
):
    manager.on_session_end(session())
    clock = fact_store.clock
    # A second end of the session that read its time an hour before the first one's, and stores after it.
    monkeypatch.setattr(fact_store, "clock", lambda conn: clock(conn) - datetime.timedelta(hours=1))
    model.content = json.dumps(LATER)
    manager.on_session_end(session())
    assert others(host) == [("digest.dropped", "ok", fact_store.DIGEST_LATER)]
    assert [body for body, *_ in rows(host)] == [DIGEST] and replaced(host) == {}


@pytest.mark.parametrize("context", ["subagent", "cron", "flush"])
def test_a_session_that_is_not_primary_writes_no_digest(host, model, judge, ollama, context):
    provider = custom_build.CustomBuildProvider()
    provider.initialize("s1", agent_context=context)
    provider.on_session_end(session())
    assert nothing_was_sent(model, judge, ollama) and rows(host) == [] and ends(host) == [] and others(host) == []


def test_a_long_session_that_names_no_session_raises_before_anything_is_sent(host, model, judge, ollama):
    provider = custom_build.CustomBuildProvider()
    provider.initialize("")
    with pytest.raises(ValueError, match="session"):
        provider.on_session_end(session())
    assert nothing_was_sent(model, judge, ollama) and rows(host) == []


def test_a_store_that_cannot_be_opened_sends_the_session_nowhere(
    host, manager, model, judge, ollama, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    away = psycopg.conninfo.make_conninfo(host["agent"], host="127.0.0.1", port=1)
    monkeypatch.setattr(custom_build, "_read_settings", lambda: (AGENT, away))
    manager.on_session_end(session())
    assert nothing_was_sent(model, judge, ollama)
    codes = [json.loads(record.getMessage())["code"] for record in caplog.records if record.name == failures.__name__]
    assert codes == ["db.unreachable", "events.write_failed"]


# A session with no text


def test_a_long_session_with_no_text_asks_no_model_and_is_recorded_as_empty(host, manager, model, judge, ollama):
    # Twenty messages by their count, each a tool call with nothing said.
    calls = [{"role": "assistant", "content": "", "tool_calls": [{"id": f"c{n}"}]} for n in range(20)]
    manager.on_session_end(calls)
    assert nothing_was_sent(model, judge, ollama) and rows(host) == [] and others(host) == []
    ((result, detail),) = ends(host)
    seconds = detail.pop("seconds")
    assert result == "empty" and isinstance(seconds, float)
    assert detail == {"messages": 20, "sent": 0, "bounded": 0, "chars": 0, "digest_chars": 0}


# What a session's end records of its sizes


def test_a_sessions_end_records_counts_and_sizes_and_no_content(host, manager, caplog):
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    long_one = "pg_dump: saving table data. " * 400  # 11,200 characters, over the bound on one message
    messages = [*session(19), {"role": "tool", "content": long_one}]
    manager.on_session_end(messages)
    ((result, detail),) = ends(host)
    seconds = detail.pop("seconds")
    bounded = digest.transcript(messages)
    assert result == "ok" and 0 <= seconds < 60
    assert detail == {
        "messages": 20,
        "sent": 20,
        "bounded": 1,
        "chars": sum(len(row["content"]) for row in bounded.rows),
        "digest_chars": len(DIGEST),
    }
    assert "pg_dump" not in caplog.text and "Postgres" not in caplog.text


# What is not stored


@pytest.mark.parametrize(("status", "code"), [(401, "digest.refused"), (500, "digest.error")])
def test_a_model_that_fails_is_recorded_and_nothing_is_stored(host, manager, model, judge, ollama, status, code):
    model.status = status
    manager.on_session_end(session())
    assert [(event, result) for event, result, _ in others(host)] == [(code, "failed")]
    assert rows(host) == [] and judge.sent == [] and ollama.sent == []
    # The sizes of what was sent are still on record, with no digest written.
    ((result, detail),) = ends(host)
    assert result == "ok" and detail["sent"] == 20 and detail["digest_chars"] == 0


def test_an_answer_that_is_not_a_digest_is_recorded_as_an_error(host, manager, model):
    model.content = "I could not summarise this."
    manager.on_session_end(session())
    assert [(event, result) for event, result, _ in others(host)] == [("digest.error", "failed")] and rows(host) == []


@pytest.mark.parametrize(("answer", "code"), [("error", "judge.error"), ("slow", "judge.timeout")])
def test_a_digest_the_judge_was_down_for_waits_with_its_time_of_writing(
    host, manager, judge, ollama, monkeypatch, answer, code
):
    # The stand-in's slow answer takes a second and a half, which the judge's own deadline would wait for.
    monkeypatch.setattr(judge_client, "DEADLINE", 0.2)
    monkeypatch.setattr(fact_store, "clock", lambda conn: READ)
    judge.answer = answer
    manager.on_session_end(session())
    assert others(host) == [
        (code, "failed", None),
        ("store.gate_error", "failed", f"{code}; {digest.QUEUED}"),
    ]
    assert rows(host) == [] and ollama.sent == []
    ((kept, tries),) = waiting()
    assert kept == queue.WaitingDigest(DIGEST, None, AGENT, "s1", READ.isoformat()) and tries == 1
    # In a table of its own: a build from before it reads the other two, and finds nothing new there.
    assert queue.waiting() == [] and queue.waiting_turns() == []
    assert [(result, detail["digest_chars"]) for result, detail in ends(host)] == [("ok", len(DIGEST))]


def test_a_key_in_a_digest_that_waits_is_not_in_the_queues_file(host, model, judge):
    judge.answer = "error"
    model.content = json.dumps({"summary": f"The staging key {FAKE} was rotated on Postgres 18.", "open_items": []})
    provider = custom_build.CustomBuildProvider()
    provider.initialize("s1")
    provider.on_session_end(session())
    file = pathlib.Path(os.environ["HERMES_HOME"]) / "plugin-data" / "custom_build" / "store_queue.db"
    ((kept, _),) = waiting()
    assert FAKE.encode() not in file.read_bytes() and b"Postgres 18" in file.read_bytes()
    assert FAKE not in kept.body and "Postgres 18" in kept.body


def test_a_request_the_judge_refuses_as_over_its_context_drops_the_digest(host, manager, judge, ollama):
    judge.answer = "too big"
    manager.on_session_end(session())
    assert others(host) == [
        ("judge.error", "failed", "the judge refused the request as over its context"),
        ("store.gate_error", "failed", "the judge refused the request; the digest is dropped"),
    ]
    assert rows(host) == [] and ollama.sent == [] and waiting() == []


def test_a_digest_the_judge_does_not_keep_is_dropped_and_is_not_a_failure(host, manager, judge):
    judge.scores = {WORTH: 0.1}
    manager.on_session_end(session())
    assert others(host) == [("digest.dropped", "ok", digest.NOT_KEPT)] and rows(host) == []
    assert [result for result, _ in ends(host)] == ["ok"]


def test_an_ollama_that_cannot_embed_is_recorded_and_nothing_is_stored(host, manager, ollama):
    ollama.answer = "error"
    manager.on_session_end(session())
    assert [(event, result) for event, result, _ in others(host)] == [("embed.unavailable", "failed")]
    assert rows(host) == [] and [result for result, _ in ends(host)] == ["ok"]


def test_a_digest_is_embedded_with_thirty_seconds_for_each_request(host, manager, monkeypatch):
    given = []
    for_store = embedding.for_store

    def timed(conn, url, text, *, timeout):
        given.append(timeout)
        return for_store(conn, url, text, timeout=timeout)

    monkeypatch.setattr(embedding, "for_store", timed)
    manager.on_session_end(session())
    assert given == [30.0]


# The retry of a digest that waits, at a primary start


def start(context="primary"):
    """A provider started in another session, as Hermes starts one, which retries what waits."""
    custom_build.CustomBuildProvider().initialize("s2", agent_context=context)


def created(db):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return [at for (at,) in owner.execute("select created_at from memory.facts order by created_at").fetchall()]


@pytest.fixture
def waits(host, manager, judge, monkeypatch):
    """A digest of the session `s1`, written at READ, that waits because the judge was down; the judge is up again."""
    with monkeypatch.context() as patched:
        patched.setattr(fact_store, "clock", lambda conn: READ)
        judge.answer = "error"
        manager.on_session_end(session())
    judge.answer = "scores"
    judge.sent.clear()
    return host


def test_a_waiting_digest_is_stored_at_the_next_primary_start_with_its_own_time(waits):
    start()
    # Its own session's, and the time it was written, not the time of this start.
    assert rows(waits) == [(DIGEST, "digest", "digest", "assistant_inferred", None, "s1", None)]
    assert created(waits) == [READ] and waiting() == []
    with psycopg.connect(waits["owner"], autocommit=True) as owner:
        last = owner.execute(
            "select code, result, reason, detail from memory.events order by id desc limit 1"
        ).fetchone()
    assert last == ("store.gate_error", "degraded", "resolved on retry", {"attempts": 2})


def test_a_waiting_digest_written_before_one_stored_since_is_dropped_and_leaves(waits, manager, model):
    # The session ended again while the first digest waited, and that later digest is stored.
    model.content = json.dumps(LATER)
    manager.on_session_end(session())
    start()
    assert [body for body, *_ in rows(waits)] == [LATER["summary"]] and waiting() == []
    assert others(waits)[-1] == ("digest.dropped", "ok", fact_store.DIGEST_LATER)


def test_a_waiting_digest_the_gate_drops_leaves_the_queue(waits, judge):
    judge.scores = {WORTH: 0.1}
    start()
    assert rows(waits) == [] and waiting() == [] and others(waits)[-1] == ("digest.dropped", "ok", digest.NOT_KEPT)


@pytest.mark.parametrize(("answer", "code"), [("error", "judge.error"), ("slow", "judge.timeout")])
def test_a_judge_still_down_leaves_the_digest_waiting_and_ends_the_pass(waits, judge, monkeypatch, answer, code):
    monkeypatch.setattr(judge_client, "DEADLINE", 0.2)
    queue.add_digest(queue.WaitingDigest("Another session's record.", None, AGENT, "s9", READ.isoformat()))
    judge.answer = answer
    start()
    # A try is counted for the one that was asked about, and the other was not asked about.
    assert len(judge.sent) == 1 and sorted(tries for _, tries in waiting()) == [1, 2]
    assert others(waits)[-2:] == [
        (code, "failed", None),
        ("store.gate_error", "failed", f"{code}; {digest.QUEUED}"),
    ]
    assert rows(waits) == []


def test_the_digest_tried_least_is_asked_about_first(waits, judge):
    ((row, _, _),) = queue.waiting_digests()
    queue.digest_again(row)
    queue.digest_again(row)
    queue.add_digest(queue.WaitingDigest("Another session's record.", None, AGENT, "s9", READ.isoformat()))
    judge.answer = "error"
    start()
    ((_, asked, _),) = judge.sent
    assert asked["state"] == {"digest": "Another session's record."}


def test_a_request_the_judge_refuses_at_a_start_drops_the_digest_and_the_pass_goes_on(waits, judge):
    queue.add_digest(queue.WaitingDigest("Another session's record.", None, AGENT, "s9", READ.isoformat()))
    judge.answer = "too big"
    start()
    assert len(judge.sent) == 2 and waiting() == [] and rows(waits) == []
    assert others(waits)[-1] == ("store.gate_error", "failed", "the judge refused the request; the digest is dropped")


def test_an_ollama_that_is_down_leaves_the_digest_waiting_and_ends_the_pass(waits, judge, ollama):
    queue.add_digest(queue.WaitingDigest("Another session's record.", None, AGENT, "s9", READ.isoformat()))
    ollama.answer = "error"
    start()
    assert len(judge.sent) == 1 and sorted(tries for _, tries in waiting()) == [1, 2]
    assert [(code, result) for code, result, _ in others(waits)][-1] == ("embed.unavailable", "failed")


def test_a_retried_digest_is_embedded_with_five_seconds_for_each_request(waits, monkeypatch):
    given = []
    for_store = embedding.for_store

    def timed(conn, url, text, *, timeout):
        given.append(timeout)
        return for_store(conn, url, text, timeout=timeout)

    monkeypatch.setattr(embedding, "for_store", timed)
    start()
    assert given == [5.0]


def test_a_store_that_cannot_be_opened_counts_no_try(waits, judge, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    away = psycopg.conninfo.make_conninfo(waits["agent"], host="127.0.0.1", port=1)
    monkeypatch.setattr(custom_build, "_read_settings", lambda: (AGENT, away))
    start()
    assert judge.sent == [] and [tries for _, tries in waiting()] == [1]
    codes = [json.loads(record.getMessage())["code"] for record in caplog.records if record.name == failures.__name__]
    assert codes == ["db.unreachable", "events.write_failed"]


def test_a_store_that_is_down_is_asked_once_a_start_though_a_fact_and_a_digest_both_wait(waits, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    queue.add(queue.Waiting("Andrew takes his coffee without sugar.", "user_stated", None, AGENT, "s1", "explicit"))
    away = psycopg.conninfo.make_conninfo(waits["agent"], host="127.0.0.1", port=1)
    monkeypatch.setattr(custom_build, "_read_settings", lambda: (AGENT, away))
    start()
    codes = [json.loads(record.getMessage())["code"] for record in caplog.records if record.name == failures.__name__]
    assert codes == ["db.unreachable", "events.write_failed"] and [tries for _, tries in waiting()] == [1]


@pytest.mark.parametrize("context", ["subagent", "cron", "flush"])
def test_a_session_that_is_not_primary_retries_no_waiting_digest(waits, judge, context):
    start(context)
    assert judge.sent == [] and [tries for _, tries in waiting()] == [1]


# The transcript queued before the model is asked


def pending():
    """(the owner's lock file, the queued transcript) of each transcript a digest is being written of."""
    return [(owner, queued) for _, owner, queued in queue.pending()]


def test_the_transcript_is_queued_while_the_model_is_asked_and_gone_when_the_end_is_through(host, manager, monkeypatch):
    monkeypatch.setattr(fact_store, "clock", lambda conn: READ)
    seen = []
    write, store = digest.write, digest.store

    def asked(rows):
        seen.append(pending())
        return write(rows)

    def stored(*args, **kwargs):
        # Still there at the store: the row covers the whole of the work a stopped process would lose.
        seen.append(pending())
        return store(*args, **kwargs)

    monkeypatch.setattr(digest, "write", asked)
    monkeypatch.setattr(digest, "store", stored)
    manager.on_session_end(session())
    (((owner, queued),), at_the_store) = seen
    assert queued == queue.PendingDigest(session()[1:], None, AGENT, "s1", READ.isoformat(), 20, 0)
    assert at_the_store == [(owner, queued)] and pending() == []
    # The owner is a file this process holds a lock on: another descriptor is refused it.
    with (plugin_data_dir("custom_build") / owner).open("a") as other, pytest.raises(BlockingIOError):
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize("failure", ["the model fails", "the end crashes"])
def test_the_queued_transcript_is_taken_off_whatever_becomes_of_the_end(host, model, monkeypatch, failure):
    provider = custom_build.CustomBuildProvider()
    provider.initialize("s1")
    if failure == "the model fails":
        model.status = 500
        provider.on_session_end(session())
    else:
        monkeypatch.setattr(digest, "write", lambda rows: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            provider.on_session_end(session())
    assert pending() == []


def test_a_key_in_a_session_is_not_in_the_queues_file_while_its_transcript_waits_there(host, monkeypatch):
    held = []
    write = digest.write

    def asked(rows):
        file = pathlib.Path(os.environ["HERMES_HOME"]) / "plugin-data" / "custom_build" / "store_queue.db"
        held.append(b"".join(path.read_bytes() for path in file.parent.glob("store_queue.db*")))
        return write(rows)

    monkeypatch.setattr(digest, "write", asked)
    provider = custom_build.CustomBuildProvider()
    provider.initialize("s1")
    provider.on_session_end(session(said=f"Rotate the staging key {FAKE}, step {{number}}."))
    assert FAKE.encode() not in held[0] and b"Rotate the staging key" in held[0]


def test_a_session_with_no_text_queues_nothing(host, manager, monkeypatch):
    monkeypatch.setattr(queue, "add_pending", lambda queued: 1 / 0)
    manager.on_session_end([{"role": "assistant", "content": "", "tool_calls": [{"id": f"c{n}"}]} for n in range(20)])
    assert [result for result, _ in ends(host)] == ["empty"]


# A transcript whose process stopped, written at the next primary start


def left_by_a_stopped_process(owner="owner-of-a-stopped-process.lock", *, session_id="s1"):
    """A queued transcript of `session_id`, written at READ, under the lock file `owner`; its row."""
    rows = digest.transcript(session()).rows
    row = queue.add_pending(queue.PendingDigest(rows, None, AGENT, session_id, READ.isoformat(), 20, 0))
    with plugin_db("custom_build", "store_queue.db") as file:
        file.execute("update pending_digests set owner = ? where id = ?", (owner, row))
        file.commit()
    return row


def started(context="primary"):
    """Start a provider as Hermes does, and wait for the thread that writes what stopped processes left."""
    start(context)
    for thread in threading.enumerate():
        if thread.name == "custom-build-pending-digests":
            thread.join(30)
            assert not thread.is_alive()


@pytest.fixture
def another_process(host):
    """A process that holds the lock on its own owner file, as one that is writing a digest does."""
    path = plugin_data_dir("custom_build") / "owner-of-another-process.lock"
    holds = "import fcntl,sys,time; f=open(sys.argv[1],'a'); fcntl.flock(f, fcntl.LOCK_EX); print(1, flush=True); time.sleep(120)"
    process = subprocess.Popen([sys.executable, "-c", holds, str(path)], stdout=subprocess.PIPE)
    process.stdout.readline()
    yield process
    process.kill()
    process.wait()


def test_a_transcript_whose_process_still_runs_is_left_and_that_is_recorded(host, model, another_process):
    left_by_a_stopped_process("owner-of-another-process.lock")
    started()
    assert model.sent == [] and len(pending()) == 1 and rows(host) == []
    assert others(host) == [("digest.pending", "ok", None)]


def test_a_transcript_whose_process_was_killed_is_written_at_the_next_primary_start(host, model, another_process):
    left_by_a_stopped_process("owner-of-another-process.lock")
    another_process.kill()
    another_process.wait()
    started()
    # Its own session's digest, with the time it was written, not the time of this start.
    assert rows(host) == [(DIGEST, "digest", "digest", "assistant_inferred", None, "s1", None)]
    assert created(host) == [READ] and pending() == [] and others(host) == []
    ((result, detail),) = ends(host)
    detail.pop("seconds")
    assert result == "ok" and detail == {
        "messages": 20,
        "sent": 20,
        "bounded": 0,
        "chars": sum(len(row["content"]) for row in session()[1:]),
        "digest_chars": len(DIGEST),
    }


# A session's end in a process of its own, with the store and the workspace it is given: the transcript goes
# to the digest model the Hermes home routes to, and nothing else is reached before that call returns.
ENDS_A_SESSION = """
import json, os, sys
from agent.redact import register_redaction_patterns
from agent.runtime_cwd import set_session_cwd
import custom_build
from custom_build import judge
register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
custom_build._read_settings = lambda: (sys.argv[1], os.environ["ENDS_A_SESSION_STORE"])
custom_build._read_ollama_url = lambda: "http://127.0.0.1:1"
custom_build._read_judge = lambda: judge.At("http://127.0.0.1:1", "stand-in", "not-a-key")
set_session_cwd(sys.argv[2])
provider = custom_build.CustomBuildProvider()
provider.initialize("s1")
provider.on_session_end(json.loads(sys.argv[3]))
"""


def test_a_process_killed_while_its_sessions_end_asks_the_model_has_its_digest_written_at_the_next_start(
    host, model, tmp_path
):
    # Nothing is planted: a real process runs a real session's end, and is killed in the middle of it.
    model.answer = "slow"
    ending = subprocess.Popen(
        [sys.executable, "-c", ENDS_A_SESSION, AGENT, str(tmp_path / "plain"), json.dumps(session())],
        env={**os.environ, "ENDS_A_SESSION_STORE": host["agent"]},
        cwd=pathlib.Path(__file__).resolve().parent.parent,
    )
    deadline = time.monotonic() + 60
    while not model.sent and ending.poll() is None and time.monotonic() < deadline:
        time.sleep(0.02)
    ending.kill()
    ending.wait()
    assert len(model.sent) == 1 and len(pending()) == 1 and rows(host) == []
    # The stand-in is still answering the killed process's request, and takes one at a time.
    time.sleep(3)
    model.answer = "chat"
    started()
    assert rows(host) == [(DIGEST, "digest", "digest", "assistant_inferred", None, "s1", None)] and pending() == []


def test_a_transcript_whose_owners_file_is_gone_is_written(host, model):
    left_by_a_stopped_process()
    started()
    assert len(rows(host)) == 1 and pending() == []


def test_a_model_that_fails_again_is_recorded_once_and_the_transcript_leaves(host, model):
    left_by_a_stopped_process()
    model.status = 500
    started()
    started()
    assert [(code, result) for code, result, _ in others(host)] == [("digest.error", "failed")]
    assert pending() == [] and rows(host) == [] and len(model.sent) == 1


def test_a_crash_while_a_stopped_processs_digest_is_written_is_recorded_and_the_transcript_leaves(host, monkeypatch):
    left_by_a_stopped_process()
    monkeypatch.setattr(digest, "write", lambda rows: 1 / 0)
    printed = []
    monkeypatch.setattr(threading, "excepthook", printed.append)
    started()
    assert [code for code, _, _ in others(host)] == ["unhandled"] and pending() == []
    # Recorded, and not raised on the thread: Python would print its traceback, message and all, outside
    # Hermes's log and its redaction.
    assert printed == []


def test_two_starts_at_once_write_a_stopped_processs_digest_once(host, model):
    left_by_a_stopped_process()
    both = [threading.Thread(target=started) for _ in range(2)]
    for thread in both:
        thread.start()
    for thread in both:
        thread.join(60)
    assert len(model.sent) == 1 and len(rows(host)) == 1 and pending() == []


def test_a_providers_start_does_not_wait_for_the_digest_model(host, monkeypatch):
    left_by_a_stopped_process()
    asked, answer = threading.Event(), threading.Event()
    write = digest.write

    def slow(rows):
        asked.set()
        answer.wait(30)
        return write(rows)

    monkeypatch.setattr(digest, "write", slow)
    start()
    # The start is back while the model is still being asked.
    assert asked.wait(30) and rows(host) == []
    answer.set()
    started()
    assert len(rows(host)) == 1


def test_this_processs_own_transcript_is_left_without_asking_and_nothing_is_recorded(host, model):
    rows_sent = digest.transcript(session()).rows
    queue.add_pending(queue.PendingDigest(rows_sent, None, AGENT, "s1", READ.isoformat(), 20, 0))
    # No thread is started for it: this process is writing it.
    readers = {
        "read_settings": custom_build._read_settings,
        "read_ollama_url": custom_build._read_ollama_url,
        "read_judge": custom_build._read_judge,
    }
    assert digest.start_orphans(**readers) is None
    started()
    assert model.sent == [] and len(pending()) == 1 and others(host) == []


def test_this_processs_own_transcript_is_left_while_a_stopped_processs_is_written(host, model):
    rows_sent = digest.transcript(session()).rows
    queue.add_pending(queue.PendingDigest(rows_sent, None, AGENT, "s7", READ.isoformat(), 20, 0))
    left_by_a_stopped_process()
    started()
    # The stopped process's is written; this process's own stays, and is not recorded as left.
    assert [session_id for *_, session_id, _ in rows(host)] == ["s1"] and others(host) == []
    assert [queued.session_id for _, queued in pending()] == ["s7"]


@pytest.mark.parametrize("context", ["subagent", "cron", "flush"])
def test_a_session_that_is_not_primary_writes_no_stopped_processs_digest(host, model, context):
    left_by_a_stopped_process()
    started(context)
    assert model.sent == [] and len(pending()) == 1 and others(host) == []


def test_a_stopped_processs_digest_the_judge_is_down_for_waits_as_any_digest_does(host, judge):
    left_by_a_stopped_process()
    judge.answer = "error"
    started()
    ((kept, tries),) = waiting()
    assert kept == queue.WaitingDigest(DIGEST, None, AGENT, "s1", READ.isoformat()) and tries == 1
    assert pending() == [] and rows(host) == []


def test_a_stopped_processs_digest_is_embedded_with_five_seconds_for_each_request(host, monkeypatch):
    left_by_a_stopped_process()
    given = []
    for_store = embedding.for_store

    def timed(conn, url, text, *, timeout):
        given.append(timeout)
        return for_store(conn, url, text, timeout=timeout)

    monkeypatch.setattr(embedding, "for_store", timed)
    started()
    assert given == [5.0]


def test_the_code_of_a_transcript_left_for_its_process_is_in_the_catalog_and_is_not_a_failure():
    assert "digest.pending" in failures.CATALOG and "digest.pending" not in failures.SEVERITY


# Nothing of a session leaves the host with a key in it


def test_a_key_in_a_session_reaches_neither_a_model_the_ollama_the_store_nor_a_log(host, model, judge, ollama, caplog):
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    # The model repeats the key in what it writes, as one that copies from its transcript would.
    model.content = json.dumps({"summary": f"The staging key {FAKE} was rotated.", "open_items": []})
    # Handed to the provider itself: Hermes's memory manager redacts a session before it hands it over, and
    # the build redacts whatever it is given.
    provider = custom_build.CustomBuildProvider()
    provider.initialize("s1")
    provider.on_session_end(session(said=f"Rotate the staging key {FAKE}, step {{number}}."))
    for sent in (model.sent, judge.sent):
        assert FAKE not in json.dumps([body for _, body, _ in sent])
    assert FAKE not in json.dumps([body for _, body in ollama.sent])
    assert len(rows(host)) == 1 and FAKE not in json.dumps(rows(host)) and FAKE not in caplog.text


def test_the_code_of_a_sessions_end_is_in_the_catalog_and_is_not_a_failure():
    assert "digest.session" in failures.CATALOG and "digest.session" not in failures.SEVERITY
