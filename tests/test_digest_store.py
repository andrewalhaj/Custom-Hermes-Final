"""A session's digest on its way into the store: the judge's gate, then the store function's digest branch.

Each case goes through `digest.store` with a stand-in judge and a stand-in Ollama, against a throwaway
Postgres that the migrations have been applied to, as a machine's login. Needs TEST_DATABASE_URL and Hermes
importable.
"""

import contextvars
import datetime
import json
import threading
import time

import psycopg
import pytest
from agent.redact import register_redaction_patterns
from conftest import AGENT, judge_at, point
from test_store_fact import BUILD, FACT, NEAR, events, facts, older, replaced

import custom_build
from custom_build import digest, embedding, fact_store, store_queue, write_path
from custom_build import judge as judge_client

WRITTEN = "Staging was moved to Postgres 18, and the replica was left on 17.\n\nOpen items:\n- Move the replica."
LATER = "The replica was moved to Postgres 18 too.\n\nOpen items:\n- Drop the old cluster."
# Words of the digest's question, which the stand-in judge knows it by.
WORTH = "record of this session"
RACED = "another digest of the session was stored at the same time"
# Two times of writing, an hour apart.
EARLY = datetime.datetime(2026, 12, 1, 9, 0, tzinfo=datetime.UTC)
LATE = EARLY + datetime.timedelta(hours=1)
# Shaped like a Supabase key. A fake value, put together at run time so that no key-shaped literal sits in
# the repository for a secret scanner to flag.
FAKE = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"


@pytest.fixture
def host(db, tmp_path, monkeypatch):
    """The store, with the build's redaction patterns registered and a Hermes home of the test's own."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))
    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    return db


def keep(db, ollama, judge, text=WRITTEN, *, session_id="s1", project=None, machine_name=AGENT, written_at=None):
    """Put `text` through the gate and the store as the machine's login, as a session's end is to.

    Written now, by this machine's clock, unless `written_at` says when.
    """
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        return digest.store(
            conn,
            text,
            project=project,
            machine_name=machine_name,
            session_id=session_id,
            written_at=written_at or datetime.datetime.now(datetime.UTC),
            url=ollama.url,
            at=judge_at(judge),
            timeout=5.0,
        )


def rows(db):
    """(text, kind, origin, basis, session, turn) of each stored row, the oldest first."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute(
            "select body, kind, origin, basis, session_id, source_turn from memory.facts order by created_at"
        ).fetchall()


def dropped(db):
    """(result, reason, detail) of each `digest.dropped` event."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute(
            "select result, reason, detail from memory.events where code = 'digest.dropped' order by id"
        ).fetchall()


# What is stored


def test_a_kept_digest_is_stored_as_the_sessions_digest(host, ollama, judge):
    answer = keep(host, ollama, judge)
    assert set(answer) == {"stored"}
    # No turn: a digest is of a whole session.
    assert rows(host) == [(WRITTEN, "digest", "digest", "assistant_inferred", "s1", None)]
    assert events(host) == []


def test_the_start_of_a_long_digest_is_embedded_and_all_of_it_is_stored(host, ollama, judge):
    long_one = "Staging was moved. " * 400
    keep(host, ollama, judge, long_one)
    (embedded,) = [text for path, body in ollama.sent if path == "/api/embed" for text in body["input"]]
    assert embedded == long_one.strip()[: fact_store.EMBED_CHARS] and rows(host)[0][0] == long_one.strip()


def test_a_later_digest_of_the_session_replaces_the_earlier_one(host, ollama, judge):
    first = keep(host, ollama, judge)["stored"]
    other = keep(host, ollama, judge, "Another session's record.\n\nOpen items:\n- Nothing.", session_id="s2")
    second = keep(host, ollama, judge, LATER)
    assert second == {"stored": second["stored"], "superseded": first}
    # Its own session's digest alone: another session's stays current.
    assert replaced(host) == {first: second["stored"]} and other["stored"] not in replaced(host)


# The order of a session's digests


def created(db):
    """When each stored row says it was stored, the oldest first."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return [at for (at,) in owner.execute("select created_at from memory.facts order by created_at").fetchall()]


def test_the_clock_is_the_stores_and_not_this_machines(host):
    # A store that is gone gives no time, where this machine's own clock always would.
    conn = psycopg.connect(host["agent"], autocommit=True)
    conn.close()
    with pytest.raises(psycopg.OperationalError):
        fact_store.clock(conn)


def test_a_stored_digest_keeps_its_time_of_writing(host, ollama, judge):
    keep(host, ollama, judge, written_at=EARLY)
    assert created(host) == [EARLY]


def test_a_digest_written_later_replaces_the_sessions_current_one(host, ollama, judge):
    first = keep(host, ollama, judge, written_at=EARLY)["stored"]
    second = keep(host, ollama, judge, LATER, written_at=LATE)
    assert second == {"stored": second["stored"], "superseded": first} and created(host) == [EARLY, LATE]


def test_a_digest_written_earlier_than_the_sessions_current_one_is_dropped(host, ollama, judge):
    keep(host, ollama, judge, LATER, written_at=LATE)
    assert keep(host, ollama, judge, written_at=EARLY) == {"dropped": fact_store.DIGEST_LATER}
    assert dropped(host) == [("ok", fact_store.DIGEST_LATER, {})]
    # Nothing is written, and the later one is still the session's digest.
    assert [body for body, *_ in rows(host)] == [LATER] and replaced(host) == {}


def test_another_sessions_later_digest_does_not_stand_in_the_way(host, ollama, judge):
    keep(host, ollama, judge, LATER, session_id="s2", written_at=LATE)
    assert set(keep(host, ollama, judge, written_at=EARLY)) == {"stored"} and replaced(host) == {}


def test_a_later_digest_committed_after_the_check_is_not_marked_and_the_commit_is_refused(
    host, ollama, judge, monkeypatch
):
    keep(host, ollama, judge, LATER, written_at=LATE)
    # As if the later digest were committed just after this one looked for it.
    monkeypatch.setattr(fact_store, "_later_digest", lambda conn, session_id, written_at: False)
    assert keep(host, ollama, judge, written_at=EARLY) == {"dropped": RACED}
    assert [body for body, *_ in rows(host)] == [LATER] and replaced(host) == {}


def test_the_store_function_refuses_a_digest_with_no_time_of_writing_before_it_embeds_it(host, ollama, judge):
    untimed = store_queue.Waiting(WRITTEN, "assistant_inferred", None, AGENT, "s1", store_queue.DIGEST)
    with psycopg.connect(host["agent"], autocommit=True) as conn, pytest.raises(ValueError, match="written"):
        fact_store.attempt(conn, untimed, ollama.url, judge_at(judge))
    assert ollama.sent == [] and rows(host) == []


def test_a_digest_is_never_compared_with_a_fact(host, ollama, judge):
    # As close to a stored fact as a fact that would supersede it outright.
    older(host)
    ollama.vectors[WRITTEN] = point(NEAR)
    assert set(keep(host, ollama, judge)) == {"stored"} and replaced(host) == {}
    # The judge was asked the gate's one question, and nothing about a pair.
    assert [list(body["questions"]) for _, body, _ in judge.sent] == [["worth_keeping"]]


def test_a_text_a_current_row_already_holds_is_not_stored_again(host, ollama, judge):
    held = older(host, FACT)
    assert keep(host, ollama, judge, FACT) == {"stored": held}
    # Found before anything is written: the store's refusal of a second copy is not what answers.
    assert [body for body, *_ in facts(host)] == [FACT] and events(host) == []


def test_a_digest_is_stored_in_its_project_and_a_text_another_project_holds_does_not_answer_for_it(host, ollama, judge):
    elsewhere = older(host, WRITTEN, project="another-project")
    answer = keep(host, ollama, judge, project="a" * 64)
    assert answer["stored"] != elsewhere
    with psycopg.connect(host["owner"], autocommit=True) as owner:
        stored = owner.execute("select project from memory.facts where id = %s", (answer["stored"],)).fetchone()
    assert stored == ("a" * 64,)


def test_a_digest_with_no_session_is_refused_before_anything_is_sent(host, ollama, judge):
    with pytest.raises(ValueError, match="session"):
        keep(host, ollama, judge, session_id="")
    assert judge.sent == [] and ollama.sent == [] and rows(host) == []


def test_a_key_in_a_digest_reaches_neither_the_judge_the_ollama_nor_the_store(host, ollama, judge):
    keep(host, ollama, judge, f"The staging key {FAKE} was rotated.\n\nOpen items:\n- Tell the team.")
    assert FAKE not in json.dumps([body for _, body, _ in judge.sent])
    assert FAKE not in json.dumps([body for _, body in ollama.sent])
    assert FAKE not in json.dumps(rows(host)) and len(rows(host)) == 1


def test_the_store_function_refuses_a_digest_with_no_session_before_it_embeds_it(host, ollama, judge):
    # The store keeps one current digest to a session, and cannot for a digest that names none.
    digest_of_none = store_queue.Waiting(WRITTEN, "assistant_inferred", None, AGENT, "", store_queue.DIGEST)
    with psycopg.connect(host["agent"], autocommit=True) as conn, pytest.raises(ValueError, match="session"):
        fact_store.attempt(conn, digest_of_none, ollama.url, judge_at(judge), written_at=EARLY)
    assert ollama.sent == [] and rows(host) == []


# The gate


def test_the_judge_is_asked_the_digests_own_question_about_the_digest_alone(host, ollama, judge):
    keep(host, ollama, judge)
    ((_, body, _),) = judge.sent
    assert body["state"] == {"digest": WRITTEN}
    assert body["questions"]["worth_keeping"]["instructions"] == write_path.DIGEST_QUESTION["instructions"]


@pytest.mark.parametrize(("worth", "kept"), [(0.30, False), (0.31, True)], ids=["at the drop score", "under it"])
def test_a_digest_is_dropped_at_the_gates_drop_score(host, ollama, judge, worth, kept):
    judge.scores = {WORTH: worth}
    answer = keep(host, ollama, judge)
    assert ("stored" in answer) is kept and (len(rows(host)) == 1) is kept


def test_a_digest_the_judge_does_not_keep_is_recorded_as_dropped_and_is_not_a_failure(host, ollama, judge, caplog):
    judge.scores = {WORTH: 0.1}
    assert keep(host, ollama, judge) == {"dropped": "the judge did not keep it"}
    assert dropped(host) == [("ok", "the judge did not keep it", {"worth_keeping": 0.1})] and rows(host) == []
    # Nothing is embedded for a digest that is not stored, and its text is in no log line.
    assert ollama.sent == [] and "Staging was moved" not in caplog.text


@pytest.mark.parametrize(
    ("answer", "error"),
    [("error", judge_client.Failed), ("too big", judge_client.Refused), ("slow", judge_client.Timeout)],
)
def test_a_judge_that_fails_is_the_callers_to_handle_and_nothing_is_stored(
    host, ollama, judge, monkeypatch, answer, error
):
    # The stand-in's slow answer takes a second and a half, which the judge's own deadline would wait for.
    monkeypatch.setattr(judge_client, "DEADLINE", 0.2)
    judge.answer = answer
    with pytest.raises(error):
        keep(host, ollama, judge)
    assert rows(host) == [] and events(host) == [] and ollama.sent == []


# What the store function answers for


def test_an_ollama_that_cannot_embed_is_recorded_and_stores_nothing(host, ollama, judge):
    ollama.answer = "error"
    assert keep(host, ollama, judge) == {"error": "embed.unavailable"}
    assert events(host) == [(AGENT, "embed.unavailable", "failed", "s1")] and rows(host) == []


def test_a_store_that_holds_another_builds_vectors_refuses_the_digest(host, ollama, judge):
    with psycopg.connect(host["owner"], autocommit=True) as owner:
        owner.execute(
            "insert into memory.facts (body, basis, source, embedding, embedding_model)"
            " values ('An older fact.', 'user_stated', %s, %s, %s)",
            (AGENT, str([0.0] * embedding.DIMENSIONS), BUILD.replace("df5b", "0000")),
        )
    assert keep(host, ollama, judge) == {"error": "embed.model_mismatch"}
    assert [body for body, *_ in rows(host)] == ["An older fact."]


def test_a_digest_the_store_refuses_to_write_is_recorded_as_db_query(host, ollama, judge, caplog):
    # The store takes a row only under the login's own name, so a machine named otherwise is refused.
    assert keep(host, ollama, judge, machine_name="host-b") == {"error": "db.query"}
    assert rows(host) == [] and "Staging was moved" not in caplog.text


def test_a_store_that_goes_away_once_the_vector_is_made_is_recorded_as_db_unreachable(
    host, ollama, judge, monkeypatch, caplog
):
    for_store = embedding.for_store

    def then_gone(conn, url, text, *, timeout):
        made = for_store(conn, url, text, timeout=timeout)
        conn.close()
        return made

    monkeypatch.setattr(embedding, "for_store", then_gone)
    assert keep(host, ollama, judge) == {"error": "db.unreachable"}
    assert rows(host) == [] and '"code": "db.unreachable"' in caplog.text


# Two ends of one session at the same moment


OTHER = "The other end's record."
WAITING = "select pid from pg_stat_activity where usename = %s and wait_event_type = 'Lock'"


def another_end(owner):
    """Another end's digest of the session `s1`, written and not yet committed; its id."""
    return owner.execute(
        "insert into memory.facts (body, basis, source, session_id, kind, origin, embedding, embedding_model)"
        " values (%s, 'assistant_inferred', %s, 's1', 'digest', 'digest', %s, %s) returning id::text",
        (OTHER, AGENT, str(point({1: 1})), BUILD),
    ).fetchone()[0]


def until_this_end_waits(server):
    deadline = time.monotonic() + 10
    while not server.execute(WAITING, (AGENT,)).fetchall() and time.monotonic() < deadline:
        time.sleep(0.05)


def test_a_digest_another_end_of_the_session_stores_first_is_dropped(host, ollama, judge):
    # This end does not see the other's digest, which is not committed, so it inserts too. The store keeps a
    # session to one current digest and checks at commit: this end's commit waits for the other's, and is
    # refused once that one is in.
    answers = []
    here = contextvars.copy_context()
    with psycopg.connect(host["owner"]) as other, psycopg.connect(host["owner"], autocommit=True) as server:
        another_end(other)
        writing = threading.Thread(target=lambda: answers.append(here.run(keep, host, ollama, judge)), daemon=True)
        writing.start()
        until_this_end_waits(server)
        other.commit()
        writing.join(15)
    assert answers == [{"dropped": RACED}]
    # The event keeps which of the two the store answered with.
    assert dropped(host) == [("ok", RACED, {"sqlstate": "23P01"})]
    assert [body for body, *_ in rows(host)] == [OTHER]


def test_two_ends_that_replace_the_sessions_digest_at_once_leave_one_and_the_other_is_dropped(host, ollama, judge):
    # The session has a digest, and each end means to replace it. This end marks it and waits at its commit
    # for the other's digest; the other then waits for the mark this end holds. The store ends one of the
    # two as a deadlock: this end's, which waited first.
    first = keep(host, ollama, judge, "The session so far.\n\nOpen items:\n- Finish the move.")["stored"]
    answers = []
    here = contextvars.copy_context()
    with psycopg.connect(host["owner"]) as other, psycopg.connect(host["owner"], autocommit=True) as server:
        theirs = another_end(other)
        writing = threading.Thread(target=lambda: answers.append(here.run(keep, host, ollama, judge)), daemon=True)
        writing.start()
        until_this_end_waits(server)
        other.execute("update memory.facts set superseded_by = %s where id = %s", (theirs, first))
        other.commit()
        writing.join(15)
    assert answers == [{"dropped": RACED}]
    assert dropped(host) == [("ok", RACED, {"sqlstate": "40P01"})]
    assert replaced(host) == {first: theirs} and [body for body, *_ in rows(host)][-1] == OTHER


def test_a_fact_whose_write_is_ended_as_a_deadlock_is_not_recorded_as_a_dropped_digest(
    host, ollama, judge, monkeypatch
):
    # The handler is the digest's alone: for a fact the store's error is not expected, and is let through.
    def deadlocked(*args, **kwargs):
        raise psycopg.errors.DeadlockDetected("deadlock detected")

    monkeypatch.setattr(fact_store, "_write", deadlocked)
    fact = store_queue.Waiting(FACT, "user_stated", None, AGENT, "s1", store_queue.EXPLICIT)
    with psycopg.connect(host["agent"], autocommit=True) as conn, pytest.raises(psycopg.errors.DeadlockDetected):
        fact_store.attempt(conn, fact, ollama.url, judge_at(judge))
    assert dropped(host) == []
