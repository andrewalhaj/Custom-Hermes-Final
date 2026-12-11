"""The provider's `sync_turn`: a finished turn goes to extraction, and what the judge keeps is stored.

Each case starts where Hermes does. Its own memory manager, v0.23.1's, hands the turn to the provider on
its background worker, and the case waits for that worker. The extraction model, the judge and the Ollama
are each a stand-in server on this machine, the first reached through Hermes's real auxiliary client, and
the store is the throwaway Postgres of the store tests.
"""

import json
import logging
import os
import pathlib
import subprocess

import psycopg
import pytest
from agent.memory_manager import MemoryManager
from agent.redact import register_redaction_patterns
from agent.runtime_cwd import reset_session_cwd, set_session_cwd
from conftest import AGENT, judge_at, point
from test_extraction import Model, route
from test_store_fact import events, facts, older, replaced, written

import custom_build
from custom_build import embedding, extraction, fact_store, failures
from custom_build import store_queue as queue

SAID = "From now on use tabs, not spaces, in my Python files."
SHOWN = "$ psql -c 'select version()'\nPostgreSQL 17.2 on x86_64-pc-linux-gnu"
REPLY = "Understood: tabs it is, and staging is on the seventeenth major release."
TABS = "The user wants tabs, not spaces, in their Python files."
POSTGRES = "The user's staging database runs Postgres 17."
# Words the stand-in judge knows a question, or the part a question is about, by.
WORTH, IN_SAID, IN_SHOWN = "worth remembering", "use tabs", "PostgreSQL 17.2"
# Shaped like a Supabase key. A fake value, put together at run time so that no key-shaped literal sits in
# the repository for a secret scanner to flag.
FAKE = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"


def turn(said=SAID, shown=(SHOWN,), reply=REPLY, *, before=()):
    """The messages of a session as Hermes hands them over once a turn has ended.

    What came `before`, then the user's message, each tool result after the call that asked for it, and the
    reply.
    """
    rows = [*before, {"role": "user", "content": said}]
    for number, result in enumerate(shown):
        rows.append({"role": "assistant", "content": "", "tool_calls": [{"id": f"c{number}"}]})
        rows.append({"role": "tool", "name": "terminal", "tool_call_id": f"c{number}", "content": result})
    return [*rows, {"role": "assistant", "content": reply}]


@pytest.fixture
def model(tmp_path, monkeypatch):
    """The stand-in extraction model, which the profile's extraction task is routed to."""
    # A key or a proxy from the environment of whoever runs the tests must not come into a request, and
    # Hermes must find no provider of theirs to fall back on with a test's turn.
    for name in list(os.environ):
        if name.upper().endswith(("_API_KEY", "_TOKEN", "_PROXY")):
            monkeypatch.delenv(name)
    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    server = Model()
    route(tmp_path / "hermes-home", server)
    yield server
    server.close()


@pytest.fixture
def host(db, model, ollama, judge, tmp_path, monkeypatch):
    """What a turn passes through on a host, each of it stood in.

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
    judge.scores = {WORTH: 0.9, IN_SHOWN: 0.9}
    model.content = json.dumps([POSTGRES])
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


def sync(manager, messages=None, *, said=SAID, reply=REPLY, session_id="s1"):
    """Hand a finished turn to the provider as Hermes does, and wait for its background worker."""
    manager.sync_all(said, reply, session_id=session_id, messages=turn() if messages is None else messages)
    assert manager.flush_pending(timeout=30)


def turns(db):
    """(result, detail) of each event that sums up a turn's extraction."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute(
            "select result, detail from memory.events where code = 'extract.turn' order by id"
        ).fetchall()


def failed(db):
    """(code, result, reason) of every other event."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute(
            "select code, result, reason from memory.events where code <> 'extract.turn' order by id"
        ).fetchall()


def sent_to(server):
    return json.dumps([body for _, body, _ in server.sent])


# What is stored


def test_a_fact_a_tool_result_states_is_stored_as_extracted_and_observed(host, manager, model, judge):
    manager.on_turn_start(3, SAID)
    sync(manager)
    assert facts(host) == [(POSTGRES, "tool_observed", None, AGENT, "s1")]
    assert written(host) == [("extracted", 3)]
    assert failed(host) == []


def test_a_fact_the_users_message_states_is_stored_as_stated_and_the_tool_results_are_not_asked_about(
    host, manager, model, judge
):
    model.content = json.dumps([TABS])
    judge.scores = {WORTH: 0.9, IN_SAID: 0.9}
    sync(manager)
    assert [(body, basis) for body, basis, *_ in facts(host)] == [(TABS, "user_stated")]
    # The gate, then the message, which states it: the asking stops there.
    assert [body["state"].get("part") for _, body, _ in judge.sent] == [None, SAID]


def test_a_fact_with_a_character_the_store_cannot_take_is_stored_without_it(host, manager, model, judge):
    model.content = '["The user\\u0000 wants tabs, not spaces, in their Python files."]'
    judge.scores = {WORTH: 0.9, IN_SAID: 0.9}
    sync(manager)
    assert [body for body, *_ in facts(host)] == [TABS] and failed(host) == []


def test_each_fact_the_model_proposes_is_judged_and_stored_on_its_own(host, manager, model, judge):
    model.content = json.dumps([TABS, POSTGRES])
    judge.scores = {WORTH: 0.9, IN_SAID: 0.9, IN_SHOWN: 0.9}
    sync(manager)
    # Each is as supported as the first part that states it, and the message is asked about first.
    assert [(body, basis) for body, basis, *_ in facts(host)] == [(TABS, "user_stated"), (POSTGRES, "user_stated")]


def test_the_fact_is_stored_in_the_project_of_the_sessions_workspace(host, manager, tmp_path):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "remote.origin.url", "https://github.com/Team/Project.git"], check=True
    )
    token = set_session_cwd(str(repo))
    try:
        sync(manager)
    finally:
        reset_session_cwd(token)
    ((_, _, key, _, _),) = facts(host)
    assert key is not None and len(key) == 64


def test_the_fact_is_stored_under_the_session_hermes_names_with_the_turn(host, manager):
    sync(manager, session_id="s7")
    assert facts(host)[0][-1] == "s7"


def test_a_turn_hermes_names_no_session_with_is_stored_under_the_session_that_started(host):
    provider = primary()
    provider.sync_turn(SAID, REPLY, session_id="", messages=turn())
    assert facts(host)[0][-1] == "s1"


def test_a_kept_fact_is_given_thirty_seconds_for_its_embedding(host, manager, monkeypatch):
    waits = []
    real = embedding.for_store

    def timed(conn, url, text, *, timeout):
        waits.append(timeout)
        return real(conn, url, text, timeout=timeout)

    monkeypatch.setattr(embedding, "for_store", timed)
    sync(manager)
    assert waits == [30.0] and fact_store.EXTRACT_EMBED_SECONDS == 30.0


def test_an_extracted_fact_is_stored_beside_a_close_one_stored_on_purpose(host, manager, ollama):
    old = older(host, "The staging database runs Postgres 16.")
    ollama.vectors[POSTGRES] = point({0: 1, 1: 0.1})
    sync(manager)
    assert replaced(host) == {} and written(host) == [("explicit", None), ("extracted", None)] and old


# What the model is sent


def test_the_model_is_sent_the_message_and_this_turns_tool_results_and_never_a_reply(host, manager, model):
    earlier = turn("What did the old log say?", ("an OLD tool result",), "An EARLIER reply.")
    sync(manager, turn(before=earlier))
    ((_, body, _),) = model.sent
    assert json.loads(body["messages"][1]["content"]) == {"user": SAID, "tool_results": [SHOWN]}
    assert "OLD tool result" not in sent_to(model) and "EARLIER reply" not in sent_to(model)
    assert "seventeenth major release" not in sent_to(model)


def test_the_judge_is_never_sent_a_reply(host, manager, judge):
    sync(manager)
    assert judge.sent and "seventeenth major release" not in sent_to(judge)


def test_a_tool_result_given_as_parts_is_read_as_its_text(host, manager, model):
    rows = turn(shown=())
    rows.insert(1, {"role": "tool", "content": [{"type": "text", "text": SHOWN}, {"type": "image_url"}]})
    sync(manager, rows)
    assert json.loads(model.sent[0][1]["messages"][1]["content"])["tool_results"] == [SHOWN]


def test_a_turn_handed_over_without_its_messages_sends_the_message_alone(host, model):
    model.content = json.dumps([TABS])
    primary().sync_turn(SAID, REPLY, session_id="s1")
    assert json.loads(model.sent[0][1]["messages"][1]["content"]) == {"user": SAID, "tool_results": []}


def test_a_turn_with_no_tool_result_sends_the_message_alone(host, manager, model):
    sync(manager, turn(shown=()))
    assert json.loads(model.sent[0][1]["messages"][1]["content"]) == {"user": SAID, "tool_results": []}


# What is not stored


def test_a_fact_the_gate_drops_is_not_stored_and_no_part_is_asked_about(host, manager, judge):
    judge.scores = {WORTH: 0.3, IN_SHOWN: 0.9}
    sync(manager)
    assert facts(host) == [] and len(judge.sent) == 1 and failed(host) == []
    ((result, detail),) = turns(host)
    assert result == "ok" and (detail["proposed"], detail["dropped"], detail["stored"]) == (1, 1, 0)


def test_a_fact_no_part_of_its_turn_states_is_not_stored(host, manager, judge):
    judge.scores = {WORTH: 0.9, IN_SHOWN: 0.74}
    sync(manager)
    assert facts(host) == [] and failed(host) == []
    assert (turns(host)[0][1]["unsupported"], turns(host)[0][1]["stored"]) == (1, 0)


def test_a_fact_a_current_fact_already_holds_is_counted_and_not_stored_again(host, manager):
    sync(manager)
    sync(manager)
    assert len(facts(host)) == 1
    assert [(detail["stored"], detail["held"]) for _, detail in turns(host)] == [(1, 0), (0, 1)]


def test_a_model_that_proposes_nothing_is_an_empty_turn_and_the_judge_is_not_asked(host, manager, model, judge):
    model.content = "[]"
    sync(manager)
    assert facts(host) == [] and judge.sent == [] and failed(host) == []
    ((result, detail),) = turns(host)
    assert result == "empty" and detail["proposed"] == 0


@pytest.mark.parametrize(("status", "code"), [(500, "extract.error"), (401, "extract.refused")])
def test_a_model_that_fails_is_recorded_under_its_code_and_nothing_is_judged_or_stored(
    host, manager, model, judge, status, code
):
    model.status = status
    sync(manager)
    assert facts(host) == [] and judge.sent == [] and turns(host) == []
    ((recorded, result, reason),) = failed(host)
    assert (recorded, result) == (code, "failed") and "tabs" not in (reason or "")


@pytest.mark.parametrize(("answer", "code"), [("error", "judge.error"), ("slow", "judge.timeout")])
def test_a_turn_the_judge_cannot_decide_on_waits_with_its_undecided_facts_and_is_not_asked_about_further(
    host, manager, model, judge, monkeypatch, answer, code
):
    from custom_build import judge as client

    monkeypatch.setattr(client, "DEADLINE", 0.3)
    model.content = json.dumps([POSTGRES, TABS])
    judge.answer = answer
    manager.on_turn_start(3, SAID)
    sync(manager)
    # Never stored unchecked: the turn waits, in a table of its own, with the facts not yet decided on.
    assert facts(host) == [] and queue.waiting() == [] and len(judge.sent) == 1
    assert waiting_turns() == [(waiting_turn(facts=[POSTGRES, TABS]), 1)]
    assert failed(host) == [
        (code, "failed", None),
        ("store.gate_error", "failed", f"{code}; the turn's undecided facts are queued for retry"),
    ]
    detail = turns(host)[0][1]
    assert (detail["undecided"], detail["queued"]) == (2, 2)


def test_a_fact_the_judge_refuses_to_read_is_dropped_and_the_next_one_is_still_asked_about(host, manager, model, judge):
    model.content = json.dumps([POSTGRES, TABS])
    judge.answer = "too big"
    sync(manager)
    # A refusal is the request's own: the judge is up, so the next fact is put to it too.
    assert facts(host) == [] and len(judge.sent) == 2
    assert [code for code, *_ in failed(host)] == ["judge.error", "store.gate_error"] * 2
    assert (turns(host)[0][1]["undecided"], turns(host)[0][1]["queued"]) == (2, 0)
    assert queue.waiting_turns() == []


def test_a_kept_fact_the_store_function_cannot_store_is_recorded_by_it_and_counted(host, manager, ollama):
    ollama.answer = "error"
    sync(manager)
    assert facts(host) == [] and [code for code, *_ in failed(host)] == ["embed.unavailable"]
    assert turns(host)[0][1]["failed"] == 1


def test_a_kept_fact_the_judge_cannot_compare_with_a_stored_one_waits_in_the_queue_with_its_turn(
    host, manager, ollama, monkeypatch
):
    from custom_build import judge as client

    def down(*args, **kwargs):
        raise client.Timeout("no answer")

    # An extracted fact close enough to the new one that the store function asks the judge about the pair,
    # which the stand-in judge cannot fail on alone: it answers the gate and the support check first.
    older(host, "The staging database runs Postgres 16.", origin="extracted")
    ollama.vectors[POSTGRES] = point({0: 1, 1: 0.6})
    monkeypatch.setattr(client, "supersede", down)
    manager.on_turn_start(3, SAID)
    sync(manager)
    assert [body for body, *_ in facts(host)] == ["The staging database runs Postgres 16."]
    ((_, kept, _),) = queue.waiting()
    assert (kept.body, kept.basis, kept.origin, kept.source_turn) == (POSTGRES, "tool_observed", "extracted", 3)
    assert failed(host) == [
        ("judge.timeout", "failed", None),
        ("store.gate_error", "failed", "judge.timeout; the fact is queued for retry"),
    ]
    assert (turns(host)[0][1]["undecided"], turns(host)[0][1]["stored"]) == (1, 0)


def test_a_turn_is_sent_nowhere_when_the_store_cannot_be_opened(host, model, judge, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    provider = primary()
    away = psycopg.conninfo.make_conninfo(host["agent"], host="127.0.0.1", port=1)
    monkeypatch.setattr(custom_build, "_read_settings", lambda: (AGENT, away))
    provider.sync_turn(SAID, REPLY, session_id="s1", messages=turn())
    assert model.sent == [] and judge.sent == []
    codes = [json.loads(record.getMessage())["code"] for record in caplog.records if record.name == failures.__name__]
    assert codes == ["db.unreachable", "events.write_failed"]


# Which sessions


@pytest.mark.parametrize("context", ["subagent", "cron", "flush"])
def test_a_session_that_is_not_primary_extracts_nothing(host, model, context):
    provider = custom_build.CustomBuildProvider()
    provider.initialize("s1", agent_context=context)
    provider.sync_turn(SAID, REPLY, session_id="s1", messages=turn())
    assert model.sent == [] and facts(host) == [] and events(host) == []


# The turn a fact came from


def primary():
    """A provider started in a primary session, called as Hermes's worker calls it, without the wait."""
    provider = custom_build.CustomBuildProvider()
    provider.initialize("s1")
    return provider


def test_a_turn_extracted_after_the_next_has_started_still_gets_its_own_number(host):
    provider = primary()
    provider.on_turn_start(3, SAID)
    provider.on_turn_start(4, "And what about the log?")
    provider.sync_turn(SAID, REPLY, session_id="s1", messages=turn())
    assert written(host) == [("extracted", 3)]


def test_a_turn_whose_message_the_provider_did_not_see_start_is_stored_with_no_turn(host):
    provider = primary()
    provider.on_turn_start(3, "Another message altogether.")
    provider.sync_turn(SAID, REPLY, session_id="s1", messages=turn())
    assert written(host) == [("extracted", None)]


def test_the_same_message_twice_gives_each_turn_its_own_number(host, model):
    provider = primary()
    provider.on_turn_start(3, SAID)
    provider.on_turn_start(4, SAID)
    provider.sync_turn(SAID, REPLY, session_id="s1", messages=turn())
    model.content = json.dumps([TABS])
    provider.sync_turn(SAID, REPLY, session_id="s1", messages=turn(shown=(SHOWN + " and use tabs",)))
    assert written(host) == [("extracted", 3), ("extracted", 4)]


def test_a_turn_that_was_never_extracted_does_not_give_its_number_to_a_later_one(host):
    provider = primary()
    provider.on_turn_start(3, SAID)
    provider.on_turn_start(4, "And what about the log?")
    provider.sync_turn("And what about the log?", REPLY, session_id="s1", messages=turn("And what about the log?"))
    # Turn 3 was interrupted, and Hermes hands an interrupted turn to no provider: its number is let go.
    provider.sync_turn(SAID, REPLY, session_id="s1", messages=turn())
    assert [number for _, number in written(host)] == [4]


def test_a_turn_handed_over_after_sixteen_later_ones_started_gets_no_turn(host):
    provider = primary()
    provider.on_turn_start(1, SAID)
    for number in range(2, 18):
        provider.on_turn_start(number, f"Message {number}.")
    provider.sync_turn(SAID, REPLY, session_id="s1", messages=turn())
    assert written(host) == [("extracted", None)]


def test_a_reset_lets_go_of_the_turns_that_started_before_it(host):
    provider = primary()
    provider.on_turn_start(3, SAID)
    provider.on_session_switch("s2", parent_session_id="s1", reset=True)
    provider.sync_turn(SAID, REPLY, session_id="s2", messages=turn())
    assert written(host) == [("extracted", None)]


# The turn that waits for the judge


def waiting_turn(**changes):
    """A turn as it waits once the judge was down for it: the turn the cases above hand over."""
    kept = {
        "message": SAID,
        "tool_results": [SHOWN],
        "facts": [POSTGRES],
        "project": None,
        "machine_name": AGENT,
        "session_id": "s1",
        "source_turn": 3,
    }
    return queue.WaitingTurn(**{**kept, **changes})


# A turn with no key in it, by the part of a waiting turn each text becomes.
PLAIN = {"message": SAID, "tool_results": SHOWN, "facts": POSTGRES}


def waiting_turns():
    """Each waiting turn without the time it was queued, and its tries."""
    return [(turn._replace(queued_at=None), tries) for _, turn, tries in queue.waiting_turns()]


def details(db):
    """The detail of every event that is not a turn's summary."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        rows = owner.execute("select detail from memory.events where code <> 'extract.turn' order by id").fetchall()
    return [detail for (detail,) in rows]


def test_a_waiting_turns_fact_is_stored_at_the_next_primary_start_with_its_basis_session_and_turn(host):
    queue.add_turn(waiting_turn())
    primary()
    assert facts(host) == [(POSTGRES, "tool_observed", None, AGENT, "s1")]
    assert written(host) == [("extracted", 3)] and queue.waiting_turns() == []
    # A retry that got an answer is a degraded outcome, with the tries it took, and no summary of a turn.
    assert failed(host) == [("store.gate_error", "degraded", "resolved on retry")]
    assert details(host) == [{"attempts": 2}] and turns(host) == []


def test_a_retried_fact_keeps_the_five_seconds_for_its_embedding_and_the_time_its_turn_was_queued(host, monkeypatch):
    waits, kept = [], []
    embed, attempt = embedding.for_store, fact_store.attempt

    def timed(conn, url, text, *, timeout):
        waits.append(timeout)
        return embed(conn, url, text, timeout=timeout)

    def seen(conn, fact, *args, **kwargs):
        kept.append(fact)
        return attempt(conn, fact, *args, **kwargs)

    monkeypatch.setattr(embedding, "for_store", timed)
    monkeypatch.setattr(fact_store, "attempt", seen)
    queue.add_turn(waiting_turn())
    ((_, queued, _),) = queue.waiting_turns()
    primary()
    assert waits == [embedding.EMBED_SECONDS] == [5.0]
    # The time it was queued keeps it from replacing a fact stored since, as for any fact that waited.
    assert [(fact.origin, fact.queued_at) for fact in kept] == [("extracted", queued.queued_at)]


def test_a_waiting_fact_its_turn_does_not_state_is_not_stored_and_leaves_the_queue(host, judge):
    judge.scores = {WORTH: 0.9, IN_SHOWN: 0.2}
    queue.add_turn(waiting_turn())
    primary()
    assert facts(host) == [] and queue.waiting_turns() == []
    assert failed(host) == [("store.gate_error", "degraded", "resolved on retry")]


def test_a_waiting_fact_a_current_fact_already_holds_leaves_the_queue_and_the_judge_is_not_asked(host, judge):
    older(host, POSTGRES, origin="extracted")
    queue.add_turn(waiting_turn())
    primary()
    assert judge.sent == [] and queue.waiting_turns() == [] and len(facts(host)) == 1
    assert failed(host) == [("store.gate_error", "degraded", "resolved on retry")]


@pytest.mark.parametrize(("answer", "code"), [("error", "judge.error"), ("slow", "judge.timeout")])
def test_a_judge_that_is_still_down_leaves_the_turn_waiting_and_ends_the_pass(host, judge, monkeypatch, answer, code):
    from custom_build import judge as client

    monkeypatch.setattr(client, "DEADLINE", 0.3)
    judge.answer = answer
    queue.add_turn(waiting_turn())
    queue.add_turn(waiting_turn(session_id="s2"))
    primary()
    # Asked once a start: the second turn is not put to a judge that just failed, and has no try counted.
    assert len(judge.sent) == 1 and facts(host) == []
    assert waiting_turns() == [(waiting_turn(session_id="s2"), 1), (waiting_turn(), 2)]
    assert failed(host) == [
        (code, "failed", None),
        ("store.gate_error", "failed", f"{code}; the turn's undecided facts are queued for retry"),
    ]


def test_a_waiting_fact_the_judge_refuses_to_read_is_dropped_and_the_next_one_is_asked_about(host, judge):
    judge.answer = "too big"
    queue.add_turn(waiting_turn(facts=[POSTGRES, TABS]))
    primary()
    assert len(judge.sent) == 2 and queue.waiting_turns() == [] and facts(host) == []
    assert [code for code, *_ in failed(host)] == ["judge.error", "store.gate_error"] * 2


def down_from_the_second_fact(monkeypatch):
    """Have the judge answer for the first fact it is asked about and time out from the second on.

    The stand-in server cannot do that: it answers every request alike. Returns the facts asked about.
    """
    from custom_build import judge as client

    keep, asked = client.keep, []

    def flaky(*args, **kwargs):
        asked.append(args[0])
        if len(asked) > 1:
            raise client.Timeout("no answer")
        return keep(*args, **kwargs)

    monkeypatch.setattr(client, "keep", flaky)
    return asked


def test_a_turn_the_judge_fails_on_after_its_first_fact_waits_with_the_rest_only(host, manager, model, monkeypatch):
    asked = down_from_the_second_fact(monkeypatch)
    model.content = json.dumps([POSTGRES, TABS, "The user's laptop runs macOS."])
    manager.on_turn_start(3, SAID)
    sync(manager)
    # The first fact was decided and stored. The second and the third wait, the third never asked about.
    assert [body for body, *_ in facts(host)] == [POSTGRES] and asked == [POSTGRES, TABS]
    assert waiting_turns() == [(waiting_turn(facts=[TABS, "The user's laptop runs macOS."]), 1)]
    detail = turns(host)[0][1]
    assert (detail["stored"], detail["undecided"], detail["queued"]) == (1, 2, 2)


def test_a_turn_the_judge_fails_on_part_way_keeps_only_the_facts_still_undecided(host, monkeypatch):
    asked = down_from_the_second_fact(monkeypatch)
    queue.add_turn(waiting_turn(facts=[POSTGRES, TABS]))
    primary()
    assert [body for body, *_ in facts(host)] == [POSTGRES] and asked == [POSTGRES, TABS]
    assert waiting_turns() == [(waiting_turn(facts=[TABS]), 2)]


def test_a_kept_waiting_fact_the_store_cannot_take_stays_and_ends_the_pass(host, ollama):
    ollama.answer = "error"
    queue.add_turn(waiting_turn(facts=[POSTGRES, TABS]))
    primary()
    assert facts(host) == [] and waiting_turns() == [(waiting_turn(facts=[POSTGRES, TABS]), 2)]
    assert [code for code, *_ in failed(host)] == ["embed.unavailable"]


def test_a_waiting_fact_the_judge_cannot_compare_with_a_stored_one_waits_on_its_own_and_ends_the_pass(
    host, judge, ollama, monkeypatch
):
    from custom_build import judge as client

    def down(*args, **kwargs):
        raise client.Timeout("no answer")

    # The judge answers the gate and the support check, then fails on whether the fact replaces a close one.
    older(host, "The staging database runs Postgres 16.", origin="extracted")
    ollama.vectors[POSTGRES] = point({0: 1, 1: 0.6})
    monkeypatch.setattr(client, "supersede", down)
    queue.add_turn(waiting_turn(facts=[POSTGRES, TABS]))
    ((_, queued, _),) = queue.waiting_turns()
    primary()
    # It waits among the single facts with the time its turn was queued, so that it replaces nothing
    # stored since then, and it is not recorded as resolved.
    ((_, kept, _),) = queue.waiting()
    assert (kept.body, kept.origin, kept.source_turn) == (POSTGRES, "extracted", 3)
    assert kept.queued_at == queued.queued_at
    # The judge is down: the fact after it is not asked about, and stays with its turn.
    assert len(judge.sent) == 3 and waiting_turns() == [(waiting_turn(facts=[TABS]), 2)]
    assert failed(host) == [
        ("judge.timeout", "failed", None),
        ("store.gate_error", "failed", "judge.timeout; the fact is queued for retry"),
    ]


def test_a_turn_whose_last_fact_must_wait_on_its_own_leaves_the_queue(host, ollama, monkeypatch):
    from custom_build import judge as client

    def down(*args, **kwargs):
        raise client.Timeout("no answer")

    older(host, "The staging database runs Postgres 16.", origin="extracted")
    ollama.vectors[POSTGRES] = point({0: 1, 1: 0.6})
    monkeypatch.setattr(client, "supersede", down)
    queue.add_turn(waiting_turn())
    primary()
    assert [fact.body for _, fact, _ in queue.waiting()] == [POSTGRES] and queue.waiting_turns() == []


def test_a_store_that_cannot_be_opened_leaves_the_waiting_turns_as_they_were(host, judge, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    queue.add_turn(waiting_turn())
    away = psycopg.conninfo.make_conninfo(host["agent"], host="127.0.0.1", port=1)
    monkeypatch.setattr(custom_build, "_read_settings", lambda: (AGENT, away))
    primary()
    # No try is counted: the turn was not put to the judge.
    assert judge.sent == [] and waiting_turns() == [(waiting_turn(), 1)]
    codes = [json.loads(record.getMessage())["code"] for record in caplog.records if record.name == failures.__name__]
    assert codes == ["db.unreachable", "events.write_failed"]


def test_a_store_that_is_down_is_asked_once_a_start_though_a_fact_and_a_turn_both_wait(host, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    queue.add(queue.Waiting("Andrew takes his coffee without sugar.", "user_stated", None, AGENT, "s1", "explicit"))
    queue.add_turn(waiting_turn())
    away = psycopg.conninfo.make_conninfo(host["agent"], host="127.0.0.1", port=1)
    monkeypatch.setattr(custom_build, "_read_settings", lambda: (AGENT, away))
    primary()
    # The facts that wait are tried first. Their pass did not run to its end, so the turns are left.
    codes = [json.loads(record.getMessage())["code"] for record in caplog.records if record.name == failures.__name__]
    assert codes == ["db.unreachable", "events.write_failed"] and waiting_turns() == [(waiting_turn(), 1)]


def test_a_fact_that_keeps_failing_for_its_own_reason_does_not_keep_the_turns_from_being_retried(host, ollama):
    # Queued under a name the store's login does not have: the store refuses its row at every start, and
    # it stays in the queue. The store, the judge and the Ollama are all up.
    stuck = queue.Waiting(
        "Andrew takes his coffee without sugar.", "user_stated", None, "another-host", "s1", "explicit"
    )
    ollama.vectors[POSTGRES] = point({1: 1})
    queue.add(stuck)
    queue.add_turn(waiting_turn())
    primary()
    assert [body for body, *_ in facts(host)] == [POSTGRES] and queue.waiting_turns() == []
    assert [(fact.body, tries) for _, fact, tries in queue.waiting()] == [(stuck.body, 2)]


def test_a_start_that_stores_the_fact_that_waits_goes_on_to_the_turns(host, ollama):
    coffee = "Andrew takes his coffee without sugar."
    ollama.vectors[POSTGRES] = point({1: 1})
    queue.add(queue.Waiting(coffee, "user_stated", None, AGENT, "s1", "explicit"))
    queue.add_turn(waiting_turn())
    primary()
    assert sorted(body for body, *_ in facts(host)) == sorted([coffee, POSTGRES])
    assert queue.waiting() == [] and queue.waiting_turns() == []


def test_a_fact_proposed_while_the_judge_is_down_is_stored_at_a_later_start_with_the_judge_up(host, manager, judge):
    judge.answer = "error"
    manager.on_turn_start(3, SAID)
    sync(manager)
    assert facts(host) == [] and len(queue.waiting_turns()) == 1
    judge.answer = "scores"
    primary()
    assert facts(host) == [(POSTGRES, "tool_observed", None, AGENT, "s1")]
    assert written(host) == [("extracted", 3)] and queue.waiting_turns() == []


def test_no_waiting_turn_reads_no_setting_and_opens_nothing(model, judge):
    def unread():
        raise AssertionError("an empty queue needs no setting")

    extraction.retry_turns(read_settings=unread, read_ollama_url=unread, read_judge=unread)
    assert model.sent == [] and judge.sent == []


def test_a_waiting_turn_whose_retry_crashes_has_its_try_counted(host, monkeypatch):
    def crash(*args, **kwargs):
        raise RuntimeError("the store function broke")

    monkeypatch.setattr(fact_store, "attempt", crash)
    queue.add_turn(waiting_turn())
    with pytest.raises(RuntimeError):
        primary()
    assert waiting_turns() == [(waiting_turn(), 2)]


@pytest.mark.parametrize("context", ["subagent", "cron", "flush"])
def test_a_session_that_is_not_primary_retries_no_waiting_turn(host, judge, context):
    queue.add_turn(waiting_turn())
    custom_build.CustomBuildProvider().initialize("s1", agent_context=context)
    assert judge.sent == [] and waiting_turns() == [(waiting_turn(), 1)]


@pytest.mark.parametrize("where", ["message", "tool_results", "facts"])
def test_a_key_in_a_turn_that_waits_is_not_in_the_queues_file(host, model, judge, where):
    judge.answer = "error"
    keyed = f"The staging key is {FAKE} and it runs PostgreSQL 17.2."
    said, shown, proposed = (keyed if part == where else plain for part, plain in PLAIN.items())
    model.content = json.dumps([proposed])
    # Handed to the provider itself: Hermes's memory manager redacts a turn before it hands it over, and
    # the build's own redaction is what is held here.
    primary().sync_turn(said, REPLY, session_id="s1", messages=turn(said, (shown,)))
    file = pathlib.Path(os.environ["HERMES_HOME"]) / "plugin-data" / "custom_build" / "store_queue.db"
    ((waiting, _),) = waiting_turns()
    kept, written_to = json.dumps(waiting._asdict()), file.read_bytes()
    assert FAKE.encode() not in written_to and b"PostgreSQL 17.2" in written_to
    assert FAKE not in kept and "PostgreSQL 17.2" in kept


# What is recorded, and what leaves the host


def test_a_turn_records_its_counts_and_sizes_and_none_of_its_text(host, manager, judge, caplog):
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    manager.on_turn_start(3, SAID)
    sync(manager)
    ((result, detail),) = turns(host)
    assert result == "ok"
    seconds = detail.pop("seconds")
    assert isinstance(seconds, (int, float)) and seconds >= 0
    assert detail == {
        "chars": len(SAID) + len(SHOWN),
        "results": 1,
        "proposed": 1,
        "stored": 1,
        "held": 0,
        "dropped": 0,
        "unsupported": 0,
        "undecided": 0,
        "queued": 0,
        "failed": 0,
        "judge_requests": 3,
    }
    with psycopg.connect(host["owner"], autocommit=True) as owner:
        row = owner.execute("select source, session_id, turn, reason from memory.events").fetchone()
    assert row == (AGENT, "s1", 3, None)
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert "extract.turn" in logged and "tabs" not in logged and "PostgreSQL" not in logged


def test_a_key_in_the_turn_or_in_a_proposed_fact_reaches_no_service_and_no_row(host, manager, model, judge, ollama):
    model.content = json.dumps([f"The user's staging key is {FAKE} and it runs PostgreSQL 17.2."])
    said, shown = f"Use {FAKE} on staging.", f"SUPABASE_KEY={FAKE}\n{SHOWN}"
    sync(manager, turn(said, (shown,)), said=said)
    stored = json.dumps(facts(host)) + json.dumps([str(event) for event in events(host)])
    everywhere = sent_to(model) + sent_to(judge) + json.dumps([body for _, body in ollama.sent]) + stored
    assert FAKE not in everywhere
    # The fact is stored, with the key masked.
    assert len(facts(host)) == 1 and "PostgreSQL 17.2" in facts(host)[0][0]
