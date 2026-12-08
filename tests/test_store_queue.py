"""The queue a fact waits in when the judge could not decide on it.

It is a file of the plugin's own, under the Hermes home of the machine. Each test has a Hermes home of its
own.
"""

import datetime
import json

import pytest

from custom_build import store_queue as queue

FACT = queue.Waiting(
    body="The staging database runs Postgres 17.",
    basis="tool_observed",
    project=None,
    machine_name="host-a",
    session_id="s1",
    origin="explicit",
)
OTHER = FACT._replace(body="Andrew takes his coffee without sugar.", project="a" * 64, session_id=None)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def waits():
    """Each waiting fact without the time it was queued, and its tries."""
    return [(fact._replace(queued_at=None), tries) for _, fact, tries in queue.waiting()]


def test_a_queue_nothing_was_added_to_holds_nothing():
    assert queue.waiting() == []


def test_a_fact_waits_as_it_was_added_with_one_try_counted():
    queue.add(FACT)
    ((row, _, _),) = queue.waiting()
    assert waits() == [(FACT, 1)] and isinstance(row, int)


def test_a_fact_waits_with_the_time_it_was_queued():
    before = datetime.datetime.now(datetime.UTC)
    queue.add(FACT)
    ((_, fact, _),) = queue.waiting()
    assert before <= datetime.datetime.fromisoformat(fact.queued_at) <= datetime.datetime.now(datetime.UTC)


def test_a_fact_that_waited_before_keeps_the_time_it_was_first_queued():
    first = "2026-12-01T09:00:00+00:00"
    queue.add(FACT._replace(queued_at=first))
    assert queue.waiting()[0][1].queued_at == first


def test_a_fact_queued_before_the_queue_kept_a_time_waits_with_none():
    with queue._open() as db, db:
        db.execute("insert into queued (fact, attempts) values (?, 1)", (json.dumps(FACT._asdict()),))
    assert queue.waiting()[0][1].queued_at is None


def test_a_fact_waits_with_the_turn_it_came_from():
    queue.add(FACT._replace(source_turn=7))
    assert queue.waiting()[0][1].source_turn == 7


def test_a_fact_queued_before_the_queue_kept_a_turn_waits_with_none():
    row = {name: value for name, value in FACT._asdict().items() if name != "source_turn"}
    with queue._open() as db, db:
        db.execute("insert into queued (fact, attempts) values (?, 1)", (json.dumps(row),))
    assert queue.waiting()[0][1].source_turn is None


def test_a_fact_waits_with_who_wrote_it():
    queue.add(FACT._replace(origin="extracted"))
    assert queue.waiting()[0][1].origin == "extracted"


def test_a_fact_queued_before_the_queue_kept_an_origin_waits_as_one_stored_on_purpose():
    # Only the tool and the mirror of built-in memory queued a fact then, and both store on purpose.
    row = {name: value for name, value in FACT._asdict().items() if name != "origin"}
    with queue._open() as db, db:
        db.execute("insert into queued (fact, attempts) values (?, 1)", (json.dumps(row),))
    assert queue.waiting()[0][1].origin == "explicit"


def test_a_fact_cannot_be_made_without_saying_who_wrote_it():
    # Left out, it would have to default to something, and the store trusts a fact stored on purpose most.
    with pytest.raises(TypeError, match="origin"):
        queue.Waiting("The staging database runs Postgres 17.", "tool_observed", None, "host-a", "s1")


def test_facts_wait_in_the_order_they_were_added():
    queue.add(FACT)
    queue.add(OTHER)
    assert waits() == [(FACT, 1), (OTHER, 1)]


def test_the_queue_is_a_file_of_the_plugins_own_under_the_hermes_home(home):
    queue.add(FACT)
    assert (home / "plugin-data" / "custom_build" / "store_queue.db").is_file()


def test_another_hermes_home_has_a_queue_of_its_own(tmp_path, monkeypatch):
    queue.add(FACT)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "another"))
    assert queue.waiting() == []


def test_a_fact_that_is_done_leaves_the_queue_and_the_others_stay():
    queue.add(FACT)
    queue.add(OTHER)
    ((first, _, _), _) = queue.waiting()
    queue.done(first)
    assert waits() == [(OTHER, 1)]


def test_a_fact_tried_again_has_one_more_try_counted():
    queue.add(FACT)
    ((row, _, _),) = queue.waiting()
    queue.again(row)
    assert waits() == [(FACT, 2)]


def test_the_facts_tried_least_wait_first_and_then_the_oldest():
    third = FACT._replace(body="The office is closed on Fridays.")
    for fact in (FACT, OTHER, third):
        queue.add(fact)
    ((row, _, _), _, _) = queue.waiting()
    queue.again(row)
    assert waits() == [(OTHER, 1), (third, 1), (FACT, 2)]


# A turn that waits: its message, its tool results and the facts of it the judge has not decided on.


def waiting_turn(**changes):
    kept = {
        "message": "From now on use tabs.",
        "tool_results": ["PostgreSQL 17.2"],
        "facts": [FACT.body, OTHER.body],
        "project": None,
        "machine_name": "host-a",
        "session_id": "s1",
        "source_turn": 7,
    }
    return queue.WaitingTurn(**{**kept, **changes})


def turns():
    """Each waiting turn without the time it was queued, and its tries."""
    return [(turn._replace(queued_at=None), tries) for _, turn, tries in queue.waiting_turns()]


def test_a_turn_waits_as_it_was_added_with_one_try_counted_and_the_time_it_was_queued():
    before = datetime.datetime.now(datetime.UTC)
    queue.add_turn(waiting_turn())
    ((row, turn, _),) = queue.waiting_turns()
    assert turns() == [(waiting_turn(), 1)] and isinstance(row, int)
    assert before <= datetime.datetime.fromisoformat(turn.queued_at) <= datetime.datetime.now(datetime.UTC)


def test_a_waiting_turn_is_in_a_table_a_build_that_reads_only_facts_never_sees():
    queue.add_turn(waiting_turn())
    assert queue.waiting() == []
    with queue._open() as db:
        assert db.execute("select count(*) from queued").fetchone() == (0,)


def test_a_turn_that_is_done_leaves_and_the_others_stay():
    queue.add_turn(waiting_turn())
    queue.add_turn(waiting_turn(session_id="s2"))
    queue.turn_done(queue.waiting_turns()[0][0])
    assert turns() == [(waiting_turn(session_id="s2"), 1)]


def test_a_new_turn_never_takes_the_row_of_one_that_left():
    queue.add_turn(waiting_turn())
    left = queue.waiting_turns()[0][0]
    queue.turn_done(left)
    queue.add_turn(waiting_turn(session_id="s2"))
    # A start that still holds the row that left must not find another turn under it.
    assert queue.waiting_turns()[0][0] > left


def test_a_turn_tried_again_has_one_more_try_counted():
    queue.add_turn(waiting_turn())
    queue.turn_again(queue.waiting_turns()[0][0])
    assert turns() == [(waiting_turn(), 2)]


def test_a_turn_keeps_only_the_facts_it_is_told_are_still_undecided():
    queue.add_turn(waiting_turn())
    ((row, turn, _),) = queue.waiting_turns()
    queue.turn_keeps(row, turn._replace(facts=[OTHER.body]))
    assert (
        turns() == [(waiting_turn(facts=[OTHER.body]), 1)] and queue.waiting_turns()[0][1].queued_at == turn.queued_at
    )


def test_the_turns_tried_least_wait_first_and_then_the_oldest():
    for session in ("s1", "s2", "s3"):
        queue.add_turn(waiting_turn(session_id=session))
    queue.turn_again(queue.waiting_turns()[0][0])
    assert [turn.session_id for turn, _ in turns()] == ["s2", "s3", "s1"]
