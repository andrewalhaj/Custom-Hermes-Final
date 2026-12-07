"""The queue a fact waits in when the judge could not decide on it: a file of the plugin's own, under the
Hermes home of the machine. Each test has a Hermes home of its own."""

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
