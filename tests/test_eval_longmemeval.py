"""A LongMemEval file as a run reads it, the questions a run takes, and how a run is scored.

LongMemEval gives each question a history of chat sessions and says where its answer is: the sessions
that hold it, and the turns that do. A run replays the history through the build's write path and asks
the question through recall; a delivered note is evidence when the row behind it came from one of those
sessions, or from one of those turns, whatever its text says. No model writes an answer and none grades
one. Thirty of the 500 questions ask about something the history never held: for those the right recall
is no note.

The run itself needs the data file and real models and is not here. What is here runs with the suite,
on made-up records, so that the reading and the scoring stay right.
"""

import hashlib
import http.server
import itertools
import json
import pathlib
import random
import re
import shutil
import sys
import threading
import types
import urllib.request

import pytest

from custom_build import search

TYPES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "temporal-reasoning",
    "knowledge-update",
    "multi-session",
)
FIELDS = (
    "question_id",
    "question_type",
    "question",
    "answer",
    "question_date",
    "haystack_session_ids",
    "haystack_dates",
    "haystack_sessions",
    "answer_session_ids",
)
ABSTENTION = "abstention"

# The one file a run reads: the cleaned release's S file, by the commit of its dataset on the hub and by
# its own SHA-256, which the hub's file listing publishes. A branch can move; a commit and a hash cannot.
HOST = "https://huggingface.co"
DATASET = "xiaowu0162/longmemeval-cleaned"
REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
FILE = "longmemeval_s_cleaned.json"
SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
# Seconds without a byte before a download is given up.
FETCH_SECONDS = 60


def _refuse_another_file(found, where):
    """Raise for a file whose SHA-256 is not the pinned one, naming both."""
    if found != SHA256:
        raise ValueError(f"{where}: its SHA-256 is {found}, and the pinned file's is {SHA256}")


def fetch(path):
    """Download the pinned file to `path` when nothing is there. About 280 MB.

    What arrives is checked against SHA256 before it is put at `path`. A file already there is left as it
    is and not checked: `load` checks it.

    Raises: ValueError, with both hashes, for a download that is not the pinned file, which is then
        removed; and what urllib raises for a download that fails, which can leave a `.part` file beside
        `path` that the next call writes over.
    """
    path = pathlib.Path(path)
    if path.exists():
        return
    arriving = path.with_name(path.name + ".part")
    address = f"{HOST}/datasets/{DATASET}/resolve/{REVISION}/{FILE}"
    with urllib.request.urlopen(address, timeout=FETCH_SECONDS) as response, arriving.open("wb") as file:
        shutil.copyfileobj(response, file)
    with arriving.open("rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != SHA256:
        arriving.unlink()
    _refuse_another_file(found, address)
    arriving.rename(path)


def load(path):
    """The questions of the pinned file at `path`, as `read` gives them.

    Raises: ValueError, with both hashes, for a file whose SHA-256 is not SHA256, of which nothing is then
        read as questions; and what `read` raises.
    """
    held = pathlib.Path(path).read_bytes()
    _refuse_another_file(hashlib.sha256(held).hexdigest(), path)
    return read(json.loads(held))


def read(records):
    """Each question of a LongMemEval file, with its sessions and where its answer is.

    `evidence_sessions` are the sessions that hold the answer. `evidence_turns` are the turns that do, each
    as its session and the number of the user turn it belongs to: counted from 1, as Hermes counts a
    session's user turns, a reply belonging to the user turn before it. A question whose id ends in `_abs`
    asks about something its history never held.

    Raises: ValueError, naming the question, for a record with a field missing, haystack lists of different
        lengths, an evidence session that is not in the haystack, no evidence session for an answerable
        question, a type that is not one of the six, or the id of another record.
    """
    questions, seen = [], set()
    for number, given in enumerate(records, 1):
        name = given.get("question_id")
        if not name:
            raise ValueError(f"record {number}: no question_id")
        missing = [field for field in FIELDS if field not in given]
        if missing:
            raise ValueError(f"{name}: missing {', '.join(missing)}")
        if name in seen:
            raise ValueError(f"{name}: the id of more than one record")
        seen.add(name)
        if given["question_type"] not in TYPES:
            raise ValueError(f"{name}: the type {given['question_type']!r} is not one of {', '.join(TYPES)}")
        ids, dates, sessions = given["haystack_session_ids"], given["haystack_dates"], given["haystack_sessions"]
        if not len(ids) == len(dates) == len(sessions):
            raise ValueError(
                f"{name}: the haystack has {len(ids)} ids, {len(dates)} dates and {len(sessions)} sessions"
            )
        unknown = sorted(set(given["answer_session_ids"]) - set(ids))
        if unknown:
            raise ValueError(f"{name}: the evidence sessions {', '.join(unknown)} are not in the haystack")
        abstention = name.endswith("_abs")
        if not abstention and not given["answer_session_ids"]:
            raise ValueError(f"{name}: an answerable question with no evidence session")
        turns = []
        for session, messages in zip(ids, sessions, strict=True):
            users = 0
            for message in messages:
                users += message["role"] == "user"
                if message.get("has_answer") and [session, users] not in turns:
                    turns.append([session, users])
        questions.append(
            {
                "id": name,
                "type": given["question_type"],
                "abstention": abstention,
                "question": given["question"],
                "answer": given["answer"],
                "date": given["question_date"],
                "sessions": [
                    {"id": session, "date": date, "messages": messages}
                    for session, date, messages in zip(ids, dates, sessions, strict=True)
                ],
                # Each once: a session named twice would otherwise count as two to cover.
                "evidence_sessions": list(dict.fromkeys(given["answer_session_ids"])),
                "evidence_turns": turns,
            }
        )
    return questions


def group(question):
    """The group a run counts a question in: its type, or the abstention questions, whatever their type."""
    return ABSTENTION if question["abstention"] else question["type"]


def choose(questions, count, *, seed):
    """`count` of the questions for a run: the same ones for the same seed, spread across the groups.

    The groups are taken from in turn, each in an order the seed decides, so that their shares of a run
    differ by at most one question until a group runs out.

    Raises: ValueError when the groups hold fewer than `count` questions.
    """
    order = random.Random(seed)
    groups = []
    for name in (*TYPES, ABSTENTION):
        members = [question for question in questions if group(question) == name]
        order.shuffle(members)
        groups.append(members)
    in_turn = [question for taken in itertools.zip_longest(*groups) for question in taken if question is not None]
    if count > len(in_turn):
        raise ValueError(f"{count} questions asked for, of {len(in_turn)}")
    return in_turn[:count]


def score(questions, delivered, traces):
    """The report's numbers for `questions`, given what recall delivered for each and what its store says.

    `delivered` holds, for each question's id, its notes, best first, each as the `session` and the `turn` the
    row behind it records, a digest's with no turn; or the failure code, when recall reported one. Only the
    first `search.RESULTS` notes count. `traces` holds, for each id, what `test_eval_replay.trace` read of
    the question's replay: the failures it recorded, as `failed`, how many of its turns left no event, as
    `unrecorded`, and the `stage` a miss was lost at.

    Returns: for each type asked and for `all`, over the answerable questions: at the `session` level and at
        the `turn` level, `recall_at_5`, the share with a note from the evidence, `mrr`, and the ids `missed`;
        at the session level also `coverage_at_5`, the mean share of a question's evidence sessions that
        have a note. The turn level is over the `questions` that mark an evidence turn, and has no share
        when none does. `failed` counts the questions whose recall failed, by code, each of them a miss;
        `stages` the questions missed at the session level, by the stage each was lost at; `write_failed`
        the questions whose replay recorded a failure; `unrecorded` those whose replay left a turn with
        no event.
        For `abstention`: `no_note`, the share that got no note and whose replay recorded no failure and
        left no turn without an event, which a failed recall never counts as; `write_failed`, how many
        had a replay that recorded a failure; and `unrecorded`, how many had one that left such a turn.
    Raises: KeyError for a question `delivered` or `traces` does not hold.
    """
    answerable = [question for question in questions if not question["abstention"]]
    report = {}
    for name in TYPES:
        if asked := [question for question in answerable if question["type"] == name]:
            report[name] = _recall(asked, delivered, traces)
    if answerable:
        report["all"] = _recall(answerable, delivered, traces)
    if abstaining := [question for question in questions if question["abstention"]]:
        # With its write path down a history stores nothing, and no note then says nothing of recall.
        clean = [
            question
            for question in abstaining
            if not traces[question["id"]]["failed"] and not traces[question["id"]]["unrecorded"]
        ]
        report[ABSTENTION] = {
            "questions": len(abstaining),
            # A failure's code is never empty, so nothing delivered is the one thing that reads as false.
            "no_note": sum(not delivered[question["id"]] for question in clean) / len(abstaining),
            "failed": _failed(abstaining, delivered),
            "write_failed": sum(bool(traces[question["id"]]["failed"]) for question in abstaining),
            "unrecorded": sum(bool(traces[question["id"]]["unrecorded"]) for question in abstaining),
        }
    return report


def _recall(asked, delivered, traces):
    """Recall over the answerable questions `asked`, at both levels, as `score` gives it for a type."""
    top = {
        question["id"]: []
        if isinstance(delivered[question["id"]], str)
        else delivered[question["id"]][: search.RESULTS]
        for question in asked
    }
    marked = [question for question in asked if question["evidence_turns"]]
    by_session = _level(asked, top, "evidence_sessions", lambda found: found["session"])
    stages = [traces[missed]["stage"] for missed in by_session["missed"]]
    return {
        "questions": len(asked),
        "session": {
            **by_session,
            "coverage_at_5": sum(
                len({note["session"] for note in top[question["id"]]} & set(question["evidence_sessions"]))
                / len(question["evidence_sessions"])
                for question in asked
            )
            / len(asked),
        },
        "turn": {
            "questions": len(marked),
            **(
                _level(marked, top, "evidence_turns", lambda found: [found["session"], found["turn"]]) if marked else {}
            ),
        },
        "failed": _failed(asked, delivered),
        "stages": {stage: stages.count(stage) for stage in dict.fromkeys(stages)},
        "write_failed": sum(bool(traces[question["id"]]["failed"]) for question in asked),
        "unrecorded": sum(bool(traces[question["id"]]["unrecorded"]) for question in asked),
    }


def _level(asked, top, evidence, where):
    """Recall and MRR over `asked`, a note counting when `where` it came from is in the question's `evidence`."""
    places = [
        next((place for place, note in enumerate(top[question["id"]], 1) if where(note) in question[evidence]), None)
        for question in asked
    ]
    return {
        "recall_at_5": sum(place is not None for place in places) / len(asked),
        "mrr": sum(1 / place for place in places if place) / len(asked),
        "missed": [question["id"] for question, place in zip(asked, places, strict=True) if place is None],
    }


def _failed(asked, delivered):
    """How many of `asked` had a recall that failed, by the code it reported."""
    codes = [delivered[question["id"]] for question in asked if isinstance(delivered[question["id"]], str)]
    return {code: codes.count(code) for code in dict.fromkeys(codes)}


def said(role, content, evidence=False):
    """One message of a session, marked as the data file marks a turn that holds the answer."""
    return {"role": role, "content": content, **({"has_answer": True} if evidence else {})}


def record(question_id="q1", question_type="single-session-user", sessions=None, answers=("s1",), **changed):
    """One made-up record of a file, whole unless `changed` says otherwise. A field changed to None is left out."""
    sessions = sessions or {"s1": [said("user", "I moved to Lisbon.", True), said("assistant", "Noted.")]}
    whole = {
        "question_id": question_id,
        "question_type": question_type,
        "question": "Where do I live?",
        "answer": "Lisbon",
        "question_date": "2023/05/30 (Tue) 23:40",
        "haystack_session_ids": list(sessions),
        "haystack_dates": [f"2023/05/{day:02d} (Mon) 10:00" for day in range(1, len(sessions) + 1)],
        "haystack_sessions": list(sessions.values()),
        "answer_session_ids": list(answers),
        **changed,
    }
    return {field: value for field, value in whole.items() if value is not None}


def note(session, turn=None):
    """A delivered note as the row behind it records where it came from. A digest's has no turn."""
    return {"session": session, "turn": turn}


def scored(questions, delivered, failed=(), unrecorded=(), **stages):
    """`score` with made-up traces, each stage named.

    A replay recorded a failure for each id of `failed`, and left two turns with no event for each of `unrecorded`.
    """
    traces = {
        question: {
            "failed": {"extract.error": 1} if question in failed else {},
            "unrecorded": 2 if question in unrecorded else 0,
            "stage": stages.get(question),
        }
        for question in delivered
    }
    return score(questions, delivered, traces)


# Reading


def test_a_question_is_read_with_its_sessions_and_the_evidence_among_them():
    sessions = {
        "filler": [said("user", "What is a monad?"), said("assistant", "A monoid in a category.")],
        "s1": [
            said("user", "Hello."),
            said("assistant", "Hi."),
            said("user", "I moved to Lisbon.", True),
            said("assistant", "Noted: Lisbon.", True),
            said("user", "Thanks."),
        ],
    }
    (question,) = read([record(sessions=sessions)])
    assert question["id"] == "q1" and question["type"] == "single-session-user" and not question["abstention"]
    assert (question["question"], question["answer"], question["date"]) == (
        "Where do I live?",
        "Lisbon",
        "2023/05/30 (Tue) 23:40",
    )
    assert [(session["id"], session["date"]) for session in question["sessions"]] == [
        ("filler", "2023/05/01 (Mon) 10:00"),
        ("s1", "2023/05/02 (Mon) 10:00"),
    ]
    assert question["sessions"][1]["messages"] == sessions["s1"]
    assert question["evidence_sessions"] == ["s1"]
    # The user's second message and the reply to it are one user turn, the session's second.
    assert question["evidence_turns"] == [["s1", 2]]


def test_an_evidence_reply_belongs_to_the_user_turn_before_it():
    sessions = {"s1": [said("user", "Suggest a city."), said("assistant", "Try Porto.", True)]}
    (question,) = read([record(question_type="single-session-assistant", sessions=sessions)])
    assert question["evidence_turns"] == [["s1", 1]]


def test_a_question_whose_id_ends_in_abs_is_an_abstention_question_of_its_type():
    asked, abstaining = read([record("q1"), record("q2_abs", "multi-session")])
    assert (asked["abstention"], abstaining["abstention"], abstaining["type"]) == (False, True, "multi-session")


@pytest.mark.parametrize(
    ("changed", "wrong"),
    [
        ({"answer": None}, "answer"),
        ({"haystack_dates": []}, "haystack"),
        ({"haystack_sessions": [[], []]}, "haystack"),
        ({"answer_session_ids": ["s9"]}, "s9"),
        ({"answer_session_ids": []}, "evidence"),
        ({"question_type": "two_hop"}, "two_hop"),
    ],
    ids=[
        "a field missing",
        "fewer dates than sessions",
        "more sessions than ids",
        "an evidence session not in the history",
        "no evidence session",
        "a type that is not one of the six",
    ],
)
def test_a_record_that_is_not_whole_raises_and_names_its_question(changed, wrong):
    with pytest.raises(ValueError, match="q7") as refused:
        read([record("q1"), record("q7", **changed)])
    assert wrong in str(refused.value)


def test_an_abstention_question_may_have_no_evidence_session():
    sessions = {"s1": [said("user", "What is a monad?"), said("assistant", "A monoid in a category.")]}
    (question,) = read([record("q1_abs", sessions=sessions, answers=())])
    assert question["evidence_sessions"] == [] and question["evidence_turns"] == []


def test_a_record_with_no_id_raises_and_says_which_record():
    with pytest.raises(ValueError, match="record 2"):
        read([record("q1"), record(question_id=None)])


def test_an_id_twice_raises():
    with pytest.raises(ValueError, match="q1: the id of more than one record"):
        read([record("q1"), record("q2"), record("q1")])


# Choosing


def file_of(each=3):
    """Made-up records: `each` questions of every type, and `each` abstention questions."""
    records = [record(f"{kind}-{number}", kind) for kind in TYPES for number in range(each)]
    return read(records + [record(f"gone-{number}_abs", "multi-session") for number in range(each)])


def test_the_same_seed_gives_the_same_questions_and_another_seed_others():
    questions = file_of(each=20)
    first = [question["id"] for question in choose(questions, 14, seed=1)]
    assert first == [question["id"] for question in choose(questions, 14, seed=1)]
    assert first != [question["id"] for question in choose(questions, 14, seed=2)]
    assert len(set(first)) == 14


def test_a_run_is_spread_across_the_types_and_the_abstention_questions():
    questions = file_of()
    assert sorted(group(question) for question in choose(questions, 7, seed=1)) == sorted([*TYPES, "abstention"])
    groups = [group(question) for question in choose(questions, 10, seed=1)]
    counts = {name: groups.count(name) for name in [*TYPES, "abstention"]}
    assert sum(counts.values()) == 10 and max(counts.values()) - min(counts.values()) <= 1


def test_a_group_that_runs_out_leaves_its_places_to_the_others():
    questions = read([record("a"), record("b", "multi-session"), record("c", "multi-session")])
    assert sorted(question["id"] for question in choose(questions, 3, seed=1)) == ["a", "b", "c"]


def test_a_run_of_every_question_takes_each_once_and_one_more_raises():
    questions = file_of()
    assert sorted(question["id"] for question in choose(questions, 21, seed=3)) == sorted(q["id"] for q in questions)
    with pytest.raises(ValueError, match="22"):
        choose(questions, 22, seed=3)


# Scoring


def two_sessions(question_id, question_type="multi-session"):
    """A question whose answer is in two sessions, at the second user turn of `s1` and the first of `s2`."""
    sessions = {
        "s1": [said("user", "Hello."), said("assistant", "Hi."), said("user", "I adopted a dog.", True)],
        "s2": [said("user", "The dog is called Bolt.", True), said("assistant", "Good name.")],
        "s3": [said("user", "What is a monad?"), said("assistant", "A monoid in a category.")],
    }
    return record(question_id, question_type, sessions, answers=("s1", "s2"))


def test_a_note_is_evidence_by_its_session_and_by_its_turn():
    questions = read([two_sessions("first"), two_sessions("second"), two_sessions("neither")])
    delivered = {
        # The evidence turn itself, in the first place.
        "first": [note("s1", 2), note("s3", 1)],
        # A note of an evidence session but of another turn, then the evidence turn of the other session.
        "second": [note("s3", 1), note("s1", 1), note("s2", 1)],
        "neither": [note("s3", 1)],
    }
    report = scored(questions, delivered, neither="not_kept")
    assert report["multi-session"] == report["all"]
    assert report["all"] == {
        "questions": 3,
        "session": {
            "recall_at_5": 2 / 3,
            "mrr": (1 + 1 / 2) / 3,
            "coverage_at_5": (1 / 2 + 2 / 2) / 3,
            "missed": ["neither"],
        },
        "turn": {"questions": 3, "recall_at_5": 2 / 3, "mrr": (1 + 1 / 3) / 3, "missed": ["neither"]},
        "failed": {},
        "stages": {"not_kept": 1},
        "write_failed": 0,
        "unrecorded": 0,
    }


def test_a_digests_note_is_evidence_by_its_session_and_never_by_a_turn():
    questions = read([two_sessions("q1")])
    report = scored(questions, {"q1": [note("s2")]})["all"]
    assert report["session"]["recall_at_5"] == 1.0 and report["turn"]["recall_at_5"] == 0.0
    assert (report["session"]["missed"], report["turn"]["missed"]) == ([], ["q1"])


def test_an_evidence_session_named_twice_is_one_session_to_cover():
    questions = read([record("q1", answers=("s1", "s1"))])
    assert scored(questions, {"q1": [note("s1", 1)]})["all"]["session"]["coverage_at_5"] == 1.0


def test_a_note_after_the_delivered_count_is_not_counted():
    assert search.RESULTS == 5
    questions = read([two_sessions("q1")])
    report = scored(questions, {"q1": [note("s3", 1)] * 5 + [note("s1", 2)]})["all"]
    assert report["session"] == {"recall_at_5": 0.0, "mrr": 0.0, "coverage_at_5": 0.0, "missed": ["q1"]}


def test_the_turn_level_is_scored_over_the_questions_that_mark_a_turn():
    unmarked = {"s1": [said("user", "I moved to Lisbon."), said("assistant", "Noted.")]}
    questions = read([record("marked"), record("unmarked", sessions=unmarked)])
    report = scored(questions, {"marked": [note("s1", 1)], "unmarked": [note("s1", 1)]})["all"]
    assert report["session"]["recall_at_5"] == 1.0
    assert report["turn"] == {"questions": 1, "recall_at_5": 1.0, "mrr": 1.0, "missed": []}


def test_a_group_in_which_no_question_marks_a_turn_has_no_turn_numbers():
    unmarked = {"s1": [said("user", "I moved to Lisbon."), said("assistant", "Noted.")]}
    report = scored(read([record("q1", sessions=unmarked)]), {"q1": [note("s1", 1)]})["all"]
    assert report["turn"] == {"questions": 0} and report["session"]["recall_at_5"] == 1.0


def test_each_type_asked_is_scored_on_its_own_and_one_not_asked_is_left_out():
    questions = read([record("u1"), two_sessions("m1"), two_sessions("m2")])
    report = scored(questions, {"u1": [note("s1", 1)], "m1": [note("s3", 1)], "m2": [note("s2", 1)]})
    assert set(report) == {"single-session-user", "multi-session", "all"}
    assert report["single-session-user"]["session"]["recall_at_5"] == 1.0
    assert report["multi-session"]["session"]["recall_at_5"] == 0.5
    assert report["all"]["session"]["recall_at_5"] == 2 / 3


def test_an_abstention_question_is_right_when_it_gets_no_note_and_is_left_out_of_recall():
    questions = read([record("q1"), record("none_abs"), record("some_abs")])
    report = scored(questions, {"q1": [note("s1", 1)], "none_abs": [], "some_abs": [note("s1", 1)]})
    assert report["abstention"] == {
        "questions": 2,
        "no_note": 0.5,
        "failed": {},
        "write_failed": 0,
        "unrecorded": 0,
    }
    assert report["all"]["questions"] == 1


def test_a_recall_that_failed_is_a_miss_and_never_no_note_and_is_counted_with_its_code():
    questions = read([record("q1"), record("q2"), record("q3"), record("down_abs"), record("none_abs")])
    delivered = {
        "q1": [note("s1", 1)],
        "q2": "recall.timeout",
        "q3": "embed.unavailable",
        "down_abs": "recall.timeout",
        "none_abs": [],
    }
    report = scored(questions, delivered, q2="recall_failed", q3="recall_failed")
    assert report["all"]["session"]["recall_at_5"] == 1 / 3 and report["all"]["session"]["missed"] == ["q2", "q3"]
    assert report["all"]["stages"] == {"recall_failed": 2}
    assert report["all"]["turn"]["missed"] == ["q2", "q3"]
    assert report["all"]["failed"] == {"recall.timeout": 1, "embed.unavailable": 1}
    assert report["abstention"] == {
        "questions": 2,
        "no_note": 0.5,
        "failed": {"recall.timeout": 1},
        "write_failed": 0,
        "unrecorded": 0,
    }


def test_a_question_with_nothing_delivered_for_it_raises():
    with pytest.raises(KeyError, match="q1"):
        scored(read([record("q1")]), {})


def test_a_question_with_no_trace_raises():
    with pytest.raises(KeyError, match="q1"):
        score(read([record("q1")]), {"q1": []}, {})


def test_each_miss_is_counted_under_the_stage_it_was_lost_at():
    questions = read([record("u1"), record("u2"), two_sessions("m1"), two_sessions("m2")])
    delivered = {"u1": [note("s1", 1)], "u2": [], "m1": [note("s3", 1)], "m2": [note("s3", 1)]}
    report = scored(questions, delivered, u2="not_kept", m1="under_floor", m2="not_kept")
    assert report["single-session-user"]["stages"] == {"not_kept": 1}
    assert report["multi-session"]["stages"] == {"under_floor": 1, "not_kept": 1}
    assert report["all"]["stages"] == {"not_kept": 2, "under_floor": 1}


def test_a_stage_named_for_a_question_that_was_not_missed_is_not_counted():
    report = scored(read([record("q1")]), {"q1": [note("s1", 1)]}, q1="outranked")
    assert report["all"]["stages"] == {}


def test_the_questions_whose_replay_recorded_a_failure_are_counted():
    questions = read([record("q1"), record("q2"), record("q3")])
    delivered = {"q1": [note("s1", 1)], "q2": [], "q3": [note("s1", 1)]}
    report = scored(questions, delivered, failed=("q1", "q2"), q2="write_failed")
    assert report["all"]["write_failed"] == 2 and report["all"]["session"]["recall_at_5"] == 2 / 3


def test_an_abstention_question_whose_replay_recorded_a_failure_is_never_one_that_got_no_note():
    questions = read([record("clean_abs"), record("down_abs"), record("noted_abs")])
    delivered = {"clean_abs": [], "down_abs": [], "noted_abs": [note("s1", 1)]}
    report = scored(questions, delivered, failed=("down_abs", "noted_abs"))
    assert report["abstention"] == {
        "questions": 3,
        "no_note": 1 / 3,
        "failed": {},
        "write_failed": 2,
        "unrecorded": 0,
    }


def test_the_questions_whose_replay_left_a_turn_with_no_event_are_counted():
    questions = read([record("q1"), record("q2"), record("q3")])
    delivered = {"q1": [note("s1", 1)], "q2": [], "q3": [note("s1", 1)]}
    report = scored(questions, delivered, unrecorded=("q1", "q2"), q2="write_unrecorded")
    assert report["all"]["unrecorded"] == 2 and report["all"]["write_failed"] == 0
    assert report["all"]["stages"] == {"write_unrecorded": 1}


def test_an_abstention_question_whose_replay_left_a_turn_with_no_event_is_never_one_that_got_no_note():
    questions = read([record("clean_abs"), record("silent_abs"), record("both_abs"), record("down_abs")])
    delivered = {"clean_abs": [], "silent_abs": [], "both_abs": [], "down_abs": []}
    report = scored(questions, delivered, failed=("both_abs", "down_abs"), unrecorded=("silent_abs", "both_abs"))
    assert report["abstention"] == {
        "questions": 4,
        "no_note": 1 / 4,
        "failed": {},
        "write_failed": 2,
        "unrecorded": 2,
    }


# The data file


def pinned_to(monkeypatch, held):
    """Have the recorded hash be that of the bytes `held`, and give it."""
    pinned = hashlib.sha256(held).hexdigest()
    monkeypatch.setattr(sys.modules[__name__], "SHA256", pinned)
    return pinned


def test_the_file_is_pinned_by_a_commit_and_a_sha256_and_never_by_a_branch():
    assert re.fullmatch(r"[0-9a-f]{40}", REVISION) and re.fullmatch(r"[0-9a-f]{64}", SHA256)


def test_a_file_with_the_recorded_hash_is_read_as_its_questions(tmp_path, monkeypatch):
    file = tmp_path / "file.json"
    file.write_text(json.dumps([record("q1"), record("q2_abs")]), encoding="utf-8")
    pinned_to(monkeypatch, file.read_bytes())
    assert [(question["id"], question["abstention"]) for question in load(file)] == [("q1", False), ("q2_abs", True)]


def test_a_file_one_byte_off_is_refused_with_both_hashes(tmp_path, monkeypatch):
    file = tmp_path / "file.json"
    file.write_text(json.dumps([record("q1")]), encoding="utf-8")
    pinned = pinned_to(monkeypatch, file.read_bytes())
    file.write_bytes(file.read_bytes() + b"\n")
    found = hashlib.sha256(file.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match=f"{found}.*{pinned}"):
        load(file)


@pytest.fixture
def hub(monkeypatch):
    """A stand-in for the hub, which sends each request for a file on to its storage, as the hub does.

    `held` is what the storage holds, and `asked` the path of each request the stand-in got.
    """

    Hub = types.SimpleNamespace(held=json.dumps([record("q1")]).encode(), asked=[])

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            Hub.asked.append(self.path)
            if self.path == "/storage":
                self.send_response(200)
                self.send_header("Content-Length", str(len(Hub.held)))
                self.end_headers()
                self.wfile.write(Hub.held)
            else:
                self.send_response(302)
                self.send_header("Location", "/storage")
                self.send_header("Content-Length", "0")
                self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(sys.modules[__name__], "HOST", f"http://127.0.0.1:{server.server_port}")
    yield Hub
    server.shutdown()
    server.server_close()


def test_the_pinned_file_is_downloaded_at_its_revision_when_nothing_is_there(hub, tmp_path, monkeypatch):
    pinned_to(monkeypatch, hub.held)
    fetch(tmp_path / "file.json")
    assert (tmp_path / "file.json").read_bytes() == hub.held
    assert hub.asked == [f"/datasets/{DATASET}/resolve/{REVISION}/{FILE}", "/storage"]
    assert [question["id"] for question in load(tmp_path / "file.json")] == ["q1"]


def test_a_file_already_there_is_not_downloaded_again(hub, tmp_path, monkeypatch):
    pinned_to(monkeypatch, hub.held)
    (tmp_path / "file.json").write_bytes(b"as it was")
    fetch(tmp_path / "file.json")
    assert hub.asked == [] and (tmp_path / "file.json").read_bytes() == b"as it was"


def test_a_download_with_another_hash_is_refused_and_leaves_nothing(hub, tmp_path, monkeypatch):
    pinned = pinned_to(monkeypatch, hub.held + b"what was pinned")
    found = hashlib.sha256(hub.held).hexdigest()
    with pytest.raises(ValueError, match=f"{found}.*{pinned}"):
        fetch(tmp_path / "file.json")
    assert list(tmp_path.iterdir()) == []
