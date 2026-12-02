"""The guide eval set and how a run of it is scored.

`eval_guides.json` holds short facts taken from this repository's guides and questions of three kinds:
`shared` uses the words of a fact that answers it, `reworded` avoids them, and `no_answer` is answered
by no fact. The run itself is `eval_guides.py`, which needs a real Ollama and is never collected; what
is here runs with the suite, so that the set stays whole and the scoring stays right.
"""

import json
import pathlib

SET = json.loads(pathlib.Path(__file__).with_name("eval_guides.json").read_text(encoding="utf-8"))
KINDS = ("shared", "reworded", "no_answer")


def score(questions, found):
    """The report's numbers for `questions`, given the fact ids each one's search gave back, best first.

    For a kind that has answers: `recall_at_5`, the share of its questions with an answering fact among
    the results, and `mrr`, the mean of one over the place of the first answering fact, nothing for a
    question with none. For `no_answer`: `no_note`, the share of its questions that got no result.
    """
    report = {}
    for kind in KINDS:
        asked = [question for question in questions if question["kind"] == kind]
        if kind == "no_answer":
            report[kind] = {
                "questions": len(asked),
                "no_note": sum(not found[question["id"]] for question in asked) / len(asked),
            }
            continue
        places = []
        for question in asked:
            hits = [place for place, fact in enumerate(found[question["id"]], 1) if fact in question["answers"]]
            places.append(hits[0] if hits else None)
        report[kind] = {
            "questions": len(asked),
            "recall_at_5": sum(place is not None for place in places) / len(asked),
            "mrr": sum(1 / place for place in places if place) / len(asked),
            "missed": [question["id"] for question, place in zip(asked, places, strict=True) if place is None],
        }
    return report


def test_score_counts_a_hit_by_its_place_and_a_miss_as_nothing():
    questions = [
        {"id": "a", "kind": "shared", "answers": ["f1"]},
        {"id": "b", "kind": "shared", "answers": ["f2", "f3"]},
        {"id": "c", "kind": "reworded", "answers": ["f4"]},
        {"id": "d", "kind": "no_answer", "answers": []},
        {"id": "e", "kind": "no_answer", "answers": []},
    ]
    found = {"a": ["f1"], "b": ["f9", "f3"], "c": ["f9"], "d": [], "e": ["f9"]}
    assert score(questions, found) == {
        "shared": {"questions": 2, "recall_at_5": 1.0, "mrr": 0.75, "missed": []},
        "reworded": {"questions": 1, "recall_at_5": 0.0, "mrr": 0.0, "missed": ["c"]},
        "no_answer": {"questions": 2, "no_note": 0.5},
    }


def test_the_set_is_whole():
    facts = {fact["id"] for fact in SET["facts"]}
    assert len(facts) == len(SET["facts"]) == 80
    kinds = [question["kind"] for question in SET["questions"]]
    assert {kind: kinds.count(kind) for kind in KINDS} == {"shared": 15, "reworded": 20, "no_answer": 10}
    for question in SET["questions"]:
        assert question["kind"] in KINDS and set(question["answers"]) <= facts
        assert bool(question["answers"]) == (question["kind"] != "no_answer")
