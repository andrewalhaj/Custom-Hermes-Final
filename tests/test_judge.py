"""The judge client: one request of typed questions about a state, answered with a probability for each.

The client is run against a stand-in server on this machine that speaks the judge's one endpoint and can
be told to answer wrongly, slowly or not at all. No model runs here; a run against the real judge is the
maintainer's, recorded in the pull request.
"""

import json
import logging
import time
import urllib.error

import pytest
from conftest import Judge

from custom_build import failures, settings
from custom_build import judge as client

MESSAGE = "Which Postgres does staging run?"
NOTES = ["The staging database runs Postgres 17.", "Andrew takes his coffee without sugar."]
QUESTION: client.Question = {
    "instructions": "Does this note help answer the user's message in `message`? Note: {note}",
    "true": "The note gives something a reply to `message` can use.",
    "false": "The note is about something else.",
}
KEY = "a-key-" + "for-the-stand-in"
MODEL = "jev-0.0.0"


def ask(judge, *, message=MESSAGE, notes=NOTES, timeout=2.0, url=None):
    return client.relevance(message, notes, QUESTION, url=url or judge.url, key=KEY, model=MODEL, timeout=timeout)


def test_each_note_gets_its_probability_in_order(judge):
    judge.scores = {"Postgres 17": 0.9, "coffee": 0.1}
    assert ask(judge) == [0.9, 0.1]
    assert ask(judge, notes=list(reversed(NOTES))) == [0.1, 0.9]


def test_one_request_carries_the_message_as_state_and_a_question_for_each_note(judge):
    ask(judge)
    ((path, body, authorization),) = judge.sent
    assert path == "/v1/systemone" and authorization == f"Bearer {KEY}"
    assert body["model"] == MODEL and body["state"] == {"message": MESSAGE}
    assert [question["instructions"] for question in body["questions"].values()] == [
        QUESTION["instructions"].replace("{note}", note) for note in NOTES
    ]
    assert all(
        question["type"] == "noul" and question["criteria"] == {"true": QUESTION["true"], "false": QUESTION["false"]}
        for question in body["questions"].values()
    )
    assert KEY not in json.dumps(body)


def test_no_notes_ask_nothing(judge):
    assert ask(judge, notes=[]) == [] and judge.sent == []


def test_a_key_in_the_message_or_a_note_does_not_leave_the_host(judge):
    # What Hermes does with the patterns `register()` hands it; the key is a fake, put together at run time
    # so that no key-shaped literal sits in the repository.
    from agent.redact import register_redaction_patterns

    import custom_build

    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    fake = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
    ask(judge, message=f"Is {fake} the staging key?", notes=[f"The staging key is {fake}", NOTES[0]])
    ((_, body, _),) = judge.sent
    assert fake not in json.dumps(body)
    # Masked, not dropped: the rest of each text goes out as it is.
    assert body["state"]["message"].startswith("Is ") and body["state"]["message"].endswith(" the staging key?")
    assert NOTES[0] in body["questions"]["c1"]["instructions"]


def assert_says_nothing(error, judge, caplog):
    said = f"{error} {error.args} {caplog.text}"
    for private in (MESSAGE, "Postgres", "coffee", KEY, "127.0.0.1", judge.url, "bad gateway", "could not read"):
        assert private not in said
    assert error.__cause__ is None and error.__context__ is None


@pytest.mark.parametrize(
    "answer",
    [
        "one answer too few",
        "not a probability",
        "a boolean",
        "above one",
        "another type",
        "answers not a mapping",
        "no answers",
        "not json",
        "error",
        "refused",
        "hangs up",
        "cut off",
    ],
)
def test_a_judge_that_does_not_give_what_was_asked_for_has_errored(judge, caplog, answer):
    caplog.set_level(logging.DEBUG)
    judge.answer = answer
    with pytest.raises(client.Failed) as caught:
        ask(judge)
    assert caught.value.code == "judge.error" and str(caught.value).startswith("judge.error: ")
    assert_says_nothing(caught.value, judge, caplog)


def test_a_judge_that_does_not_answer_in_time_has_timed_out(judge, caplog):
    caplog.set_level(logging.DEBUG)
    judge.answer = "slow"
    started = time.monotonic()
    with pytest.raises(client.Timeout) as caught:
        ask(judge, timeout=0.3)
    assert time.monotonic() - started < 1.2
    assert caught.value.code == "judge.timeout" and str(caught.value).startswith("judge.timeout: ")
    assert_says_nothing(caught.value, judge, caplog)


def test_a_judge_that_cannot_be_connected_to_in_time_has_timed_out(judge, caplog, monkeypatch):
    # urllib wraps a timeout while connecting in its own error, where one while reading comes bare.
    def refuse(request, timeout):
        raise urllib.error.URLError(TimeoutError(f"timed out reaching {request.full_url}"))

    monkeypatch.setattr(client._OPENER, "open", refuse)
    caplog.set_level(logging.DEBUG)
    with pytest.raises(client.Timeout) as caught:
        ask(judge)
    assert_says_nothing(caught.value, judge, caplog)


def test_an_address_nothing_listens_on_has_errored(judge, caplog):
    caplog.set_level(logging.DEBUG)
    closed = Judge()
    closed.stop()
    with pytest.raises(client.Failed) as caught:
        ask(judge, url=closed.url)
    assert_says_nothing(caught.value, judge, caplog)


# 307 keeps the method, the body and the headers where a client follows it.
@pytest.mark.parametrize("status", [302, 307])
def test_a_redirect_sends_neither_the_key_nor_the_text_to_another_address(judge, caplog, status):
    caplog.set_level(logging.DEBUG)
    other = Judge()
    try:
        judge.redirect = (status, other.url)
        with pytest.raises(client.Failed) as caught:
            ask(judge)
    finally:
        other.stop()
    assert other.sent == [] and len(judge.sent) == 1
    assert_says_nothing(caught.value, judge, caplog)


@pytest.mark.parametrize("address", ["file:///etc/hosts", "ftp://judge.example", "judge.example", ""])
def test_an_address_that_is_not_http_is_refused_before_anything_is_sent(address):
    with pytest.raises(ValueError, match="not an http or https address") as caught:
        client.relevance(MESSAGE, NOTES, QUESTION, url=address, key=KEY, model=MODEL, timeout=2)
    assert not address or address not in str(caught.value)


WRITTEN = "Staging was moved to Postgres 18.\n\nOpen items:\n- Move the replica."
RECORD = {"instructions": "Is `digest` worth keeping as a record?", "true": "It is.", "false": "It is not."}


def worth(judge, text=WRITTEN, *, timeout=2.0):
    return client.digest_worth(text, RECORD, url=judge.url, key=KEY, model=MODEL, timeout=timeout)


def test_a_digest_gets_the_probability_that_it_is_worth_keeping(judge):
    judge.scores = {"worth keeping as a record": 0.83}
    assert worth(judge) == 0.83


def test_one_request_carries_the_digest_as_state_and_the_question_as_worded(judge):
    worth(judge)
    ((_, body, authorization),) = judge.sent
    assert body["state"] == {"digest": WRITTEN} and body["model"] == MODEL and authorization == f"Bearer {KEY}"
    assert body["questions"] == {
        "worth_keeping": {
            "type": "noul",
            "instructions": RECORD["instructions"],
            "criteria": {"true": RECORD["true"], "false": RECORD["false"]},
        }
    }


def test_a_key_in_a_digest_does_not_leave_the_host(judge):
    from agent.redact import register_redaction_patterns

    import custom_build

    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    fake = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
    worth(judge, f"The staging key {fake} was rotated.")
    assert fake not in json.dumps([body for _, body, _ in judge.sent])


def test_a_judge_that_fails_on_a_digest_raises_as_for_any_request(judge):
    judge.answer = "error"
    with pytest.raises(client.Failed):
        worth(judge)


def test_both_codes_are_in_the_catalog():
    assert {client.Timeout.code, client.Failed.code} <= set(failures.CATALOG)
    assert client.DEADLINE == 2 and client.URL == "https://api.typesafe.ai"


# The judge's settings


class Context:
    """What `settings.judge` uses of Hermes's plugin context: the plugin's own settings, by key."""

    def __init__(self, **values):
        self.values = values

    def get_config(self, key):
        return self.values.get(key)


SETTING = "plugins.entries.custom_build.settings.judge_model"


def test_the_judges_model_and_key_are_read_through_hermes(monkeypatch):
    monkeypatch.setattr(settings, "get_secret", {"TYPESAFE_API_KEY": KEY}.get)
    assert settings.judge(Context(judge_model="jev-1.14.0")) == ("jev-1.14.0", KEY)


@pytest.mark.parametrize(
    ("model", "key", "names"),
    [
        (None, KEY, [SETTING]),
        ("   ", KEY, [SETTING]),
        (1.14, KEY, [SETTING]),  # YAML reads an unquoted number as a number
        ("jev-1.14.0", None, ["TYPESAFE_API_KEY"]),
        ("jev-1.14.0", "  ", ["TYPESAFE_API_KEY"]),
        (None, None, [SETTING, "TYPESAFE_API_KEY"]),
    ],
)
def test_a_judge_setting_that_is_missing_or_not_text_is_config_missing_and_named(monkeypatch, model, key, names):
    monkeypatch.setattr(settings, "get_secret", {"TYPESAFE_API_KEY": key}.get)
    with pytest.raises(settings.Unusable) as caught:
        settings.judge(Context(judge_model=model))
    assert (caught.value.code, caught.value.names) == ("config.missing", names)
    assert KEY not in f"{caught.value} {caught.value!r}"


# A pair of facts: is the new one about the same subject as the stored one, and does it replace it?

SAME: client.Question = {
    "instructions": "Are `stored` and `new` about the same subject?",
    "true": "Both state something about the same thing.",
    "false": "They are about different things.",
}
REPLACES: client.Question = {
    "instructions": "Does `new` replace what `stored` says?",
    "true": "`new` updates or corrects `stored`.",
    "false": "`stored` stays true beside `new`.",
}
STORED, NEW = "The staging database runs Postgres 16.", "The staging database runs Postgres 17."


def decide(judge, *, stored=STORED, new=NEW, timeout=2.0):
    return client.supersede(stored, new, SAME, REPLACES, url=judge.url, key=KEY, model=MODEL, timeout=timeout)


def test_a_pair_gets_the_two_probabilities(judge):
    judge.scores = {"same subject": 0.9, "replace": 0.2}
    assert decide(judge) == (0.9, 0.2)
    ((path, body, authorization),) = judge.sent
    assert path == "/v1/systemone" and authorization == f"Bearer {KEY}"
    assert body["state"] == {"stored": STORED, "new": NEW}
    assert body["questions"] == {
        "same_subject": {
            "type": "noul",
            "instructions": SAME["instructions"],
            "criteria": {"true": SAME["true"], "false": SAME["false"]},
        },
        "supersedes": {
            "type": "noul",
            "instructions": REPLACES["instructions"],
            "criteria": {"true": REPLACES["true"], "false": REPLACES["false"]},
        },
    }


def test_a_key_in_either_text_of_a_pair_does_not_leave_the_host(judge):
    from agent.redact import register_redaction_patterns

    import custom_build

    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    fake = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
    decide(judge, stored=f"The old key was {fake}", new=f"The new key is {fake}")
    ((_, body, _),) = judge.sent
    assert fake not in json.dumps(body)
    assert body["state"]["stored"].startswith("The old key was ") and body["state"]["new"].startswith("The new key is ")


def test_a_request_refused_as_over_the_judges_context_is_told_apart(judge, caplog):
    caplog.set_level(logging.DEBUG)
    judge.answer = "too big"
    with pytest.raises(client.Refused) as caught:
        decide(judge)
    assert isinstance(caught.value, client.Failed) and caught.value.code == "judge.error"
    assert_says_nothing(caught.value, judge, caplog)


@pytest.mark.parametrize(
    "answer", ["bad request", "a refusal with no type", "a refusal that is not json", "error", "refused"]
)
def test_any_other_refusal_is_an_error_a_later_request_may_not_get(judge, caplog, answer):
    caplog.set_level(logging.DEBUG)
    judge.answer = answer
    with pytest.raises(client.Failed) as caught:
        decide(judge)
    assert not isinstance(caught.value, client.Refused)
    assert_says_nothing(caught.value, judge, caplog)


def test_a_pair_the_judge_does_not_answer_in_time_has_timed_out(judge):
    judge.answer = "slow"
    with pytest.raises(client.Timeout):
        decide(judge, timeout=0.3)


def test_an_address_that_is_not_http_is_refused_whatever_is_asked():
    with pytest.raises(ValueError, match="not an http or https address"):
        client.relevance(MESSAGE, [], QUESTION, url="judge.example", key=KEY, model=MODEL, timeout=2)
    with pytest.raises(ValueError, match="not an http or https address"):
        client.supersede(STORED, NEW, SAME, REPLACES, url="judge.example", key=KEY, model=MODEL, timeout=2)


# The gate and the support check on a fact the extraction model proposes

WORTH: client.Question = {
    "instructions": "Is `fact` worth remembering in a later session with this user?",
    "true": "It states something lasting.",
    "false": "It is true only for this moment.",
}
SUPPORTS: client.Question = {
    "instructions": "`part` is {label} from the turn that `fact` was taken from. Does `part` state what `fact` says?",
    "true": "It says it outright.",
    "false": "It does not say it.",
}
FACT = "The staging database runs Postgres 17."
SAID = "Staging is on the new major version since last week."
SHOWN = "PostgreSQL 17.2 on x86_64-pc-linux-gnu"
ASKED_WORTH, IN_SAID, IN_SHOWN = "worth remembering", "new major version", "PostgreSQL 17.2"


def keep(judge, *, fact=FACT, message=SAID, results=(SHOWN,), part_chars=30000, timeout=2.0):
    return client.keep(
        fact,
        message,
        list(results),
        WORTH,
        SUPPORTS,
        drop_score=0.70,
        support_threshold=0.75,
        part_chars=part_chars,
        url=judge.url,
        key=KEY,
        model=MODEL,
        timeout=timeout,
    )


def asked(judge):
    """What each request the judge was sent asks, and about what.

    Its questions' names, and the part in its state, None for a request about the fact alone.
    """
    return [(list(body["questions"]), body["state"].get("part")) for _, body, _ in judge.sent]


def test_a_fact_gets_its_worth_and_the_support_of_its_best_part(judge):
    judge.scores = {ASKED_WORTH: 0.9, IN_SAID: 0.2, IN_SHOWN: 0.8}
    assert keep(judge)[:2] == (0.9, 0.8)


def test_the_part_that_states_a_fact_is_named_and_the_requests_are_counted(judge):
    judge.scores = {ASKED_WORTH: 0.9, IN_SHOWN: 0.8}
    verdict = keep(judge)
    # The gate, the message, which does not state it, and the tool result, which does.
    assert (verdict.worth, verdict.supported, verdict.stated_by, verdict.requests) == (0.9, 0.8, client.RESULT_LABEL, 3)


def test_the_users_message_is_named_when_it_states_the_fact_and_nothing_after_it_is_asked(judge):
    judge.scores = {ASKED_WORTH: 0.9, IN_SAID: 0.8, IN_SHOWN: 0.9}
    verdict = keep(judge)
    assert (verdict.supported, verdict.stated_by, verdict.requests) == (0.8, client.MESSAGE_LABEL, 2)


@pytest.mark.parametrize(("worth", "requests"), [(0.9, 3), (0.3, 1)], ids=["no part states it", "the gate drops it"])
def test_no_part_is_named_for_a_fact_that_is_not_supported(judge, worth, requests):
    judge.scores = {ASKED_WORTH: worth}
    verdict = keep(judge)
    assert (verdict.stated_by, verdict.requests) == (None, requests)


def test_the_gate_is_asked_about_the_fact_alone_and_each_part_is_the_state_of_a_request_of_its_own(judge):
    keep(judge)
    assert all((path, key) == ("/v1/systemone", f"Bearer {KEY}") for path, _, key in judge.sent)
    criteria = {"true": SUPPORTS["true"], "false": SUPPORTS["false"]}

    def supports(label):
        instructions = SUPPORTS["instructions"].replace("{label}", label)
        return {"supports": {"type": "noul", "instructions": instructions, "criteria": criteria}}

    assert [body for _, body, _ in judge.sent] == [
        {
            "model": MODEL,
            "state": {"fact": FACT},
            "questions": {
                "worth_keeping": {
                    "type": "noul",
                    "instructions": WORTH["instructions"],
                    "criteria": {"true": WORTH["true"], "false": WORTH["false"]},
                }
            },
        },
        {"model": MODEL, "state": {"fact": FACT, "part": SAID}, "questions": supports("the user's message")},
        {"model": MODEL, "state": {"fact": FACT, "part": SHOWN}, "questions": supports("a tool result")},
    ]


def test_no_question_holds_a_part_of_the_turn(judge):
    # A tool result is text from outside, and inside a question it could pass for the question.
    keep(judge)
    questions = json.dumps([body["questions"] for _, body, _ in judge.sent])
    assert SAID not in questions and SHOWN not in questions
    assert [body["state"].get("part") for _, body, _ in judge.sent] == [None, SAID, SHOWN]


# Twenty characters said, and a tool result of seventy: with parts of thirty, the result is asked about
# in three pieces.
LONG = "a" * 30 + "b" * 30 + "c" * 10
SMALL = {"message": "m" * 20, "results": (LONG,), "part_chars": 30}
PIECES = ["m" * 20, "a" * 30, "b" * 30, "c" * 10]


def test_a_long_part_is_asked_about_in_pieces_each_in_a_request_of_its_own(judge):
    assert keep(judge, **SMALL)[:2] == (0.5, 0.5)
    assert asked(judge) == [(["worth_keeping"], None), *((["supports"], piece) for piece in PIECES)]


def test_the_asking_stops_at_the_first_part_that_supports_the_fact(judge):
    judge.scores = {"aaa": 0.75}
    assert keep(judge, **SMALL)[:2] == (0.5, 0.75)
    assert [part for _, part in asked(judge)] == [None, "m" * 20, "a" * 30]


def test_a_later_part_can_be_the_one_that_supports_the_fact(judge):
    judge.scores = {"ccc": 0.9}
    assert keep(judge, **SMALL)[:2] == (0.5, 0.9)
    assert len(judge.sent) == 5


@pytest.mark.parametrize(
    ("worth", "requests", "supported"), [(0.3, 1, 0.0), (0.31, 5, 0.5)], ids=["at the drop score", "just under it"]
)
def test_no_part_is_asked_about_for_a_fact_the_gate_drops(judge, worth, requests, supported):
    judge.scores = {ASKED_WORTH: worth}
    assert keep(judge, **SMALL)[:2] == (worth, supported)
    assert len(judge.sent) == requests


def test_a_turn_with_nothing_said_and_nothing_shown_supports_nothing(judge):
    judge.scores = {ASKED_WORTH: 0.9}
    assert keep(judge, message="", results=("",)) == (0.9, 0.0, None, 1)
    assert asked(judge) == [(["worth_keeping"], None)]


def test_a_key_in_the_fact_or_in_its_turn_does_not_leave_the_host_even_across_a_cut(judge):
    from agent.redact import register_redaction_patterns

    import custom_build

    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    fake = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
    # The key in the result begins twenty characters in, after a space, so a cut at thirty made before
    # the redaction would send it in pieces that no pattern knows; and so would a result not redacted.
    keep(
        judge,
        fact=f"The key is {fake}",
        message=f"Use {fake} for it.",
        results=("x" * 19 + " " + fake,),
        part_chars=30,
    )
    sent = json.dumps([body for _, body, _ in judge.sent])
    # No twelve characters of the key in a row, wherever a cut fell.
    assert not [at for at in range(len(fake) - 11) if fake[at : at + 12] in sent]
    assert "The key is " in sent and "Use " in sent


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        ("too big", client.Refused),
        ("error", client.Failed),
        ("one answer too few", client.Failed),
        ("slow", client.Timeout),
    ],
)
def test_a_judge_that_fails_on_a_fact_raises_as_it_does_for_any_request(judge, answer, error):
    judge.answer = answer
    with pytest.raises(error):
        keep(judge, timeout=0.3)


def test_a_failure_in_a_later_request_raises_and_gives_no_probabilities(judge, monkeypatch):
    answers = iter(["scores", "error"])
    real = client._ask

    def flaky(*args):
        judge.answer = next(answers)
        return real(*args)

    monkeypatch.setattr(client, "_ask", flaky)
    with pytest.raises(client.Failed):
        keep(judge, **SMALL)
    assert len(judge.sent) == 2


def test_an_address_that_is_not_http_is_refused_before_a_fact_is_sent():
    with pytest.raises(ValueError, match="not an http or https address"):
        client.keep(
            FACT,
            SAID,
            [SHOWN],
            WORTH,
            SUPPORTS,
            drop_score=0.70,
            support_threshold=0.75,
            part_chars=30000,
            url="file:///etc/hosts",
            key=KEY,
            model=MODEL,
            timeout=2.0,
        )
