"""The digest model call: a session's transcript sent through Hermes's auxiliary client, and the digest it writes.

Nothing is stood in for Hermes. Each case that asks the model goes through Hermes v0.23.1's own `call_llm`,
routed by the `auxiliary.custom_build_digest` block of a throwaway Hermes home to a stand-in server on this
machine. Needs Hermes importable.
"""

import json
import os

import pytest
from agent.redact import register_redaction_patterns
from test_extraction import FAKE, Model, route

import custom_build
from custom_build import digest, extraction, write_path

SUMMARY = "Staging was moved to Postgres 18, and the replica was left on 17."
OPEN = ["Move the replica to Postgres 18.", "Drop the old cluster once the replica is moved."]
ANSWER = json.dumps({"summary": SUMMARY, "open_items": OPEN})
DIGEST = SUMMARY + "\n\nOpen items:\n- " + OPEN[0] + "\n- " + OPEN[1]
ASKED = {"role": "user", "content": "Move staging to Postgres 18."}
SHOWN = {"role": "tool", "content": "pg_upgrade: the cluster is on 18"}
SESSION = [
    {"role": "system", "content": "You are an agent with a terminal."},
    ASKED,
    {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]},  # a call, with nothing said
    SHOWN,
    {"role": "assistant", "content": [{"type": "text", "text": "Staging is on 18."}, {"type": "image_url"}]},
    {"role": "user", "content": None},
]
# What the model is to read of SESSION: no system prompt, no message without text, a message in parts as its text.
READ = [ASKED, SHOWN, {"role": "assistant", "content": "Staging is on 18."}]


def read(messages):
    """What the model is given of `messages`."""
    return digest.transcript(messages).rows


def write(messages):
    """The digest the model writes of `messages`, as a session's end asks for it."""
    return digest.write(read(messages))


@pytest.fixture
def models(tmp_path, monkeypatch):
    """Two stand-in servers, the first of which the digest task is routed to."""
    # A key or a proxy from the environment of whoever runs the tests must not come into a request, and
    # Hermes must find no provider of theirs to fall back on with a test's transcript.
    for name in list(os.environ):
        if name.upper().endswith(("_API_KEY", "_TOKEN", "_PROXY")):
            monkeypatch.delenv(name)
    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    first, second = Model(), Model()
    first.content = ANSWER
    route(tmp_path / "hermes-home", first, task=digest.TASK)
    yield first, second
    first.close()
    second.close()


@pytest.fixture
def model(models):
    return models[0]


# What is sent, and what comes back


def test_the_transcript_goes_to_the_routed_model_and_its_digest_comes_back(model):
    assert write(SESSION) == DIGEST
    ((path, body, authorization),) = model.sent
    assert path == "/v1/chat/completions" and authorization == "Bearer not-a-key" and body["model"] == "stand-in"
    system, user = body["messages"]
    assert system == {"role": "system", "content": digest.PROMPT}
    assert user["role"] == "user" and json.loads(user["content"]) == READ


def test_the_task_is_the_digests_own():
    assert digest.TASK == "custom_build_digest"


@pytest.mark.parametrize(
    ("content", "written"),
    [
        (json.dumps({"summary": SUMMARY, "open_items": []}), SUMMARY),
        ("```json\n" + ANSWER + "\n```", DIGEST),
        ("```\n" + ANSWER + "\n```", DIGEST),
        (json.dumps({"summary": f"  {SUMMARY}\n", "open_items": [f"  {OPEN[0]} ", OPEN[1]]}) + "\n", DIGEST),
    ],
    ids=["nothing left open", "in a json fence", "in a bare fence", "with space around it"],
)
def test_the_answer_is_read_as_a_summary_and_its_open_items(model, content, written):
    model.content = content
    assert write(SESSION) == written


def test_an_open_item_is_written_on_one_line(model):
    # Left with its line break, one item reads as two in the list, or as a line with no dash.
    model.content = json.dumps({"summary": SUMMARY, "open_items": ["Move the replica\n- to Postgres 18.", OPEN[1]]})
    assert write(SESSION) == SUMMARY + "\n\nOpen items:\n- Move the replica - to Postgres 18.\n- " + OPEN[1]


@pytest.mark.parametrize(
    ("content", "written"),
    [
        ('{"summary": "Staging was moved\\u0000 to 18.", "open_items": []}', "Staging was moved to 18."),
        (
            '{"summary": "Staging was moved to 18.", "open_items": ["Move the replica \\ud83d too."]}',
            "Staging was moved to 18.\n\nOpen items:\n- Move the replica ? too.",
        ),
        ('{"summary": "Staging was moved \\ud83d to 18.", "open_items": []}', "Staging was moved ? to 18."),
        (
            '{"summary": "Staging was moved to 18.", "open_items": ["Move the replica\\u0000 too."]}',
            "Staging was moved to 18.\n\nOpen items:\n- Move the replica too.",
        ),
    ],
    ids=[
        "a NUL in the summary",
        "half of a surrogate pair in an open item",
        "half of a surrogate pair in the summary",
        "a NUL in an open item",
    ],
)
def test_a_character_the_store_cannot_take_is_cleaned_out_of_a_digest(model, content, written):
    model.content = content
    assert write(SESSION) == written


@pytest.mark.parametrize(
    "content",
    [
        '{"summary": "\\u0000", "open_items": []}',
        '{"summary": "Staging was moved to 18.", "open_items": ["\\u0000"]}',
    ],
    ids=["the summary", "an open item"],
)
def test_a_summary_or_an_open_item_of_nothing_but_a_nul_is_a_blank_one(model, content):
    model.content = content
    with pytest.raises(digest.Failed) as error:
        write(SESSION)
    assert refused_or_failed(error) == "digest.error"


def test_a_message_is_sent_as_it_is_written_and_not_escaped(model):
    # Escaped to ASCII, each letter here would go out as six characters, and the cap would bound a sixth
    # of what is sent.
    said_in_arabic = {"role": "user", "content": "انقل قاعدة البيانات إلى الإصدار 18"}
    write([said_in_arabic])
    ((_, body, _),) = model.sent
    (_, user) = body["messages"]
    assert said_in_arabic["content"] in user["content"] and json.loads(user["content"]) == [said_in_arabic]


def test_a_character_that_cannot_be_encoded_does_not_stop_the_digest(model):
    # Half of a pair, as a bad paste or a tool's undecodable output leaves it: no request can carry it.
    digest_of = write([{"role": "tool", "content": "The build log ends in \ud83d and exit code 0."}])
    assert digest_of == DIGEST
    ((_, body, _),) = model.sent
    (read,) = json.loads(body["messages"][1]["content"])
    assert read["content"].startswith("The build log ends in ") and read["content"].endswith(" and exit code 0.")


def test_a_key_in_a_message_does_not_leave_the_host(model):
    write([{"role": "user", "content": f"Use {FAKE} for it."}, {"role": "tool", "content": f"KEY={FAKE}"}])
    sent = json.dumps([body for _, body, _ in model.sent])
    assert FAKE not in sent and "Use " in sent and "KEY=" in sent


# The transcript the model reads


def test_the_transcript_leaves_out_system_prompts_and_messages_with_no_text():
    assert read(SESSION) == READ
    assert read(None) == [] and read([]) == []


def test_a_message_of_nothing_but_space_has_no_text():
    assert read([ASKED, {"role": "assistant", "content": "  \n"}, SHOWN]) == [ASKED, SHOWN]


def said(number):
    return {"role": "user", "content": f"message {number:02} of the session"}  # 25 characters


def test_a_transcript_over_the_cap_keeps_its_newest_messages_whole(monkeypatch):
    # Room for two messages and part of a third, which is left out and not cut.
    monkeypatch.setattr(digest, "MAX_CHARS", 60)
    assert read([said(number) for number in range(1, 6)]) == [said(4), said(5)]


def test_a_newest_message_over_the_cap_alone_is_cut_and_not_left_out(monkeypatch):
    monkeypatch.setattr(digest, "MAX_CHARS", 10)
    assert read([said(1), said(2)]) == [{"role": "user", "content": "message 02"}]


def test_a_message_is_redacted_before_it_is_cut(monkeypatch):
    # Cut first, the key's first half is no key to the redactor, and would be sent as it is.
    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    monkeypatch.setattr(digest, "MAX_CHARS", 25)
    (row,) = read([{"role": "tool", "content": FAKE}])
    assert row["content"] and FAKE[10:25] not in row["content"]


# One message's bound


def bound(monkeypatch, chars, head, tail):
    monkeypatch.setattr(write_path, "MESSAGE_CHARS", chars)
    monkeypatch.setattr(write_path, "MESSAGE_HEAD", head)
    monkeypatch.setattr(write_path, "MESSAGE_TAIL", tail)


def test_a_message_over_its_bound_keeps_its_start_and_its_end_and_says_what_was_left_out(monkeypatch):
    bound(monkeypatch, 40, 10, 5)
    printed = "pg_upgrade " + "." * 30 + " done"
    (row,) = read([{"role": "tool", "content": printed}])
    assert row == {"role": "tool", "content": "pg_upgrade\n[31 characters of this message left out]\n done"}


@pytest.mark.parametrize(("length", "whole"), [(5999, True), (6000, True), (6001, False)])
def test_a_message_is_bounded_only_over_six_thousand_characters(length, whole):
    (row,) = read([{"role": "tool", "content": "x" * length}])
    assert (row["content"] == "x" * length) is whole and len(row["content"]) <= length


def test_a_transcript_says_how_many_of_its_messages_were_bounded():
    over = {"role": "tool", "content": "x" * (write_path.MESSAGE_CHARS + 1)}
    assert digest.transcript([ASKED, over, SHOWN, over]).bounded == 2
    assert digest.transcript(SESSION).bounded == 0 and digest.transcript(None).bounded == 0


def test_a_bounded_message_the_cap_leaves_out_is_not_counted(monkeypatch):
    monkeypatch.setattr(digest, "MAX_CHARS", 20)
    over = {"role": "tool", "content": "x" * (write_path.MESSAGE_CHARS + 1)}
    # The newest message fills the cap, so the bounded one before it is not sent.
    assert digest.transcript([over, {"role": "user", "content": "y" * 20}]).bounded == 0


def test_a_message_of_nothing_but_space_over_the_bound_is_still_left_out():
    # Bounded before it is looked at, it would be sent as blank lines around a note that something was cut.
    assert read([ASKED, {"role": "tool", "content": "\n" * 7000}, SHOWN]) == [ASKED, SHOWN]


def test_large_messages_near_a_sessions_end_do_not_push_out_what_came_before():
    # Unbounded, the cap over the whole has room for two of these three tool results, and everything before
    # the one that does not fit is left out with it: the model would read the session from its last lines.
    shown = [{"role": "tool", "content": f"result {number} " + "." * 90_000} for number in range(3)]
    session = [ASKED, *shown, {"role": "user", "content": "Thanks, done."}]
    kept = read(session)
    assert len(kept) == 5 and kept[0] == ASKED and kept[-1] == session[-1]


def test_a_key_is_redacted_before_its_message_is_bounded(monkeypatch):
    # Bounded first, the start would end inside the key, and half a key is no key to the redactor.
    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    bound(monkeypatch, 30, 15, 5)
    (row,) = read([{"role": "tool", "content": FAKE + " is the key of the staging project"}])
    assert row["content"] and FAKE[10:15] not in row["content"]


# Which sessions get a digest


@pytest.mark.parametrize(("count", "long"), [(19, False), (20, True), (21, True)])
def test_a_session_is_long_at_twenty_messages_not_counting_system_prompts(count, long):
    system = {"role": "system", "content": "You are an agent with a terminal."}
    assert digest.is_long([system, *[said(number) for number in range(count)], system]) is long


def test_a_session_with_no_messages_is_not_long():
    assert digest.is_long(None) is False and digest.is_long([]) is False


# The call's failures, each raised with its code and with nothing of the session in it


def refused_or_failed(error):
    """What the caller records: the error's code, with nothing of the transcript or the answer in its text."""
    text = str(error.value)
    assert "staging" not in text.lower() and "pg_upgrade" not in text and "127.0.0.1" not in text
    assert "not-a-key" not in text
    # Hermes's and the provider's own errors quote what was sent and answered, so none is carried along.
    assert error.value.__cause__ is None and error.value.__context__ is None
    return error.value.code


@pytest.mark.parametrize("status", [401, 402, 403])
def test_a_provider_that_refuses_the_account_is_told_apart(model, status):
    model.status = status
    with pytest.raises(digest.Refused) as error:
        write(SESSION)
    assert refused_or_failed(error) == "digest.refused"
    assert len(model.sent) == 1


@pytest.mark.parametrize("status", [400, 429, 500])
def test_any_other_refusal_of_the_request_is_a_failure(model, status):
    model.status = status
    with pytest.raises(digest.Failed) as error:
        write(SESSION)
    assert refused_or_failed(error) == "digest.error" and not isinstance(error.value, digest.Refused)
    assert len(model.sent) == 1


@pytest.mark.parametrize("answer", ["not json", "no choices", "slow"])
def test_a_provider_that_does_not_answer_with_a_chat_is_a_failure(model, answer):
    model.answer = answer
    with pytest.raises(digest.Failed) as error:
        write(SESSION)
    assert refused_or_failed(error) == "digest.error"


def test_a_provider_that_cannot_be_reached_is_a_failure(model):
    model.close()
    with pytest.raises(digest.Failed) as error:
        write(SESSION)
    assert refused_or_failed(error) == "digest.error"


@pytest.mark.parametrize(
    "content",
    [
        "",
        "Staging was moved to Postgres 18.",
        json.dumps([SUMMARY]),
        json.dumps({"open_items": OPEN}),
        json.dumps({"summary": "  ", "open_items": OPEN}),
        json.dumps({"summary": 18, "open_items": OPEN}),
        json.dumps({"summary": SUMMARY}),
        json.dumps({"summary": SUMMARY, "open_items": OPEN[0]}),
        json.dumps({"summary": SUMMARY, "open_items": [OPEN[0], 7]}),
        json.dumps({"summary": SUMMARY, "open_items": [OPEN[0], "  "]}),
    ],
    ids=[
        "no text",
        "prose",
        "a list",
        "no summary",
        "a blank summary",
        "a summary that is a number",
        "no open items named",
        "open items as one text",
        "a number among them",
        "a blank among them",
    ],
)
def test_an_answer_that_is_not_a_digest_is_a_failure_and_not_an_empty_digest(model, content):
    model.content = content
    with pytest.raises(digest.Failed) as error:
        write(SESSION)
    assert refused_or_failed(error) == "digest.error"
    assert len(model.sent) == 1


@pytest.mark.parametrize(
    ("status", "error", "code"),
    # Hermes v0.23.1 goes on to a task's next provider after a server error or a payment error, and after
    # a 401 only to a provider of another kind: after one of the same kind it raises the refusal itself.
    [
        (500, digest.Failed, "digest.error"),
        (402, digest.Refused, "digest.refused"),
        (401, digest.Refused, "digest.refused"),
        (403, digest.Refused, "digest.refused"),
    ],
    ids=["after a failure", "after a refused payment", "after a refused sign-in", "after a forbidden one"],
)
def test_an_answer_hermes_took_from_another_provider_is_discarded(models, tmp_path, status, error, code):
    first, second = models
    second.content = ANSWER
    route(tmp_path / "hermes-home", first, task=digest.TASK, fallback=second, kind="ollama")
    first.status = status
    with pytest.raises(error) as raised:
        write(SESSION)
    assert refused_or_failed(raised) == code
    # The other provider did answer, with a digest: it is what is thrown away.
    assert len(first.sent) == 1 and len(second.sent) == 1


def test_an_answer_from_the_agents_own_model_is_discarded_too(models, tmp_path):
    # With no next provider of the task's own, Hermes goes on to the provider the agent itself talks to.
    first, second = models
    second.content = ANSWER
    route(tmp_path / "hermes-home", first, task=digest.TASK, main=second)
    first.status = 500
    with pytest.raises(digest.Failed) as error:
        write(SESSION)
    assert refused_or_failed(error) == "digest.error" and len(first.sent) == 1 and len(second.sent) == 1


def test_the_default_route_without_its_provider_is_a_failure_and_sends_the_transcript_nowhere(models, tmp_path):
    # The route the task follows on a first deployment, where the subscription's provider plugin is not
    # installed, which is how the tests run: the agent's own model is there to fall back on, and is not asked.
    first, second = models
    route(tmp_path / "hermes-home", first, task=digest.TASK, main=second)
    config = tmp_path / "hermes-home" / "config.yaml"
    text = config.read_text(encoding="utf-8")
    custom = f"    provider: custom\n    base_url: {first.url}\n    model: stand-in\n    api_key: not-a-key\n"
    assert custom in text
    config.write_text(
        text.replace(custom, "".join(f"    {name}: {value}\n" for name, value in extraction.DEFAULTS.items())),
        encoding="utf-8",
    )
    with pytest.raises(digest.Failed) as error:
        write(SESSION)
    assert refused_or_failed(error) == "digest.error" and first.sent == [] and second.sent == []
