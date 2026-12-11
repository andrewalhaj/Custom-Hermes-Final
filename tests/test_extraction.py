"""The extraction model call: one turn sent through Hermes's auxiliary client, and the facts it proposes.

Nothing is stood in for Hermes. Each case goes through Hermes v0.23.1's own `call_llm`, routed by the
`auxiliary.custom_build_extraction` block of a throwaway Hermes home to a stand-in server on this machine
that speaks the one endpoint an OpenAI-compatible provider has. Needs Hermes importable.
"""

import http.server
import json
import os
import threading
import time

import pytest
from agent.redact import register_redaction_patterns

import custom_build
from custom_build import extraction

SAID = "From now on use tabs, not spaces, in my Python files."
SHOWN = "$ psql -c 'select version()'\nPostgreSQL 17.2 on x86_64-pc-linux-gnu"
FACTS = ["The user wants tabs, not spaces, in their Python files.", "The user's database runs Postgres 17."]
# Shaped like a Supabase key. A fake value, put together at run time so that no key-shaped literal sits in
# the repository for a secret scanner to flag.
FAKE = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"


class Model:
    """A stand-in for a provider's chat-completions endpoint: how it answers, and what it was sent."""

    def __init__(self):
        self.status = 200
        self.content = json.dumps(FACTS)  # the text of the answer's one message
        self.answer = "chat"  # or "not json", "no choices", "slow"
        self.sent = []  # (path, the body, the Authorization header) of each request
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.sent.append((self.path, body, self.headers.get("Authorization")))
                message = {"role": "assistant", "content": outer.content}
                chat = {
                    "id": "c1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": body["model"],
                    "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
                reply = json.dumps(chat).encode()
                if outer.status != 200:
                    # A provider's refusal can repeat what it was sent.
                    reply = json.dumps({"error": {"message": f"could not read {body['messages']}"}}).encode()
                elif outer.answer == "not json":
                    reply = b"<html>bad gateway</html>"
                elif outer.answer == "no choices":
                    reply = json.dumps({**chat, "choices": []}).encode()
                elif outer.answer == "slow":
                    time.sleep(2.5)
                self.send_response(outer.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(reply)))
                self.end_headers()
                self.wfile.write(reply)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def route(home, model, *, task=extraction.TASK, fallback=None, kind="custom", main=None):
    """Write a Hermes home whose extraction task, or the auxiliary task `task`, goes to `model`.

    From there it falls back to `fallback`, a provider of `kind`. `main` is the server the agent's own model
    is on.
    """
    lines = [
        "auxiliary:",
        "  transient_retries: 0",  # one request for each call, so that a failing case is not asked three times
        f"  {task}:",
        "    provider: custom",
        f"    base_url: {model.url}",
        "    model: stand-in",
        "    api_key: not-a-key",
        "    timeout: 1",
    ]
    if fallback:
        lines += [
            "    fallback_chain:",
            f"      - provider: {kind}",
            f"        base_url: {fallback.url}",
            "        model: another",
            "        api_key: not-a-key",
        ]
    if main:
        lines += ["model:", "  provider: custom", f"  base_url: {main.url}", "  default: main", "  api_key: not-a-key"]
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def models(tmp_path, monkeypatch):
    """Two stand-in servers, the first of which the extraction task is routed to."""
    # A key or a proxy from the environment of whoever runs the tests must not come into a request, and
    # Hermes must find no provider of theirs to fall back on with a test's turn.
    for name in list(os.environ):
        if name.upper().endswith(("_API_KEY", "_TOKEN", "_PROXY")):
            monkeypatch.delenv(name)
    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    first, second = Model(), Model()
    route(tmp_path / "hermes-home", first)
    yield first, second
    first.close()
    second.close()


@pytest.fixture
def model(models):
    return models[0]


def test_the_turn_goes_to_the_routed_model_and_its_facts_come_back(model):
    assert extraction.propose(SAID, [SHOWN]) == FACTS
    ((path, body, authorization),) = model.sent
    assert path == "/v1/chat/completions" and authorization == "Bearer not-a-key" and body["model"] == "stand-in"
    system, user = body["messages"]
    assert system == {"role": "system", "content": extraction.PROMPT}
    assert user["role"] == "user" and json.loads(user["content"]) == {"user": SAID, "tool_results": [SHOWN]}


def test_the_model_is_not_asked_what_a_fact_rests_on():
    # The support check decides that, from the part of the turn that states the fact.
    assert "basis" not in extraction.PROMPT and "user_stated" not in extraction.PROMPT


@pytest.mark.parametrize(
    ("content", "facts"),
    [
        ("[]", []),
        ("```json\n" + json.dumps(FACTS) + "\n```", FACTS),
        ("```\n" + json.dumps(FACTS) + "\n```", FACTS),
        ('  ["  The user prefers tabs.  "]\n', ["The user prefers tabs."]),
    ],
    ids=["nothing to remember", "in a json fence", "in a bare fence", "with space around it"],
)
def test_the_answer_is_read_as_a_list_of_facts(model, content, facts):
    model.content = content
    assert extraction.propose(SAID, [SHOWN]) == facts


def test_a_key_in_the_message_or_in_a_tool_result_does_not_leave_the_host(model):
    extraction.propose(f"Use {FAKE} for it.", [f"SUPABASE_KEY={FAKE}", SHOWN])
    sent = json.dumps([body for _, body, _ in model.sent])
    assert FAKE not in sent and "Use " in sent and "SUPABASE_KEY=" in sent


def refused_or_failed(error):
    """What the caller records: the error's code, with nothing of the turn or the answer in its text."""
    text = str(error.value)
    assert "tabs" not in text and "PostgreSQL" not in text and "127.0.0.1" not in text and "not-a-key" not in text
    # Hermes's and the provider's own errors quote what was sent and answered, so none is carried along.
    assert error.value.__cause__ is None and error.value.__context__ is None
    return error.value.code


@pytest.mark.parametrize("status", [401, 402, 403])
def test_a_provider_that_refuses_the_account_is_told_apart(model, status):
    model.status = status
    with pytest.raises(extraction.Refused) as error:
        extraction.propose(SAID, [SHOWN])
    assert refused_or_failed(error) == "extract.refused"
    assert len(model.sent) == 1


@pytest.mark.parametrize("status", [400, 429, 500])
def test_any_other_refusal_of_the_request_is_a_failure(model, status):
    model.status = status
    with pytest.raises(extraction.Failed) as error:
        extraction.propose(SAID, [SHOWN])
    assert refused_or_failed(error) == "extract.error" and not isinstance(error.value, extraction.Refused)
    assert len(model.sent) == 1


@pytest.mark.parametrize("answer", ["not json", "no choices", "slow"])
def test_a_provider_that_does_not_answer_with_a_chat_is_a_failure(model, answer):
    model.answer = answer
    with pytest.raises(extraction.Failed) as error:
        extraction.propose(SAID, [SHOWN])
    assert refused_or_failed(error) == "extract.error"


def test_a_provider_that_cannot_be_reached_is_a_failure(model):
    model.close()
    with pytest.raises(extraction.Failed) as error:
        extraction.propose(SAID, [SHOWN])
    assert refused_or_failed(error) == "extract.error"


@pytest.mark.parametrize(
    ("content", "fact"),
    [
        ('["The key file ends in \\u0000 on disk."]', "The key file ends in  on disk."),
        ('["The log shows \\ud83d at line 4."]', "The log shows ? at line 4."),
    ],
    ids=["a NUL", "half of a surrogate pair"],
)
def test_a_character_the_store_cannot_take_is_cleaned_out_of_a_fact(model, content, fact):
    # Written as an escape in the model's JSON, each is a character once the answer is read, and the
    # store's driver refuses a text that holds either.
    model.content = content
    assert extraction.propose(SAID, [SHOWN]) == [fact]


def test_a_fact_of_nothing_but_a_nul_is_a_blank_one(model):
    model.content = '["The user prefers tabs.", "\\u0000"]'
    with pytest.raises(extraction.Failed) as error:
        extraction.propose(SAID, [SHOWN])
    assert refused_or_failed(error) == "extract.error"


@pytest.mark.parametrize(
    "content",
    [
        "",
        "I found nothing worth remembering.",
        '{"facts": []}',
        '["The user prefers tabs.", 7]',
        '["The user prefers tabs.", "  "]',
        '"The user prefers tabs."',
    ],
    ids=["no text", "prose", "an object", "a number among them", "a blank among them", "one text, not a list"],
)
def test_an_answer_that_is_not_a_list_of_facts_is_a_failure_and_not_an_empty_list(model, content):
    model.content = content
    with pytest.raises(extraction.Failed) as error:
        extraction.propose(SAID, [SHOWN])
    assert refused_or_failed(error) == "extract.error"
    assert len(model.sent) == 1


@pytest.mark.parametrize(
    ("status", "error", "code"),
    # Hermes v0.23.1 goes on to a task's next provider after a server error or a payment error, and after
    # a 401 only to a provider of another kind: after one of the same kind it raises the refusal itself.
    [
        (500, extraction.Failed, "extract.error"),
        (402, extraction.Refused, "extract.refused"),
        (401, extraction.Refused, "extract.refused"),
        (403, extraction.Refused, "extract.refused"),
    ],
    ids=["after a failure", "after a refused payment", "after a refused sign-in", "after a forbidden one"],
)
def test_an_answer_hermes_took_from_another_provider_is_discarded(models, tmp_path, status, error, code):
    first, second = models
    route(tmp_path / "hermes-home", first, fallback=second, kind="ollama")
    first.status = status
    with pytest.raises(error) as raised:
        extraction.propose(SAID, [SHOWN])
    assert refused_or_failed(raised) == code
    # The other provider did answer, with facts: they are what is thrown away.
    assert len(first.sent) == 1 and len(second.sent) == 1


def test_an_answer_from_the_agents_own_model_is_discarded_too(models, tmp_path):
    # With no next provider of the task's own, Hermes goes on to the provider the agent itself talks to.
    first, second = models
    route(tmp_path / "hermes-home", first, main=second)
    first.status = 500
    with pytest.raises(extraction.Failed) as error:
        extraction.propose(SAID, [SHOWN])
    assert refused_or_failed(error) == "extract.error" and len(first.sent) == 1 and len(second.sent) == 1


def test_the_default_route_without_its_provider_is_a_failure_and_sends_the_turn_nowhere(models, tmp_path):
    # A host on the task's default route where the subscription's provider plugin is not installed, which
    # is how the tests run: the agent's own model is there to fall back on, and is not asked.
    first, second = models
    route(tmp_path / "hermes-home", first, main=second)
    config = tmp_path / "hermes-home" / "config.yaml"
    text = config.read_text(encoding="utf-8")
    custom = f"    provider: custom\n    base_url: {first.url}\n    model: stand-in\n    api_key: not-a-key\n"
    assert custom in text
    config.write_text(
        text.replace(custom, "".join(f"    {name}: {value}\n" for name, value in extraction.DEFAULTS.items())),
        encoding="utf-8",
    )
    with pytest.raises(extraction.Failed) as error:
        extraction.propose(SAID, [SHOWN])
    assert refused_or_failed(error) == "extract.error" and first.sent == [] and second.sent == []


def test_the_task_carries_the_route_the_first_deployment_uses():
    assert extraction.TASK == "custom_build_extraction"
    assert extraction.DEFAULTS == {"provider": "claude-subscription-directsdk-experimental", "model": "haiku"}
