"""One LongMemEval question put through the build, and where each note recall then delivers came from.

A run replays a question's history the way Hermes hands a conversation to the memory provider: through
Hermes's own memory manager, session after session in the order of their dates, each user message a turn
that goes to extraction and each session's end one that can write a digest. It then asks the question
through the search `prefetch()` uses, and reads the session and the turn the row behind each result
records, which is what `test_eval_longmemeval.score` counts.

The run itself needs the data file and real models and is not here. What is here runs with the suite: the
extraction model, the digest model, the judge and the Ollama are each a stand-in server on this machine,
the first two reached through Hermes v0.23.1's real auxiliary client, and the store is the throwaway
Postgres of the store tests.
"""

import json
import os
import sys

import psycopg
import pytest
from agent.memory_manager import MemoryManager
from agent.redact import register_redaction_patterns
from agent.runtime_cwd import reset_session_cwd, set_session_cwd
from conftest import AGENT, judge_at, point
from test_digest import ANSWER, DIGEST
from test_eval_longmemeval import note, read, record, said, score
from test_extraction import Model

import custom_build
from custom_build import digest, extraction, write_path

# What a user says in a made-up session, and the fact the stand-in extraction model reads out of it.
SAID_CITY, CITY = "I moved to Lisbon last month.", "The user lives in Lisbon."
SAID_DOG, DOG = "I adopted a dog called Bolt.", "The user has a dog called Bolt."
ASKED = "Where do I live?"


class Reader(Model):
    """The stand-in extraction model: it proposes the facts of each text of `facts` that its request holds."""

    def __init__(self, facts):
        self.facts = facts
        super().__init__()

    @property
    def content(self):
        request = json.dumps(self.sent[-1][1]) if self.sent else ""
        return json.dumps([fact for text, found in self.facts.items() if text in request for fact in found])

    @content.setter
    def content(self, answer):
        """The one fixed answer a `Model` starts with is not this server's."""


@pytest.fixture
def models(tmp_path, monkeypatch):
    """The stand-in extraction model and digest model, each with its task of the profile routed to it."""
    # A key or a proxy from the environment of whoever runs the tests must not come into a request, and
    # Hermes must find no provider of theirs to fall back on with a test's turn.
    for name in list(os.environ):
        if name.upper().endswith(("_API_KEY", "_TOKEN", "_PROXY")):
            monkeypatch.delenv(name)
    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    reader, writer = Reader({SAID_CITY: [CITY], SAID_DOG: [DOG]}), Model()
    writer.content = ANSWER
    lines = ["auxiliary:", "  transient_retries: 0"]
    for task, model in ((extraction.TASK, reader), (digest.TASK, writer)):
        lines += [
            f"  {task}:",
            "    provider: custom",
            f"    base_url: {model.url}",
            "    model: stand-in",
            "    api_key: not-a-key",
            "    timeout: 1",
        ]
    home = tmp_path / "hermes-home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    yield reader, writer
    reader.close()
    writer.close()


@pytest.fixture
def ask(db, models, ollama, judge, tmp_path, monkeypatch):
    """Replay a question on a host whose every outside service is stood in, and give what `replay` gives.

    Hermes's own memory manager holds the provider, started in a primary session, in a workspace outside
    any repository, so that what is stored and what is asked have no project.
    """
    readers = {
        "read_settings": lambda: (AGENT, db["agent"]),
        "read_ollama_url": lambda: ollama.url,
        "read_judge": lambda: judge_at(judge),
    }
    for name, reader in readers.items():
        monkeypatch.setattr(custom_build, "_" + name, reader)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    plain = tmp_path / "plain"
    plain.mkdir()
    token = set_session_cwd(str(plain))
    # The gate keeps each fact; the part that states a fact is known by the user's words, and a note that
    # answers the question by the fact's, so that the support check and the rerank are told apart.
    judge.scores = {
        "worth remembering": 0.9,
        "moved to Lisbon": 0.9,
        "adopted a dog": 0.9,
        "lives in Lisbon": 0.9,
        "has a dog": 0.4,
    }
    ollama.vectors = {CITY: point({0: 1}), DOG: point({1: 1}), DIGEST: point({2: 1}), ASKED: point({0: 1})}
    manager = MemoryManager()
    manager.add_provider(custom_build.CustomBuildProvider())
    manager.initialize_all("eval", platform="cli")
    yield lambda question: replay(question, manager, **readers)
    manager.shutdown_all()
    reset_session_cwd(token)


def chat(*told):
    """A session in which the user says each of `told` and the assistant answers each."""
    return [message for text in told for message in (said("user", text), said("assistant", "Noted."))]


def stored(db):
    """(text, session, turn) of each stored row, the oldest first."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute("select body, session_id, source_turn from memory.facts order by created_at").fetchall()


def test_a_fact_is_delivered_with_the_session_and_the_turn_its_row_records(db, ask):
    sessions = {
        "filler": chat("What is a monad?"),
        "s1": [
            said("user", "Hello."),
            said("assistant", "Hi."),
            said("user", SAID_CITY, True),
            said("assistant", "Ok."),
        ],
    }
    (question,) = read([record(sessions=sessions)])
    delivered = ask(question)
    assert delivered == [note("s1", 2)]
    assert stored(db) == [(CITY, "s1", 2)]
    assert score([question], {"q1": delivered})["all"]["turn"]["recall_at_5"] == 1.0


def test_each_session_counts_its_user_turns_again_from_one(db, ask):
    (question,) = read([record(sessions={"s1": chat("Hello.", SAID_CITY), "s2": chat(SAID_DOG)}, answers=("s1", "s2"))])
    ask(question)
    assert stored(db) == [(CITY, "s1", 2), (DOG, "s2", 1)]


def test_the_notes_are_given_best_first(ask):
    (question,) = read([record(sessions={"s1": chat(SAID_DOG), "s2": chat(SAID_CITY)}, answers=("s2",))])
    assert ask(question) == [note("s2", 1), note("s1", 1)]


def test_the_sessions_are_replayed_in_the_order_of_their_dates_whatever_the_files_order(db, ask):
    late_first = record(
        sessions={"late": chat(SAID_DOG), "early": chat(SAID_CITY)},
        answers=("early",),
        haystack_dates=["2023/05/20 (Sat) 02:21", "2023/05/01 (Mon) 10:00"],
    )
    ask(read([late_first])[0])
    assert [session for _, session, _ in stored(db)] == ["early", "late"]


def test_a_long_sessions_digest_is_delivered_with_its_session_and_no_turn(db, ask, ollama):
    told = [f"Move staging to Postgres 18, step {number}." for number in range(write_path.LONG_SESSION // 2)]
    (question,) = read([record(sessions={"long": chat(*told)}, answers=("long",))])
    ollama.vectors[ASKED] = point({2: 1})
    assert ask(question) == [note("long")]
    assert stored(db) == [(DIGEST, "long", None)]


def test_only_a_messages_role_and_text_reach_the_models(ask, models):
    told = [said("user", SAID_CITY, True), said("assistant", "Noted.", True)]
    told += chat(*(f"Step {number}." for number in range(write_path.LONG_SESSION // 2)))
    (question,) = read([record(sessions={"s1": told})])
    ask(question)
    reader, writer = models
    assert reader.sent and writer.sent
    for server in models:
        assert "has_answer" not in json.dumps([body for _, body, _ in server.sent])


def test_a_search_that_finds_nothing_gives_an_empty_list(db, ask):
    (question,) = read([record("q1_abs", sessions={"s1": chat("What is a monad?")}, answers=())])
    delivered = ask(question)
    assert delivered == [] and stored(db) == []
    assert score([question], {"q1_abs": delivered})["abstention"]["no_note"] == 1.0


def test_a_search_that_fails_gives_its_code_and_never_an_empty_list(ask, ollama):
    (question,) = read([record(sessions={"s1": chat("What is a monad?")})])
    # Nothing is stored, so the Ollama is first asked when the question is.
    ollama.answer = "error"
    delivered = ask(question)
    assert delivered == "embed.unavailable"
    assert score([question], {"q1": delivered})["all"]["failed"] == {"embed.unavailable": 1}


def test_a_turn_not_handed_over_in_time_raises_with_the_questions_id(ask, models, monkeypatch):
    reader, _ = models
    reader.answer = "slow"
    monkeypatch.setattr(sys.modules[__name__], "TURN_SECONDS", 0.01)
    with pytest.raises(TimeoutError, match="q1.*s1"):
        ask(read([record(sessions={"s1": chat(SAID_CITY)})])[0])


def test_a_date_that_cannot_be_read_raises_with_the_questions_id_before_anything_is_handed_over(ask, models):
    (question,) = read([record(sessions={"s1": chat(SAID_CITY)}, haystack_dates=["yesterday"])])
    with pytest.raises(ValueError, match="q1"):
        ask(question)
    reader, _ = models
    assert reader.sent == []
