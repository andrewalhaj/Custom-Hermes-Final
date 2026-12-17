"""One LongMemEval question put through the build, and where each note recall then delivers came from.

A run replays a question's history the way Hermes hands a conversation to the memory provider: through
Hermes's own memory manager, session after session in the order of their dates, each user message a turn
that goes to extraction and each session's end one that can write a digest. It then asks the question
through the search `prefetch()` uses, and reads the session and the turn the row behind each result
records, which is what `test_eval_longmemeval.score` counts. `trace` then reads what the question's store
says of that replay: the failures recorded in it, the turns that left nothing in it, and the stage at
which a missed question was lost.

`run` takes a list of questions through all of it, each in a store and a Hermes home of its own, and
writes the report. The measurement itself needs the data file and real models and is not here. What is
here runs with the suite: the extraction model, the digest model, the judge and the Ollama are each a
stand-in server on this machine, the first two reached through Hermes v0.23.1's real auxiliary client,
and the store is the throwaway Postgres of the store tests.
"""

import collections
import concurrent.futures
import contextlib
import datetime
import errno
import functools
import json
import multiprocessing
import os
import pathlib
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import unittest.mock

import psycopg
import pytest
from agent.memory_manager import MemoryManager
from agent.redact import register_redaction_patterns
from agent.runtime_cwd import reset_session_cwd, scoped_session_cwd, set_session_cwd
from conftest import AGENT, MIGRATIONS, database, judge_at, point
from test_digest import ANSWER, DIGEST
from test_eval_longmemeval import note, read, record, said, score, scored
from test_extraction import FAKE, Model

import custom_build
from custom_build import digest, embedding, extraction, failures, project, search, settings, write_path
from custom_build import judge as judge_client

# How the data file writes a session's date, as in "2023/05/20 (Sat) 02:21".
DATES = "%Y/%m/%d (%a) %H:%M"
# Seconds the replay waits for a turn Hermes hands over on its background worker: the extraction model's
# call, then for each fact it proposes the judge and three requests to the Ollama.
TURN_SECONDS = 600.0
# The session the question is asked in, which is none of the history's.
ASKING = "asking"


def replay(question, manager, *, read_settings, read_ollama_url, read_judge):
    """Put one question's history through the provider, ask the question, and say where each note came from.

    `question` is one of `test_eval_longmemeval.read`'s. `manager` is Hermes's memory manager with the
    provider started in a primary session, whose workspace the caller has set. The sessions go in the
    order of their dates: for each, a switch to it with the turns counted again from 1, each user
    message as a turn that is started and then handed over with its reply and the session's messages so
    far, each handing over waited for, and the session's end. Only a message's role and text are
    handed over. The question is then asked through `search.find`, the search `prefetch()` uses, which
    names each result's row; the 6 seconds `prefetch()` itself waits are not replayed. A failure inside the
    provider is recorded by the provider and not raised here, as on a host.

    Returns: what `test_eval_longmemeval.score` takes for the question: the notes delivered, best first,
        each as the `session` and the `turn` its row records, a digest's turn being None, and `[]` when the
        search found nothing; or, as text, the code of the failure the search recorded.
    Raises: ValueError for a session's date that is not written as DATES, before anything is handed over,
        and TimeoutError for a turn not handed over in TURN_SECONDS, each naming the question; and what
        `search.find` and the read of the rows raise.
    """
    try:
        sessions = sorted(question["sessions"], key=lambda one: datetime.datetime.strptime(one["date"], DATES))
    except ValueError as unread:
        raise ValueError(f"{question['id']}: a session's date is not written as {DATES!r}") from unread
    for session in sessions:
        manager.on_session_switch(session["id"], reset=True)
        messages = [{"role": message["role"], "content": message["content"]} for message in session["messages"]]
        turn = 0
        for place, message in enumerate(messages):
            if message["role"] != "user":
                continue
            turn += 1
            # The turn ends where the user speaks next, and what the assistant said until then is its reply.
            ends = next((later for later in range(place + 1, len(messages)) if messages[later]["role"] == "user"), None)
            reply = "\n".join(
                spoken["content"] for spoken in messages[place + 1 : ends] if spoken["role"] == "assistant"
            )
            manager.on_turn_start(turn, message["content"])
            manager.sync_all(message["content"], reply, session_id=session["id"], messages=messages[:ends])
            if not manager.flush_pending(timeout=TURN_SECONDS):
                raise TimeoutError(
                    f"{question['id']}: turn {turn} of session {session['id']} was not handed over"
                    f" in {TURN_SECONDS} seconds"
                )
        manager.on_session_end(messages)
    found = search.find(
        question["question"],
        session_id=ASKING,
        read_settings=read_settings,
        read_ollama_url=read_ollama_url,
        read_judge=read_judge,
    )
    if isinstance(found, str):
        return found
    _, database_url = read_settings()
    with psycopg.connect(database_url, autocommit=True) as conn:
        rows = {
            row: {"session": its_session, "turn": its_turn}
            for row, its_session, its_turn in conn.execute(
                "select id::text, session_id, source_turn from memory.facts where id = any(%s::uuid[])",
                ([fact["id"] for fact in found],),
            )
        }
    return [rows[fact["id"]] for fact in found]


# What an `extract.turn` event counts of the facts proposed from its turn.
COUNTED = ("proposed", "stored", "held", "dropped", "unsupported", "undecided", "failed")
# What a turn handed over leaves under its session, one row of one of them: that it went through
# extraction, that the model failed on it, or that it crashed. A turn whose store could not be opened
# leaves none.
TURN_EVENTS = ("extract.turn", "extract.refused", "extract.error", "unhandled")


class NotRecallsPool(RuntimeError):
    """The pool a trace read again is not the one recall had: a delivered note is from no row of it."""


def trace(question, delivered, *, read_settings, read_ollama_url, read_judge):
    """What the store says of one question's replay: its failures, and the stage a miss was lost at.

    `delivered` is what `replay` gave for `question`, so at most `search.RESULTS` notes. The store holds
    that replay and nothing else, and is read as the machine's login, in the workspace the replay ran
    in, which the caller has left set. A question is missed when it is answerable and none of its notes
    is from an evidence session. For a miss with a current row, recall's pool is read again through
    `search.facts` with the question's own vector, and for a row in it the judge is asked once more
    about that pool, unless the store records that the search's rerank fell back; its answer can differ
    slightly from the one the rerank got.

    Returns: `failed`, how many events were recorded as failed outside the session the question was
        asked in, by code; `unrecorded`, how many turns of the history left none of TURN_EVENTS, a
        session's user messages that hold text counted against its rows of them; `extraction`, the
        counts COUNTED of the evidence sessions' `extract.turn` events, summed; and `stage`, None for a
        question that was not missed, else the furthest any row of an evidence session got:
        recall_failed    recall reported a failure
        write_failed     no row was ever stored, and a failure is on record for an evidence session
        write_unrecorded no row was ever stored, no failure is on record for an evidence session, and
                         a turn of one left no event
        not_proposed     no row was ever stored, and no fact was proposed from an evidence session
        not_kept         no row was ever stored, though facts were proposed; `extraction` says why
        replaced         rows were stored and none is current
        not_in_pool      a row is current and none is in recall's pool
        rerank_fallback  a row is in the pool, and the ask kept the fused order, its rerank having fallen back
        under_floor      a row is in the pool, and the judge scores each under the rerank's floor
        outranked        a row is in the pool and scores at the floor or over it
    Raises: NotRecallsPool, naming the question, when a delivered note is not from a row of the pool read
        again, which is then not the pool recall had; and what psycopg, `embedding.for_store`,
        `search.facts`, `project.current` and `judge.relevance` raise.
    """
    evidence = set(question["evidence_sessions"])
    _, database_url = read_settings()
    with psycopg.connect(database_url, autocommit=True) as conn:
        events = conn.execute("select code, result, session_id, detail from memory.events").fetchall()
        rows = conn.execute(
            "select id::text, session_id, source_turn, superseded_by is null and retired_at is null from memory.facts"
        ).fetchall()
        failed = [(code, session) for code, result, session, _ in events if result == "failed" and session != ASKING]
        turns = [detail for code, _, session, detail in events if code == "extract.turn" and session in evidence]
        codes = [code for code, _ in failed]
        handed = collections.Counter(
            session["id"]
            for session in question["sessions"]
            for message in session["messages"]
            # Hermes v0.23.1 hands no turn over for a message with no text.
            if message["role"] == "user" and message["content"]
        )
        # A Counter's difference keeps only the sessions with turns left over, each with how many.
        unrecorded = handed - collections.Counter(session for code, _, session, _ in events if code in TURN_EVENTS)
        read_back = {
            "failed": {code: codes.count(code) for code in dict.fromkeys(codes)},
            "unrecorded": unrecorded.total(),
            "stage": None,
            "extraction": {count: sum(turn[count] for turn in turns) for count in COUNTED},
        }
        stored = {row for row, session, _, _ in rows if session in evidence}
        current = {row for row, session, _, live in rows if session in evidence and live}
        if question["abstention"]:
            return read_back
        if isinstance(delivered, str):
            return {**read_back, "stage": "recall_failed"}
        if any(found["session"] in evidence for found in delivered):
            return read_back
        if not stored:
            if any(session in evidence for _, session in failed):
                return {**read_back, "stage": "write_failed"}
            if any(session in evidence for session in unrecorded):
                return {**read_back, "stage": "write_unrecorded"}
            return {**read_back, "stage": "not_kept" if read_back["extraction"]["proposed"] else "not_proposed"}
        if not current:
            return {**read_back, "stage": "replaced"}
        # Redacted and cut as `search.find` does, so that the pool is the one it had.
        query = failures.redact(question["question"])
        vector = embedding.for_store(
            conn, read_ollama_url(), query[: search.QUERY_CHARS], timeout=embedding.EMBED_SECONDS
        )[0]
        pool = search.facts(conn, query, vector, project.current())
    where = {row: {"session": session, "turn": turn} for row, session, turn, _ in rows}
    if any(found not in [where[fact["id"]] for fact in pool] for found in delivered):
        raise NotRecallsPool(f"{question['id']}: a delivered note is not from the pool read again")
    if not any(fact["id"] in current for fact in pool):
        return {**read_back, "stage": "not_in_pool"}
    if any(code == "rerank.fallback" for code, _, _, _ in events):
        return {**read_back, "stage": "rerank_fallback"}
    at = read_judge()
    scores = judge_client.relevance(
        query,
        [fact["fact"] for fact in pool],
        write_path.RERANK_QUESTION,
        url=at.url,
        key=at.key,
        model=at.model,
        timeout=judge_client.DEADLINE,
    )
    best = max(score for fact, score in zip(pool, scores, strict=True) if fact["id"] in current)
    return {**read_back, "stage": "under_floor" if best < write_path.RERANK_FLOOR else "outranked"}


# How one question's replay or trace can fail and leave the next question worth running: a turn not
# handed over in time, the store, the Ollama or the judge failing where the eval itself calls them, and
# a pool read again that is not recall's. The judge client's timeout is not one of its Failed.
QUESTION_ERRORS = (
    TimeoutError,
    NotRecallsPool,
    psycopg.Error,
    embedding.Unavailable,
    embedding.Mismatch,
    judge_client.Failed,
    judge_client.Timeout,
)
ROOT = pathlib.Path(__file__).resolve().parent.parent


def run(questions, *, home, read_ollama_url, read_judge, out):
    """Replay each of `questions` in a store and a Hermes home of its own, and report what recall delivered.

    The questions go one after another. Each gets a throwaway database on the server TEST_DATABASE_URL
    names, with every migration applied and a machine's login; a copy of the folder `home`, a Hermes home
    that holds the routes of the extraction and the digest tasks; a workspace outside any repository; and
    a process of its own, in which the provider is started in a primary session and its settings are that
    store, `read_ollama_url` and `read_judge`, whatever the home or the environment says. The store, its
    roles and the copy are removed once that process has ended, and `home` is never written to. Only its
    replay and its trace can fail a question: a store or a home that cannot be made, or put away, ends
    the run, and so does a process that dies. Nothing bounds how long a question's process may take, so one
    that hangs holds the run. Each process imports the caller's main module again, so a
    script that calls this keeps its own work under `if __name__ == "__main__"`.

    Returns: the report, also written as JSON to the file `out`, when the run ends and when it crashes:
        `commit`, marked "-dirty" when the working tree holds an uncommitted change; `judge`, its model;
        `embedding`, the builds the stores held; `asked`, the ids in the order they ran; `each`, for a
        question that ran through, what `replay` delivered and its `trace`; `errors`, for one whose
        replay or trace failed as QUESTION_ERRORS names, the class of its error; `scores`, what `score`
        gives over the questions that ran through; and `finished`, False when the run did not get
        through its list.
    Raises: after the report is written, whatever a replay or a trace raises that QUESTION_ERRORS does
        not name; BrokenProcessPool for a question whose process died, or raised an error that cannot be
        rebuilt here, which its cause then shows; and whatever making or putting away a question's store
        and home raises, as `database` on a server that already has one of the roles it makes.
    """
    # Read before any question: the provider's own readers read Hermes's home, which is then still this run's.
    ollama_url, at = read_ollama_url(), read_judge()
    report = {
        # Marked when the working tree is not the commit's, so that numbers are never put down to a
        # commit that did not make them.
        "commit": subprocess.run(
            ["git", "-C", str(ROOT), "describe", "--always", "--dirty", "--abbrev=40"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "judge": at.model,
        "embedding": [],
        "asked": [],
        "each": {},
        "errors": {},
        "finished": False,
    }
    try:
        for question in questions:
            report["asked"].append(question["id"])
            with tempfile.TemporaryDirectory() as folder, contextlib.contextmanager(database)(MIGRATIONS) as store:
                own = pathlib.Path(folder)
                shutil.copytree(home, own / "home")
                (own / "workspace").mkdir()
                # Started fresh and not forked, so that it holds nothing of this process or of another
                # question, and with its home named before it starts: Hermes reads its home as it is
                # imported, for the providers installed there, and adds to it what it lacks. Leaving the
                # block waits for the process to end, with any turn still running in it.
                with (
                    unittest.mock.patch.dict(os.environ, HERMES_HOME=str(own / "home")),
                    concurrent.futures.ProcessPoolExecutor(1, multiprocessing.get_context("spawn")) as process,
                ):
                    answer = process.submit(_ask, question, own / "workspace", store["agent"], ollama_url, at).result()
            if "error" in answer:
                report["errors"][question["id"]] = answer["error"]
            else:
                report["each"][question["id"]] = {"delivered": answer["delivered"], "trace": answer["trace"]}
                report["embedding"] = sorted({*report["embedding"], *answer["embedding"]})
        report["finished"] = True
    finally:
        through = [question for question in questions if question["id"] in report["each"]]
        report["scores"] = score(
            through,
            {name: each["delivered"] for name, each in report["each"].items()},
            {name: each["trace"] for name, each in report["each"].items()},
        )
        pathlib.Path(out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _ask(question, workspace, database_url, ollama_url, at):
    """Replay `question` and read its trace, in a process that is the question's own and ends after it.

    What is set here is therefore never put back.

    Returns: `delivered`, `trace` and `embedding`, the builds its store holds; or `error` alone, the class of
        an error QUESTION_ERRORS names.
    """
    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    set_session_cwd(str(workspace))
    readers = answering(setattr, database_url, ollama_url, at)
    manager = started(custom_build.CustomBuildProvider())
    try:
        delivered = replay(question, manager, **readers)
        read_back = trace(question, delivered, **readers)
    except QUESTION_ERRORS as failed:
        return {"error": type(failed).__name__}
    finally:
        manager.shutdown_all()
    with psycopg.connect(database_url, autocommit=True) as conn:
        builds = [build for (build,) in conn.execute("select distinct embedding_model from memory.facts")]
    return {"delivered": delivered, "trace": read_back, "embedding": builds}


def answering(put, database_url, ollama_url, at):
    """Have the plugin's settings module answer with this store, this Ollama and this judge, and give its readers.

    `put` sets an attribute, as `setattr` does. The settings module and not the provider's readers: the
    wrapper that records a crash holds on to the reader it was made with, and would record one in the store
    that the Hermes home and the environment name.
    """
    put(settings, "read", lambda ctx: (AGENT, database_url))
    put(settings, "ollama_url", lambda ctx: ollama_url)
    put(settings, "judge", lambda ctx: (at.model, at.key))
    put(judge_client, "URL", at.url)
    return {name: getattr(custom_build, "_" + name) for name in ("read_settings", "read_ollama_url", "read_judge")}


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
def taught(ollama, judge):
    """The stand-in judge and Ollama, taught what the made-up sessions need of them."""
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


@pytest.fixture
def host(db, models, ollama, judge, taught, tmp_path, monkeypatch):
    """A host whose every outside service is stood in: the three settings a provider and a search read.

    The session's workspace is a directory outside any repository, so that what is stored and what is asked
    have no project.
    """
    readers = answering(monkeypatch.setattr, db["agent"], ollama.url, judge_at(judge))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    plain = tmp_path / "plain"
    plain.mkdir()
    token = set_session_cwd(str(plain))
    yield readers
    reset_session_cwd(token)


def started(provider):
    """Hermes's own memory manager with `provider` on it, started in a primary session."""
    manager = MemoryManager()
    manager.add_provider(provider)
    manager.initialize_all("eval", platform="cli")
    return manager


@pytest.fixture
def ask(host):
    """Replay a question through the build's provider on that host, and give what `replay` gives."""
    manager = started(custom_build.CustomBuildProvider())
    yield lambda question: replay(question, manager, **host)
    manager.shutdown_all()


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
    assert scored([question], {"q1": delivered})["all"]["turn"]["recall_at_5"] == 1.0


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


class Handed(custom_build.CustomBuildProvider):
    """The build's provider, keeping what Hermes hands it where it would act on it."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def on_session_switch(self, new_session_id, *, reset=False, **kwargs):
        self.calls.append(("switch", new_session_id, reset))

    def on_turn_start(self, turn_number, message, **kwargs):
        self.calls.append(("start", turn_number, message))

    def sync_turn(self, user_content, assistant_content, *, session_id="", messages=None, **kwargs):
        self.calls.append(("turn", user_content, assistant_content, session_id, messages))

    def on_session_end(self, messages):
        self.calls.append(("end", messages))


def test_a_session_is_handed_over_turn_by_turn_as_hermes_hands_one_over(host):
    first = [
        said("assistant", "Welcome back."),
        said("user", "Hello."),
        said("assistant", "Hi."),
        said("assistant", "What now?"),
        said("user", SAID_CITY, True),
        said("assistant", "Noted.", True),
        said("user", "Bye."),
    ]
    (question,) = read([record(sessions={"s1": first, "s2": chat(SAID_DOG)})])
    provider = Handed()
    manager = started(provider)
    try:
        assert replay(question, manager, **host) == []
    finally:
        manager.shutdown_all()
    # A message's role and text, and nothing else of the file's: no mark on the turn that holds the answer.
    plain = [{"role": message["role"], "content": message["content"]} for message in first]
    assert provider.calls == [
        ("switch", "s1", True),
        ("start", 1, "Hello."),
        ("turn", "Hello.", "Hi.\nWhat now?", "s1", plain[:4]),
        ("start", 2, SAID_CITY),
        ("turn", SAID_CITY, "Noted.", "s1", plain[:6]),
        ("start", 3, "Bye."),
        ("turn", "Bye.", "", "s1", plain),
        ("end", plain),
        ("switch", "s2", True),
        ("start", 1, SAID_DOG),
        (
            "turn",
            SAID_DOG,
            "Noted.",
            "s2",
            [{"role": "user", "content": SAID_DOG}, {"role": "assistant", "content": "Noted."}],
        ),
        ("end", [{"role": "user", "content": SAID_DOG}, {"role": "assistant", "content": "Noted."}]),
    ]


def test_a_search_that_finds_nothing_gives_an_empty_list(db, ask):
    (question,) = read([record("q1_abs", sessions={"s1": chat("What is a monad?")}, answers=())])
    delivered = ask(question)
    assert delivered == [] and stored(db) == []
    assert scored([question], {"q1_abs": delivered})["abstention"]["no_note"] == 1.0


def test_a_search_that_fails_gives_its_code_and_never_an_empty_list(ask, ollama):
    (question,) = read([record(sessions={"s1": chat("What is a monad?")})])
    # Nothing is stored, so the Ollama is first asked when the question is.
    ollama.answer = "error"
    delivered = ask(question)
    assert delivered == "embed.unavailable"
    assert scored([question], {"q1": delivered})["all"]["failed"] == {"embed.unavailable": 1}


def test_a_turn_not_handed_over_in_time_raises_with_the_questions_id(host, models, monkeypatch):
    reader, _ = models
    reader.answer = "slow"
    monkeypatch.setattr(sys.modules[__name__], "TURN_SECONDS", 0.01)
    manager = started(custom_build.CustomBuildProvider())
    try:
        with pytest.raises(TimeoutError, match="q1.*s1"):
            replay(read([record(sessions={"s1": chat(SAID_CITY)})])[0], manager, **host)
        # The turn is still with Hermes's worker, which gets a few seconds when the manager closes and no
        # more: it is waited for here, so that it does not write to a store the case's end has dropped.
        assert manager.flush_pending(timeout=30)
    finally:
        manager.shutdown_all()


def test_a_date_that_cannot_be_read_raises_with_the_questions_id_before_anything_is_handed_over(ask, models):
    (question,) = read([record(sessions={"s1": chat(SAID_CITY)}, haystack_dates=["yesterday"])])
    with pytest.raises(ValueError, match="q1"):
        ask(question)
    reader, _ = models
    assert reader.sent == []


# What the store says of a replay

SAID_PORTO, PORTO = "I moved to Porto this week.", "The user lives in Porto."
# What an evidence session's turns count when nothing was proposed from them.
NOTHING = {"proposed": 0, "stored": 0, "held": 0, "dropped": 0, "unsupported": 0, "undecided": 0, "failed": 0}


@pytest.fixture
def traced(ask, host):
    """Replay a question on that host, and give what was delivered and what `trace` reads of it."""

    def both(question):
        delivered = ask(question)
        return delivered, trace(question, delivered, **host)

    return both


def dog_then_city(**changed):
    """A question whose answer is in the session about the dog, with a later session about the city."""
    return read([record(sessions={"s1": chat(SAID_DOG), "s2": chat(SAID_CITY)}, **changed)])[0]


def test_a_question_that_got_a_note_from_its_evidence_has_no_stage(traced):
    delivered, read_back = traced(read([record(sessions={"s1": chat(SAID_CITY)})])[0])
    assert delivered == [note("s1", 1)]
    assert read_back == {
        "failed": {},
        "unrecorded": 0,
        "stage": None,
        "extraction": {**NOTHING, "proposed": 1, "stored": 1},
    }


def test_an_abstention_question_has_no_stage(traced):
    (question,) = read([record("q1_abs", sessions={"s1": chat(SAID_CITY)}, answers=())])
    delivered, read_back = traced(question)
    assert delivered == [note("s1", 1)]
    assert read_back == {"failed": {}, "unrecorded": 0, "stage": None, "extraction": NOTHING}


def test_a_recall_that_failed_is_lost_at_recall_and_is_not_among_the_replays_failures(traced, ollama):
    (question,) = read([record(sessions={"s1": chat("What is a monad?")})])
    # Nothing is stored, so the Ollama is first asked when the question is.
    ollama.answer = "error"
    delivered, read_back = traced(question)
    assert delivered == "embed.unavailable"
    assert read_back == {"failed": {}, "unrecorded": 0, "stage": "recall_failed", "extraction": NOTHING}


@pytest.mark.parametrize(("status", "code"), [(500, "extract.error"), (401, "extract.refused")])
def test_an_evidence_turn_the_extraction_model_failed_on_is_lost_at_the_write(traced, models, status, code):
    reader, _ = models
    reader.status = status
    delivered, read_back = traced(read([record(sessions={"s1": chat(SAID_CITY)})])[0])
    assert delivered == []
    assert read_back == {"failed": {code: 1}, "unrecorded": 0, "stage": "write_failed", "extraction": NOTHING}


def test_a_failure_outside_the_evidence_sessions_is_counted_and_is_not_the_stage(traced, ollama):
    # A vector of the wrong size, which no build of the model gives: the fact of the session beside the
    # evidence is not stored.
    ollama.vectors[DOG] = [1.0, 0.0, 0.0]
    (question,) = read([record(sessions={"s1": chat("What is a monad?"), "beside": chat(SAID_DOG)})])
    delivered, read_back = traced(question)
    assert delivered == []
    assert read_back == {
        "failed": {"embed.model_mismatch": 1},
        "unrecorded": 0,
        "stage": "not_proposed",
        "extraction": NOTHING,
    }


def unreachable_for(monkeypatch, message):
    """Have the store not open for each turn that starts with `message`, which the provider then logs and no more."""
    remember = extraction.remember

    def or_nowhere(started_with, messages, **named):
        if started_with == message:
            # A port nothing listens on, so the connection is refused at once.
            named["read_settings"] = lambda: (AGENT, "postgresql://127.0.0.1:1/nowhere")
        return remember(started_with, messages, **named)

    monkeypatch.setattr(extraction, "remember", or_nowhere)


def test_an_evidence_turn_that_left_no_event_is_lost_at_a_write_nothing_recorded(traced, monkeypatch):
    unreachable_for(monkeypatch, SAID_CITY)
    # The turn before it went through extraction, so the session's two turns left one event between them.
    (question,) = read([record(sessions={"s1": chat("What is a monad?", SAID_CITY)})])
    delivered, read_back = traced(question)
    assert delivered == []
    assert read_back == {"failed": {}, "unrecorded": 1, "stage": "write_unrecorded", "extraction": NOTHING}


def test_turns_outside_the_evidence_that_left_no_event_are_counted_and_are_not_the_stage(traced, monkeypatch):
    unreachable_for(monkeypatch, SAID_DOG)
    (question,) = read([record(sessions={"s1": chat("What is a monad?"), "beside": chat(SAID_DOG, SAID_DOG)})])
    delivered, read_back = traced(question)
    assert delivered == []
    assert read_back == {"failed": {}, "unrecorded": 2, "stage": "not_proposed", "extraction": NOTHING}


def crashing_on(message, question=None):
    """Have each turn that starts with `message` crash in the provider, in the process this is called in.

    `question` is what a run tells a change made in a question's process, and is not used.
    """
    remember = extraction.remember

    def or_crash(started_with, messages, **named):
        if started_with == message:
            raise psycopg.OperationalError("the connection was lost between two facts")
        return remember(started_with, messages, **named)

    extraction.remember = or_crash


CRASHED = {"failed": {"unhandled": 1}, "unrecorded": 0, "stage": "write_failed", "extraction": NOTHING}


def test_an_evidence_turn_that_crashed_is_a_failure_on_record_and_not_a_turn_that_left_no_event(traced, monkeypatch):
    # Set to itself first, so that it is put back when the test ends.
    monkeypatch.setattr(extraction, "remember", extraction.remember)
    crashing_on(SAID_CITY)
    delivered, read_back = traced(read([record(sessions={"s1": chat(SAID_CITY)})])[0])
    assert delivered == [] and read_back == CRASHED


def test_a_crash_at_a_sessions_end_does_not_stand_for_a_turn_that_left_no_event(traced, monkeypatch):
    def or_crash(*args, **named):
        raise psycopg.OperationalError("the connection was lost at the session's end")

    unreachable_for(monkeypatch, SAID_CITY)
    monkeypatch.setattr(digest, "at_session_end", or_crash)
    delivered, read_back = traced(read([record(sessions={"s1": chat(SAID_CITY)})])[0])
    # Hermes names no session with the end of one, so the crash is on record under none.
    assert delivered == []
    assert read_back == {
        "failed": {"unhandled": 1},
        "unrecorded": 1,
        "stage": "write_unrecorded",
        "extraction": NOTHING,
    }


def test_a_message_with_no_text_is_no_turn_that_left_no_event(traced):
    # Hermes hands a finished turn over only when the user's message holds text.
    delivered, read_back = traced(read([record(sessions={"s1": chat("What is a monad?", "")})])[0])
    assert delivered == []
    assert read_back == {"failed": {}, "unrecorded": 0, "stage": "not_proposed", "extraction": NOTHING}


def test_a_failure_on_record_for_the_evidence_is_the_stage_before_a_turn_that_left_no_event(
    traced, models, monkeypatch
):
    reader, _ = models
    reader.status = 500
    unreachable_for(monkeypatch, SAID_DOG)
    delivered, read_back = traced(read([record(sessions={"s1": chat(SAID_CITY, SAID_DOG)})])[0])
    assert delivered == []
    assert read_back == {
        "failed": {"extract.error": 1},
        "unrecorded": 1,
        "stage": "write_failed",
        "extraction": NOTHING,
    }


def test_an_evidence_session_no_fact_was_proposed_from_is_lost_at_the_proposal(traced):
    (question,) = read([record(sessions={"s1": chat("What is a monad?"), "s2": chat(SAID_CITY)})])
    delivered, read_back = traced(question)
    assert delivered == [note("s2", 1)]
    assert read_back == {"failed": {}, "unrecorded": 0, "stage": "not_proposed", "extraction": NOTHING}


def test_a_fact_the_judge_did_not_keep_is_lost_at_the_keeping(traced, judge):
    judge.scores["worth remembering"] = 0.1
    delivered, read_back = traced(read([record(sessions={"s1": chat(SAID_CITY)})])[0])
    assert delivered == []
    assert read_back == {
        "failed": {},
        "unrecorded": 0,
        "stage": "not_kept",
        "extraction": {**NOTHING, "proposed": 1, "dropped": 1},
    }


def test_a_fact_a_later_one_replaced_is_lost_at_the_replacing(traced, models, ollama, judge):
    reader, _ = models
    reader.facts[SAID_PORTO] = [PORTO]
    # As near the city's fact as a text can be, and short: it replaces it with the judge not asked.
    ollama.vectors[PORTO] = point({0: 1})
    judge.scores["moved to Porto"] = 0.9
    (question,) = read([record(sessions={"s1": chat(SAID_CITY), "s2": chat(SAID_PORTO)})])
    delivered, read_back = traced(question)
    assert delivered == [note("s2", 1)]
    assert read_back == {
        "failed": {},
        "unrecorded": 0,
        "stage": "replaced",
        "extraction": {**NOTHING, "proposed": 1, "stored": 1},
    }


def test_a_current_fact_the_search_did_not_put_forward_is_lost_at_the_pool(traced, monkeypatch):
    # A pool of one: the city's fact is the nearest and the only one that shares a word with the question.
    monkeypatch.setattr(search, "POOL", 1)
    delivered, read_back = traced(dog_then_city())
    assert delivered == [note("s2", 1)]
    assert read_back["stage"] == "not_in_pool"


def test_a_fact_the_fused_order_left_out_with_the_judge_not_asked_is_lost_at_the_fallback(traced, monkeypatch):
    monkeypatch.setattr(search, "RESULTS", 1)
    # No time is left for the judge of the search's own, so the pool keeps its fused order.
    monkeypatch.setattr(search, "RERANK_MARGIN", 100)
    delivered, read_back = traced(dog_then_city())
    assert delivered == [note("s2", 1)]
    assert read_back["stage"] == "rerank_fallback" and read_back["failed"] == {}


def test_a_fact_the_judge_scores_under_the_floor_is_lost_at_the_floor(traced, judge):
    judge.scores["has a dog"] = 0.1
    delivered, read_back = traced(dog_then_city())
    assert delivered == [note("s2", 1)]
    assert read_back["stage"] == "under_floor"


def test_a_fact_at_the_floor_that_others_outranked_is_lost_at_the_rank(traced, judge, monkeypatch):
    monkeypatch.setattr(search, "RESULTS", 1)
    judge.scores["has a dog"] = write_path.RERANK_FLOOR
    delivered, read_back = traced(dog_then_city())
    assert delivered == [note("s2", 1)]
    assert read_back["stage"] == "outranked"


def test_the_stage_is_the_furthest_any_evidence_session_got(traced, models, ollama, judge, monkeypatch):
    monkeypatch.setattr(search, "RESULTS", 1)
    reader, _ = models
    reader.facts[SAID_PORTO] = [PORTO]
    # A fact of its own, far from the others: the judge gives it the 0.5 it gives what it has no score for.
    ollama.vectors[PORTO] = point({3: 1})
    judge.scores |= {"moved to Porto": 0.9, "has a dog": 0.1}
    sessions = {
        "none": chat("What is a monad?"),
        "floor": chat(SAID_DOG),
        "rank": chat(SAID_PORTO),
        "beside": chat(SAID_CITY),
    }
    delivered, read_back = traced(read([record(sessions=sessions, answers=("none", "floor", "rank"))])[0])
    assert delivered == [note("beside", 1)]
    assert read_back == {
        "failed": {},
        "unrecorded": 0,
        "stage": "outranked",
        "extraction": {**NOTHING, "proposed": 2, "stored": 2},
    }


def test_a_delivered_note_that_is_not_of_the_pool_read_again_raises_with_the_questions_id(ask, host):
    question = dog_then_city()
    assert ask(question) == [note("s2", 1), note("s1", 1)]
    with pytest.raises(RuntimeError, match="q1"):
        trace(question, [note("another", 1)], **host)


def test_the_pool_is_read_again_with_what_the_search_sent_the_store(ask, host, ollama, judge, monkeypatch):
    # A question with a key in it, and longer than what a search embeds of one.
    asked = f"Where do I live? My key is {FAKE}. " + "And so on. " * 150
    ollama.vectors[failures.redact(asked)[: search.QUERY_CHARS]] = point({0: 1})
    judge.scores["has a dog"] = 0.1
    sent, pooled = [], search.facts

    def kept(conn, query, vector, key):
        sent.append((query, vector))
        return pooled(conn, query, vector, key)

    monkeypatch.setattr(search, "facts", kept)
    question = dog_then_city(question=asked)
    delivered = ask(question)
    assert delivered == [note("s2", 1)]
    embedded, judged = len(ollama.sent), len(judge.sent)
    assert trace(question, delivered, **host)["stage"] == "under_floor"
    # The search's own call, then the trace's: the same text to the word search, and the same vector.
    assert len(sent) == 2 and sent[0] == sent[1] and FAKE not in sent[1][0]
    assert FAKE not in json.dumps([ollama.sent[embedded:], judge.sent[judged:]])


# A run of several questions


@pytest.fixture
def stand_ins(models, taught, ollama, judge, tmp_path, monkeypatch):
    """What `run` is given where every outside service is stood in.

    The home to copy is the test's own, which holds the routes of the two models' tasks.
    """
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    return {
        "home": tmp_path / "hermes-home",
        "read_ollama_url": lambda: ollama.url,
        "read_judge": lambda: judge_at(judge),
        "out": tmp_path / "report.json",
    }


def city_then_dog():
    """Two questions, each answered by its own one session, both sessions named alike."""
    return read([record("city", sessions={"s1": chat(SAID_CITY)}), record("dog", sessions={"s1": chat(SAID_DOG)})])


def on_the_server():
    """The databases and the roles of the test server."""
    with psycopg.connect(os.environ["TEST_DATABASE_URL"], autocommit=True) as admin:
        return admin.execute(
            "select array(select datname::text from pg_database order by 1),"
            " array(select rolname::text from pg_roles order by 1)"
        ).fetchone()


def _changed(change, question, *given):
    """In a question's process: make `change`, told the question, and then ask it as a run does."""
    change(question)
    return _ask(question, *given)


def in_its_process(monkeypatch, change, *told):
    """Have a run call `change(*told, question)` in each question's process, before anything else there.

    A process starts with none of what a test has patched, so `change` is a function of this module, which
    the process imports, and what it is told can be pickled.
    """
    monkeypatch.setattr(sys.modules[__name__], "_ask", functools.partial(_changed, functools.partial(change, *told)))


def _fails(question_id, error, question):
    """Have the replay of the question `question_id` raise `error`, and no other's."""

    def or_raise(*args, **readers):
        raise error

    if question["id"] == question_id:
        globals()["replay"] = or_raise


def test_a_run_reports_what_each_question_got_and_the_scores_over_them(stand_ins):
    nothing_said = record("none_abs", sessions={"s1": chat("What is a monad?")}, answers=())
    questions = read([record("city", sessions={"s1": chat(SAID_CITY)}), nothing_said])
    report = run(questions, **stand_ins)
    assert (report["asked"], report["errors"], report["finished"]) == (["city", "none_abs"], {}, True)
    assert report["each"] == {
        "city": {
            "delivered": [note("s1", 1)],
            "trace": {
                "failed": {},
                "unrecorded": 0,
                "stage": None,
                "extraction": {**NOTHING, "proposed": 1, "stored": 1},
            },
        },
        "none_abs": {"delivered": [], "trace": {"failed": {}, "unrecorded": 0, "stage": None, "extraction": NOTHING}},
    }
    assert report["scores"]["all"]["session"]["recall_at_5"] == 1.0
    assert report["scores"]["abstention"] == {
        "questions": 1,
        "no_note": 1.0,
        "failed": {},
        "write_failed": 0,
        "unrecorded": 0,
    }


def test_a_run_says_which_commit_judge_and_embedding_build_made_its_numbers(stand_ins):
    report = run(city_then_dog(), **stand_ins)
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", report["commit"])
    assert report["judge"] == "jev-0.0.0"
    (build,) = report["embedding"]
    assert build.startswith(embedding.MODEL + "@sha256:")


def test_a_commit_whose_working_tree_holds_a_change_is_marked(stand_ins, tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    checkout.mkdir()

    def git(*words):
        subprocess.run(
            ["git", "-C", str(checkout), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *words], check=True
        )

    git("init", "--quiet")
    (checkout / "file").write_text("as committed\n", encoding="utf-8")
    git("add", "file")
    git("commit", "--quiet", "--message", "one")
    monkeypatch.setattr(sys.modules[__name__], "ROOT", checkout)
    # A run of no question makes no store and asks nothing: its report still says what made it.
    clean = run([], **stand_ins)["commit"]
    (checkout / "file").write_text("changed since\n", encoding="utf-8")
    assert re.fullmatch(r"[0-9a-f]{40}", clean) and run([], **stand_ins)["commit"] == clean + "-dirty"


def _notes_where(folder, question):
    """Have the question's replay write its project, its process and Hermes's home to a file named for it in `folder`."""
    replayed = replay

    def noting(*args, **readers):
        where = {"project": project.current(), "process": os.getpid(), "home": os.environ["HERMES_HOME"]}
        (folder / question["id"]).write_text(json.dumps(where), encoding="utf-8")
        return replayed(*args, **readers)

    globals()["replay"] = noting


def test_a_question_is_replayed_in_a_process_a_home_and_a_workspace_of_its_own(stand_ins, tmp_path, monkeypatch):
    in_its_process(monkeypatch, _notes_where, tmp_path)
    assert run(city_then_dog(), **stand_ins)["finished"]
    city, dog = (json.loads((tmp_path / name).read_text(encoding="utf-8")) for name in ("city", "dog"))
    assert len({city["process"], dog["process"], os.getpid()}) == 3
    assert len({city["home"], dog["home"], os.environ["HERMES_HOME"]}) == 3
    # The suite itself runs in a checkout of this repository, which has a project.
    assert project.current() is not None and city["project"] is None and dog["project"] is None


def _hurries(folder, question):
    """Give a turn half a second to be handed over, and note the process."""
    globals()["TURN_SECONDS"] = 0.5
    (folder / "process").write_text(str(os.getpid()), encoding="utf-8")


def test_a_turn_still_running_ends_with_its_question_before_the_store_is_dropped(
    stand_ins, judge, tmp_path, monkeypatch
):
    judge.answer = "slow"
    in_its_process(monkeypatch, _hurries, tmp_path)
    ended, made = [], contextlib.contextmanager(database)

    def noting_the_end(migrations):
        with made(migrations) as store:
            yield store
            try:
                os.kill(int((tmp_path / "process").read_text(encoding="utf-8")), 0)
            except ProcessLookupError:
                ended.append(True)

    monkeypatch.setattr(sys.modules[__name__], "database", noting_the_end)
    report = run(city_then_dog()[:1], **stand_ins)
    assert report["errors"] == {"city": "TimeoutError"} and ended == [True]


def open_files():
    """How many regular files this process has open."""
    found = 0
    for number in os.listdir("/dev/fd"):
        try:
            found += stat.S_ISREG(os.fstat(int(number)).st_mode)
        except OSError as closed:
            # The listing's own descriptor is closed by the time it is looked at.
            assert closed.errno == errno.EBADF
    return found


def test_a_question_with_a_long_session_leaves_no_file_open(stand_ins):
    question = read([record(sessions={"s1": chat(*[SAID_CITY] * 10)})])
    before = open_files()
    report = run(question, **stand_ins)
    # The session was long enough for a digest, whose transcript is queued under a lock file held open.
    assert report["finished"] and note("s1", None) in report["each"]["q1"]["delivered"]
    assert open_files() == before


def test_a_crash_in_a_replayed_turn_reaches_the_questions_own_store_and_no_other(stand_ins, monkeypatch):
    # The two settings of a real host, in the home to copy and in the environment: the store is a port that
    # is listened on, which would see the attempt.
    with socket.create_server(("127.0.0.1", 0)) as shared:
        shared.setblocking(False)
        monkeypatch.setenv(
            "CUSTOM_BUILD_DATABASE_URL", f"postgresql://host-a@127.0.0.1:{shared.getsockname()[1]}/shared"
        )
        with (stand_ins["home"] / "config.yaml").open("a", encoding="utf-8") as config:
            config.write("plugins:\n  entries:\n    custom_build:\n      settings:\n        machine_name: host-a\n")
        assert custom_build._read_settings()[0] == "host-a"
        in_its_process(monkeypatch, crashing_on, SAID_CITY)
        report = run(city_then_dog()[:1], **stand_ins)
        assert report["each"]["city"] == {"delivered": [], "trace": CRASHED}
        with pytest.raises(BlockingIOError):
            shared.accept()


def test_a_key_in_a_history_reaches_no_service_of_a_run(stand_ins, models, ollama, judge):
    reader, writer = models
    told = [f"{SAID_CITY} My key is {FAKE}.", *["And so on."] * 9]
    report = run(read([record(sessions={"s1": chat(*told)})]), **stand_ins)
    assert report["finished"] and reader.sent and writer.sent and judge.sent
    assert FAKE not in json.dumps([reader.sent, writer.sent, ollama.sent, judge.sent])


def test_where_the_ollama_and_the_judge_are_is_read_once_and_from_the_runs_own_home(stand_ins):
    # A reader of the provider's reads Hermes's home: from a question's copy it could name another judge than
    # the report does.
    asked = []

    def noting(name):
        answer = stand_ins[name]

        def reader():
            asked.append((name, os.environ["HERMES_HOME"]))
            return answer()

        return reader

    own = os.environ["HERMES_HOME"]
    readers = {name: noting(name) for name in ("read_ollama_url", "read_judge")}
    assert run(city_then_dog(), **{**stand_ins, **readers})["finished"]
    assert sorted(asked) == [("read_judge", own), ("read_ollama_url", own)]


def _notes_the_close(folder, question):
    """Write a file named for the question in `folder` when its memory manager is closed."""
    close = MemoryManager.shutdown_all

    def noting(manager):
        (folder / f"closed-{question['id']}").touch()
        return close(manager)

    MemoryManager.shutdown_all = noting


def _fails_once_closing_is_noted(folder, question_id, error, question):
    """Both `_notes_the_close` and `_fails`."""
    _notes_the_close(folder, question)
    _fails(question_id, error, question)


def test_the_memory_manager_is_closed_after_a_question_that_ran_through_and_one_that_failed(
    stand_ins, tmp_path, monkeypatch
):
    in_its_process(monkeypatch, _fails_once_closing_is_noted, tmp_path, "city", TimeoutError("not handed over"))
    report = run(city_then_dog(), **stand_ins)
    assert (list(report["errors"]), list(report["each"])) == (["city"], ["dog"])
    assert sorted(file.name for file in tmp_path.glob("closed-*")) == ["closed-city", "closed-dog"]


def _dies(question):
    """End the question's process at once, as one that is killed ends."""
    os._exit(1)


def test_a_process_that_dies_ends_the_run_with_the_report_written_and_the_store_dropped(stand_ins, monkeypatch):
    in_its_process(monkeypatch, _dies)
    before = on_the_server()
    with pytest.raises(concurrent.futures.process.BrokenProcessPool):
        run(city_then_dog(), **stand_ins)
    written = json.loads(stand_ins["out"].read_text(encoding="utf-8"))
    assert (written["asked"], written["errors"], written["each"], written["finished"]) == (["city"], {}, {}, False)
    assert on_the_server() == before


def test_a_run_refuses_a_server_that_already_has_one_of_the_roles_it_makes(stand_ins):
    with psycopg.connect(os.environ["TEST_DATABASE_URL"], autocommit=True) as admin:
        admin.execute("create role memory_agent")
        try:
            with pytest.raises(pytest.fail.Exception, match="memory_agent"):
                run(city_then_dog(), **stand_ins)
            # The role is not the run's own, and the run has not dropped it.
            assert admin.execute("select count(*) from pg_roles where rolname = 'memory_agent'").fetchone() == (1,)
        finally:
            admin.execute("drop role if exists memory_agent")
    written = json.loads(stand_ins["out"].read_text(encoding="utf-8"))
    assert (written["asked"], written["each"], written["errors"], written["finished"]) == (["city"], {}, {}, False)


def test_a_fact_of_one_questions_history_is_not_delivered_for_the_next(stand_ins):
    # Both ask where the user lives, and only the first one's history says. In one store the second
    # would get the first's note.
    told = record("told", sessions={"s1": chat(SAID_CITY)})
    never_told = record("never_told", sessions={"s1": chat("What is a monad?")})
    report = run(read([told, never_told]), **stand_ins)
    assert report["each"]["told"]["delivered"] == [note("s1", 1)]
    assert report["each"]["never_told"] == {
        "delivered": [],
        "trace": {"failed": {}, "unrecorded": 0, "stage": "not_proposed", "extraction": NOTHING},
    }


def test_the_report_is_written_to_the_file_as_it_is_returned(stand_ins):
    report = run(city_then_dog(), **stand_ins)
    assert json.loads(stand_ins["out"].read_text(encoding="utf-8")) == report


def test_the_home_and_the_runs_own_process_are_left_as_they_were(stand_ins):
    def state():
        held = {
            str(file.relative_to(stand_ins["home"])): file.read_bytes()
            for file in sorted(stand_ins["home"].rglob("*"))
            if file.is_file()
        }
        answers = [getattr(settings, name) for name in ("read", "ollama_url", "judge")]
        return held, dict(os.environ), scoped_session_cwd(), answers, judge_client.URL

    before = state()
    assert list(before[0]) == ["config.yaml"]
    run(city_then_dog(), **stand_ins)
    assert state() == before


def test_a_run_started_with_no_hermes_home_named_leaves_none_named(stand_ins, monkeypatch):
    monkeypatch.delenv("HERMES_HOME")
    report = run(city_then_dog(), **stand_ins)
    assert report["finished"] and "HERMES_HOME" not in os.environ


def test_no_database_and_no_role_of_a_run_is_left_on_the_server(stand_ins):
    before = on_the_server()
    run(city_then_dog(), **stand_ins)
    assert on_the_server() == before


def test_a_question_that_fails_in_a_named_way_is_reported_and_the_next_still_runs(stand_ins, monkeypatch):
    in_its_process(monkeypatch, _fails, "city", TimeoutError("city: turn 1 of session s1 was not handed over"))
    before = on_the_server()
    report = run(city_then_dog(), **stand_ins)
    assert (report["asked"], report["errors"], report["finished"]) == (["city", "dog"], {"city": "TimeoutError"}, True)
    assert list(report["each"]) == ["dog"] and report["each"]["dog"]["delivered"] == [note("s1", 1)]
    # The failed question is in no score, as a miss or as anything else.
    assert report["scores"]["all"]["questions"] == 1 and report["scores"]["all"]["session"]["recall_at_5"] == 1.0
    assert on_the_server() == before


@pytest.mark.parametrize(
    "error",
    [
        psycopg.OperationalError("the connection is lost"),
        embedding.Unavailable("the Ollama answered 500"),
        embedding.Mismatch("the Ollama serves another build"),
        judge_client.Failed("the judge answered 500"),
        judge_client.Timeout("no answer in 2 seconds"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_each_way_the_store_the_ollama_and_the_judge_fail_a_question_is_a_named_way(stand_ins, monkeypatch, error):
    in_its_process(monkeypatch, _fails, "city", error)
    report = run(city_then_dog(), **stand_ins)
    assert (report["errors"], list(report["each"]), report["finished"]) == (
        {"city": type(error).__name__},
        ["dog"],
        True,
    )


def test_a_store_that_cannot_be_made_ends_the_run_and_is_no_questions_failure(stand_ins, monkeypatch):
    def no_server(migrations):
        raise psycopg.OperationalError("the server is gone")
        yield

    monkeypatch.setattr(sys.modules[__name__], "database", no_server)
    with pytest.raises(psycopg.OperationalError, match="the server is gone"):
        run(city_then_dog(), **stand_ins)
    written = json.loads(stand_ins["out"].read_text(encoding="utf-8"))
    assert (written["asked"], written["errors"], written["each"], written["finished"]) == (["city"], {}, {}, False)


def test_an_error_that_is_not_named_ends_the_run_with_the_report_written(stand_ins, monkeypatch):
    in_its_process(monkeypatch, _fails, "dog", KeyError("no such thing"))
    before = on_the_server()
    with pytest.raises(KeyError, match="no such thing"):
        run(city_then_dog(), **stand_ins)
    written = json.loads(stand_ins["out"].read_text(encoding="utf-8"))
    assert (written["asked"], written["errors"], written["finished"]) == (["city", "dog"], {}, False)
    assert list(written["each"]) == ["city"] and written["scores"]["all"]["questions"] == 1
    assert on_the_server() == before


def _traces_another_pool(question):
    """Have the trace told of a note that is from no row of the question's store."""
    read_as = trace

    def another_pool(question, delivered, **readers):
        return read_as(question, [note("another", 1)], **readers)

    globals()["trace"] = another_pool


def test_a_trace_of_a_pool_that_is_not_recalls_is_one_of_the_named_ways(stand_ins, monkeypatch):
    in_its_process(monkeypatch, _traces_another_pool)
    # The dog's question is asked of a history that also holds the city, so that its trace reads the pool.
    report = run([dog_then_city()], **stand_ins)
    assert report["errors"] == {"q1": "NotRecallsPool"} and report["finished"]
