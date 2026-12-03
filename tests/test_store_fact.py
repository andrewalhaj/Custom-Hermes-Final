"""The `store_fact` tool: what it stores, what it refuses, and how each failure is answered and recorded.

The tool is run against the throwaway Postgres of the store tests, with Hermes v0.23.1's own redactor and
the build's key patterns registered the way `register()` registers them. The session's workspace is
declared through Hermes's own `agent.runtime_cwd`, in a throwaway directory or repository, so that no
case reads the project of the checkout the tests run in.
"""

import contextvars
import hashlib
import json
import logging
import os
import subprocess
import threading
import time

import psycopg
import psycopg.conninfo
import pytest
from agent.runtime_cwd import reset_session_cwd, set_session_cwd
from conftest import AGENT, DIGEST, MIGRATIONS

import custom_build
from custom_build import embedding, failures, settings, tool, write_path

# Shaped like Supabase's documented keys. A fake value, put together at run time so that no key-shaped
# literal sits in the repository for a secret scanner to flag.
FAKE_SECRET = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
FACT = "The staging database runs Postgres 17."
ARGS = {"fact": FACT, "basis": "tool_observed"}
# Stands for the secret part of a connection string. Not shaped like a credential.
MARKER = "marker7Qx"
BUILD = f"{embedding.MODEL}@sha256:{DIGEST}"
OTHER_BUILD = f"{embedding.MODEL}@sha256:{'1' * 64}"
# Where the stand-in Ollama of the test that is running listens: every call of `store` embeds through it.
OLLAMA = {}


@pytest.fixture(autouse=True)
def patterns():
    """What Hermes does with the patterns `register()` hands it. Registering twice changes nothing."""
    from agent.redact import register_redaction_patterns

    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    """Declare a directory outside any repository as the session's workspace; returns what declares another."""
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    plain = tmp_path / "plain"
    plain.mkdir()
    tokens = [set_session_cwd(str(plain))]
    yield lambda path: tokens.append(set_session_cwd(str(path)))
    for token in reversed(tokens):
        reset_session_cwd(token)


@pytest.fixture(autouse=True)
def model(ollama):
    """The stand-in Ollama that `store` embeds through."""
    OLLAMA["url"] = ollama.url
    return ollama


@pytest.fixture
def lines(caplog):
    """(level name, the JSON object) for each line the failure module logged."""
    caplog.set_level(logging.DEBUG, logger=failures.__name__)
    return lambda: [(r.levelname, json.loads(r.getMessage())) for r in caplog.records if r.name == failures.__name__]


def facts(db):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute(
            "select body, basis, project, source, session_id from memory.facts order by created_at"
        ).fetchall()


def vectors(db):
    """(the build, the vector's size) of each stored fact."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute(
            "select embedding_model, vector_dims(embedding) from memory.facts order by created_at"
        ).fetchall()


def events(db):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute("select source, code, result, session_id from memory.events order by id").fetchall()


def keep(db, build):
    """A fact already in the store, with a vector from `build`, or with none when `build` is None."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute(
            "insert into memory.facts (body, basis, source, embedding, embedding_model)"
            " values ('An older fact, stored before this one.', 'user_stated', %s, %s, %s)",
            (AGENT, build and str([0.0] * embedding.DIMENSIONS), build),
        )


def embedded(model):
    """The texts the stand-in Ollama was asked to embed."""
    return [text for path, body in model.sent if path == "/api/embed" for text in body["input"]]


def store(db, args=None, *, machine_name=AGENT, url=None):
    return tool.store_fact(
        ARGS if args is None else args,
        session_id="s1",
        read_settings=lambda: (machine_name, url or db["agent"]),
        read_ollama_url=lambda: OLLAMA["url"],
    )


# What is stored


def test_a_fact_is_stored_with_no_project_outside_a_repository(db, lines):
    answer = store(db)
    assert set(answer) == {"stored"}
    assert facts(db) == [(FACT, "tool_observed", None, AGENT, "s1")]
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        assert owner.execute("select id::text from memory.facts").fetchall() == [(answer["stored"],)]
    assert lines() == []  # a stored fact is not an event


def test_a_fact_stored_in_a_repository_carries_its_project_key(db, workspace, tmp_path):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "remote.origin.url", "https://github.com/Team/Project.git"], check=True
    )
    workspace(repo)
    assert set(store(db)) == {"stored"}
    ((_, _, project, _, _),) = facts(db)
    assert project == hashlib.sha256(b"github.com/team/project").hexdigest()


def test_a_secret_in_the_text_is_not_stored_or_sent_to_the_ollama(db, caplog, model):
    caplog.set_level(logging.DEBUG)
    assert set(store(db, {"fact": f"The deploy key is {FAKE_SECRET} on staging.", "basis": "user_stated"})) == {
        "stored"
    }
    ((body, *_),) = facts(db)
    assert FAKE_SECRET not in body and body.startswith("The deploy key is ") and body.endswith(" on staging.")
    assert FAKE_SECRET not in caplog.text
    assert embedded(model) == [body]


def test_a_fact_is_stored_with_its_vector_and_the_build_that_made_it(db, model):
    assert set(store(db)) == {"stored"}
    assert vectors(db) == [(BUILD, embedding.DIMENSIONS)]
    assert embedded(model) == [FACT]


def test_the_start_of_a_long_fact_is_embedded_and_all_of_it_is_stored(db, model):
    long = " ".join([FACT] * 200)
    assert len(long) > tool.EMBED_CHARS == 4000
    assert set(store(db, {"fact": long, "basis": "tool_observed"})) == {"stored"}
    assert embedded(model) == [long[:4000]] and facts(db)[0][0] == long


def test_a_fact_joins_a_store_that_holds_its_build_or_facts_with_no_vector(db):
    keep(db, BUILD)
    keep(db, None)
    assert set(store(db)) == {"stored"}
    assert vectors(db) == [(BUILD, embedding.DIMENSIONS), (None, None), (BUILD, embedding.DIMENSIONS)]


def test_the_surrounding_whitespace_is_not_stored(db):
    assert set(store(db, {"fact": f"  {FACT}\n", "basis": "user_stated"})) == {"stored"}
    assert facts(db)[0][0] == FACT


# The newest migration, on a store the plugin already writes to


def test_the_tools_store_and_find_across_the_newest_migration(db_before_newest):
    # A migration reaches the store before any host's plugin is updated, so the plugin as it is has to
    # go on working against the store on both sides of it, as a machine's login.
    db = db_before_newest
    before = store(db)
    assert set(before) == {"stored"}
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute(MIGRATIONS[-1].read_text(encoding="utf-8"))
        (level,) = owner.execute("select level from memory.schema_level").fetchone()
    assert level == len(MIGRATIONS)
    after = store(db, {"fact": "The staging database was moved to Postgres 18.", "basis": "tool_observed"})
    assert set(after) == {"stored"}
    found = tool.search_memory(
        {"query": "staging database"},
        session_id="s1",
        read_settings=lambda: (AGENT, db["agent"]),
        read_ollama_url=lambda: OLLAMA["url"],
    )
    assert {result["id"] for result in found["results"]} == {before["stored"], after["stored"]}


# What is refused: the model's misuse, or a text not worth keeping. No code, and nothing recorded.


@pytest.mark.parametrize(
    "args",
    [
        {"fact": "too short", "basis": "user_stated"},
        {"fact": "   padded   ", "basis": "user_stated"},
        {"fact": "Let me check the logs before I answer.", "basis": "assistant_inferred"},
        {"fact": "I felt unsure about the migration order.", "basis": "assistant_inferred"},
        {"fact": "I was struggling with the retention function.", "basis": "assistant_inferred"},
        {"fact": "Going with my gut on the index type here.", "basis": "assistant_inferred"},
        {"fact": "The index is built.\nLet me check the logs next.", "basis": "assistant_inferred"},
        {"fact": FAKE_SECRET, "basis": "user_stated"},  # nothing is left once the key is masked
        {"fact": f"key {FAKE_SECRET}", "basis": "user_stated"},
        {"fact": FACT, "basis": "a hunch"},
        {"fact": FACT},
        {"basis": "user_stated"},
        {"fact": 17, "basis": "tool_observed"},
        {"fact": FACT, "basis": ["user_stated"]},
    ],
)
def test_a_refused_call_stores_nothing_records_nothing_and_asks_the_ollama_nothing(db, lines, model, args):
    answer = store(db, args)
    assert set(answer) == {"refused"} and answer["refused"]
    assert facts(db) == [] and lines() == [] and model.sent == []


# The filter's file


def filter_file(tmp_path, text):
    path = tmp_path / "write_path.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_filters_file_is_read_as_written(tmp_path):
    length, patterns = write_path.load(filter_file(tmp_path, "min_length = 4\nnarration = ['^let me']\n"))
    assert length == 4 and [pattern.pattern for pattern in patterns] == ["^let me"]


@pytest.mark.parametrize(
    "text",
    [
        "narration = ['^let me']\n",  # no minimum length
        "min_length = 10\n",  # no patterns
        "min_length = '10'\nnarration = ['^let me']\n",
        "min_length = true\nnarration = ['^let me']\n",
        "min_length = 0\nnarration = ['^let me']\n",
        "min_length = 10\nnarration = ''\n",
        "min_length = 10\nnarration = []\n",
        "min_length = 10\nnarration = ['^let me', 7]\n",
        "min_length = 10\nnarration = ['^let me', '']\n",  # an empty pattern matches every text
    ],
)
def test_a_filters_file_that_would_switch_the_filter_off_or_break_it_does_not_load(tmp_path, text):
    with pytest.raises(ValueError, match="^write_path.toml: "):
        write_path.load(filter_file(tmp_path, text))


# The failures the tool expects: answered with their code, recorded, and nothing stored.


def test_a_store_that_holds_another_builds_vectors_refuses_the_fact(db, lines, model):
    keep(db, OTHER_BUILD)
    assert store(db) == {"error": "embed.model_mismatch"}
    ((level, event),) = lines()
    assert (level, event["code"], event["result"]) == ("WARNING", "embed.model_mismatch", "failed")
    # Which two builds, for whoever reads the event: a model's name and a digest, nothing of the fact.
    assert BUILD in event["reason"] and OTHER_BUILD in event["reason"]
    assert events(db) == [(AGENT, "embed.model_mismatch", "failed", "s1")]
    assert len(facts(db)) == 1 and embedded(model) == []


def test_a_model_replaced_while_the_vector_is_made_refuses_the_fact(db, lines, model):
    # The vector is the old build's or the new one's, and nothing says which.
    model.replaced_by = "2" * 64
    assert store(db) == {"error": "embed.model_mismatch"}
    assert [(level, event["code"]) for level, event in lines()] == [("WARNING", "embed.model_mismatch")]
    assert events(db) == [(AGENT, "embed.model_mismatch", "failed", "s1")]
    assert facts(db) == [] and embedded(model) == [FACT]


def test_vectors_of_another_size_refuse_the_fact(db, lines, model):
    model.answer = "short vectors"
    assert store(db) == {"error": "embed.model_mismatch"}
    assert events(db) == [(AGENT, "embed.model_mismatch", "failed", "s1")] and facts(db) == []


@pytest.mark.parametrize("answer", ["error", "hangs up", "not vectors"])
def test_an_ollama_that_cannot_embed_refuses_the_fact(db, lines, caplog, model, answer):
    model.answer = answer
    assert store(db) == {"error": "embed.unavailable"}
    assert [(level, event["code"], event["result"]) for level, event in lines()] == [
        ("WARNING", "embed.unavailable", "failed")
    ]
    assert events(db) == [(AGENT, "embed.unavailable", "failed", "s1")]
    assert facts(db) == [] and FACT not in caplog.text


def test_an_ollama_slower_than_the_limit_refuses_the_fact(db, monkeypatch, model):
    monkeypatch.setattr(tool, "EMBED_SECONDS", 0.5)
    model.answer = "slow"
    assert store(db) == {"error": "embed.unavailable"}
    assert events(db) == [(AGENT, "embed.unavailable", "failed", "s1")] and facts(db) == []


def test_a_fact_waits_five_seconds_for_each_request_to_the_ollama():
    assert tool.EMBED_SECONDS == 5


def test_a_store_that_refuses_the_login_is_answered_and_recorded_as_db_auth(db, lines):
    url = psycopg.conninfo.make_conninfo(db["agent"], user="memory_agent", password=MARKER)
    assert store(db, url=url) == {"error": "db.auth"}
    assert [line["code"] for _, line in lines()] == ["db.auth", "events.write_failed"]
    assert facts(db) == []


def test_a_store_nothing_answers_for_is_answered_and_recorded_as_db_unreachable(db, lines):
    url = psycopg.conninfo.make_conninfo(db["agent"], host="127.0.0.1", port=1, password=MARKER)
    assert store(db, url=url) == {"error": "db.unreachable"}
    assert [line["code"] for _, line in lines()] == ["db.unreachable", "events.write_failed"]


def test_an_insert_the_store_rejects_is_answered_and_recorded_as_db_query(db, lines, caplog):
    # The store takes a fact only under the login's own name, so a machine named otherwise is refused.
    assert store(db, machine_name="host-b") == {"error": "db.query"}
    (level, event), (_, lost) = lines()
    assert (level, event["code"], event["result"], event["source"], event["session_id"]) == (
        "WARNING",
        "db.query",
        "failed",
        "host-b",
        "s1",
    )
    assert event["reason"] == "SQL state 42501"
    # The event is refused for the same reason the fact was, so its write is lost too.
    assert lost["code"] == "events.write_failed"
    assert FACT not in caplog.text  # psycopg's message can quote the row
    assert facts(db) == []


def test_a_store_that_goes_away_once_the_vector_is_made_is_answered_and_recorded_as_db_unreachable(
    db, lines, monkeypatch
):
    for_store = embedding.for_store

    def then_gone(conn, url, text, *, timeout):
        made = for_store(conn, url, text, timeout=timeout)
        conn.close()
        return made

    monkeypatch.setattr(embedding, "for_store", then_gone)
    assert store(db) == {"error": "db.unreachable"}
    assert [line["code"] for _, line in lines()] == ["db.unreachable", "events.write_failed"]
    assert facts(db) == []


def test_a_store_that_goes_away_before_it_is_asked_its_build_is_answered_and_recorded_as_db_unreachable(
    db, lines, monkeypatch
):
    connect = failures.connect

    def closed(machine_name, database_url):
        conn, down = connect(machine_name, database_url)
        conn.close()
        return conn, down

    monkeypatch.setattr(failures, "connect", closed)
    assert store(db) == {"error": "db.unreachable"}
    assert [line["code"] for _, line in lines()] == ["db.unreachable", "events.write_failed"]
    assert facts(db) == []


def test_a_store_lost_while_the_tool_waits_for_it_is_answered_and_recorded_as_db_unreachable(db, lines):
    # The tool's first statement waits on a lock, and the server ends its session: a real loss, in the
    # middle of the statement.
    answers = []
    here = contextvars.copy_context()  # the thread below needs the session's declared workspace
    with psycopg.connect(db["owner"]) as locker, psycopg.connect(db["owner"], autocommit=True) as server:
        locker.execute("lock table memory.facts in access exclusive mode")
        writing = threading.Thread(target=lambda: answers.append(here.run(store, db)), daemon=True)
        writing.start()
        waiting = "select pid from pg_stat_activity where usename = %s and wait_event_type = 'Lock'"
        deadline = time.monotonic() + 10
        while not (found := server.execute(waiting, (AGENT,)).fetchall()) and time.monotonic() < deadline:
            time.sleep(0.05)
        ((pid,),) = found
        server.execute("select pg_terminate_backend(%s)", (pid,))
        writing.join(10)
        locker.rollback()
    assert answers == [{"error": "db.unreachable"}]
    assert [line["code"] for _, line in lines()] == ["db.unreachable", "events.write_failed"]
    assert facts(db) == []


def test_a_store_without_the_table_is_not_a_rejected_insert(db, lines):
    # A store that is not the one the build was written for is a bug to crash on, not an answer to give.
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute("alter table memory.facts rename to facts_elsewhere")
    with pytest.raises(psycopg.errors.UndefinedTable):
        store(db)
    assert lines() == []


def test_a_write_the_store_cancels_is_not_a_store_that_went_away(db, lines):
    # The connection is still open, so "unreachable" would send whoever reads the event the wrong way.
    url = psycopg.conninfo.make_conninfo(db["agent"], options="-c statement_timeout=200")
    with psycopg.connect(db["owner"]) as owner:
        owner.execute("lock table memory.facts in access exclusive mode")
        with pytest.raises(psycopg.errors.QueryCanceled):
            store(db, url=url)
        owner.rollback()
    assert lines() == [] and facts(db) == []


@pytest.mark.parametrize("machine_name", [AGENT, "host-b"])
def test_the_tool_closes_the_connection_it_opened(db, monkeypatch, machine_name):
    opened = []
    connect = failures.connect

    def keeping(machine_name, database_url):
        opened.append(connect(machine_name, database_url)[0])
        return opened[-1], None

    monkeypatch.setattr(failures, "connect", keeping)
    store(db, machine_name=machine_name)
    (conn,) = opened
    assert conn.closed


# The provider


def test_the_provider_offers_the_tool():
    schema = next(s for s in custom_build.CustomBuildProvider().get_tool_schemas() if s["name"] == "store_fact")
    assert schema["parameters"]["required"] == ["fact", "basis"]
    assert schema["parameters"]["properties"]["basis"]["enum"] == list(tool.BASES)


def test_the_tool_runs_with_the_session_hermes_last_named(monkeypatch):
    # Through Hermes's own manager: it names no session with a tool call, only at the start and at a switch.
    from agent.memory_manager import MemoryManager

    calls = []

    def run(args, *, session_id, read_settings, read_ollama_url):
        assert read_ollama_url is custom_build._read_ollama_url
        calls.append(session_id)
        return {"stored": "an-id"}

    monkeypatch.setattr(tool, "store_fact", run)
    manager = MemoryManager()
    manager.add_provider(custom_build.CustomBuildProvider())
    manager.initialize_all("s1", platform="cli")
    assert json.loads(manager.handle_tool_call("store_fact", ARGS)) == {"stored": "an-id"}
    manager.on_session_switch("s2", parent_session_id="s1")
    manager.handle_tool_call("store_fact", ARGS)
    assert calls == ["s1", "s2"]


def test_the_provider_embeds_through_this_machines_ollama_when_no_setting_names_another():
    # Read through Hermes's own plugin context, in a process whose profile sets nothing for the build.
    assert custom_build._read_ollama_url() == settings.OLLAMA_HERE


def test_a_tool_the_provider_does_not_offer_raises():
    provider = custom_build.CustomBuildProvider()
    with pytest.raises(ValueError, match="^custom_build offers no tool named 'search'$"):
        provider.handle_tool_call("search", {})


def test_a_crash_in_the_tool_is_recorded_and_reaches_the_agent_as_a_tool_error_through_hermes(lines, monkeypatch):
    from agent.memory_manager import MemoryManager

    def crash(args, *, session_id, read_settings, read_ollama_url):
        raise RuntimeError("the tool broke")

    monkeypatch.setattr(tool, "store_fact", crash)
    manager = MemoryManager()
    manager.add_provider(custom_build.CustomBuildProvider())
    manager.initialize_all("s1", platform="cli")
    answer = json.loads(manager.handle_tool_call("store_fact", ARGS))
    assert set(answer) == {"error"} and "store_fact" in answer["error"]
    # This process has no profile with the build's settings, so the crash has no machine to be recorded
    # under: the boundary wrapper logs it as lost, which shows the call went through the wrapper.
    ((level, lost),) = lines()
    assert (level, lost["code"], lost["detail"]["lost"]) == ("ERROR", "events.write_failed", "unhandled")
    assert "RuntimeError at " in lost["reason"] and "the tool broke" not in lost["reason"]
