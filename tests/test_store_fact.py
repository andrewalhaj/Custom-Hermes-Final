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
import pathlib
import subprocess
import threading
import time

import psycopg
import psycopg.conninfo
import pytest
from agent.runtime_cwd import reset_session_cwd, set_session_cwd
from conftest import AGENT, DIGEST, MIGRATIONS, judge_at, point

import custom_build
from custom_build import embedding, fact_store, failures, judge, settings, tool, write_path
from custom_build import store_queue as queue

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
JUDGE = {}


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


@pytest.fixture(autouse=True)
def judged(judge):
    """The stand-in judge every search reranks through.

    It gives each fact 0.5 unless a case says otherwise, which leaves the fused order as it is.
    """
    JUDGE["at"] = judge_at(judge)
    return judge


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """A Hermes home of the test's own, where the queue of facts the judge could not decide on is kept."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))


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
            " values (%s, 'user_stated', %s, %s, %s)",
            # A text of its own for each build: the store holds one current fact of a text.
            (f"An older fact, stored with {build}.", AGENT, build and str([0.0] * embedding.DIMENSIONS), build),
        )


def embedded(model):
    """The texts the stand-in Ollama was asked to embed."""
    return [text for path, body in model.sent if path == "/api/embed" for text in body["input"]]


def store(db, args=None, *, machine_name=AGENT, url=None, turn=None):
    return tool.store_fact(
        ARGS if args is None else args,
        session_id="s1",
        turn=turn,
        read_settings=lambda: (machine_name, url or db["agent"]),
        read_ollama_url=lambda: OLLAMA["url"],
        read_judge=lambda: JUDGE["at"],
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
    assert len(long) > fact_store.EMBED_CHARS == 4000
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


# What the store already holds: the same text, or a fact close to the new one in meaning


NEWER = "The staging database was moved to Postgres 18."
NEAR = {0: 1, 1: 0.1}  # cosine 0.995 with a vector along axis 0 alone
FAR = {0: 1, 1: 0.5}  # cosine 0.894 with it: somewhat close


def older(db, body=FACT, *, project=None, weights=None, origin="explicit"):
    """A fact the store already holds, written as the machine's own, with a vector along axis 0; its id."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute(
            "insert into memory.facts (body, basis, project, source, origin, embedding, embedding_model)"
            " values (%s, 'user_stated', %s, %s, %s, %s, %s) returning id::text",
            (body, project, AGENT, origin, str(point(weights or {0: 1})), BUILD),
        ).fetchone()[0]


def replaced(db):
    """{a superseded fact's id: the id of the fact that replaced it}."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return dict(
            owner.execute(
                "select id::text, superseded_by::text from memory.facts where superseded_by is not null"
            ).fetchall()
        )


def test_a_text_the_store_already_holds_is_not_stored_again_and_is_answered_with_its_id(db, lines):
    first = store(db)
    again = store(db, {"fact": "  the STAGING   database runs\npostgres 17. ", "basis": "user_stated"})
    assert again == first and set(first) == {"stored"}
    assert [body for body, *_ in facts(db)] == [FACT]
    assert lines() == []


def test_a_text_the_project_already_holds_is_not_stored_again(db, workspace, tmp_path):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "remote.origin.url", "https://github.com/Team/Project.git"], check=True
    )
    workspace(repo)
    assert store(db) == store(db, {"fact": FACT.upper(), "basis": "user_stated"})
    assert [body for body, *_ in facts(db)] == [FACT]


def test_the_same_text_in_another_project_is_stored_beside_it(db):
    there = older(db, project="another-project")
    here = store(db)
    assert here["stored"] != there and len(facts(db)) == 2 and replaced(db) == {}


def test_the_same_text_as_a_superseded_fact_is_stored_again(db):
    old, new = older(db), older(db, NEWER, weights={5: 1})
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute("update memory.facts set superseded_by = %s where id = %s", (new, old))
    assert store(db)["stored"] not in (old, new)
    assert len(facts(db)) == 3


SUMMED = "Staging was moved to Postgres 18, and the replica was left on 17."


def digest(db, body=SUMMED, *, weights=None):
    """A session's digest the store already holds, with no project, written by its owner; its id.

    No code writes one yet, so a test puts it there.
    """
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute(
            "insert into memory.facts"
            " (body, basis, source, session_id, kind, origin, embedding, embedding_model)"
            " values (%s, 'assistant_inferred', %s, 's0', 'digest', 'digest', %s, %s) returning id::text",
            (body, AGENT, str(point(weights or {0: 1})), BUILD),
        ).fetchone()[0]


@pytest.mark.parametrize("weights", [NEAR, FAR], ids=["very close", "somewhat close"])
def test_a_new_fact_is_not_compared_with_a_digest(db, model, judged, weights):
    # As close as a fact that would be superseded outright, or that the judge would be asked about.
    digest(db)
    model.vectors[NEWER] = point(weights)
    answer = store(db, {"fact": NEWER, "basis": "tool_observed"})
    assert set(answer) == {"stored"} and replaced(db) == {} and judged.sent == []


def test_a_digest_nearer_than_the_nearest_fact_does_not_hide_that_fact(db, model):
    old = older(db)
    digest(db, weights=NEAR)
    model.vectors[NEWER] = point(NEAR)
    answer = store(db, {"fact": NEWER, "basis": "tool_observed"})
    assert replaced(db) == {old: answer["stored"]}


def test_a_text_a_digest_holds_is_not_stored_again(db):
    # The store has one current row of a text in a project, whatever its kind.
    held = digest(db, FACT)
    assert store(db) == {"stored": held} and [body for body, *_ in facts(db)] == [FACT]


def test_a_short_fact_very_close_to_a_stored_one_supersedes_it(db, model, lines):
    old = older(db)
    model.vectors[NEWER] = point(NEAR)
    answer = store(db, {"fact": NEWER, "basis": "tool_observed"})
    assert answer == {"stored": answer["stored"], "superseded": old} and answer["stored"] != old
    assert replaced(db) == {old: answer["stored"]}
    # The fact that was replaced stays in the store.
    assert [body for body, *_ in facts(db)] == [FACT, NEWER]
    assert lines() == []


def test_the_thresholds_are_the_ones_in_the_file():
    assert (write_path.SUPERSEDE_SIMILARITY, write_path.SHORT_CHARS) == (0.92, 300)
    assert (write_path.ASK_JUDGE_FROM, write_path.JUDGE_THRESHOLD) == (0.8, 0.75)


# Somewhat close, or very close and long: the judge says whether the new fact replaces the stored one.

SAME, REPLACES = "same subject", "replace what"  # words of the two questions the stand-in judge knows them by


def test_the_judge_is_asked_about_a_fact_somewhat_close_to_a_stored_one(db, model, judged):
    older(db)
    model.vectors[NEWER] = point(FAR)
    store(db, {"fact": NEWER, "basis": "tool_observed"})
    ((path, body, _),) = judged.sent
    assert path == "/v1/systemone" and body["model"] == JUDGE["at"].model
    assert body["state"] == {"stored": FACT, "new": NEWER}
    assert set(body["questions"]) == {"same_subject", "supersedes"}


def test_a_fact_the_judge_says_replaces_a_stored_one_supersedes_it(db, model, judged, lines):
    old = older(db)
    model.vectors[NEWER] = point(FAR)
    judged.scores = {SAME: 0.75, REPLACES: 0.9}  # the threshold itself is enough
    answer = store(db, {"fact": NEWER, "basis": "tool_observed"})
    assert answer["superseded"] == old and replaced(db) == {old: answer["stored"]}
    assert lines() == []


@pytest.mark.parametrize("scores", [{SAME: 0.9, REPLACES: 0.74}, {SAME: 0.74, REPLACES: 0.9}, {}])
def test_a_fact_the_judge_does_not_say_replaces_a_stored_one_is_stored_beside_it(db, model, judged, scores):
    old = older(db)
    model.vectors[NEWER] = point(FAR)
    judged.scores = scores
    assert set(store(db, {"fact": NEWER, "basis": "tool_observed"})) == {"stored"}
    assert replaced(db) == {} and len(facts(db)) == 2 and old


@pytest.mark.parametrize("weights", [NEAR, {0: 1, 1: 0.9}], ids=["very close and short", "under the asking line"])
def test_the_judge_is_not_asked_about_a_pair_it_is_not_needed_for(db, model, judged, weights):
    # Cosine 0.995, which supersedes outright, and 0.743, which is under 0.80.
    older(db)
    model.vectors[NEWER] = point(weights)
    store(db, {"fact": NEWER, "basis": "tool_observed"})
    assert judged.sent == []


def test_a_store_with_no_fact_to_compare_with_asks_the_judge_nothing(db, judged):
    assert set(store(db)) == {"stored"} and judged.sent == []


@pytest.mark.parametrize(
    ("answer", "code"), [("error", "judge.error"), ("not json", "judge.error"), ("slow", "judge.timeout")]
)
def test_a_fact_the_judge_could_not_decide_on_is_queued_and_not_stored(
    db, model, judged, lines, monkeypatch, answer, code
):
    monkeypatch.setattr(judge, "DEADLINE", 0.3)
    older(db)
    model.vectors[NEWER] = point(FAR)
    judged.answer = answer
    assert store(db, {"fact": NEWER, "basis": "tool_observed"}) == {"error": "store.gate_error", "queued": True}
    assert [body for body, *_ in facts(db)] == [FACT] and replaced(db) == {}
    ((_, waiting, tries),) = queue.waiting()
    asked = queue.Waiting(NEWER, "tool_observed", None, AGENT, "s1", origin="explicit")
    assert waiting._replace(queued_at=None) == asked and tries == 1
    # The judge's own failure first, so that it is on record whatever the queue then does.
    assert [(level, line["code"], line["result"], line["reason"]) for level, line in lines()] == [
        ("WARNING", code, "failed", None),
        ("WARNING", "store.gate_error", "failed", f"{code}; the fact is queued for retry"),
    ]
    assert events(db) == [(AGENT, code, "failed", "s1"), (AGENT, "store.gate_error", "failed", "s1")]


def test_a_fact_the_judge_refuses_to_read_is_recorded_and_neither_stored_nor_queued(db, model, judged, lines):
    older(db)
    model.vectors[NEWER] = point(FAR)
    judged.answer = "too big"
    assert store(db, {"fact": NEWER, "basis": "tool_observed"}) == {"error": "store.gate_error", "queued": False}
    assert [body for body, *_ in facts(db)] == [FACT] and queue.waiting() == []
    assert [(line["code"], line["result"], line["reason"]) for _, line in lines()] == [
        ("judge.error", "failed", "the judge refused the request as over its context"),
        ("store.gate_error", "failed", "the judge refused the request; the fact is dropped"),
    ]
    assert events(db) == [(AGENT, "judge.error", "failed", "s1"), (AGENT, "store.gate_error", "failed", "s1")]


def test_a_judge_whose_settings_are_unusable_is_a_crash_before_anything_is_sent_or_stored(db, model, judged):
    def unusable():
        raise settings.Unusable("config.missing", ["TYPESAFE_API_KEY"])

    with pytest.raises(settings.Unusable):
        tool.store_fact(
            ARGS,
            session_id="s1",
            read_settings=lambda: (AGENT, db["agent"]),
            read_ollama_url=lambda: OLLAMA["url"],
            read_judge=unusable,
        )
    assert model.sent == [] and judged.sent == [] and facts(db) == []


def test_a_key_in_a_queued_fact_is_already_masked(db, model, judged):
    from agent.redact import register_redaction_patterns

    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    fake = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
    older(db)
    judged.answer = "error"
    text = f"The staging database key is {fake} since the move."
    masked = failures.redact(text)
    assert fake not in masked and masked != text
    # The Ollama is asked for the masked text's vector: somewhat close, so that the judge is asked and fails.
    model.vectors[masked] = point(FAR)
    assert store(db, {"fact": text, "basis": "tool_observed"}) == {"error": "store.gate_error", "queued": True}
    ((_, waiting, _),) = queue.waiting()
    assert waiting.body == masked
    queued = (pathlib.Path(os.environ["HERMES_HOME"]) / "plugin-data" / "custom_build" / "store_queue.db").read_bytes()
    assert fake.encode() not in queued and b"The staging database key is" in queued


def test_a_queue_that_cannot_be_written_is_a_crash_and_nothing_is_stored(
    db, model, judged, lines, tmp_path, monkeypatch
):
    blocked = tmp_path / "not-a-folder"
    blocked.write_text("a file where the Hermes home should be", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(blocked))
    older(db)
    model.vectors[NEWER] = point(FAR)
    judged.answer = "error"
    with pytest.raises(OSError):
        store(db, {"fact": NEWER, "basis": "tool_observed"})
    assert [body for body, *_ in facts(db)] == [FACT]
    # What the judge did is on record, and nothing says the fact was queued.
    assert [line["code"] for _, line in lines()] == ["judge.error"]


@pytest.mark.parametrize(("across", "superseded"), [(0.41, True), (0.44, False)])
def test_the_line_between_very_close_and_somewhat_close_is_the_files_similarity(db, model, across, superseded):
    # Cosine 0.925 and 0.915 with the stored fact: either side of 0.92, as near as a stored vector's
    # half precision lets a test stand.
    older(db)
    model.vectors[NEWER] = point({0: 1, 1: across})
    assert ("superseded" in store(db, {"fact": NEWER, "basis": "tool_observed"})) is superseded


@pytest.mark.parametrize("long_one", ["the new fact", "the stored fact"])
def test_a_long_text_supersedes_nothing_and_is_not_superseded_however_close(db, model, long_one):
    long_text = "The staging database runs Postgres 17, " + "and so does its replica, " * 12 + "as of today."
    assert len(long_text) > write_path.SHORT_CHARS
    stored_text, new_text = (FACT, long_text) if long_one == "the new fact" else (long_text, NEWER)
    older(db, stored_text)
    model.vectors[new_text] = point(NEAR)
    assert set(store(db, {"fact": new_text, "basis": "tool_observed"})) == {"stored"}
    assert replaced(db) == {} and len(facts(db)) == 2


def test_a_long_text_very_close_to_a_stored_one_supersedes_it_when_the_judge_says_so(db, model, judged):
    long_text = "The staging database runs Postgres 17, " + "and so does its replica, " * 12 + "as of today."
    old = older(db)
    model.vectors[long_text] = point(NEAR)
    judged.scores = {SAME: 0.9, REPLACES: 0.9}
    assert store(db, {"fact": long_text, "basis": "tool_observed"})["superseded"] == old


def test_a_text_of_exactly_the_short_length_still_supersedes(db, model):
    short = ("The staging database runs Postgres 17. " * 8)[: write_path.SHORT_CHARS - 1] + "."
    assert len(short) == write_path.SHORT_CHARS
    old = older(db)
    model.vectors[short] = point(NEAR)
    assert store(db, {"fact": short, "basis": "tool_observed"})["superseded"] == old


def test_a_fact_supersedes_only_within_its_own_project(db, model):
    # The session has no project here: a close fact of some project is not its to replace.
    older(db, project="another-project")
    model.vectors[NEWER] = point(NEAR)
    assert set(store(db, {"fact": NEWER, "basis": "tool_observed"})) == {"stored"}
    assert replaced(db) == {} and len(facts(db)) == 2


def test_a_fact_that_cannot_mark_the_one_it_replaces_is_not_stored_either(db, model, lines):
    # The new fact and the mark on the old one are written together or not at all.
    old = older(db)
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute("revoke update (superseded_by) on memory.facts from memory_agent")
    model.vectors[NEWER] = point(NEAR)
    assert store(db, {"fact": NEWER, "basis": "tool_observed"}) == {"error": "db.query"}
    assert [(event["code"], event["reason"]) for _, event in lines()] == [("db.query", "SQL state 42501")]
    assert [body for body, *_ in facts(db)] == [FACT] and replaced(db) == {} and old


def test_a_mark_that_reaches_no_fact_raises_with_nothing_stored(db, model):
    # A policy that hides the row makes the update change nothing, without an error from Postgres.
    older(db)
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute("drop policy facts_agent_update on memory.facts")
        owner.execute(
            "create policy facts_agent_update on memory.facts for update to memory_agent using (false) with check (true)"
        )
    model.vectors[NEWER] = point(NEAR)
    with pytest.raises(RuntimeError, match="marked 0 facts"):
        store(db, {"fact": NEWER, "basis": "tool_observed"})
    assert [body for body, *_ in facts(db)] == [FACT] and replaced(db) == {}


def test_a_superseded_fact_is_not_found_by_a_search(db, model):
    old = older(db)
    model.vectors[NEWER] = point(NEAR)
    new = store(db, {"fact": NEWER, "basis": "tool_observed"})["stored"]
    found = tool.search_memory(
        {"query": "staging database"},
        session_id="s1",
        read_settings=lambda: (AGENT, db["agent"]),
        read_ollama_url=lambda: OLLAMA["url"],
        read_judge=lambda: JUDGE["at"],
    )
    assert [result["id"] for result in found["results"]] == [new] and old != new


# Who wrote a fact, and the turn it came from


def written(db):
    """(origin, source_turn) of each stored fact."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return owner.execute("select origin, source_turn from memory.facts order by created_at").fetchall()


def test_a_fact_is_stored_as_one_stored_on_purpose_with_the_turn_it_was_stored_in(db):
    store(db, turn=3)
    assert written(db) == [("explicit", 3)]


def test_a_fact_stored_before_any_turn_has_no_turn(db):
    store(db)
    assert written(db) == [("explicit", None)]


@pytest.mark.parametrize("entrance", ["the tool", "the mirror"])
def test_the_plugin_names_the_origin_itself_and_does_not_leave_it_to_the_stores_default(db, monkeypatch, entrance):
    # The default is the most trusted origin, so an entrance that forgot to name its own would be stored as it.
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute("alter table memory.facts alter column origin set default 'imported'")
    if entrance == "the tool":
        store(db)
    else:
        memory(db, monkeypatch).on_memory_write("add", "user", ENTRY)
    assert written(db) == [("explicit", None)]


def test_a_fact_stored_after_a_reset_and_before_the_next_turn_has_no_turn(db, monkeypatch):
    # Hermes switches with reset at a session boundary, where the turns are counted again from 1.
    manager = memory(db, monkeypatch)
    manager.on_turn_start(9, "What runs on staging?")
    manager.on_session_switch("s2", parent_session_id="s1", reset=True, reason="new_session")
    manager.handle_tool_call("store_fact", ARGS)
    assert facts(db)[-1][-1] == "s2" and written(db) == [("explicit", None)]


@pytest.mark.parametrize(
    "switch",
    [{"reason": "compression"}, {"reason": "resume"}, {"rewound": True}, {}],
    ids=["a compression", "a resume", "an undo", "a switch that says nothing more"],
)
def test_a_switch_that_is_not_a_reset_keeps_the_turn(db, monkeypatch, switch):
    # Hermes switches during a turn when it compresses: the rest of that turn's facts are still its facts.
    manager = memory(db, monkeypatch)
    manager.on_turn_start(9, "What runs on staging?")
    manager.on_session_switch("s2", parent_session_id="s1", reset=False, **switch)
    manager.handle_tool_call("store_fact", ARGS)
    assert written(db) == [("explicit", 9)]


def test_the_tool_stores_the_turn_hermes_last_started(db, monkeypatch):
    manager = memory(db, monkeypatch)
    manager.on_turn_start(1, "What runs on staging?")
    manager.on_turn_start(2, "And since when?")
    assert set(json.loads(manager.handle_tool_call("store_fact", ARGS))) == {"stored"}
    assert written(db) == [("explicit", 2)]


def test_an_entry_is_mirrored_with_the_turn_it_was_written_in(db, monkeypatch):
    manager = memory(db, monkeypatch)
    manager.on_turn_start(4, "Remember how I like my Python.")
    manager.on_memory_write("add", "user", ENTRY)
    assert written(db) == [("explicit", 4)]


def test_a_fact_that_waits_for_the_judge_keeps_its_turn_and_is_stored_with_it(db, model, judged):
    older(db)
    model.vectors[NEWER] = point(FAR)
    judged.answer = "error"
    assert store(db, {"fact": NEWER, "basis": "tool_observed"}, turn=5) == {"error": "store.gate_error", "queued": True}
    assert [fact.source_turn for _, fact, _ in queue.waiting()] == [5]
    judged.answer = "scores"
    fact_store.retry_queued(
        read_settings=lambda: (AGENT, db["agent"]),
        read_ollama_url=lambda: OLLAMA["url"],
        read_judge=lambda: JUDGE["at"],
    )
    assert queue.waiting() == [] and written(db)[-1] == ("explicit", 5)


# An extracted fact, and the fact stored on purpose it must never replace. Nothing but the retry of the
# queue stores an extracted fact yet, so each of these waits there first.

EXTRACTED = queue.Waiting(NEWER, "tool_observed", None, AGENT, "s0", origin="extracted")
CLOSE = pytest.mark.parametrize("weights", [NEAR, FAR], ids=["very close and short", "the judge would say it replaces"])


def test_a_fact_is_stored_as_what_wrote_it(db):
    queue.add(EXTRACTED)
    retry(db)
    assert written(db) == [("extracted", None)] and waits() == []


@CLOSE
def test_an_extracted_fact_never_supersedes_one_stored_on_purpose_and_the_judge_is_not_asked(
    db, model, judged, weights
):
    older(db)
    model.vectors[NEWER] = point(weights)
    judged.scores = {SAME: 0.9, REPLACES: 0.9}
    queue.add(EXTRACTED)
    retry(db)
    # Stored beside it: both are current, each saying who wrote it.
    assert replaced(db) == {} and [body for body, *_ in facts(db)] == [FACT, NEWER]
    assert written(db) == [("explicit", None), ("extracted", None)]
    assert judged.sent == [] and waits() == []


@CLOSE
def test_an_extracted_fact_supersedes_an_extracted_one_as_any_fact_does(db, model, judged, weights):
    old = older(db, origin="extracted")
    model.vectors[NEWER] = point(weights)
    judged.scores = {SAME: 0.9, REPLACES: 0.9}
    queue.add(EXTRACTED)
    retry(db)
    assert list(replaced(db)) == [old] and waits() == []
    # The judge is asked where it was before: about the pair that is only somewhat close.
    assert len(judged.sent) == (0 if weights is NEAR else 1)


@CLOSE
def test_a_fact_stored_on_purpose_supersedes_an_extracted_one(db, model, judged, weights):
    old = older(db, origin="extracted")
    model.vectors[NEWER] = point(weights)
    judged.scores = {SAME: 0.9, REPLACES: 0.9}
    answer = store(db, {"fact": NEWER, "basis": "tool_observed"})
    assert answer["superseded"] == old and written(db) == [("extracted", None), ("explicit", None)]


# A text an extracted fact already holds, stored on purpose: the deliberate fact takes the extracted one's
# place, where it would otherwise stay a fact a model read out of a turn, which rule 5 does not protect.


def test_a_fact_stored_on_purpose_supersedes_the_extracted_fact_that_holds_its_text(db, model, judged, lines):
    old = older(db, origin="extracted")
    answer = store(db, {"fact": "  the STAGING   database runs\npostgres 17. ", "basis": "user_stated"}, turn=4)
    assert answer == {"stored": answer["stored"], "superseded": old} and answer["stored"] != old
    assert replaced(db) == {old: answer["stored"]}
    # The row extraction wrote stays, marked; the one current fact of the text is the deliberate one.
    assert written(db) == [("extracted", None), ("explicit", 4)]
    assert judged.sent == [] and lines() == []


def test_a_mirrored_entry_supersedes_the_extracted_fact_that_holds_its_text(db, monkeypatch):
    old = older(db, ENTRY, origin="extracted")
    memory(db, monkeypatch).on_memory_write("add", "user", ENTRY)
    assert list(replaced(db)) == [old] and written(db) == [("extracted", None), ("explicit", None)]


def test_a_replaced_entry_whose_new_text_an_extracted_fact_holds_supersedes_that_fact_and_the_old_entrys(
    db, monkeypatch, model
):
    was = older(db, ENTRY)
    held = older(db, EDITED, origin="extracted", weights={1: 1})
    memory(db, monkeypatch).on_memory_write("replace", "memory", EDITED, metadata={"previous_content": ENTRY})
    # Both are replaced by the one new row: no fact stored on purpose is left pointing at an extracted one.
    new = set(replaced(db).values())
    assert set(replaced(db)) == {was, held} and len(new) == 1 and not new & {was, held}
    assert written(db) == [("explicit", None), ("extracted", None), ("explicit", None)]


def test_a_queued_fact_stored_on_purpose_takes_the_place_of_an_extracted_one_stored_while_it_waited(db):
    # The same text, so there is no place beside it: the rule that a retried fact replaces nothing stored
    # since it was queued is for a fact close in meaning, which can be stored beside the later one.
    queue.add(WAITING)
    old = older(db, NEWER, origin="extracted")
    retry(db)
    assert list(replaced(db)) == [old] and waits() == []
    assert written(db) == [("extracted", None), ("explicit", None)]


def test_nothing_is_written_over_an_extracted_fact_that_is_no_longer_current(db):
    old, other = older(db, origin="extracted"), older(db, NEWER, weights={3: 1})
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute("update memory.facts set superseded_by = %s where id = %s", (other, old))
    row = (FACT, "user_stated", None, AGENT, "s1", "explicit", None, str(point({0: 1})), BUILD)
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        assert conn.execute(fact_store._OVER_EXTRACTED, (old, "extracted", *row)).fetchone() is None
    assert replaced(db) == {old: other} and len(facts(db)) == 2


@pytest.mark.parametrize("stored_as", ["explicit", "extracted"])
def test_an_extracted_fact_whose_text_is_already_held_is_not_stored_again(db, stored_as):
    older(db, NEWER, origin=stored_as)
    queue.add(EXTRACTED)
    retry(db)
    assert replaced(db) == {} and written(db) == [(stored_as, None)] and waits() == []


def test_a_fact_stored_on_purpose_whose_text_one_stored_on_purpose_holds_is_still_not_stored_again(db):
    old = older(db)
    assert store(db) == {"stored": old} and replaced(db) == {} and written(db) == [("explicit", None)]


# The newest migration, on a store the plugin already writes to


def test_the_tools_store_and_find_across_the_newest_migration(db_before_newest):
    # A migration reaches the store before any host's plugin is updated, so the plugin as it is has to
    # go on working against the store on both sides of it, as a machine's login.
    db = db_before_newest
    before = store(db)
    assert set(before) == {"stored"} and searched(db) == [before["stored"]]
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute(MIGRATIONS[-1].read_text(encoding="utf-8"))
        (level,) = owner.execute("select level from memory.schema_level").fetchone()
    assert level == len(MIGRATIONS)
    after = store(db, {"fact": "The staging database was moved to Postgres 18.", "basis": "tool_observed"})
    assert set(after) == {"stored"}
    assert set(searched(db)) == {before["stored"], after["stored"]}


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


FILTER = "min_length = 4\nnarration = ['^let me']\n"
PAIR = (
    "[supersede.questions.same_subject]\ninstructions = 'Same subject?'\ncriteria.true = 'Yes.'\ncriteria.false = 'No.'\n"
    "[supersede.questions.supersedes]\ninstructions = 'Replaces it?'\ncriteria.true = 'Yes.'\ncriteria.false = 'No.'\n"
)
CLOSE = "[supersede]\nsimilarity = 0.9\nshort_chars = 200\n"
SUPERSEDE = CLOSE + "ask_judge_from = 0.7\njudge_threshold = 0.6\n" + PAIR
ASKED = "[rerank.question]\ninstructions = 'Does {note} help?'\ncriteria.true = 'It helps.'\ncriteria.false = 'It does not.'\n"
RERANK = "[rerank]\nfloor = 0.25\n" + ASKED
WORTH = "[gate.question]\ninstructions = 'Worth keeping?'\ncriteria.true = 'Yes.'\ncriteria.false = 'No.'\n"
GATE = "[gate]\ndrop_score = 0.6\n" + WORTH
PART = "[support.question]\ninstructions = 'Does {label} say it?'\ncriteria.true = 'Yes.'\ncriteria.false = 'No.'\n"
SIZES = "part_chars = 100\n"
SUPPORT = "[support]\nthreshold = 0.8\n" + SIZES + PART
LONG = "[digest]\nlong_session = 12\n"
BOUND = "message_chars = 90\nmessage_head = 50\nmessage_tail = 30\n"
RECORD = (
    "[digest.question]\ninstructions = 'Worth keeping as a record?'\ncriteria.true = 'Yes.'\ncriteria.false = 'No.'\n"
)
# Not DIGEST, which is the embedding build's digest here.
DIGESTS = LONG + BOUND + RECORD
# Everything before the gate, which a file must hold for its gate and its support check to be reached.
BEFORE = FILTER + SUPERSEDE + RERANK


def test_the_filters_file_is_read_as_written(tmp_path):
    values = write_path.load(filter_file(tmp_path, BEFORE + GATE + SUPPORT + DIGESTS))
    assert values.min_length == 4 and [pattern.pattern for pattern in values.narration] == ["^let me"]
    assert (values.supersede_similarity, values.short_chars, values.rerank_floor) == (0.9, 200, 0.25)
    assert values.rerank_question == {"instructions": "Does {note} help?", "true": "It helps.", "false": "It does not."}
    assert (values.ask_judge_from, values.judge_threshold) == (0.7, 0.6)
    assert values.same_subject == {"instructions": "Same subject?", "true": "Yes.", "false": "No."}
    assert values.supersedes == {"instructions": "Replaces it?", "true": "Yes.", "false": "No."}
    assert (values.gate_drop_score, values.support_threshold) == (0.6, 0.8)
    assert values.part_chars == 100
    assert values.gate_question == {"instructions": "Worth keeping?", "true": "Yes.", "false": "No."}
    assert values.support_question == {"instructions": "Does {label} say it?", "true": "Yes.", "false": "No."}
    assert values.long_session == 12
    assert (values.message_chars, values.message_head, values.message_tail) == (90, 50, 30)
    assert values.digest_question == {"instructions": "Worth keeping as a record?", "true": "Yes.", "false": "No."}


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
        FILTER,  # no thresholds for superseding
        FILTER + "[supersede]\nshort_chars = 200\n",
        FILTER + "[supersede]\nsimilarity = 0.9\n",
        FILTER + "[supersede]\nsimilarity = '0.9'\nshort_chars = 200\n",
        FILTER + "[supersede]\nsimilarity = true\nshort_chars = 200\n",
        FILTER + "[supersede]\nsimilarity = 0\nshort_chars = 200\n",  # every fact would supersede its nearest
        FILTER + "[supersede]\nsimilarity = 1.5\nshort_chars = 200\n",  # no cosine reaches it
        FILTER + "[supersede]\nsimilarity = 0.9\nshort_chars = 0\n",
        FILTER + "[supersede]\nsimilarity = 0.9\nshort_chars = true\n",
        FILTER + "[supersede]\nsimilarity = 0.9\nshort_chars = 200.5\n",
        FILTER + "supersede = 3\n",
        FILTER + CLOSE + PAIR + RERANK,  # nothing says when the judge is asked, or what its answers must reach
        FILTER + CLOSE + "ask_judge_from = 0.7\n" + PAIR + RERANK,
        FILTER + CLOSE + "judge_threshold = 0.6\n" + PAIR + RERANK,
        FILTER + CLOSE + "ask_judge_from = '0.7'\njudge_threshold = 0.6\n" + PAIR + RERANK,
        FILTER
        + CLOSE
        + "ask_judge_from = 0\njudge_threshold = 0.6\n"
        + PAIR
        + RERANK,  # every pair would go to the judge
        FILTER + CLOSE + "ask_judge_from = 0.95\njudge_threshold = 0.6\n" + PAIR + RERANK,  # above the similarity
        FILTER + CLOSE + "ask_judge_from = 0.7\njudge_threshold = true\n" + PAIR + RERANK,
        FILTER + CLOSE + "ask_judge_from = 0.7\njudge_threshold = 0\n" + PAIR + RERANK,  # any answer would do
        FILTER + CLOSE + "ask_judge_from = 0.7\njudge_threshold = 1.5\n" + PAIR + RERANK,
        FILTER + CLOSE + "ask_judge_from = 0.7\njudge_threshold = 0.6\n" + RERANK,  # no questions
        FILTER + SUPERSEDE.replace("[supersede.questions.supersedes]", "[supersede.questions.other]") + RERANK,
        FILTER + SUPERSEDE.replace("instructions = 'Same subject?'\n", "") + RERANK,
        FILTER + SUPERSEDE.replace("criteria.false = 'No.'\n", "", 1) + RERANK,
        FILTER + SUPERSEDE,  # no floor and no question for the rerank
        FILTER + SUPERSEDE + "[rerank]\nfloor = 0.25\n",  # no question
        FILTER + SUPERSEDE + ASKED,  # no floor
        FILTER + SUPERSEDE + "[rerank]\nfloor = '0.25'\n" + ASKED,
        FILTER + SUPERSEDE + "[rerank]\nfloor = true\n" + ASKED,
        FILTER + SUPERSEDE + "[rerank]\nfloor = -0.1\n" + ASKED,
        FILTER + SUPERSEDE + "[rerank]\nfloor = 1.5\n" + ASKED,  # no probability reaches it
        FILTER + SUPERSEDE + "[rerank]\nfloor = 0.25\n" + ASKED.replace("{note}", "it"),  # no place for the note
        FILTER + SUPERSEDE + "[rerank]\nfloor = 0.25\n" + ASKED.replace("criteria.true = 'It helps.'\n", ""),
        FILTER + SUPERSEDE + "[rerank]\nfloor = 0.25\n" + ASKED.replace("criteria.false = 'It does not.'\n", ""),
        FILTER + SUPERSEDE + "[rerank]\nfloor = 0.25\n" + ASKED.replace("'Does {note} help?'", "7"),
        FILTER + SUPERSEDE + "rerank = 3\n",
        BEFORE,  # no gate and no support check
        BEFORE + SUPPORT,  # no gate
        BEFORE + WORTH + SUPPORT,  # no drop score
        BEFORE + "[gate]\ndrop_score = 0.6\n" + SUPPORT,  # no question
        BEFORE + "[gate]\ndrop_score = '0.6'\n" + WORTH + SUPPORT,
        BEFORE + "[gate]\ndrop_score = true\n" + WORTH + SUPPORT,
        BEFORE + "[gate]\ndrop_score = 0\n" + WORTH + SUPPORT,  # every fact would be dropped
        BEFORE + "[gate]\ndrop_score = 1.5\n" + WORTH + SUPPORT,  # no fact would be dropped
        BEFORE + GATE.replace("criteria.true = 'Yes.'\n", "") + SUPPORT,
        "gate = 3\n" + BEFORE + SUPPORT,  # before the first table, where a line is the file's own
        BEFORE + "[gate]\ndrop_score = 1\n" + WORTH + SUPPORT,  # only a fact of no worth at all would be dropped
        BEFORE + GATE,  # no support check
        BEFORE + GATE + "[support]\n" + SIZES + PART,  # no threshold
        BEFORE + GATE + "[support]\nthreshold = 0\n" + SIZES + PART,  # any answer would support a fact
        BEFORE + GATE + "[support]\nthreshold = 1.5\n" + SIZES + PART,
        BEFORE + GATE + "[support]\nthreshold = true\n" + SIZES + PART,
        BEFORE + GATE + "[support]\nthreshold = 0.8\n" + PART,  # no size for a part
        BEFORE + GATE + "[support]\nthreshold = 0.8\npart_chars = 0\n" + PART,
        BEFORE + GATE + "[support]\nthreshold = 0.8\npart_chars = 100.5\n" + PART,
        BEFORE + GATE + "[support]\nthreshold = 0.8\npart_chars = true\n" + PART,
        BEFORE + GATE + "[support]\nthreshold = 0.8\n" + SIZES,  # no question
        BEFORE + GATE + SUPPORT.replace("{label}", "it"),  # no place for what the part is
        BEFORE + GATE + SUPPORT.replace("criteria.false = 'No.'\n", ""),
        "support = 3\n" + BEFORE + GATE,
        BEFORE + GATE + SUPPORT,  # no length for a long session
        BEFORE + GATE + SUPPORT + "[digest]\nlong_session = 0\n",  # every session would get a digest
        BEFORE + GATE + SUPPORT + "[digest]\nlong_session = 20.5\n",
        BEFORE + GATE + SUPPORT + "[digest]\nlong_session = '20'\n",
        BEFORE + GATE + SUPPORT + "[digest]\nlong_session = true\n",
        BEFORE + GATE + SUPPORT + LONG,  # no bound for one message
        BEFORE + GATE + SUPPORT + LONG + BOUND.replace("message_chars = 90\n", ""),
        BEFORE + GATE + SUPPORT + LONG + BOUND.replace("message_head = 50\n", ""),
        BEFORE + GATE + SUPPORT + LONG + BOUND.replace("message_tail = 30\n", ""),
        BEFORE + GATE + SUPPORT + LONG + BOUND.replace("= 90", "= 0"),
        BEFORE + GATE + SUPPORT + LONG + BOUND.replace("= 90", "= 90.5"),
        BEFORE + GATE + SUPPORT + LONG + BOUND.replace("= 50", "= 0"),  # a message would lose its start
        BEFORE + GATE + SUPPORT + LONG + BOUND.replace("= 30", "= 0"),  # and here be sent whole again after its start
        BEFORE + GATE + SUPPORT + LONG + BOUND.replace("= 50", "= true"),
        BEFORE + GATE + SUPPORT + LONG + BOUND.replace("= 30", "= '30'"),
        BEFORE + GATE + SUPPORT + LONG + BOUND.replace("= 30", "= 40"),  # nothing left out, and a note added
        BEFORE + GATE + SUPPORT + LONG + BOUND,  # no question for a digest's gate
        BEFORE + GATE + SUPPORT + LONG + BOUND + RECORD.replace("criteria.false = 'No.'\n", ""),
        BEFORE + GATE + SUPPORT + LONG + BOUND + RECORD.replace("'Worth keeping as a record?'", "''"),
        "digest = 3\n" + BEFORE + GATE + SUPPORT,
    ],
)
def test_a_filters_file_that_would_switch_the_filter_off_or_break_it_does_not_load(tmp_path, text):
    with pytest.raises(ValueError, match="^write_path.toml: "):
        write_path.load(filter_file(tmp_path, text))


def test_a_long_session_has_the_guides_length():
    assert write_path.LONG_SESSION == 20


def test_a_digest_has_a_question_of_its_own_for_the_gate():
    # The gate's own question asks for something lasting, which a record of one session is not.
    assert write_path.DIGEST_QUESTION["instructions"] != write_path.GATE_QUESTION["instructions"]
    assert "`digest`" in write_path.DIGEST_QUESTION["instructions"]


@pytest.mark.parametrize(("worth", "kept"), [(0.9, True), (0.31, True), (0.30, False), (0.0, False)])
def test_a_digest_is_kept_when_the_gate_does_not_drop_it(worth, kept):
    assert write_path.keeps_digest(worth) is kept


def test_one_message_of_a_transcript_has_the_bound_that_was_decided():
    assert (write_path.MESSAGE_CHARS, write_path.MESSAGE_HEAD, write_path.MESSAGE_TAIL) == (6000, 4000, 1500)


def test_the_gate_and_the_support_check_have_the_guides_values():
    assert (write_path.GATE_DROP_SCORE, write_path.SUPPORT_THRESHOLD) == (0.70, 0.75)
    assert write_path.PART_CHARS == 30000
    assert "`fact`" in write_path.GATE_QUESTION["instructions"]
    # The part is named as the state's `part`, and its text has no place in the question.
    asked = write_path.SUPPORT_QUESTION["instructions"]
    assert "{label}" in asked and "`part`" in asked and "`fact`" in asked and "{text}" not in asked


@pytest.mark.parametrize(
    ("worth", "supported", "kept"),
    [(0.9, 0.9, True), (0.31, 0.75, True), (0.3, 0.9, False), (0.9, 0.74, False), (0.1, 0.1, False)],
    ids=["worth keeping and supported", "just inside both", "at the drop score", "just under the support", "neither"],
)
def test_a_fact_is_kept_when_the_gate_does_not_drop_it_and_a_part_supports_it(worth, supported, kept):
    assert write_path.kept(worth, supported) is kept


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
    monkeypatch.setattr(embedding, "EMBED_SECONDS", 0.5)
    model.answer = "slow"
    assert store(db) == {"error": "embed.unavailable"}
    assert events(db) == [(AGENT, "embed.unavailable", "failed", "s1")] and facts(db) == []


def test_a_fact_waits_five_seconds_for_each_request_to_the_ollama():
    assert embedding.EMBED_SECONDS == 5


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


@pytest.mark.parametrize("mode", ["access exclusive", "share"])
def test_a_store_lost_while_the_tool_waits_for_it_is_answered_and_recorded_as_db_unreachable(db, lines, mode):
    # A statement of the tool's waits on a lock, and the server ends its session: a real loss, in the
    # middle of the statement. An exclusive lock stops its first read; a share lock lets it read and stops
    # its insert, inside the transaction that stores the fact.
    answers = []
    here = contextvars.copy_context()  # the thread below needs the session's declared workspace
    with psycopg.connect(db["owner"]) as locker, psycopg.connect(db["owner"], autocommit=True) as server:
        locker.execute(f"lock table memory.facts in {mode} mode")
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


def test_a_text_another_call_stores_at_the_same_moment_is_answered_with_that_fact(db, lines):
    # The other call's fact is not committed when the tool looks for the text, so the tool inserts too. The
    # store's unique index makes that insert wait, and refuses it once the first is committed.
    answers = []
    here = contextvars.copy_context()  # the thread below needs the session's declared workspace
    with psycopg.connect(db["owner"]) as other, psycopg.connect(db["owner"], autocommit=True) as server:
        first = other.execute(
            "insert into memory.facts (body, basis, source) values (%s, 'user_stated', %s) returning id::text",
            (FACT.upper(), AGENT),
        ).fetchone()[0]
        writing = threading.Thread(target=lambda: answers.append(here.run(store, db)), daemon=True)
        writing.start()
        waiting = "select pid from pg_stat_activity where usename = %s and wait_event_type = 'Lock'"
        deadline = time.monotonic() + 10
        while not server.execute(waiting, (AGENT,)).fetchall() and time.monotonic() < deadline:
            time.sleep(0.05)
        other.commit()
        writing.join(10)
    assert answers == [{"stored": first}]
    assert [(level, event["code"], event["result"], event["reason"]) for level, event in lines()] == [
        ("WARNING", "db.query", "degraded", "SQL state 23505")
    ]
    assert events(db) == [(AGENT, "db.query", "degraded", "s1")]
    assert [body for body, *_ in facts(db)] == [FACT.upper()]


def test_a_refused_copy_of_a_text_no_live_fact_holds_is_raised_again(db, lines, monkeypatch):
    # Nothing to answer with: the violation is a bug to crash on, not a text that is held.
    def refused(*args):
        raise psycopg.errors.UniqueViolation("duplicate key value")

    monkeypatch.setattr(fact_store, "_write", refused)
    with pytest.raises(psycopg.errors.UniqueViolation):
        store(db)
    assert lines() == [] and facts(db) == []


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

    def run(args, *, session_id, turn, read_settings, read_ollama_url, read_judge):
        assert read_ollama_url is custom_build._read_ollama_url and read_judge is custom_build._read_judge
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

    def crash(args, *, session_id, turn, read_settings, read_ollama_url, read_judge):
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


# The retry of the queue when the provider starts in a primary session

WAITING = queue.Waiting(NEWER, "tool_observed", None, AGENT, "s0", origin="explicit")
LATER = WAITING._replace(body="The staging database is backed up at midnight.")


def retry(db, *, url=None):
    return fact_store.retry_queued(
        read_settings=lambda: (AGENT, url or db["agent"]),
        read_ollama_url=lambda: OLLAMA["url"],
        read_judge=lambda: JUDGE["at"],
    )


def waits():
    return [(fact._replace(queued_at=None), tries) for _, fact, tries in queue.waiting()]


def test_a_queued_fact_the_judge_can_now_decide_on_is_stored_and_leaves_the_queue(db, model, judged, lines):
    old = older(db)
    model.vectors[NEWER] = point(FAR)
    judged.scores = {SAME: 0.9, REPLACES: 0.9}
    queue.add(WAITING)
    queue.again(queue.waiting()[0][0])
    retry(db)
    assert waits() == []
    # Stored as the call that queued it would have stored it: its own session, and the stored fact replaced.
    assert facts(db)[-1] == (NEWER, "tool_observed", None, AGENT, "s0") and list(replaced(db)) == [old]
    assert [(level, line["code"], line["result"], line["reason"], line["detail"]) for level, line in lines()] == [
        ("WARNING", "store.gate_error", "degraded", "resolved on retry", {"attempts": 3})
    ]
    assert events(db) == [(AGENT, "store.gate_error", "degraded", "s0")]


@pytest.mark.parametrize("weights", [NEAR, FAR], ids=["very close and short", "the judge would say it replaces"])
def test_a_retried_fact_does_not_supersede_a_fact_stored_after_it_was_queued(db, model, judged, weights):
    queue.add(WAITING)
    # The correction: stored while the first fact waited, so the queued one is the older statement.
    older(db)
    model.vectors[NEWER] = point(weights)
    judged.scores = {SAME: 0.9, REPLACES: 0.9}
    retry(db)
    assert waits() == [] and replaced(db) == {} and [body for body, *_ in facts(db)] == [FACT, NEWER]
    assert judged.sent == []


def test_the_copies_of_a_queued_fact_leave_the_queue_with_it_and_it_is_stored_once(db, model, judged):
    queue.add(WAITING)
    queue.add(WAITING)
    retry(db)
    assert waits() == [] and [body for body, *_ in facts(db)] == [NEWER]
    assert events(db) == [(AGENT, "store.gate_error", "degraded", "s0")] * 2


@pytest.mark.parametrize(("answer", "code"), [("error", "judge.error"), ("slow", "judge.timeout")])
def test_a_judge_that_still_cannot_decide_ends_the_pass_at_its_first_fact(
    db, model, judged, lines, monkeypatch, answer, code
):
    monkeypatch.setattr(judge, "DEADLINE", 0.3)
    older(db)
    model.vectors[NEWER] = model.vectors[LATER.body] = point(FAR)
    judged.answer = answer
    queue.add(WAITING)
    queue.add(LATER)
    retry(db)
    # One request to a judge that is down, however many facts wait; the fact it was about goes to the back.
    assert len(judged.sent) == 1 and waits() == [(LATER, 1), (WAITING, 2)]
    assert [body for body, *_ in facts(db)] == [FACT]
    assert [(line["code"], line["result"], line["reason"]) for _, line in lines()] == [
        (code, "failed", None),
        ("store.gate_error", "failed", f"{code}; the fact is queued for retry"),
    ]


def test_the_fact_tried_least_is_retried_first(db, model, judged):
    older(db)
    model.vectors[NEWER] = model.vectors[LATER.body] = point(FAR)
    judged.answer = "error"
    queue.add(WAITING)
    queue.again(queue.waiting()[0][0])
    queue.add(LATER)
    retry(db)
    ((_, body, _),) = judged.sent
    assert body["state"]["new"] == LATER.body


def test_a_queued_fact_the_judge_refuses_to_read_is_dropped_and_the_pass_goes_on(db, model, judged, lines):
    older(db)
    model.vectors[NEWER] = model.vectors[LATER.body] = point(FAR)
    judged.answer = "too big"
    queue.add(WAITING)
    queue.add(LATER)
    retry(db)
    assert waits() == [] and len(judged.sent) == 2 and [body for body, *_ in facts(db)] == [FACT]
    assert [(line["code"], line["result"], line["reason"]) for _, line in lines()] == [
        ("judge.error", "failed", "the judge refused the request as over its context"),
        ("store.gate_error", "failed", "the judge refused the request; the fact is dropped"),
    ] * 2


@pytest.mark.parametrize("answer", ["error", "slow"])
def test_a_queued_fact_that_cannot_be_embedded_stays_and_ends_the_pass(db, model, monkeypatch, answer):
    monkeypatch.setattr(embedding, "EMBED_SECONDS", 0.5)
    model.answer = answer
    queue.add(WAITING)
    queue.add(LATER)
    retry(db)
    assert waits() == [(LATER, 1), (WAITING, 2)] and facts(db) == []
    # One event: the second fact was not tried.
    assert events(db) == [(AGENT, "embed.unavailable", "failed", "s0")]


def test_a_store_that_cannot_be_opened_leaves_the_queue_as_it_was(db, lines, model):
    queue.add(WAITING)
    retry(db, url=psycopg.conninfo.make_conninfo(db["agent"], host="127.0.0.1", port=1, password=MARKER))
    assert waits() == [(WAITING, 1)] and model.sent == []
    assert [line["code"] for _, line in lines()] == ["db.unreachable", "events.write_failed"]


def test_an_empty_queue_reads_no_setting_and_opens_nothing(model, judged):
    def unread():
        raise AssertionError("an empty queue needs no setting")

    fact_store.retry_queued(read_settings=unread, read_ollama_url=unread, read_judge=unread)
    assert model.sent == [] and judged.sent == []


def test_a_retried_fact_whose_event_the_store_refuses_still_leaves_the_queue_and_is_logged(db, lines):
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        owner.execute("revoke insert on memory.events from memory_agent")
    queue.add(WAITING)
    retry(db)
    # The fact is stored, so it has nothing left to wait for; what the store did not take is in the log.
    assert waits() == [] and [body for body, *_ in facts(db)] == [NEWER] and events(db) == []
    assert [(level, line["code"]) for level, line in lines()] == [
        ("WARNING", "store.gate_error"),
        ("ERROR", "events.write_failed"),
    ]


def test_a_queued_fact_whose_retry_crashes_moves_behind_the_others(db, monkeypatch):
    write = fact_store._write

    def crash(conn, fact, *rest):
        if fact.body == NEWER:
            raise RuntimeError("the supersede marked 0 facts")
        return write(conn, fact, *rest)

    monkeypatch.setattr(fact_store, "_write", crash)
    queue.add(WAITING)
    queue.add(LATER)
    with pytest.raises(RuntimeError):
        retry(db)
    # The try is counted before it is made, so the next start begins with the other fact.
    assert waits() == [(LATER, 1), (WAITING, 2)]
    with pytest.raises(RuntimeError):
        retry(db)
    assert waits() == [(WAITING, 3)] and [body for body, *_ in facts(db)] == [LATER.body]


def start(db, monkeypatch, **kwargs):
    """Start the provider the way Hermes does, through its own memory manager, and return it.

    The manager hands on what it is told of the session.
    """
    from agent.memory_manager import MemoryManager

    monkeypatch.setattr(custom_build, "_read_settings", lambda: (AGENT, db["agent"]))
    monkeypatch.setattr(custom_build, "_read_ollama_url", lambda: OLLAMA["url"])
    monkeypatch.setattr(custom_build, "_read_judge", lambda: JUDGE["at"])
    provider = custom_build.CustomBuildProvider()
    manager = MemoryManager()
    manager.add_provider(provider)
    manager.initialize_all("s1", platform="cli", **kwargs)
    return provider


@pytest.mark.parametrize("kwargs", [{}, {"agent_context": "primary"}])
def test_the_provider_retries_the_queue_when_it_starts_in_a_primary_session(db, monkeypatch, kwargs):
    queue.add(WAITING)
    start(db, monkeypatch, **kwargs)
    assert waits() == [] and [body for body, *_ in facts(db)] == [NEWER]


@pytest.mark.parametrize("context", ["subagent", "cron", "flush"])
def test_the_provider_retries_nothing_when_it_starts_in_any_other_session(db, monkeypatch, model, context):
    queue.add(WAITING)
    start(db, monkeypatch, agent_context=context)
    assert waits() == [(WAITING, 1)] and model.sent == [] and facts(db) == []


def test_a_queued_row_that_is_not_a_fact_of_this_build_is_a_crash_of_the_start_that_is_logged(lines):
    from plugins.plugin_storage import plugin_db

    queue.add(WAITING)
    # The shape an earlier build of the plugin queued, in the same file and table.
    with plugin_db("custom_build", "store_queue.db") as file:
        file.execute("update queued set fact = ?", (json.dumps({"body": NEWER, "source": AGENT}),))
    provider = custom_build.CustomBuildProvider()
    with pytest.raises(TypeError):
        provider.initialize("s1")
    # The session is named before the retry, so the tools of a provider whose retry crashed still name it.
    assert provider._session_id == "s1"
    # This process has no profile with the build's settings, so the wrapper's event has no store to go to.
    assert [line["detail"]["lost"] for _, line in lines()] == ["unhandled"]
    # Nothing is taken out of a queue that cannot be read.
    with plugin_db("custom_build", "store_queue.db") as file:
        assert file.execute("select count(*) from queued").fetchone() == (1,)


def test_a_key_in_a_queued_fact_reaches_neither_the_store_nor_the_ollama_nor_the_judge_on_retry(db, model, judged):
    older(db)
    text = f"The staging database key is {FAKE_SECRET} since the move."
    masked = failures.redact(text)
    model.vectors[masked] = point(FAR)
    judged.answer = "error"
    assert store(db, {"fact": text, "basis": "tool_observed"}) == {"error": "store.gate_error", "queued": True}
    judged.answer = "scores"
    retry(db)
    assert waits() == [] and [body for body, *_ in facts(db)] == [FACT, masked]
    assert FAKE_SECRET not in masked and FAKE_SECRET not in json.dumps([model.sent, judged.sent])


# The mirror of built-in memory: each write Hermes reports to MEMORY.md or USER.md, stored as a fact

ENTRY = "Andrew prefers tabs over spaces in Python."
EDITED = "Andrew prefers four spaces in Python."


def memory(db, monkeypatch):
    """Hermes's own memory manager, with the provider started in a primary session.

    The manager is what reports a built-in memory write to a provider.
    """
    from agent.memory_manager import MemoryManager

    monkeypatch.setattr(custom_build, "_read_settings", lambda: (AGENT, db["agent"]))
    monkeypatch.setattr(custom_build, "_read_ollama_url", lambda: OLLAMA["url"])
    monkeypatch.setattr(custom_build, "_read_judge", lambda: JUDGE["at"])
    manager = MemoryManager()
    manager.add_provider(custom_build.CustomBuildProvider())
    manager.initialize_all("s1", platform="cli")
    return manager


@pytest.mark.parametrize("target", ["memory", "user"])
def test_an_added_entry_is_stored_as_a_fact_the_user_stated(db, monkeypatch, model, lines, target):
    memory(db, monkeypatch).on_memory_write("add", target, ENTRY, metadata={"tool_name": "memory"})
    assert facts(db) == [(ENTRY, "user_stated", None, AGENT, "s1")]
    assert embedded(model) == [ENTRY] and lines() == []


def test_an_entry_hermes_reports_from_its_memory_tool_is_stored(db, monkeypatch):
    # The whole of Hermes's path: the tool's own result and arguments, as its agent loop hands them on.
    memory(db, monkeypatch).notify_memory_tool_write(
        json.dumps({"success": True}), {"action": "add", "target": "user", "content": ENTRY}
    )
    assert [body for body, *_ in facts(db)] == [ENTRY]


def test_an_entry_added_in_a_repository_belongs_to_no_project(db, monkeypatch, workspace, tmp_path):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "remote.origin.url", "https://github.com/Team/Project.git"], check=True
    )
    workspace(repo)
    memory(db, monkeypatch).on_memory_write("add", "memory", ENTRY)
    assert facts(db) == [(ENTRY, "user_stated", None, AGENT, "s1")]


def test_the_pattern_filter_does_not_apply_to_an_entry(db, monkeypatch):
    short = "Use tabs."
    assert write_path.refusal(short)
    memory(db, monkeypatch).on_memory_write("add", "memory", short)
    assert [body for body, *_ in facts(db)] == [short]


def test_a_replaced_entry_supersedes_the_old_entrys_fact_without_the_judge(db, monkeypatch, model, judged, lines):
    old = older(db, ENTRY)
    # Far from the old entry in meaning: nothing but the person's own edit says that it replaces it.
    model.vectors[EDITED] = point({1: 1})
    memory(db, monkeypatch).on_memory_write("replace", "memory", EDITED, metadata={"previous_content": ENTRY})
    assert facts(db)[-1] == (EDITED, "user_stated", None, AGENT, "s1")
    assert list(replaced(db)) == [old] and judged.sent == [] and lines() == []


def test_a_replaced_entry_does_not_mark_a_digest_that_holds_its_old_text(db, monkeypatch, model):
    digest(db, ENTRY)
    model.vectors[EDITED] = point({1: 1})
    memory(db, monkeypatch).on_memory_write("replace", "memory", EDITED, metadata={"previous_content": ENTRY})
    assert facts(db)[-1] == (EDITED, "user_stated", None, AGENT, "s1") and replaced(db) == {}


def test_a_patch_hermes_reports_supersedes_the_entry_as_it_was(db, monkeypatch, model):
    old = older(db, ENTRY)
    model.vectors[EDITED] = point({1: 1})
    memory(db, monkeypatch).notify_memory_tool_write(
        json.dumps({"success": True, "patched_entry_before": ENTRY, "patched_entry_after": EDITED}),
        {"action": "patch", "target": "memory", "old_text": "tabs over spaces", "new_text": "four spaces"},
    )
    assert [body for body, *_ in facts(db)] == [ENTRY, EDITED] and list(replaced(db)) == [old]


def test_a_replace_hermes_reports_supersedes_the_entry_it_names_as_replaced(db, monkeypatch, model):
    old = older(db, ENTRY)
    model.vectors[EDITED] = point({1: 1})
    memory(db, monkeypatch).notify_memory_tool_write(
        json.dumps({"success": True, "replaced_entry": ENTRY}),
        {"action": "replace", "target": "memory", "old_text": "tabs over spaces", "content": EDITED},
    )
    assert [body for body, *_ in facts(db)] == [ENTRY, EDITED] and list(replaced(db)) == [old]


@pytest.mark.parametrize("metadata", [None, {}, {"previous_content": ""}, {"previous_content": 7}])
def test_a_replaced_entry_hermes_names_no_old_text_for_is_stored_like_an_added_one(db, monkeypatch, model, metadata):
    older(db, ENTRY)
    model.vectors[EDITED] = point({1: 1})
    memory(db, monkeypatch).on_memory_write("replace", "memory", EDITED, metadata=metadata)
    assert [body for body, *_ in facts(db)] == [ENTRY, EDITED] and replaced(db) == {}


def test_an_entry_written_while_the_store_cannot_be_opened_is_recorded_and_not_stored(db, monkeypatch, model, lines):
    manager = memory(db, monkeypatch)
    monkeypatch.setattr(custom_build, "_read_settings", lambda: (AGENT, "host=127.0.0.1 port=1 connect_timeout=1"))
    assert manager.on_memory_write("add", "memory", ENTRY) is None
    assert [event["code"] for _, event in lines()] == ["db.unreachable", "events.write_failed"]
    assert facts(db) == [] and model.sent == []


def test_a_replaced_entry_whose_old_text_no_fact_holds_is_stored_like_an_added_one(db, monkeypatch, lines):
    memory(db, monkeypatch).on_memory_write("replace", "memory", EDITED, metadata={"previous_content": ENTRY})
    assert facts(db) == [(EDITED, "user_stated", None, AGENT, "s1")] and replaced(db) == {} and lines() == []


def test_a_replaced_entry_supersedes_no_fact_of_a_project(db, monkeypatch, model):
    older(db, ENTRY, project="a" * 64)
    model.vectors[EDITED] = point({1: 1})
    memory(db, monkeypatch).on_memory_write("replace", "memory", EDITED, metadata={"previous_content": ENTRY})
    assert replaced(db) == {} and len(facts(db)) == 2


def test_a_replaced_entry_whose_new_text_a_fact_already_holds_is_superseded_by_that_fact(db, monkeypatch):
    held = older(db, EDITED, weights={1: 1})
    old = older(db, ENTRY)
    memory(db, monkeypatch).on_memory_write("replace", "memory", EDITED, metadata={"previous_content": ENTRY})
    assert replaced(db) == {old: held} and len(facts(db)) == 2


REMOVED = "removed from built-in memory"


def retired(db):
    """{a retired fact's text: the reason it was retired for}."""
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        return dict(
            owner.execute("select body, retired_reason from memory.facts where retired_at is not null").fetchall()
        )


def searched(db, query="staging database"):
    """The ids a search by the tool finds."""
    found = tool.search_memory(
        {"query": query},
        session_id="s1",
        read_settings=lambda: (AGENT, db["agent"]),
        read_ollama_url=lambda: OLLAMA["url"],
        read_judge=lambda: JUDGE["at"],
    )
    return [result["id"] for result in found["results"]]


def test_a_removed_entry_retires_its_fact_without_the_ollama_or_the_judge(db, monkeypatch, model, judged, lines):
    older(db, ENTRY)
    memory(db, monkeypatch).on_memory_write("remove", "memory", "", metadata={"previous_content": ENTRY})
    assert retired(db) == {ENTRY: REMOVED} and replaced(db) == {}
    assert model.sent == [] and judged.sent == [] and lines() == []


def test_a_removed_entry_does_not_retire_a_digest_that_holds_its_text(db, monkeypatch):
    digest(db, ENTRY)
    memory(db, monkeypatch).on_memory_write("remove", "memory", "", metadata={"previous_content": ENTRY})
    assert retired(db) == {}


def test_a_remove_hermes_reports_retires_the_entry_it_names_as_removed(db, monkeypatch):
    older(db, ENTRY)
    memory(db, monkeypatch).notify_memory_tool_write(
        json.dumps({"success": True, "removed_entry": ENTRY}),
        {"action": "remove", "target": "memory", "old_text": "tabs over spaces"},
    )
    assert retired(db) == {ENTRY: REMOVED}


@pytest.mark.parametrize("metadata", [None, {}, {"previous_content": ""}, {"previous_content": 7}])
def test_a_removed_entry_hermes_names_no_text_for_retires_nothing(db, monkeypatch, lines, metadata):
    older(db, ENTRY)
    memory(db, monkeypatch).on_memory_write("remove", "memory", "", metadata=metadata)
    assert retired(db) == {} and lines() == []


def test_a_removed_entry_whose_text_no_fact_holds_retires_nothing(db, monkeypatch, lines):
    older(db, EDITED)
    memory(db, monkeypatch).on_memory_write("remove", "memory", "", metadata={"previous_content": ENTRY})
    assert retired(db) == {} and lines() == []


def test_a_removed_entry_retires_no_fact_of_a_project(db, monkeypatch):
    older(db, ENTRY, project="a" * 64)
    memory(db, monkeypatch).on_memory_write("remove", "memory", "", metadata={"previous_content": ENTRY})
    assert retired(db) == {}


def test_a_key_in_a_removed_entry_is_masked_before_its_fact_is_looked_for(db, monkeypatch):
    was = f"The staging key is {FAKE_SECRET} for the old project."
    older(db, failures.redact(was))
    memory(db, monkeypatch).on_memory_write("remove", "memory", "", metadata={"previous_content": was})
    assert retired(db) == {failures.redact(was): REMOVED} and FAKE_SECRET not in json.dumps(facts(db))


def test_an_entry_removed_while_the_store_cannot_be_opened_is_recorded_and_retires_nothing(db, monkeypatch, lines):
    older(db, ENTRY)
    manager = memory(db, monkeypatch)
    monkeypatch.setattr(custom_build, "_read_settings", lambda: (AGENT, "host=127.0.0.1 port=1 connect_timeout=1"))
    assert manager.on_memory_write("remove", "memory", "", metadata={"previous_content": ENTRY}) is None
    assert [event["code"] for _, event in lines()] == ["db.unreachable", "events.write_failed"]
    assert retired(db) == {}


def test_a_retired_fact_is_not_found_by_a_search(db, monkeypatch):
    kept, gone = older(db), older(db, "The staging database has a replica.")
    assert sorted(searched(db)) == sorted([kept, gone])
    memory(db, monkeypatch).on_memory_write(
        "remove", "memory", "", metadata={"previous_content": "The staging database has a replica."}
    )
    assert searched(db) == [kept]


def test_a_new_fact_supersedes_no_retired_fact_however_close(db, monkeypatch, model):
    older(db, ENTRY)
    manager = memory(db, monkeypatch)
    manager.on_memory_write("remove", "memory", "", metadata={"previous_content": ENTRY})
    model.vectors[EDITED] = point(NEAR)
    manager.on_memory_write("add", "memory", EDITED)
    assert replaced(db) == {} and [body for body, *_ in facts(db)] == [ENTRY, EDITED]


def test_a_retired_fact_is_not_the_one_a_later_replace_supersedes(db, monkeypatch, model):
    older(db, ENTRY)
    manager = memory(db, monkeypatch)
    manager.on_memory_write("remove", "memory", "", metadata={"previous_content": ENTRY})
    model.vectors[EDITED] = point({1: 1})
    manager.on_memory_write("replace", "memory", EDITED, metadata={"previous_content": ENTRY})
    assert replaced(db) == {} and retired(db) == {ENTRY: REMOVED}


def test_a_removed_entry_added_again_is_stored_as_a_new_fact_beside_the_retired_one(db, monkeypatch, lines):
    older(db, ENTRY)
    manager = memory(db, monkeypatch)
    manager.on_memory_write("remove", "memory", "", metadata={"previous_content": ENTRY})
    manager.on_memory_write("add", "memory", ENTRY)
    assert retired(db) == {ENTRY: REMOVED} and [body for body, *_ in facts(db)] == [ENTRY, ENTRY]
    assert lines() == []


def test_a_retired_fact_is_not_marked_as_superseded(db):
    gone, new = older(db, ENTRY), older(db, EDITED)
    with psycopg.connect(db["agent"], autocommit=True) as conn:
        conn.execute("update memory.facts set retired_at = now(), retired_reason = %s where id = %s", (REMOVED, gone))
        with pytest.raises(RuntimeError, match="marked 0 facts"):
            fact_store._mark(conn, gone, new)
    assert replaced(db) == {}


def test_an_action_hermes_does_not_send_is_a_crash(db, monkeypatch):
    provider = custom_build.CustomBuildProvider()
    with pytest.raises(ValueError, match="rename"):
        provider.on_memory_write("rename", "memory", ENTRY)
    assert facts(db) == []


def test_a_key_in_an_entry_or_in_the_entry_it_replaces_is_masked_first(db, monkeypatch, model, judged):
    was = f"The staging key is {FAKE_SECRET} for the old project."
    now = f"The staging key is {FAKE_SECRET} for the new project."
    old = older(db, failures.redact(was))
    model.vectors[failures.redact(now)] = point({1: 1})
    memory(db, monkeypatch).on_memory_write("replace", "memory", now, metadata={"previous_content": was})
    assert list(replaced(db)) == [old] and facts(db)[-1][0] == failures.redact(now)
    assert FAKE_SECRET not in json.dumps([facts(db), model.sent, judged.sent])


def test_an_entry_that_cannot_be_embedded_is_recorded_and_hermes_is_not_told(db, monkeypatch, model, lines, caplog):
    model.answer = "error"
    assert memory(db, monkeypatch).on_memory_write("add", "memory", ENTRY) is None
    assert [(level, event["code"], event["result"]) for level, event in lines()] == [
        ("WARNING", "embed.unavailable", "failed")
    ]
    assert events(db) == [(AGENT, "embed.unavailable", "failed", "s1")]
    assert facts(db) == [] and ENTRY not in caplog.text


def test_an_added_entry_the_judge_cannot_decide_on_waits_in_the_queue(db, monkeypatch, model, judged):
    older(db)
    model.vectors[ENTRY] = point(FAR)
    judged.answer = "error"
    memory(db, monkeypatch).on_memory_write("add", "memory", ENTRY)
    assert waits() == [(queue.Waiting(ENTRY, "user_stated", None, AGENT, "s1", origin="explicit"), 1)]
    assert [body for body, *_ in facts(db)] == [FACT]
    assert events(db) == [(AGENT, "judge.error", "failed", "s1"), (AGENT, "store.gate_error", "failed", "s1")]


def test_an_entry_is_mirrored_with_the_session_hermes_last_named(db, monkeypatch):
    manager = memory(db, monkeypatch)
    manager.on_session_switch("s2", parent_session_id="s1")
    manager.on_memory_write("add", "memory", ENTRY)
    assert facts(db) == [(ENTRY, "user_stated", None, AGENT, "s2")]
