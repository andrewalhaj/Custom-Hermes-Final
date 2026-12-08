"""A measurement, not a test: how well recall finds the facts in `eval_guides.json`.

The set holds short facts taken from this repository's guides and questions of three kinds: `shared`
uses the words of a fact that answers it, `reworded` avoids them, and `no_answer` is answered by no
fact. The facts are stored through the `store_fact` tool, with vectors from a real Ollama, and each
question is asked through the search that `prefetch()` uses, which the real judge reranks.

The suite never collects this file. Run it on purpose, with the store tests' database, an Ollama that
has the pinned model, and the judge's model and key:

    EVAL_OLLAMA_URL=http://127.0.0.1:11434 EVAL_JUDGE_MODEL=<judge-model> \
        EVAL_JUDGE_KEY="$(<a command that prints the key from a secret store>)" \
        python -m pytest -q -s tests/eval_guides.py

The key is read from the environment and is never an argument, and is never typed into the command. Every question and every fact a search finds goes to the judge. It prints the report, and
writes it as JSON to the file EVAL_OUT names when that is set. It fails, and does not skip, without
EVAL_OLLAMA_URL, EVAL_JUDGE_MODEL or EVAL_JUDGE_KEY. The set is small: a difference of two or three questions between
two runs means nothing.
"""

import json
import os
import pathlib
import subprocess

import psycopg
import pytest
from agent.redact import register_redaction_patterns
from agent.runtime_cwd import reset_session_cwd, set_session_cwd
from conftest import AGENT
from test_eval_guides import SET, score

import custom_build
from custom_build import judge, search, tool

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_recall_over_the_guide_set(db, tmp_path, monkeypatch):
    url = os.environ.get("EVAL_OLLAMA_URL")
    if not url:
        pytest.fail("EVAL_OLLAMA_URL is not set: this run needs an Ollama that has the pinned model")
    model, key = os.environ.get("EVAL_JUDGE_MODEL"), os.environ.get("EVAL_JUDGE_KEY")
    if not model or not key:
        pytest.fail("EVAL_JUDGE_MODEL or EVAL_JUDGE_KEY is not set: this run needs the judge that reranks")
    at = judge.At(judge.URL, model, key)
    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    # A fact the judge cannot decide on is queued under the Hermes home: this run's own, never the machine's.
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))

    def read_settings():
        return AGENT, db["agent"]

    # A directory outside any repository, so that the facts and the questions have no project.
    declared = set_session_cwd(str(tmp_path))
    try:
        stored = {}
        superseded = []
        for fact in SET["facts"]:
            answer = tool.store_fact(
                {"fact": fact["fact"], "basis": "tool_observed"},
                session_id="eval",
                read_settings=read_settings,
                read_ollama_url=lambda: url,
                read_judge=lambda: at,
            )
            # A fact of the set can replace an earlier one, when the judge says it does: the earlier one
            # is then out of every search, which the report has to say.
            assert "stored" in answer, (fact["id"], answer)
            if "superseded" in answer:
                superseded.append([stored[answer["superseded"]], fact["id"]])
            stored[answer["stored"]] = fact["id"]
        found = {}
        for question in SET["questions"]:
            results = search.find(
                question["question"],
                session_id="eval",
                read_settings=read_settings,
                read_ollama_url=lambda: url,
                read_judge=lambda: at,
            )
            assert isinstance(results, list), (question["id"], results)
            found[question["id"]] = [stored[result["id"]] for result in results]
    finally:
        reset_session_cwd(declared)
    assert all(len(results) <= search.RESULTS == 5 for results in found.values())

    commit = subprocess.run(
        # Marked "-dirty" when the working tree holds a change that is not committed, so that numbers
        # are never put down to a commit that did not make them.
        ["git", "-C", str(ROOT), "describe", "--always", "--dirty", "--abbrev=40"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    with psycopg.connect(db["owner"], autocommit=True) as owner:
        builds = [build for (build,) in owner.execute("select distinct embedding_model from memory.facts")]
        # A search whose rerank failed kept its fused order with no floor, so its numbers are another search's.
        fallbacks = owner.execute(
            "select coalesce(reason, ''), count(*) from memory.events where code = 'rerank.fallback' group by 1"
        ).fetchall()
    report = {
        "commit": commit,
        "embedding": builds,  # as stored with the vectors
        "judge": model,
        "rerank_fallbacks": dict(fallbacks),
        "superseded": superseded,  # [the fact replaced, the fact that replaced it]
        "facts": len(stored),
        **score(SET["questions"], found),
    }
    text = json.dumps(report, indent=2)
    print("\n" + text)
    if out := os.environ.get("EVAL_OUT"):
        pathlib.Path(out).write_text(text + "\n", encoding="utf-8")
