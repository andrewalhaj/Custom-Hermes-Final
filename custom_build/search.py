"""The search over stored facts, by meaning and by words, and the order the judge gives what it found.

It reads current facts only, those neither superseded nor retired. A session in a project reads that
project's facts and the facts with no project; a session with no project reads only the facts with no
project, and never another project's. A query is redacted before it is sent anywhere.

`find` is a whole search for the active session, which the `search_memory` tool and automatic recall both
use; `facts` is its pool of candidates and `reranked` that pool in the judge's order. An error no function
here names is not caught, and reaches the boundary wrapper.
"""

import time
from collections.abc import Callable
from typing import Final, Literal, TypedDict

import psycopg
from psycopg.rows import TupleRow

from . import embedding, failures, judge, project, write_path

# How many facts one search gives back.
RESULTS: Final = 5
# How many facts each of the two searches may put forward to be fused: three times the results wanted
# and at least 15, which is 15 for 5 results.
POOL: Final = max(3 * RESULTS, 15)
# The constant of the fusion by rank: the higher, the less a first place outweighs a second.
FUSION_K: Final = 20
# Milliseconds the store has to answer one search: the recall deadline.
DEADLINE_MS: Final = 6000

# How much of a query is embedded, from its start; the search by words reads all of it.
QUERY_CHARS: Final = 1200
# Seconds of a search's time kept back from the rerank, to hand the results over once the judge has answered.
RERANK_MARGIN: Final = 0.3

# The function gives the pool back, best first.
_FUSED: Final = """
select id::text, body, basis, created_at::date::text, by_meaning, by_words
from memory.search_current_facts(%(vector)s, %(query)s, %(project)s, %(pool)s, %(k)s)
"""


class Found(TypedDict):
    """One fact a search found, with what a note about it shows."""

    id: str
    fact: str
    basis: str
    stored: str  # the date, as YYYY-MM-DD
    by_meaning: int | None  # its place in the search by meaning, None when that search did not find it
    by_words: int | None  # its place in the search by words, None likewise
    ranked_by: Literal["fusion", "judge"]  # which stage gave it its place among the results
    score: float | None  # the judge's probability that it helps answer the message, None when not judged


def facts(conn: psycopg.Connection[TupleRow], query: str, vector: list[float], project: str | None) -> list[Found]:
    """The pool of candidates for a search, best first.

    They are the facts nearest `vector` in meaning and those that share a word with `query`, fused, each
    ranked by `fusion` and with no score. `vector` is the query's, from the build whose vectors the store
    holds. `conn` is in autocommit mode with no transaction open, and is left that way.

    Returns: at most POOL facts from the scope of a session whose project key is `project`; `[]` when the
        store has no current fact with a vector in that scope and none shares a word with `query`.
    Raises: psycopg's QueryCanceled when the store cancels the search after DEADLINE_MS milliseconds, and
        every other psycopg error, each the caller's to handle.
    """
    # The limit is set for this transaction alone, so that it never outlives the search on the connection.
    with conn.transaction():
        conn.execute("select set_config('statement_timeout', %s, true)", (str(DEADLINE_MS),))
        rows = conn.execute(
            _FUSED,
            {"vector": str(vector), "query": query, "project": project, "pool": POOL, "k": FUSION_K},
        ).fetchall()
    return [
        Found(
            id=row[0],
            fact=row[1],
            basis=row[2],
            stored=row[3],
            by_meaning=row[4],
            by_words=row[5],
            ranked_by="fusion",
            score=None,
        )
        for row in rows
    ]


def reranked(pool: list[Found], scores: list[float]) -> list[Found]:
    """`pool` in the judge's order, without the facts scored under `write_path.RERANK_FLOOR`.

    Each fact has its score, `scores[place]`, highest first; facts with one score keep the order they came in.
    `scores` holds one probability for each fact of `pool`.
    """
    judged = [
        Found(
            id=fact["id"],
            fact=fact["fact"],
            basis=fact["basis"],
            stored=fact["stored"],
            by_meaning=fact["by_meaning"],
            by_words=fact["by_words"],
            ranked_by="judge",
            score=score,
        )
        for fact, score in zip(pool, scores, strict=True)
    ]
    judged.sort(key=_score, reverse=True)
    return [fact for fact in judged if _score(fact) >= write_path.RERANK_FLOOR]


def _score(fact: Found) -> float:
    return fact["score"] or 0.0


def find(
    query: str,
    *,
    session_id: str | None,
    read_settings: failures.ReadSettings,
    read_ollama_url: Callable[[], str],
    read_judge: Callable[[], judge.At],
) -> list[Found] | str:
    """The facts a search for `query` finds for the active session, or the code of why it found none.

    A query that cannot be embedded fails the search: there is no search by words alone. Nothing here bounds
    a store, an Ollama or a network that stops answering altogether, so a caller that cannot wait sets its
    own limit.

    Returns: at most RESULTS facts, best first, in the judge's order and without those it scores under the
        floor; `[]` when nothing matches; or a failure's code, as text, after it is recorded.
    Records: db.auth, db.unreachable, embed.unavailable, embed.model_mismatch, recall.timeout (failed);
        rerank.fallback (degraded), with the judge's code as its reason, when the judge failed, timed out or
        had no time left of the search's own: the pool's first facts are returned in their fused order.
    Raises: settings.Unusable, and what `project.current` raises for a workspace it cannot key, each before
        anything is sent anywhere.
    """
    started = time.monotonic()
    # Redacted like everything sent to the store. Stored facts are redacted too, so no match is lost.
    query = failures.redact(query)
    machine_name, database_url = read_settings()
    url = read_ollama_url()
    at = read_judge()
    key = project.current()
    opened = failures.connect(machine_name, database_url)
    if opened[0] is None:
        return opened[1]
    conn = opened[0]
    try:
        pool = _search(conn, query, url, key, machine_name, session_id)
        if isinstance(pool, str) or not pool:
            return pool
        return _reranked(conn, pool, query, at, started, key, machine_name, session_id)
    finally:
        conn.close()


def _search(
    conn: psycopg.Connection[TupleRow],
    query: str,
    url: str,
    key: str | None,
    machine_name: str,
    session_id: str | None,
) -> list[Found] | str:
    """The pool the search found, or the code of why it found nothing, recorded first."""
    try:
        vector = _query_vector(conn, url, query[:QUERY_CHARS])
    # The messages of both hold a build's name at most: nothing of the query, and no address.
    except embedding.Unavailable as exc:
        return _failed(conn, "embed.unavailable", str(exc), machine_name, key, session_id)
    except embedding.Mismatch as exc:
        return _failed(conn, "embed.model_mismatch", str(exc), machine_name, key, session_id)
    except psycopg.errors.QueryCanceled:
        # The store did not say in time which build it holds. The connection lives on, as below.
        return _failed(conn, "recall.timeout", None, machine_name, key, session_id)
    except psycopg.OperationalError:
        if not conn.closed:  # the store answered with a failure that is not expected here
            raise
        return _failed(None, "db.unreachable", None, machine_name, key, session_id)
    try:
        return facts(conn, query, vector, key)
    except psycopg.errors.QueryCanceled:
        # The statement was cancelled and the connection lives on, so the event is written through it.
        # A cancel by an operator, or by a shorter limit the store sets for the role, reads the same.
        return _failed(conn, "recall.timeout", None, machine_name, key, session_id)
    except psycopg.OperationalError:
        if not conn.closed:  # the store answered with a failure that is not expected here
            raise
        # The connection is gone, so the event has nothing to be written through.
        return _failed(None, "db.unreachable", None, machine_name, key, session_id)


def _reranked(
    conn: psycopg.Connection[TupleRow],
    pool: list[Found],
    query: str,
    at: judge.At,
    started: float,
    key: str | None,
    machine_name: str,
    session_id: str | None,
) -> list[Found]:
    """The results of a search whose `pool` was found, in the judge's order where it can be asked.

    When the judge cannot be asked in the time left, or fails, they are the pool's first facts as they are,
    after recording why, with whether the judge was asked in the event's detail.
    """
    left = min(judge.DEADLINE, DEADLINE_MS / 1000 - (time.monotonic() - started) - RERANK_MARGIN)
    asked = left > 0
    why = "" if asked else "judge.timeout"
    scores: list[float] = []
    if not why:
        try:
            scores = judge.relevance(
                query,
                [fact["fact"] for fact in pool],
                write_path.RERANK_QUESTION,
                url=at.url,
                key=at.key,
                model=at.model,
                timeout=left,
            )
        except judge.Timeout:
            why = "judge.timeout"
        except judge.Failed:
            why = "judge.error"
    if not why:
        return reranked(pool, scores)[:RESULTS]
    # The notes are still worth giving: the fused order stands, and the turn is not told of a failure.
    failures.record(
        conn,
        "rerank.fallback",
        "degraded",
        source=machine_name,
        project=key,
        session_id=session_id,
        reason=why,
        # Whether a request was made: with no time left none is, and the judge is not what was slow.
        detail={"asked": asked},
    )
    return pool[:RESULTS]


def _query_vector(conn: psycopg.Connection[TupleRow], url: str, text: str) -> list[float]:
    """The vector of a query's `text`, as `embedding.for_store` gives it and raises for it.

    `conn` must be the search's own, closed after it: the store's time limit for a search is set on it.
    """
    # For every statement on `conn`, and first, so that the check of the store's build waits on the store
    # no longer than the search may.
    conn.execute("select set_config('statement_timeout', %s, false)", (str(DEADLINE_MS),))
    return embedding.for_store(conn, url, text, timeout=embedding.EMBED_SECONDS)[0]


def _failed(
    conn: psycopg.Connection[TupleRow] | None,
    code: str,
    why: str | None,
    machine_name: str,
    key: str | None,
    session_id: str | None,
) -> str:
    """Record `code` as failed, through `conn` when there is one, and answer the code."""
    failures.record(conn, code, "failed", source=machine_name, project=key, session_id=session_id, reason=why)
    return code
