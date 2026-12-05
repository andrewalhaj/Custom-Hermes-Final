"""The search over stored facts, by meaning and by words, and the order the judge gives what it found. It
reads current facts: those neither superseded nor retired.

A session in a project reads that project's facts and the facts with no project; a session with no project
reads only the facts with no project, and never another project's.
"""

from typing import Final, Literal, TypedDict

import psycopg
from psycopg.rows import TupleRow

from . import write_path

# How many facts one search gives back.
RESULTS: Final = 5
# How many facts each of the two searches may put forward to be fused: three times the results wanted
# and at least 15, which is 15 for 5 results.
POOL: Final = max(3 * RESULTS, 15)
# The constant of the fusion by rank: the higher, the less a first place outweighs a second.
FUSION_K: Final = 20
# Milliseconds the store has to answer one search: the recall deadline.
DEADLINE_MS: Final = 6000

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
    """The pool of candidates for a search: the facts nearest `vector` in meaning and those that share a
    word with `query`, fused, best first, each ranked by `fusion` and with no score.

    `vector` is the query's, from the build whose vectors the store holds. At most POOL facts, from the scope of
    a session whose project key is `project`; an empty list when the store has no current fact with a vector in
    that scope and none shares a word with `query`. `conn` is in autocommit mode with no transaction
    open, and is left that way.

    The store cancels the search after DEADLINE_MS milliseconds, which
    raises psycopg's QueryCanceled. That and every other psycopg error is the caller's to handle.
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
    """`pool` in the judge's order: each fact with its score, `scores[place]`, highest first, and without
    the facts scored under `write_path.RERANK_FLOOR`. Facts with one score keep the order they came in.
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
