"""The search over stored facts, by meaning and by words.

A session in a project reads that project's facts and the facts with no project; a session with no project
reads only the facts with no project, and never another project's.
"""

from typing import Final, TypedDict

import psycopg
from psycopg.rows import TupleRow

from . import embedding

# How many facts one search gives back.
RESULTS: Final = 5
# How many facts each of the two searches may put forward to be fused.
POOL: Final = max(3 * RESULTS, 15)
# The constant of the fusion by rank: the higher, the less a first place outweighs a second.
FUSION_K: Final = 20
# Milliseconds the store has to answer one search: the recall deadline.
DEADLINE_MS: Final = 6000

_OTHER_BUILD: Final = "select embedding_model from memory.facts where embedding_model <> %s limit 1"
# The function gives the pool back, best first.
_FUSED: Final = """
select id::text, body, basis, created_at::date::text, by_meaning, by_words
from memory.search_facts(%(vector)s, %(query)s, %(project)s, %(pool)s, %(k)s)
limit %(limit)s
"""


class Found(TypedDict):
    """One fact a search found, with what a note about it shows."""

    id: str
    fact: str
    basis: str
    stored: str  # the date, as YYYY-MM-DD
    by_meaning: int | None  # its place in the search by meaning, None when that search did not find it
    by_words: int | None  # its place in the search by words, None likewise


def facts(
    conn: psycopg.Connection[TupleRow], query: str, vector: list[float], build: str, project: str | None
) -> list[Found]:
    """The facts nearest `vector` in meaning and those that share a word with `query`, fused, best first.

    `vector` is the query's, from the embedding build `build`. At most RESULTS facts, from the scope of
    a session whose project key is `project`; an empty list when the store has no fact with a vector in
    that scope and none shares a word with `query`. `conn` is in autocommit mode with no transaction
    open, and is left that way.

    Raises embedding.Mismatch when the store holds a vector from a build other than `build`, with which
    the query's cannot be compared. The store cancels the search after DEADLINE_MS milliseconds, which
    raises psycopg's QueryCanceled. That and every other psycopg error is the caller's to handle.
    """
    # The limit is set for this transaction alone, so that it never outlives the search on the connection.
    with conn.transaction():
        conn.execute("select set_config('statement_timeout', %s, true)", (str(DEADLINE_MS),))
        other = conn.execute(_OTHER_BUILD, (build,)).fetchone()
        if other is not None:
            raise embedding.Mismatch(f"the Ollama serves {build}; the store holds vectors from {other[0]}")
        rows = conn.execute(
            _FUSED,
            {"vector": str(vector), "query": query, "project": project, "pool": POOL, "k": FUSION_K, "limit": RESULTS},
        ).fetchall()
    return [
        Found(id=row[0], fact=row[1], basis=row[2], stored=row[3], by_meaning=row[4], by_words=row[5]) for row in rows
    ]
