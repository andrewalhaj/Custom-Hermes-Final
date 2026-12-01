"""The search over stored facts: by words, for now.

A session in a project reads that project's facts and the facts with no project; a session with no project
reads only the facts with no project, and never another project's.
"""

from typing import Final, TypedDict

import psycopg
from psycopg.rows import TupleRow

# How many facts one search gives back.
RESULTS: Final = 5
# Milliseconds the store has to answer one search: the recall deadline.
DEADLINE_MS: Final = 6000

# `plainto_tsquery` joins the query's words with AND, which a long question never satisfies, so its
# operators become OR. A query of stop words alone leaves nothing to search with, and finds nothing.
# A project that is null compares as unknown, so the one condition serves both kinds of session.
_BY_WORDS: Final = """
with words as (
  select nullif(replace(plainto_tsquery('english', %(query)s)::text, ' & ', ' | '), '')::tsquery as q
)
select f.id::text, f.body, f.basis, f.created_at::date::text
from memory.facts f, words
where (f.project is null or f.project = %(project)s)
  and f.search_text @@ words.q
order by ts_rank_cd(f.search_text, words.q) desc, f.created_at desc
limit %(limit)s
"""


class Found(TypedDict):
    """One fact a search found, with what a note about it shows."""

    id: str
    fact: str
    basis: str
    stored: str  # the date, as YYYY-MM-DD


def facts(conn: psycopg.Connection[TupleRow], query: str, project: str | None) -> list[Found]:
    """The facts that share a word with `query`, best match first and the newer of equals first.

    At most RESULTS of them, from the scope of a session whose project key is `project`; an empty list
    when nothing matches. `conn` is in autocommit mode with no transaction open, and is left that way.
    The store cancels the search after DEADLINE_MS milliseconds, which raises psycopg's QueryCanceled.
    That and every other psycopg error is the caller's to handle.
    """
    # The limit is set for this transaction alone, so that it never outlives the search on the connection.
    with conn.transaction():
        conn.execute("select set_config('statement_timeout', %s, true)", (str(DEADLINE_MS),))
        rows = conn.execute(_BY_WORDS, {"query": query, "project": project, "limit": RESULTS}).fetchall()
    return [Found(id=row[0], fact=row[1], basis=row[2], stored=row[3]) for row in rows]
