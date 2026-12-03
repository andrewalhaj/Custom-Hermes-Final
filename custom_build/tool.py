"""The two tools the provider offers: one stores a fact on purpose, one searches the stored facts.

`store_fact` answers one of three ways, so that a failure never reads as a stored fact or as a refusal:
`{"stored": id}`; `{"refused": why}`, for a text the filter turns away or an argument the model got wrong;
`{"error": code}`, for a failure the tool expects, which is recorded under that code first. A stored
fact has its vector and the build that made it: a fact that cannot be embedded is not stored.
`search_memory` answers `{"results": [...]}`, empty when there is nothing to find, or `{"error": ...}` with a reason
in words for a query the model got wrong, or with the code of a failure, recorded first. `find` is the
search under it, which automatic recall uses too.
"""

from collections.abc import Callable
from typing import Final

import psycopg
from psycopg.rows import TupleRow

from . import embedding, failures, project, search, write_path

BASES: Final = ("user_stated", "tool_observed", "assistant_inferred")
# How much of a fact is embedded, from its start; all of it is stored. On an agent host with no GPU the
# model takes about 3 seconds for 800 characters.
EMBED_CHARS: Final = 4000
# How much of a query is embedded, from its start; the search by words reads all of it.
QUERY_CHARS: Final = 1200
# How long each connect to the Ollama and each read from it may take; the tool runs inside the turn. It
# does not bound a request as a whole, nor the three a fact takes: `embedding.embed` says what is left.
EMBED_SECONDS: Final = 5.0

SCHEMA: Final[dict[str, object]] = {
    "name": "store_fact",
    "description": (
        "Store one fact in long-term memory, for this session and later ones: a plain statement of "
        "something the user stated, a tool showed, or you inferred, with `basis` saying which. "
        "Not a plan, a step you are about to take, or how something felt."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "fact": {"type": "string", "description": "The fact, as one plain statement."},
            "basis": {
                "type": "string",
                "enum": list(BASES),
                "description": "What the fact rests on: the user stated it, a tool showed it, or you inferred it.",
            },
        },
        "required": ["fact", "basis"],
    },
}

SEARCH_SCHEMA: Final[dict[str, object]] = {
    "name": "search_memory",
    "description": (
        "Search long-term memory for the stored facts nearest `query` in meaning and those that share a "
        "word with it: facts from this project and facts that belong to no project. The nearest facts "
        "come back even when none is close, so read each before relying on it. An empty list means "
        "there was nothing to find; an error means the search did not run."
    ),
    "parameters": {
        "type": "object",
        "properties": {"query": {"type": "string", "description": "What to look for, as a question or in words."}},
        "required": ["query"],
    },
}


def store_fact(
    args: dict[str, object],
    *,
    session_id: str | None,
    read_settings: failures.ReadSettings,
    read_ollama_url: Callable[[], str],
) -> dict[str, str]:
    """Run the tool for one call and return its answer.

    `{"refused": why}` when `fact` is not text, `basis` is not one of BASES, or the redacted text fails
    the pattern filter, as a whole or in what is left of it beside the masked parts; nothing is
    recorded, the store is not opened and nothing is sent to the Ollama. `{"error": code}`, after the
    code is recorded as failed under the machine's name: `db.auth` or `db.unreachable` when the store
    cannot be opened, `embed.unavailable` or `embed.model_mismatch` when `embedding.for_store` raises
    it for the text's first EMBED_CHARS characters, each connect and each read given EMBED_SECONDS,
    `db.unreachable` when the connection is lost during that or during the write, `db.query` when the
    store refuses the write, by its row policy or for want of a grant. `{"stored": id}` with the new
    row's id otherwise. The connection is closed before returning.

    Anything else is not caught: settings.Unusable from `read_settings` or `read_ollama_url`, what
    `project.current` raises for a workspace it cannot key, an ImportError when Hermes's redactor cannot be
    imported, and any other error from the store, such as a missing table or a statement it cancels.
    Nothing is stored in any of those cases.
    """
    fact, basis = args.get("fact"), args.get("basis")
    if not isinstance(fact, str):
        return {"refused": "fact must be text"}
    if not isinstance(basis, str) or basis not in BASES:
        return {"refused": f"basis must be one of {', '.join(BASES)}"}
    body = failures.redact(fact).strip()
    # The words the redaction left as they were. A text that is a key and little else has nothing worth
    # keeping once the key is masked, and would be stored as the mask.
    given = set(fact.split())
    unmasked = " ".join(word for word in body.split() if word in given)
    if reason := write_path.refusal(body) or write_path.refusal(unmasked):
        return {"refused": reason}
    machine_name, database_url = read_settings()
    url = read_ollama_url()
    key = project.current()
    opened = failures.connect(machine_name, database_url)
    if opened[0] is None:
        return {"error": opened[1]}
    conn = opened[0]
    try:
        try:
            vector, build = embedding.for_store(conn, url, body[:EMBED_CHARS], timeout=EMBED_SECONDS)
        # The messages of both hold a build's name at most: nothing of the fact, and no address.
        except embedding.Unavailable as exc:
            return _failed(conn, "embed.unavailable", str(exc), machine_name, key, session_id)
        except embedding.Mismatch as exc:
            return _failed(conn, "embed.model_mismatch", str(exc), machine_name, key, session_id)
        except psycopg.OperationalError:
            if not conn.closed:  # the store answered with a failure that is not expected here
                raise
            # Lost while the store was asked which build it holds, so the event has no connection either.
            return _failed(None, "db.unreachable", None, machine_name, key, session_id)
        return _insert(conn, body, basis, key, machine_name, session_id, str(vector), build)
    finally:
        conn.close()


def _failed(
    conn: psycopg.Connection[TupleRow] | None,
    code: str,
    why: str | None,
    machine_name: str,
    key: str | None,
    session_id: str | None,
) -> dict[str, str]:
    """Record `code` as failed, through `conn` when there is one, and answer `{"error": code}`."""
    failures.record(conn, code, "failed", source=machine_name, project=key, session_id=session_id, reason=why)
    return {"error": code}


def _insert(
    conn: psycopg.Connection[TupleRow],
    body: str,
    basis: str,
    key: str | None,
    machine_name: str,
    session_id: str | None,
    vector: str,
    build: str,
) -> dict[str, str]:
    """Write the row and answer `{"stored": id}`, or record why not and answer `{"error": code}`.

    `vector` is the vector as text, which the column's type reads.
    """
    try:
        row = conn.execute(
            "insert into memory.facts (body, basis, project, source, session_id, embedding, embedding_model)"
            " values (%s, %s, %s, %s, %s, %s, %s) returning id::text",
            (body, basis, key, machine_name, session_id, vector, build),
        ).fetchone()
    except psycopg.OperationalError:
        if not conn.closed:  # the store answered: a cancelled or failed statement, which is not expected here
            raise
        # The connection is gone, so the event has nothing to be written through.
        failures.record(None, "db.unreachable", "failed", source=machine_name, project=key, session_id=session_id)
        return {"error": "db.unreachable"}
    except psycopg.errors.InsufficientPrivilege as exc:
        # The store refuses the write: its row policy, as for a source that is not the login's name, or a
        # login without the grant. psycopg's message can quote the row, so only the SQL state is kept.
        failures.record(
            conn,
            "db.query",
            "failed",
            source=machine_name,
            project=key,
            session_id=session_id,
            reason=f"SQL state {exc.sqlstate}",
        )
        return {"error": "db.query"}
    if row is None:
        raise RuntimeError("the insert returned no row")
    stored: str = row[0]
    return {"stored": stored}


def search_memory(
    args: dict[str, object],
    *,
    session_id: str | None,
    read_settings: failures.ReadSettings,
    read_ollama_url: Callable[[], str],
) -> dict[str, object]:
    """Run the search tool for one call and return its answer.

    `{"results": [...]}` with what `find` found, an empty list when nothing matches. `{"error": why}`,
    in words and with nothing recorded, when `query` is not text or is blank: the model's misuse.
    `{"error": code}` with the code `find` recorded when the search failed. Raises what `find` raises.
    """
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return {"error": "query must be text that is not blank"}
    found = find(query, session_id=session_id, read_settings=read_settings, read_ollama_url=read_ollama_url)
    return {"error": found} if isinstance(found, str) else {"results": found}


def find(
    query: str, *, session_id: str | None, read_settings: failures.ReadSettings, read_ollama_url: Callable[[], str]
) -> list[search.Found] | str:
    """The facts a search for `query` finds for the active session, or the code of why it found none.

    A list, as `search.facts` gives it. A code, as text, after it is recorded as failed under the
    machine's name: `db.auth` or `db.unreachable` when the store cannot be opened; `embed.unavailable`
    or `embed.model_mismatch` when `embedding.for_store` raises it for the query's first QUERY_CHARS
    characters, each connect and each read given EMBED_SECONDS; `db.unreachable` when the connection
    is lost during the search; `recall.timeout` when the store cancels the search at its deadline. There
    is no search by words alone when the query cannot be embedded. The query is redacted before it is
    sent anywhere, and the connection is closed before returning. The deadline is the store's own: a
    store, an Ollama or a network that stops answering altogether is not bounded here, and a caller that
    cannot wait bounds it itself.

    Anything else is not caught: settings.Unusable from `read_settings` or `read_ollama_url`, what
    `project.current` raises for a workspace it cannot key, an ImportError when Hermes's redactor cannot be
    imported, and any other error from the store, such as a missing column.
    """
    # Redacted like everything sent to the store. Stored facts are redacted too, so no match is lost.
    query = failures.redact(query)
    machine_name, database_url = read_settings()
    url = read_ollama_url()
    key = project.current()
    opened = failures.connect(machine_name, database_url)
    if opened[0] is None:
        return opened[1]
    conn = opened[0]
    try:
        return _search(conn, query, url, key, machine_name, session_id)
    finally:
        conn.close()


def _search(
    conn: psycopg.Connection[TupleRow],
    query: str,
    url: str,
    key: str | None,
    machine_name: str,
    session_id: str | None,
) -> list[search.Found] | str:
    """What the search found, or the code of why it found nothing, recorded first."""
    try:
        vector = _query_vector(conn, url, query[:QUERY_CHARS])
    # The messages of both hold a build's name at most: nothing of the query, and no address.
    except embedding.Unavailable as exc:
        return _failed(conn, "embed.unavailable", str(exc), machine_name, key, session_id)["error"]
    except embedding.Mismatch as exc:
        return _failed(conn, "embed.model_mismatch", str(exc), machine_name, key, session_id)["error"]
    except psycopg.errors.QueryCanceled:
        # The store did not say in time which build it holds. The connection lives on, as below.
        return _failed(conn, "recall.timeout", None, machine_name, key, session_id)["error"]
    except psycopg.OperationalError:
        if not conn.closed:  # the store answered with a failure that is not expected here
            raise
        return _failed(None, "db.unreachable", None, machine_name, key, session_id)["error"]
    try:
        return search.facts(conn, query, vector, key)
    except psycopg.errors.QueryCanceled:
        # The statement was cancelled and the connection lives on, so the event is written through it.
        # A cancel by an operator, or by a shorter limit the store sets for the role, reads the same.
        return _failed(conn, "recall.timeout", None, machine_name, key, session_id)["error"]
    except psycopg.OperationalError:
        if not conn.closed:  # the store answered with a failure that is not expected here
            raise
        # The connection is gone, so the event has nothing to be written through.
        return _failed(None, "db.unreachable", None, machine_name, key, session_id)["error"]


def _query_vector(conn: psycopg.Connection[TupleRow], url: str, text: str) -> list[float]:
    """The vector of a query's `text`, as `embedding.for_store` gives it and raises for it.

    The store's time limit for a search is set for every statement on `conn` first, so that the check
    of the store's build waits on the store no longer than the search may. `conn` is the search's own,
    closed after it.
    """
    conn.execute("select set_config('statement_timeout', %s, false)", (str(search.DEADLINE_MS),))
    return embedding.for_store(conn, url, text, timeout=EMBED_SECONDS)[0]
