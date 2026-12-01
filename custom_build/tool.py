"""The tool the agent stores a fact with on purpose.

Its answer is one of three, so that a failure never reads as a stored fact or as a refusal:
`{"stored": id}`; `{"refused": why}`, for a text the filter turns away or an argument the model got wrong;
`{"error": code}`, for a failure the tool expects, which is recorded under that code first.
"""

from typing import Final

import psycopg
from psycopg.rows import TupleRow

from . import failures, project, write_path

BASES: Final = ("user_stated", "tool_observed", "assistant_inferred")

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


def store_fact(
    args: dict[str, object], *, session_id: str | None, read_settings: failures.ReadSettings
) -> dict[str, str]:
    """Run the tool for one call and return its answer.

    `{"refused": why}` when `fact` is not text, `basis` is not one of BASES, or the redacted text fails
    the pattern filter, as a whole or in what is left of it beside the masked parts; nothing is
    recorded, and the store is not opened. `{"error": code}`, after the
    code is recorded as failed under the machine's name: `db.auth` or `db.unreachable` when the store
    cannot be opened, `db.unreachable` when the connection is lost during the write, `db.query` when the
    store refuses the write, by its row policy or for want of a grant. `{"stored": id}` with the new row's id otherwise. The connection is closed before returning.

    Anything else is not caught: settings.Unusable from `read_settings`, what `project.current` raises
    for a workspace it cannot key, an ImportError when Hermes's redactor cannot be imported, and any
    other error from the store, such as a missing table or a statement it cancels. Nothing is stored in
    any of those cases.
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
    key = project.current()
    opened = failures.connect(machine_name, database_url)
    if opened[0] is None:
        return {"error": opened[1]}
    conn = opened[0]
    try:
        return _insert(conn, body, basis, key, machine_name, session_id)
    finally:
        conn.close()


def _insert(
    conn: psycopg.Connection[TupleRow],
    body: str,
    basis: str,
    key: str | None,
    machine_name: str,
    session_id: str | None,
) -> dict[str, str]:
    """Write the row and answer `{"stored": id}`, or record why not and answer `{"error": code}`."""
    try:
        row = conn.execute(
            "insert into memory.facts (body, basis, project, source, session_id) values (%s, %s, %s, %s, %s)"
            " returning id::text",
            (body, basis, key, machine_name, session_id),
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
