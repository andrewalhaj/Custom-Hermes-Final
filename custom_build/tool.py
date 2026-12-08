"""The two tools the provider offers: one stores a fact on purpose, one searches the stored facts.

`store_fact` answers one of three ways, so that a failure never reads as a stored fact or as a refusal:
`{"stored": id}`, with `"superseded": id` beside it when the new fact replaced a stored one;
`{"refused": why}`, for a text the filter turns away or an argument the model got wrong; `{"error": code}`,
for a failure the tool expects, which is recorded under that code first, with `"queued": true` or
`false` beside `store.gate_error`, the one failure after which a fact may still be stored later. A
stored fact has its vector and the build that made it: a fact that cannot be embedded is not stored.
`search_memory` answers `{"results": [...]}`, empty when there is nothing to find, or `{"error": ...}` with a reason
in words for a query the model got wrong, or with the code of a failure, recorded first. `search.find` is
the search under it, which automatic recall uses too. Every fact goes through the one store function,
`fact_store.attempt`.
"""

from collections.abc import Callable, Mapping
from typing import Final

from . import fact_store, failures, judge, project, search, store_queue, write_path

BASES: Final = ("user_stated", "tool_observed", "assistant_inferred")
# Who wrote a fact the agent stores: the agent, on purpose.
ORIGIN: Final = store_queue.EXPLICIT

SCHEMA: Final[dict[str, object]] = {
    "name": "store_fact",
    "description": (
        "Store one fact in long-term memory, for this session and later ones: a plain statement of "
        "something the user stated, a tool showed, or you inferred, with `basis` saying which. "
        "Not a plan, a step you are about to take, or how something felt. An error of "
        "`store.gate_error` with `queued` true means the fact was kept to be stored later: do not "
        "store it again. With `queued` false it was not kept, because a stored fact close to it is "
        "too long to be compared: storing the same text again gets the same answer."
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
        "word with it: facts from this project and facts that belong to no project. A judge orders them "
        "by how likely each is to help answer the query and drops the unlikely ones; a result's "
        "`ranked_by` says `fusion` when the judge could not be asked, and then the nearest facts come "
        "back even when none is close, so read each before relying on it. An empty list means there "
        "was nothing to find; an error means the search did not run."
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
    turn: int | None = None,
    read_settings: failures.ReadSettings,
    read_ollama_url: Callable[[], str],
    read_judge: Callable[[], judge.At],
) -> Mapping[str, object]:
    """Run the tool for one call and return its answer. `turn` is the session's user turn the call is
    made in, stored with the fact as the turn it came from, or None before any turn has started.

    `{"refused": why}` when `fact` is not text, `basis` is not one of BASES, or the redacted text fails
    the pattern filter, as a whole or in what is left of it beside the masked parts; nothing is
    recorded, the store is not opened and nothing is sent to the Ollama. `{"error": code}`, after the
    code is recorded as failed under the machine's name: `db.auth` or `db.unreachable` when the store
    cannot be opened, `embed.unavailable` or `embed.model_mismatch` when `embedding.for_store` raises
    it for the text's first
    `fact_store.EMBED_CHARS` characters, each connect and each read given `embedding.EMBED_SECONDS`,
    `db.unreachable` when the connection is lost during that or during the write, `db.query` when the
    store refuses the write, by its row policy or for want of a grant. `{"error": "store.gate_error",
    "queued": true or false}` when the judge had to decide whether the fact replaces a stored one and
    could not: nothing is stored, and `queued` says whether the fact waits in `store_queue` to be tried again,
    which it does unless the judge refused the request as over its context. Otherwise what
    `fact_store`'s `_write` answers:
    `{"stored": id}`, the id of the new row or of the current fact of this project that already holds the
    text, and `"superseded": id` beside it when the new fact replaced a stored one. A fact the store
    refuses as a second current copy of its text, which another call stored at the same moment, is answered
    `{"stored": id}` with that call's fact too, after `db.query` is recorded as degraded: that event
    goes with a stored fact, not a failure. The connection is closed before returning.

    Anything else is not caught: settings.Unusable from `read_settings`, `read_ollama_url` or
    `read_judge`, what `project.current` raises for a workspace it cannot key, an ImportError when
    Hermes's redactor cannot be imported, any other error from the store, such as a missing table or a
    statement it cancels, and what `store_queue.add` raises for a queue that cannot be written. Nothing is
    stored in any of those cases.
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
    at = read_judge()
    key = project.current()
    opened = failures.connect(machine_name, database_url)
    if opened[0] is None:
        return {"error": opened[1]}
    conn = opened[0]
    try:
        fact = store_queue.Waiting(body, basis, key, machine_name, session_id, ORIGIN, source_turn=turn)
        return fact_store.attempt(conn, fact, url, at)
    finally:
        conn.close()


def search_memory(
    args: dict[str, object],
    *,
    session_id: str | None,
    read_settings: failures.ReadSettings,
    read_ollama_url: Callable[[], str],
    read_judge: Callable[[], judge.At],
) -> dict[str, object]:
    """Run the search tool for one call and return its answer.

    `{"results": [...]}` with what `search.find` found, an empty list when nothing matches. `{"error": why}`,
    in words and with nothing recorded, when `query` is not text or is blank: the model's misuse.
    `{"error": code}` with the code `search.find` recorded when the search failed. Raises what `search.find` raises.
    """
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return {"error": "query must be text that is not blank"}
    found = search.find(
        query,
        session_id=session_id,
        read_settings=read_settings,
        read_ollama_url=read_ollama_url,
        read_judge=read_judge,
    )
    return {"error": found} if isinstance(found, str) else {"results": found}
