"""The two tools the provider offers the agent: `store_fact` and `search_memory`.

Each answers a mapping. A failure the tool expects is `{"error": code}`, recorded under that code first,
and never reads as a result or as a refusal. An error no function here names is not caught, and reaches
the boundary wrapper.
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
    """Run the `store_fact` tool for one call.

    `turn` is the session's user turn the call is made in, stored with the fact as the turn it came from, or
    None before any turn has started.

    Returns:
        {"stored": id}, the new row or the current fact of this project that already holds the text, with
            "superseded": id beside it when the new fact replaced a stored one.
        {"refused": why} when `fact` is not text, `basis` is not one of BASES, or the redacted text fails
            the pattern filter, as a whole or in what is left of it beside the masked parts. Nothing is
            recorded, the store is not opened and nothing is sent to the Ollama.
        {"error": code} for a failure, recorded first. `store.gate_error` has "queued": true or false
            beside it: whether the fact waits in `store_queue` to be tried again, which it does unless the
            judge refused the request as over its context. Nothing is stored.
    Records: db.auth or db.unreachable (failed) when the store cannot be opened, as `failures.connect` says;
        db.unreachable, db.query, embed.unavailable, embed.model_mismatch, judge.error, judge.timeout and
        store.gate_error (failed), as `fact_store.attempt` says for each; db.query (degraded)
        for a fact another call stored at the same moment, which is answered {"stored": id} with that fact.
    Raises: settings.Unusable; what `project.current` raises for a workspace it cannot key; what
        `store_queue.add` raises for a queue that cannot be written.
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
    """Run the `search_memory` tool for one call.

    Returns: {"results": [...]} with what `search.find` found, `[]` when nothing matches; {"error": why}, in
        words and with nothing recorded, when `query` is not text or is blank, the model's misuse; or
        {"error": code} with the code `search.find` recorded when the search failed.
    Raises: what `search.find` raises.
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
