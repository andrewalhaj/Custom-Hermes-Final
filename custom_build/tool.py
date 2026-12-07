"""The two tools the provider offers: one stores a fact on purpose, one searches the stored facts.

`store_fact` answers one of three ways, so that a failure never reads as a stored fact or as a refusal:
`{"stored": id}`, with `"superseded": id` beside it when the new fact replaced a stored one;
`{"refused": why}`, for a text the filter turns away or an argument the model got wrong; `{"error": code}`,
for a failure the tool expects, which is recorded under that code first, with `"queued": true` or
`false` beside `store.gate_error`, the one failure after which a fact may still be stored later. A
stored fact has its vector and the build that made it: a fact that cannot be embedded is not stored.
`search_memory` answers `{"results": [...]}`, empty when there is nothing to find, or `{"error": ...}` with a reason
in words for a query the model got wrong, or with the code of a failure, recorded first. `find` is the
search under it, which automatic recall uses too.
"""

import time
from collections.abc import Callable, Mapping
from typing import Final

import psycopg
from psycopg.rows import TupleRow

from . import embedding, failures, judge, project, search, store_queue, write_path

BASES: Final = ("user_stated", "tool_observed", "assistant_inferred")
# How much of a fact is embedded, from its start; all of it is stored. On an agent host with no GPU the
# model takes about 3 seconds for 800 characters.
EMBED_CHARS: Final = 4000
# How much of a query is embedded, from its start; the search by words reads all of it.
QUERY_CHARS: Final = 1200
# How long each connect to the Ollama and each read from it may take; the tool runs inside the turn. It
# does not bound a request as a whole, nor the three a fact takes: `embedding.embed` says what is left.
EMBED_SECONDS: Final = 5.0
# Seconds for a fact the extraction model proposed: it is stored after the reply is shown, where a slow
# embedding holds up no turn.
EXTRACT_EMBED_SECONDS: Final = 30.0
# The reason a fact is retired for when its entry is removed from built-in memory.
RETIRED_AS: Final = "removed from built-in memory"
# Who wrote a fact the agent stores or built-in memory mirrors: someone, on purpose.
ORIGIN: Final = store_queue.EXPLICIT
# Seconds of a search's time kept back from the rerank, to hand the results over once the judge has answered.
RERANK_MARGIN: Final = 0.3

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
    it for the text's first EMBED_CHARS characters, each connect and each read given EMBED_SECONDS,
    `db.unreachable` when the connection is lost during that or during the write, `db.query` when the
    store refuses the write, by its row policy or for want of a grant. `{"error": "store.gate_error",
    "queued": true or false}` when the judge had to decide whether the fact replaces a stored one and
    could not: nothing is stored, and `queued` says whether the fact waits in `store_queue` to be tried again,
    which it does unless the judge refused the request as over its context. Otherwise what `_write` answers:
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
        return _attempt(conn, fact, url, at)
    finally:
        conn.close()


def _attempt(
    conn: psycopg.Connection[TupleRow],
    fact: store_queue.Waiting,
    url: str,
    at: judge.At,
    *,
    waiting: bool = False,
    replaces: str | None = None,
    timeout: float | None = None,
) -> Mapping[str, object]:
    """Embed `fact` and store it: what `_store` answers, or `{"error": code}` after recording why the
    fact could not be embedded, as `store_fact` says. `waiting` and `replaces` are `_store`'s, and
    `timeout` the seconds each request to the Ollama is given, EMBED_SECONDS when None."""
    try:
        vector, build = embedding.for_store(
            conn, url, fact.body[:EMBED_CHARS], timeout=EMBED_SECONDS if timeout is None else timeout
        )
    # The messages of both hold a build's name at most: nothing of the fact, and no address.
    except embedding.Unavailable as exc:
        return _failed(conn, "embed.unavailable", str(exc), fact.machine_name, fact.project, fact.session_id)
    except embedding.Mismatch as exc:
        return _failed(conn, "embed.model_mismatch", str(exc), fact.machine_name, fact.project, fact.session_id)
    except psycopg.OperationalError:
        if not conn.closed:  # the store answered with a failure that is not expected here
            raise
        # Lost while the store was asked which build it holds, so the event has no connection either.
        return _failed(None, "db.unreachable", None, fact.machine_name, fact.project, fact.session_id)
    return _store(conn, fact, str(vector), build, at, waiting=waiting, replaces=replaces)


def store_extracted(
    conn: psycopg.Connection[TupleRow], fact: store_queue.Waiting, url: str, at: judge.At
) -> Mapping[str, object]:
    """Store one fact the extraction model proposed and the judge kept, through `conn`, which stays open.

    What `store_fact` answers once a fact's text is accepted, with the same events recorded, but with
    EXTRACT_EMBED_SECONDS for each request to the Ollama: `{"stored": id}`, with `"superseded": id`
    beside it when it replaced a stored fact, or `{"error": code}`, with `"queued": true or false` beside
    `store.gate_error`. Not caught: what `store_fact` does not catch of the store's and the queue's errors.
    """
    return _attempt(conn, fact, url, at, timeout=EXTRACT_EMBED_SECONDS)


def mirror(
    action: str,
    content: str,
    previous: str | None,
    *,
    session_id: str | None,
    turn: int | None = None,
    read_settings: failures.ReadSettings,
    read_ollama_url: Callable[[], str],
    read_judge: Callable[[], judge.At],
) -> None:
    """Mirror one write Hermes committed to built-in memory: `action` is `add`, `replace` or `remove`,
    `content` the entry as it now is, `previous` the entry as it was, or None, and `turn` the session's
    user turn the write was made in, as `store_fact` takes it.

    An added or a replaced entry is stored as `store_fact` stores a fact once its text is accepted,
    redacted, with the basis `user_stated` and no project, whatever the session's workspace. The pattern
    filter is not applied: a person approved the text. For a replaced entry, the current fact with no
    project that holds `previous`, redacted, is marked as superseded by the stored fact, as `_write`
    says for `replaces`, and the judge is not asked. When no current fact holds it, or `previous` is None
    or empty, the entry is stored as an added one is.

    A removed entry retires the current fact with no project that holds `previous`, redacted, with the
    reason RETIRED_AS: nothing is embedded and the judge is not asked. When no current fact holds it
    nothing is retired, and when `previous` is None or empty nothing is read or opened.

    Nothing is returned, because Hermes takes nothing back. A failure `store_fact` answers with a code is
    recorded under that code, as there, a fact the judge could not decide on waits in `store_queue`, and
    the caller is not told: the events are where such a write shows. Raises ValueError for any other
    action, before anything is read. Not caught: what `store_fact` does not catch, and what psycopg
    raises while the fact that holds `previous` is looked for or retired.
    """
    if action not in ("add", "replace", "remove"):
        raise ValueError(f"custom_build mirrors no built-in memory action named {action!r}")
    if action == "remove":
        if previous:
            _retire(failures.redact(previous).strip(), read_settings)
        return
    body = failures.redact(content).strip()
    machine_name, database_url = read_settings()
    url = read_ollama_url()
    at = read_judge()
    conn = failures.connect(machine_name, database_url)[0]
    if conn is None:
        return
    try:
        replaces = None
        if action == "replace" and previous:
            replaces = holder(conn, failures.redact(previous).strip(), None)
        fact = store_queue.Waiting(body, "user_stated", None, machine_name, session_id, ORIGIN, source_turn=turn)
        _attempt(conn, fact, url, at, replaces=replaces)
    finally:
        conn.close()


def retry_queued(
    *, read_settings: failures.ReadSettings, read_ollama_url: Callable[[], str], read_judge: Callable[[], judge.At]
) -> None:
    """Try again to store each fact that waits in `store_queue`, the facts tried least first.

    Each goes through what `store_fact` does once its text is accepted, as the machine and the session
    that queued it and with the origin it was queued with, with EMBED_SECONDS for each request to the
    Ollama. A fact that is stored, or that a current fact of its project already holds, leaves the
    queue, and `store.gate_error` is recorded as degraded with the tries it took in its detail. One
    whose request the judge refuses as over its context leaves the queue too, recorded as `store_fact`
    records it, and the pass goes on. Any other
    failure is recorded under its code as `store_fact` records it and ends the pass, the fact staying:
    a judge, an Ollama or a store that is down is asked once a start, however many facts wait. A try
    is counted for a fact before it is made, so one whose try raises is counted too.

    Nothing is read and nothing is opened for an empty queue. When the store cannot be opened,
    `failures.connect` records why and the queue is left as it was. Not caught: what `store_fact` does
    not catch, and what `store_queue` raises for a queue that cannot be read or written.
    """
    queued = store_queue.waiting()
    if not queued:
        return
    machine_name, database_url = read_settings()
    url = read_ollama_url()
    at = read_judge()
    conn = failures.connect(machine_name, database_url)[0]
    if conn is None:
        return
    try:
        for row, fact, attempts in queued:
            # Counted before it is made: a try that crashes then still moves its fact behind the others,
            # and the next start begins with another.
            store_queue.again(row)
            answer = _attempt(conn, fact, url, at, waiting=True)
            if "stored" in answer:
                # Recorded before the fact leaves: a queue that cannot be written then crashes with the
                # retry on record, and the next start finds the fact held and records it once more.
                failures.record(
                    conn,
                    "store.gate_error",
                    "degraded",
                    source=fact.machine_name,
                    project=fact.project,
                    session_id=fact.session_id,
                    reason="resolved on retry",
                    detail={"attempts": attempts + 1},
                )
            elif answer.get("queued") is not False:
                return
            # Stored, or refused by a judge that is up and would refuse it again.
            store_queue.done(row)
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


# One statement, so that no other write comes between finding the fact and retiring it. The store holds
# at most one current fact of a text with no project.
_RETIRE: Final = r"""
update memory.facts set retired_at = now(), retired_reason = %s
where superseded_by is null and retired_at is null and project is null
  and body_hash = md5(lower(btrim(regexp_replace(%s, '\s+', ' ', 'g'))))
"""


def _retire(body: str, read_settings: failures.ReadSettings) -> None:
    """Retire the current fact with no project that holds `body`, case and spacing aside, with the reason
    RETIRED_AS; none when no such fact holds it. When the store cannot be opened, `failures.connect`
    records why and nothing is retired. Raises settings.Unusable from `read_settings`, and what psycopg
    raises for the update."""
    machine_name, database_url = read_settings()
    conn = failures.connect(machine_name, database_url)[0]
    if conn is None:
        return
    try:
        conn.execute(_RETIRE, (RETIRED_AS, body))
    finally:
        conn.close()


# The current fact that holds a text, among the facts of one project or of none. The expression is the one the
# `body_hash` column is made with: the two must stay the same, or a text the store holds is stored again.
# The project is compared with `=` or `is null`, which the index over current facts' hashes serves; `is not
# distinct from` would be one statement and leave the index its second column only.
_HELD: Final = r"""
select id::text from memory.facts
where superseded_by is null and retired_at is null and {project}
  and body_hash = md5(lower(btrim(regexp_replace(%s, '\s+', ' ', 'g'))))
order by created_at
limit 1
"""
_HELD_IN_PROJECT: Final = _HELD.format(project="project = %s")
_HELD_IN_NO_PROJECT: Final = _HELD.format(project="project is null")
# One statement: the fact that holds the text is marked, when it is a current extracted one, as superseded
# by a row that the same statement then writes. The store has one current fact of a text, so the new row
# cannot be written while the old one is current, and the old one cannot point at a row that is not
# there: the mark is read before the insert, and the pointer is checked when the statement ends. Marks
# and writes nothing for a fact that is not extracted, or no longer current.
_OVER_EXTRACTED: Final = r"""
with fresh as (select gen_random_uuid() as id),
marked as (
  update memory.facts set superseded_by = (select id from fresh)
  where id = %s and origin = %s and superseded_by is null and retired_at is null
  returning id
)
insert into memory.facts
  (id, body, basis, project, source, session_id, origin, source_turn, embedding, embedding_model)
select (select id from fresh), %s, %s, %s, %s, %s, %s, %s, %s, %s from marked
returning id::text
"""


def _store(
    conn: psycopg.Connection[TupleRow],
    fact: store_queue.Waiting,
    vector: str,
    build: str,
    at: judge.At,
    *,
    waiting: bool = False,
    replaces: str | None = None,
) -> Mapping[str, object]:
    """What `_write` answers for `replaces`, or `{"error": code}` after recording why the store did not take the fact.

    `vector` is the vector as text, which the column's type reads. When the store refuses the fact as a
    second current copy of its text, which another call stored between this one's lookup and its insert, the
    answer is `{"stored": id}` with that fact's id, and the refusal is recorded as `db.query`, degraded.
    A refused copy of a text no current fact holds raises psycopg's UniqueViolation.

    When the judge was asked about the fact and failed or did not answer in time, the judge's code is
    recorded as failed, the fact is put in `store_queue` unless `waiting` says it is there already,
    `store.gate_error` is recorded as failed with that code as its reason, and the answer is
    `{"error": "store.gate_error", "queued": True}`. When the judge refused the request as over its
    context, `judge.error` and `store.gate_error` are recorded as failed, the fact is not queued, and
    the answer says `"queued": False`. Nothing is stored in either case.
    """
    why = ""
    try:
        return _write(conn, fact, vector, build, at, replaces)
    except psycopg.OperationalError:
        if not conn.closed:  # the store answered: a cancelled or failed statement, which is not expected here
            raise
        # The connection is gone, so the event has nothing to be written through.
        failures.record(
            None, "db.unreachable", "failed", source=fact.machine_name, project=fact.project, session_id=fact.session_id
        )
        return {"error": "db.unreachable"}
    except psycopg.errors.InsufficientPrivilege as exc:
        # The store refuses the write: its row policy, as for a source that is not the login's name, or a
        # login without the grant. psycopg's message can quote the row, so only the SQL state is kept.
        return _failed(conn, "db.query", f"SQL state {exc.sqlstate}", fact.machine_name, fact.project, fact.session_id)
    except psycopg.errors.UniqueViolation as exc:
        held = holder(conn, fact.body, fact.project)
        if held is None:
            raise
        failures.record(
            conn,
            "db.query",
            "degraded",
            source=fact.machine_name,
            project=fact.project,
            session_id=fact.session_id,
            reason=f"SQL state {exc.sqlstate}",
        )
        return {"stored": held}
    # The judge's own failures, each before the one it is a kind of. Their messages hold nothing sent.
    except judge.Refused:
        # The same request would be refused again, so the fact is not kept to be tried again.
        _failed(
            conn,
            "judge.error",
            "the judge refused the request as over its context",
            fact.machine_name,
            fact.project,
            fact.session_id,
        )
    except judge.Timeout:
        why = "judge.timeout"
    except judge.Failed:
        why = "judge.error"
    if why:
        # Recorded before the queue is written: a queue that cannot be written crashes, and what the
        # judge did must be on record by then.
        _failed(conn, why, None, fact.machine_name, fact.project, fact.session_id)
        if not waiting:
            store_queue.add(fact)
    reason = f"{why}; the fact is queued for retry" if why else "the judge refused the request; the fact is dropped"
    _failed(conn, "store.gate_error", reason, fact.machine_name, fact.project, fact.session_id)
    return {"error": "store.gate_error", "queued": bool(why)}


def holder(conn: psycopg.Connection[TupleRow], body: str, key: str | None) -> str | None:
    """The id of the oldest current fact of exactly `key`'s project with `body`'s text, case and spacing
    aside, or None when no current fact holds it. Raises what psycopg raises."""
    row = (
        conn.execute(_HELD_IN_NO_PROJECT, (body,)) if key is None else conn.execute(_HELD_IN_PROJECT, (key, body))
    ).fetchone()
    return None if row is None else row[0]


def _write(
    conn: psycopg.Connection[TupleRow],
    fact: store_queue.Waiting,
    vector: str,
    build: str,
    at: judge.At,
    replaces: str | None = None,
) -> dict[str, str]:
    """Store one fact beside what its project already holds, and answer for it.

    The project is exactly `fact.project`: the facts with no project when it is None. Against that
    project's current facts:

    - one holds the same text, case and spacing aside: nothing is written, and the answer is
      `{"stored": id}` with that fact's id. But when the new fact was stored on purpose and the one that
      holds the text is the extraction model's, the new fact is written and that one marked as
      superseded by it, in one statement, so that what the agent stored on purpose is not left as a fact
      a model read out of a turn: `{"stored": id, "superseded": id}`;
    - the new fact replaces the nearest in meaning, as `_replaced` decides, which may ask the judge: the
      new fact is written and the nearest is marked as superseded by it, both or neither, in one
      transaction, and the answer is `{"stored": id, "superseded": id}`;
    - otherwise the new fact is written beside them: `{"stored": id}`.

    A fact that waited in the queue replaces nothing stored since `fact.queued_at`: the nearest fact is
    then the later statement, the judge is not asked, and the new fact is written beside it. Nor does a
    fact the extraction model proposed replace one stored on purpose, however close: the judge is not
    asked about that pair either, and the new fact is written beside the stored one. A fact stored on
    purpose replaces an extracted one as it replaces any other. Neither holds for the one case above
    in which a text a fact already holds is written: a fact stored on purpose takes the place of the
    extracted fact that holds its text whenever that one was stored, since the store has no place
    beside it for a second current fact of the text.

    `replaces` is the id of a current fact the caller knows the new one replaces. The nearest fact is then
    not looked for and the judge is not asked: the new fact is written and that one marked, as above.
    When a current fact already holds the text, that fact is the one `replaces` is marked as superseded
    by, and the answer is `{"stored": id, "superseded": id}`, unless it is `replaces` itself. When the
    new fact took an extracted one's place, as above, `replaces` is marked as superseded by the new row
    too, in the same transaction, and the answer names the extracted fact.

    The judge is asked before the transaction opens, so the store waits on nothing while it answers. Two
    calls at the same moment do not see each other's fact; the store's unique index over a project's
    current texts refuses the second copy of a text. Raises what psycopg raises, what `_replaced` raises,
    and RuntimeError when the nearest fact could not be marked: it is no longer current, another call
    having replaced it, or the store hid it. Nothing is written then.
    """
    row = (fact.body, fact.basis, fact.project, fact.machine_name, fact.session_id, fact.origin, fact.source_turn)
    held = holder(conn, fact.body, fact.project)
    if held is not None:
        if fact.origin == store_queue.EXPLICIT:
            with conn.transaction():
                over = conn.execute(_OVER_EXTRACTED, (held, store_queue.EXTRACTED, *row, vector, build)).fetchone()
                if over is not None:
                    if replaces is not None and replaces != held:
                        _mark(conn, replaces, over[0])
                    return {"stored": over[0], "superseded": held}
        if replaces is None or replaces == held:
            return {"stored": held}
        _mark(conn, replaces, held)
        return {"stored": held, "superseded": replaces}
    old = replaces
    if old is None:
        # The nearest fact's origin is read in the statement that finds it, so no other write comes between.
        nearest = conn.execute(
            "select n.id::text, n.body, n.similarity, f.origin"
            " from memory.nearest_current_fact(%s, %s) n join memory.facts f on f.id = n.id",
            (vector, fact.project),
        ).fetchone()
        if nearest is not None:
            nearest_id, nearest_body, similarity, origin = _nearest(nearest)
            # What the agent stored on purpose is not replaced by what a model read out of a turn.
            protected = fact.origin == store_queue.EXTRACTED and origin == store_queue.EXPLICIT
            if not protected and not _stored_since(conn, nearest_id, fact.queued_at):
                old = _replaced(nearest_id, nearest_body, similarity, fact.body, at)
    with conn.transaction():
        written = conn.execute(
            # The origin is the fact's own, not left to the column's default: the default is the most
            # trusted origin.
            "insert into memory.facts"
            " (body, basis, project, source, session_id, origin, source_turn, embedding, embedding_model)"
            " values (%s, %s, %s, %s, %s, %s, %s, %s, %s) returning id::text",
            (*row, vector, build),
        ).fetchone()
        if written is None:
            raise RuntimeError("the insert returned no row")
        stored: str = written[0]
        if old is None:
            return {"stored": stored}
        _mark(conn, old, stored)
        return {"stored": stored, "superseded": old}


def _mark(conn: psycopg.Connection[TupleRow], old: str, new: str) -> None:
    """Mark the fact `old` as superseded by the fact `new`. Raises RuntimeError when `old` is not one
    current fact the store lets this login mark."""
    # Only a fact that is still current: another call may have replaced it since it was read.
    marked = conn.execute(
        "update memory.facts set superseded_by = %s where id = %s and superseded_by is null and retired_at is null",
        (new, old),
    ).rowcount
    if marked != 1:
        raise RuntimeError(f"the supersede marked {marked} facts")


def _stored_since(conn: psycopg.Connection[TupleRow], stored: str, queued_at: str | None) -> bool:
    """Whether the fact with the id `stored` was stored after `queued_at`; False when that is None."""
    if queued_at is None:
        return False
    # shortcut: the queue's time is this machine's clock and `created_at` is the store's, so a fact stored
    # within their difference of the queueing is judged wrongly; ask the store for the time if that shows.
    newer = conn.execute(
        "select 1 from memory.facts where id = %s and created_at > %s::timestamptz", (stored, queued_at)
    ).fetchone()
    return newer is not None


def _replaced(old: str, old_body: str, similarity: float, body: str, at: judge.At) -> str | None:
    """`old`, the id of the nearest stored fact, when a new fact with the text `body` replaces it, else None.

    At `write_path.SUPERSEDE_SIMILARITY` or closer, with both texts `write_path.SHORT_CHARS` characters
    or fewer, it does. Otherwise, from `write_path.ASK_JUDGE_FROM` up, the judge is asked, with
    `judge.DEADLINE` seconds to answer, and it does when both of the judge's probabilities reach
    `write_path.JUDGE_THRESHOLD`. Under that similarity nothing is asked and it does not. Raises what
    `judge.supersede` raises.
    """
    # A similarity that is not a number, as for a vector of zeros, is not at or above anything.
    if not similarity >= write_path.ASK_JUDGE_FROM:
        return None
    short = len(body) <= write_path.SHORT_CHARS and len(old_body) <= write_path.SHORT_CHARS
    if short and similarity >= write_path.SUPERSEDE_SIMILARITY:
        return old
    answers = judge.supersede(
        old_body,
        body,
        write_path.SAME_SUBJECT,
        write_path.SUPERSEDES,
        url=at.url,
        key=at.key,
        model=at.model,
        timeout=judge.DEADLINE,
    )
    return old if min(answers) >= write_path.JUDGE_THRESHOLD else None


def _nearest(row: TupleRow) -> tuple[str, str, float, str]:
    """The id, the text and the cosine similarity in a row of `memory.nearest_current_fact`, and the
    origin `_write` reads beside them."""
    return row[0], row[1], row[2], row[3]


def search_memory(
    args: dict[str, object],
    *,
    session_id: str | None,
    read_settings: failures.ReadSettings,
    read_ollama_url: Callable[[], str],
    read_judge: Callable[[], judge.At],
) -> dict[str, object]:
    """Run the search tool for one call and return its answer.

    `{"results": [...]}` with what `find` found, an empty list when nothing matches. `{"error": why}`,
    in words and with nothing recorded, when `query` is not text or is blank: the model's misuse.
    `{"error": code}` with the code `find` recorded when the search failed. Raises what `find` raises.
    """
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return {"error": "query must be text that is not blank"}
    found = find(
        query,
        session_id=session_id,
        read_settings=read_settings,
        read_ollama_url=read_ollama_url,
        read_judge=read_judge,
    )
    return {"error": found} if isinstance(found, str) else {"results": found}


def find(
    query: str,
    *,
    session_id: str | None,
    read_settings: failures.ReadSettings,
    read_ollama_url: Callable[[], str],
    read_judge: Callable[[], judge.At],
) -> list[search.Found] | str:
    """The facts a search for `query` finds for the active session, or the code of why it found none.

    A list of at most search.RESULTS facts, best first. The judge reads the whole pool `search.facts`
    gives against the query, in one request, and the list is in its order, without the facts it scores
    under the floor, as `search.reranked` gives it. When the judge fails, times out, or has no time left
    of the search's own, the list is the pool's first facts in their fused order with no floor, and
    `rerank.fallback` is recorded as degraded with the judge's code as its reason. A code, as text, after it is recorded as failed under the
    machine's name: `db.auth` or `db.unreachable` when the store cannot be opened; `embed.unavailable`
    or `embed.model_mismatch` when `embedding.for_store` raises it for the query's first QUERY_CHARS
    characters, each connect and each read given EMBED_SECONDS; `db.unreachable` when the connection
    is lost during the search; `recall.timeout` when the store cancels the search at its deadline. There
    is no search by words alone when the query cannot be embedded. The query is redacted before it is
    sent anywhere, and the connection is closed before returning. The judge has `judge.DEADLINE`
    seconds, or what is left of the search's time less RERANK_MARGIN. The deadline is the store's own: a
    store, an Ollama or a network that stops answering altogether is not bounded here, and a caller that
    cannot wait bounds it itself.

    Anything else is not caught: settings.Unusable from `read_settings`, `read_ollama_url` or
    `read_judge`, raised before anything is sent anywhere, what `project.current` raises for a workspace
    it cannot key, an ImportError when Hermes's redactor cannot be imported, and any other error from the
    store, such as a missing column.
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
) -> list[search.Found] | str:
    """The pool the search found, or the code of why it found nothing, recorded first."""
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


def _reranked(
    conn: psycopg.Connection[TupleRow],
    pool: list[search.Found],
    query: str,
    at: judge.At,
    started: float,
    key: str | None,
    machine_name: str,
    session_id: str | None,
) -> list[search.Found]:
    """The results of a search whose `pool` was found: in the judge's order, or, when the judge cannot be
    asked in the time left or fails, the pool's first facts as they are, after recording why, with
    whether the judge was asked in the event's detail."""
    left = min(judge.DEADLINE, search.DEADLINE_MS / 1000 - (time.monotonic() - started) - RERANK_MARGIN)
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
        return search.reranked(pool, scores)[: search.RESULTS]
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
    return pool[: search.RESULTS]


def _query_vector(conn: psycopg.Connection[TupleRow], url: str, text: str) -> list[float]:
    """The vector of a query's `text`, as `embedding.for_store` gives it and raises for it.

    The store's time limit for a search is set for every statement on `conn` first, so that the check
    of the store's build waits on the store no longer than the search may. `conn` is the search's own,
    closed after it.
    """
    conn.execute("select set_config('statement_timeout', %s, false)", (str(search.DEADLINE_MS),))
    return embedding.for_store(conn, url, text, timeout=EMBED_SECONDS)[0]
