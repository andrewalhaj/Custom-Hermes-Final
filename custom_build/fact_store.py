"""The one store function: every fact that is stored goes through it, whoever proposed it.

`attempt` embeds a fact and stores it beside what its project already holds: a text a current fact
holds is not stored again, a fact that replaces the nearest one supersedes it, which may take the judge,
and anything else is written beside them. A failure it expects is recorded under its code and answered
as `{"error": code}`, never as a stored fact. `retry_queued` puts the facts that wait in `store_queue`
through it again, and `holder` says which current fact holds a text.
"""

from collections.abc import Callable, Mapping
from typing import Final

import psycopg
from psycopg.rows import TupleRow

from . import embedding, failures, judge, store_queue, write_path

# How much of a fact is embedded, from its start; all of it is stored. On an agent host with no GPU the
# model takes about 3 seconds for 800 characters.
EMBED_CHARS: Final = 4000
# Seconds for a fact the extraction model proposed: it is stored after the reply is shown, where a slow
# embedding holds up no turn.
EXTRACT_EMBED_SECONDS: Final = 30.0


def attempt(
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
    fact could not be embedded, as `tool.store_fact` says. `waiting` and `replaces` are `_store`'s, and
    `timeout` the seconds each request to the Ollama is given, `embedding.EMBED_SECONDS` when None."""
    try:
        vector, build = embedding.for_store(
            conn, url, fact.body[:EMBED_CHARS], timeout=embedding.EMBED_SECONDS if timeout is None else timeout
        )
    # The messages of both hold a build's name at most: nothing of the fact, and no address.
    except embedding.Unavailable as exc:
        return failed(conn, "embed.unavailable", str(exc), fact.machine_name, fact.project, fact.session_id)
    except embedding.Mismatch as exc:
        return failed(conn, "embed.model_mismatch", str(exc), fact.machine_name, fact.project, fact.session_id)
    except psycopg.OperationalError:
        if not conn.closed:  # the store answered with a failure that is not expected here
            raise
        # Lost while the store was asked which build it holds, so the event has no connection either.
        return failed(None, "db.unreachable", None, fact.machine_name, fact.project, fact.session_id)
    return _store(conn, fact, str(vector), build, at, waiting=waiting, replaces=replaces)


def store_extracted(
    conn: psycopg.Connection[TupleRow], fact: store_queue.Waiting, url: str, at: judge.At
) -> Mapping[str, object]:
    """Store one fact the extraction model proposed and the judge kept, through `conn`, which stays open.

    What `tool.store_fact` answers once a fact's text is accepted, with the same events recorded, but with
    EXTRACT_EMBED_SECONDS for each request to the Ollama: `{"stored": id}`, with `"superseded": id`
    beside it when it replaced a stored fact, or `{"error": code}`, with `"queued": true or false` beside
    `store.gate_error`. Not caught: what `tool.store_fact` does not catch of the store's and the queue's errors.
    """
    return attempt(conn, fact, url, at, timeout=EXTRACT_EMBED_SECONDS)


def retry_queued(
    *, read_settings: failures.ReadSettings, read_ollama_url: Callable[[], str], read_judge: Callable[[], judge.At]
) -> None:
    """Try again to store each fact that waits in `store_queue`, the facts tried least first.

    Each goes through what `tool.store_fact` does once its text is accepted, as the machine and the
    session that queued it and with the origin it was queued with, with `embedding.EMBED_SECONDS` for
    each request to the Ollama. A fact that is stored, or that a current fact of its project already holds, leaves the
    queue, and `store.gate_error` is recorded as degraded with the tries it took in its detail. One
    whose request the judge refuses as over its context leaves the queue too, recorded as `tool.store_fact`
    records it, and the pass goes on. Any other
    failure is recorded under its code as `tool.store_fact` records it and ends the pass, the fact staying:
    a judge, an Ollama or a store that is down is asked once a start, however many facts wait. A try
    is counted for a fact before it is made, so one whose try raises is counted too.

    Nothing is read and nothing is opened for an empty queue. When the store cannot be opened,
    `failures.connect` records why and the queue is left as it was. Not caught: what `tool.store_fact` does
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
            answer = attempt(conn, fact, url, at, waiting=True)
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


def failed(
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
        return failed(conn, "db.query", f"SQL state {exc.sqlstate}", fact.machine_name, fact.project, fact.session_id)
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
        failed(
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
        failed(conn, why, None, fact.machine_name, fact.project, fact.session_id)
        if not waiting:
            store_queue.add(fact)
    reason = f"{why}; the fact is queued for retry" if why else "the judge refused the request; the fact is dropped"
    failed(conn, "store.gate_error", reason, fact.machine_name, fact.project, fact.session_id)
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
