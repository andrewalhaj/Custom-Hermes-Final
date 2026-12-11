"""The one store function: every fact that is stored goes through `attempt`, whoever proposed it.

`retry_queued` puts the facts that wait in `store_queue` through it again, and `holder` says which
current row holds a text. A failure `attempt` expects is recorded under its code and answered as
`{"error": code}`, never as a stored fact. An error no function here names is not caught, and reaches
the boundary wrapper.
"""

import datetime
from collections.abc import Callable, Mapping
from typing import Final

import psycopg
from psycopg.rows import TupleRow

from . import embedding, failures, judge, store_queue, write_path

# How much of a fact is embedded, from its start; all of it is stored. On an agent host with no GPU the
# model takes about 3 seconds for 800 characters.
EMBED_CHARS: Final = 4000
# Seconds for a fact the extraction model proposed, and for a session's digest. An extracted fact is stored
# after the reply is shown, where a slow embedding holds up no turn. A digest is not always: at a
# compression it is written inline, and the turn being compressed waits for each request this long.
EXTRACT_EMBED_SECONDS: Final = 30.0
# Why a session's digest was not stored when another end of the session stored one first.
DIGEST_RACED: Final = "another digest of the session was stored at the same time"
# Why one was not stored when the session's current digest was written after it.
DIGEST_LATER: Final = "a later digest of the session is current"
_NO_TIME: Final = "a digest needs the time it was written"


def attempt(
    conn: psycopg.Connection[TupleRow],
    fact: store_queue.Waiting,
    url: str,
    at: judge.At,
    *,
    waiting: bool = False,
    replaces: str | None = None,
    timeout: float | None = None,
    written_at: datetime.datetime | None = None,
) -> Mapping[str, object]:
    """Embed `fact` and store it beside what its project already holds.

    Against the current facts of exactly `fact.project`, case and spacing aside:
    - one holds the same text: nothing is written, unless the new fact was stored on purpose and that one is
      the extraction model's, whose place it then takes, whenever that one was stored;
    - it replaces the nearest in meaning, as `_replaced` decides, which may ask the judge: the new row and
      the mark on the nearest are written together or not at all;
    - otherwise it is written beside them.
    A fact that waited does not replace a nearest fact stored since `fact.queued_at`, and an extracted fact
    never replaces one stored on purpose: the judge is not asked then.

    A session's digest, whose `origin` is `store_queue.DIGEST` and which carries its session, is compared
    with no fact: it is written as the session's digest, and the session's current digest, when it has
    one, is marked as superseded by it, together or not at all. A text a current row of the project
    already holds is not written again, as for a fact. `written_at` is when the digest was written, by the
    store's clock as `clock` reads it, and is the time its row carries: a digest written before the
    session's current one is not stored, however late it arrives.

    `replaces` is a current fact the caller knows the new one replaces, so the nearest is not looked for.
    When another current fact already holds the text, `replaces` is marked as superseded by that fact, and
    "superseded" names `replaces`. When the new row took an extracted fact's place, `replaces` is marked as
    superseded by the new row too, and "superseded" names the extracted fact. When `replaces` itself holds
    the text, the answer is as without `replaces`.
    `waiting` says the fact is in `store_queue` already. `timeout` is the seconds for each request to the
    Ollama, `embedding.EMBED_SECONDS` when None.

    Returns:
        {"stored": id}: the new row, or the current fact that already holds the text, with "superseded": id
            beside it when a fact was replaced.
        {"dropped": why}: a digest only. Nothing is stored and it is not a failure. DIGEST_LATER: the
            session's current digest was written after this one. DIGEST_RACED: another end of the session
            stored its digest at the same moment, and the store keeps one.
        {"error": code}: a failure, recorded first. Nothing is stored. `store.gate_error` has "queued"
            beside it: True when the fact waits in `store_queue`, False when the judge refused the request
            as over its context and the fact is dropped.
    Records: embed.unavailable, embed.model_mismatch, db.unreachable, db.query, judge.error, judge.timeout,
        store.gate_error (failed); db.query (degraded) when another call stored the same text first, which
        is answered {"stored": id} with that call's fact; digest.dropped (ok) with {"dropped": ...}.
    Raises: any other psycopg error; RuntimeError when the fact to supersede is no longer current, with
        nothing written; what `store_queue.add` raises for a queue that cannot be written; ValueError for a
        digest that names no session or has no `written_at`, before it is embedded.
    """
    if fact.origin == store_queue.DIGEST:
        # The store's rule of one current digest to a session does not see a digest that names none.
        if not fact.session_id:
            raise ValueError("a digest needs the session it is of")
        if written_at is None:
            raise ValueError(_NO_TIME)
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
    return _store(conn, fact, str(vector), build, at, waiting=waiting, replaces=replaces, written_at=written_at)


def retry_queued(
    *, read_settings: failures.ReadSettings, read_ollama_url: Callable[[], str], read_judge: Callable[[], judge.At]
) -> bool:
    """Try again to store each fact that waits in `store_queue`, the facts tried least first.

    Each goes through `attempt` as the machine, the session and the origin it was queued with. A fact that
    is stored, already held, or refused by the judge as over its context leaves the queue. Any other failure
    ends the pass, the fact staying: a service that is down is asked once a start. A try is counted before
    it is made, so one whose try raises is counted too. Nothing is read or opened for an empty queue.

    Returns: False when the store could not be opened, so that a caller does not open it again; True
        otherwise, also when a fact's own failure ended the pass early.
    Records: store.gate_error (degraded), with its tries in the detail, for each fact that leaves stored or
        held; what `attempt` and `failures.connect` record.
    Raises: settings.Unusable; what `store_queue` raises for a queue that cannot be read or written; what
        `attempt` raises.
    """
    queued = store_queue.waiting()
    if not queued:
        return True
    machine_name, database_url = read_settings()
    url = read_ollama_url()
    at = read_judge()
    conn = failures.connect(machine_name, database_url)[0]
    if conn is None:
        return False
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
                return True
            # Stored, or refused by a judge that is up and would refuse it again.
            store_queue.done(row)
    finally:
        conn.close()
    return True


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
# The same with no project, over single facts alone: a session's digest that holds the text is not found.
_FACT_HELD_IN_NO_PROJECT: Final = _HELD.format(project="project is null and kind = 'fact'")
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
    written_at: datetime.datetime | None = None,
) -> Mapping[str, object]:
    """What `_write` answers, or `{"error": code}` after recording why the store did not take the fact.

    As `attempt` says. `vector` is the vector as text, which the column's type reads.
    """
    why = ""
    try:
        return _write(conn, fact, vector, build, at, replaces, written_at)
    # Before the handler for a lost connection: a deadlock is one of psycopg's OperationalErrors.
    except (psycopg.errors.ExclusionViolation, psycopg.errors.DeadlockDetected) as exc:
        # The store keeps a session to one current digest and checks at commit. Two ends of a session at the
        # same moment do not see each other's digest, so both insert: this commit was refused once the
        # other's was in, or, where each waited for the other, was the one ended as a deadlock.
        if fact.origin != store_queue.DIGEST:  # for a fact neither is expected here
            raise
        failures.record(
            conn,
            "digest.dropped",
            "ok",
            source=fact.machine_name,
            project=fact.project,
            session_id=fact.session_id,
            reason=DIGEST_RACED,
            detail={"sqlstate": exc.sqlstate},
        )
        return {"dropped": DIGEST_RACED}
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
        # Two calls at the same moment do not see each other's fact: the index over a project's current
        # texts refused this one's copy of a text the other stored between its lookup and its insert.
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
    """The id of the oldest current row of exactly `key`'s project that holds `body`'s text, or None.

    Case and spacing aside. A session's digest counts as a row, as it does to the store's index over one
    project's current texts: a lookup that left it out would say no row holds a text the store then refuses.

    Raises: what psycopg raises.
    """
    row = (
        conn.execute(_HELD_IN_NO_PROJECT, (body,)) if key is None else conn.execute(_HELD_IN_PROJECT, (key, body))
    ).fetchone()
    return None if row is None else row[0]


def has_digest(conn: psycopg.Connection[TupleRow], session_id: str | None) -> bool:
    """Whether the store holds a current digest of the session.

    Raises: what psycopg raises.
    """
    found = conn.execute(
        "select 1 from memory.facts"
        " where session_id = %s and kind = 'digest' and superseded_by is null and retired_at is null limit 1",
        (session_id,),
    ).fetchone()
    return found is not None


def fact_holder(conn: psycopg.Connection[TupleRow], body: str) -> str | None:
    """The id of the current single fact with no project that holds `body`'s text, or None.

    Case and spacing aside. A session's digest that holds the text is not found.

    Raises: what psycopg raises.
    """
    row = conn.execute(_FACT_HELD_IN_NO_PROJECT, (body,)).fetchone()
    return None if row is None else row[0]


def _write(
    conn: psycopg.Connection[TupleRow],
    fact: store_queue.Waiting,
    vector: str,
    build: str,
    at: judge.At,
    replaces: str | None = None,
    written_at: datetime.datetime | None = None,
) -> dict[str, str]:
    """Store one fact beside what its project already holds and answer for it, as `attempt` says.

    Raises what psycopg and `_replaced` raise, and RuntimeError when the fact to supersede could not be marked.
    """
    if fact.origin == store_queue.DIGEST:
        if written_at is None:  # `attempt` refuses one before it embeds it
            raise ValueError(_NO_TIME)
        return _write_digest(conn, fact, vector, build, written_at)
    row = (fact.body, fact.basis, fact.project, fact.machine_name, fact.session_id, fact.origin, fact.source_turn)
    held = holder(conn, fact.body, fact.project)
    if held is not None:
        if fact.origin == store_queue.EXPLICIT:
            # Whenever the extracted fact was stored: the store has no place beside it for a second
            # current fact of the text, and what the agent stored on purpose is not left as that one.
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
        # Over single facts alone: a session's digest is never compared with a fact, and one that is nearer
        # than every fact must not hide the fact this one replaces.
        nearest = conn.execute(
            "select n.id::text, n.body, n.similarity, f.origin"
            " from memory.nearest_current_fact_not_digest(%s, %s) n join memory.facts f on f.id = n.id",
            (vector, fact.project),
        ).fetchone()
        if nearest is not None:
            nearest_id, nearest_body, similarity, origin = _nearest(nearest)
            # What the agent stored on purpose is not replaced by what a model read out of a turn.
            protected = fact.origin == store_queue.EXTRACTED and origin == store_queue.EXPLICIT
            if not protected and not _stored_since(conn, nearest_id, fact.queued_at):
                old = _replaced(nearest_id, nearest_body, similarity, fact.body, at)
    # The judge was asked above, before this opens, so the store waits on nothing while it answers.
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


# Every other current digest of the session written no later than the new one; the store holds at most
# one. Not `_mark`, which raises when the row is no longer current: another end of the session may have
# replaced it since, and then the store's check at commit is what decides between the two. One written
# later, committed since it was looked for, is left unmarked for the same check to refuse this write.
_EARLIER_DIGESTS: Final = (
    "update memory.facts set superseded_by = %s"
    " where session_id = %s and kind = 'digest' and superseded_by is null and retired_at is null and id <> %s"
    "   and created_at <= %s"
    " returning id::text"
)


def clock(conn: psycopg.Connection[TupleRow]) -> datetime.datetime:
    """The time it is by the store's clock, which every machine's digests are ordered by.

    Raises: what psycopg raises.
    """
    row = conn.execute("select now()").fetchone()
    if row is None:
        raise RuntimeError("the store gave no time")
    read: datetime.datetime = row[0]
    return read


def _later_digest(conn: psycopg.Connection[TupleRow], session_id: str | None, written_at: datetime.datetime) -> bool:
    """Whether the session's current digest was written after `written_at`."""
    found = conn.execute(
        "select 1 from memory.facts"
        " where session_id = %s and kind = 'digest' and superseded_by is null and retired_at is null"
        "   and created_at > %s limit 1",
        (session_id, written_at),
    ).fetchone()
    return found is not None


def _write_digest(
    conn: psycopg.Connection[TupleRow],
    fact: store_queue.Waiting,
    vector: str,
    build: str,
    written_at: datetime.datetime,
) -> dict[str, str]:
    """Store a session's digest in place of the session's current one and answer for it, as `attempt` says.

    Records: digest.dropped (ok) with DIGEST_LATER.
    Raises what psycopg raises, at the commit too: the store checks there that the session has one
    current digest.
    """
    held = holder(conn, fact.body, fact.project)
    if held is not None:
        return {"stored": held}
    if _later_digest(conn, fact.session_id, written_at):
        failures.record(
            conn,
            "digest.dropped",
            "ok",
            source=fact.machine_name,
            project=fact.project,
            session_id=fact.session_id,
            reason=DIGEST_LATER,
        )
        return {"dropped": DIGEST_LATER}
    with conn.transaction():
        written = conn.execute(
            "insert into memory.facts"
            " (body, basis, project, source, session_id, kind, origin, embedding, embedding_model, created_at)"
            " values (%s, %s, %s, %s, %s, 'digest', %s, %s, %s, %s) returning id::text",
            (
                fact.body,
                fact.basis,
                fact.project,
                fact.machine_name,
                fact.session_id,
                fact.origin,
                vector,
                build,
                # When it was written, not when this insert runs: the session's digests are ordered by it.
                written_at,
            ),
        ).fetchone()
        if written is None:
            raise RuntimeError("the insert returned no row")
        stored: str = written[0]
        earlier = conn.execute(_EARLIER_DIGESTS, (stored, fact.session_id, stored, written_at)).fetchone()
    # Answered once the commit is through: the store's check of the session's one digest runs there.
    return {"stored": stored} if earlier is None else {"stored": stored, "superseded": earlier[0]}


def _mark(conn: psycopg.Connection[TupleRow], old: str, new: str) -> None:
    """Mark the fact `old` as superseded by the fact `new`.

    Raises RuntimeError when `old` is not one current fact the store lets this login mark.
    """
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

    By `write_path`'s thresholds where they settle it, else by the judge's two answers. Raises as `judge.supersede`.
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
    """A row of `memory.nearest_current_fact_not_digest` as its id, text and similarity, with the origin beside them."""
    return row[0], row[1], row[2], row[3]
