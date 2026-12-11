"""The queue a fact waits in when the judge could not decide on it: neither stored unchecked nor forgotten.

It is a file of the plugin's own under the Hermes home, which a reinstall leaves in place. A fact the
store function could not compare with a stored one waits on its own. A fact the extraction model
proposed that the judge failed on, or never got to, waits with its turn, kept once with all its facts
still undecided. Everything is redacted before it comes here. Nothing in this module is caught: a queue
that cannot be opened or written is a crash.
"""

import contextlib
import datetime
import json
import sqlite3
from typing import Final, NamedTuple, cast

from plugins.plugin_storage import plugin_db

# Who wrote a fact: the agent on purpose, with its tool or through built-in memory, or the extraction model.
EXPLICIT: Final = "explicit"
EXTRACTED: Final = "extracted"
# A session's digest, which the store function takes as a fact is taken. It asks the judge nothing there,
# so it never waits in this queue.
DIGEST: Final = "digest"

_FILE: Final = "store_queue.db"
_TABLE: Final = (
    "create table if not exists queued (id integer primary key, fact text not null, attempts integer not null)"
)
# A table of its own: a build from before it reads `queued` alone, and a row there that it could not
# read would stop its provider at every start. `autoincrement`: a row's id is never given out again, so
# a start that still holds the id of a turn that left cannot act on another turn. It must be here from
# the table's first creation: `if not exists` leaves a table that exists as it is.
_TURNS: Final = (
    "create table if not exists queued_turns"
    " (id integer primary key autoincrement, turn text not null, attempts integer not null)"
)


class Waiting(NamedTuple):
    """A fact as the store function takes it, its text already redacted.

    Attributes:
        body, basis: the text, and what it rests on.
        project, machine_name, session_id: the project's key or None, the machine that stores it, and the
            session it came from or None.
        origin: who wrote it, EXPLICIT or EXTRACTED, or DIGEST for a session's digest. It has no default:
            the store trusts a fact stored on purpose most, so whoever makes one says which it is.
        queued_at: when it first waited, as ISO text with its zone, by this machine's clock. None for a fact
            that has not waited, and for one queued before the queue kept a time.
        source_turn: the session's user turn it came from, as Hermes numbers it. None for a fact stored
            before any turn started, and for one queued before the queue kept a turn.
    """

    body: str
    basis: str
    project: str | None
    machine_name: str
    session_id: str | None
    origin: str
    queued_at: str | None = None
    source_turn: int | None = None


class WaitingTurn(NamedTuple):
    """A turn the judge has not decided on, everything in it already redacted.

    Attributes:
        message, tool_results: the user's message and the turn's tool results.
        facts: the facts proposed from it that are still undecided, in the order they were proposed.
        project, machine_name, session_id: the project's key or None, the machine, and the session or None.
        source_turn: the session's user turn, as Hermes numbers it, or None when it is not known.
        queued_at: when `add_turn` queued it, as ISO text with its zone, by this machine's clock. None for a
            turn that has not waited.
    """

    message: str
    tool_results: list[str]
    facts: list[str]
    project: str | None
    machine_name: str
    session_id: str | None
    source_turn: int | None
    queued_at: str | None = None


def _open() -> contextlib.closing[sqlite3.Connection]:
    db = plugin_db("custom_build", _FILE)
    db.execute(_TABLE)
    db.execute(_TURNS)
    return contextlib.closing(db)


def add(fact: Waiting) -> None:
    """Put `fact` in the queue, with one try counted, the one that just failed.

    Its `queued_at` is the time it is now, unless it has one already, from the turn it waited with: that one is
    kept.
    """
    # A fact replaces nothing stored since it first waited, so a second wait must not move that time.
    queued = fact._replace(queued_at=fact.queued_at or datetime.datetime.now(datetime.UTC).isoformat())
    # The inner `db` commits, or rolls back when the insert raises.
    with _open() as db, db:
        db.execute("insert into queued (fact, attempts) values (?, 1)", (json.dumps(queued._asdict()),))


def waiting() -> list[tuple[int, Waiting, int]]:
    """Every fact in the queue as (its row, the fact, the tries counted so far).

    The facts tried least come first, and among those the oldest, so that a fact the judge keeps failing on
    moves behind the others.
    """
    with _open() as db:
        # The cast: sqlite3 gives rows of anything, and these three columns are what the table declares.
        rows = cast(
            list[tuple[int, str, int]],
            db.execute("select id, fact, attempts from queued order by attempts, id").fetchall(),
        )
    queued: list[tuple[int, Waiting, int]] = []
    for row, text, attempts in rows:
        fact = json.loads(text)
        # A row from before the queue kept an origin names none. Only the tool and the mirror of built-in
        # memory queued a fact then, and both store on purpose.
        fact.setdefault("origin", EXPLICIT)
        queued.append((row, Waiting(**fact), attempts))
    return queued


def done(row: int) -> None:
    """Take the fact at `row` out of the queue: it was stored, or never can be."""
    with _open() as db, db:
        db.execute("delete from queued where id = ?", (row,))


def again(row: int) -> None:
    """Count one more try for the fact at `row`, which stays in the queue."""
    with _open() as db, db:
        db.execute("update queued set attempts = attempts + 1 where id = ?", (row,))


def add_turn(turn: WaitingTurn) -> None:
    """Put `turn` in the queue, with one try counted, the one that just failed, and now as its `queued_at`."""
    queued = turn._replace(queued_at=datetime.datetime.now(datetime.UTC).isoformat())
    with _open() as db, db:
        db.execute("insert into queued_turns (turn, attempts) values (?, 1)", (json.dumps(queued._asdict()),))


def waiting_turns() -> list[tuple[int, WaitingTurn, int]]:
    """Every turn in the queue as (its row, the turn, its tries so far), the least tried and then the oldest first."""
    with _open() as db:
        # The cast: sqlite3 gives rows of anything, and these three columns are what the table declares.
        rows = cast(
            list[tuple[int, str, int]],
            db.execute("select id, turn, attempts from queued_turns order by attempts, id").fetchall(),
        )
    return [(row, WaitingTurn(**json.loads(text)), attempts) for row, text, attempts in rows]


def turn_done(row: int) -> None:
    """Take the turn at `row` out of the queue: each of its facts was decided on, or never can be."""
    with _open() as db, db:
        db.execute("delete from queued_turns where id = ?", (row,))


def turn_again(row: int) -> None:
    """Count one more try for the turn at `row`, which stays in the queue."""
    with _open() as db, db:
        db.execute("update queued_turns set attempts = attempts + 1 where id = ?", (row,))


def turn_keeps(row: int, turn: WaitingTurn) -> None:
    """Leave `turn` at `row` in place of the turn there, as when fewer of its facts are still undecided."""
    with _open() as db, db:
        db.execute("update queued_turns set turn = ? where id = ?", (json.dumps(turn._asdict()), row))
