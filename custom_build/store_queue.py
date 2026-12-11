"""The queue a fact waits in when the judge could not decide on it: neither stored unchecked nor forgotten.

It is a file of the plugin's own under the Hermes home, which a reinstall leaves in place. A fact the
store function could not compare with a stored one waits on its own. A fact the extraction model
proposed that the judge failed on, or never got to, waits with its turn, kept once with all its facts
still undecided. A session's digest the judge could not be asked about waits in a table of its own, with
the time it was written. A transcript is here while its digest is being written, under the name of a
lock file its process holds for as long as it lives, so that a later start can tell a process that
stopped from one that still runs. Everything is redacted before it comes here. Nothing in this module is
caught: a queue that cannot be opened or written is a crash.
"""

import contextlib
import datetime
import fcntl
import json
import pathlib
import sqlite3
import threading
import uuid
from typing import Final, NamedTuple, TextIO, cast

from plugins.plugin_storage import plugin_data_dir, plugin_db

# Who wrote a fact: the agent on purpose, with its tool or through built-in memory, or the extraction model.
EXPLICIT: Final = "explicit"
EXTRACTED: Final = "extracted"
# A session's digest, which the store function takes as a fact is taken. It asks the judge nothing there,
# so a digest never waits as a `Waiting`: one the gate's judge was down for waits as a `WaitingDigest`.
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
# A table of its own for the same reason: a build from before it reads neither a digest nor this table.
_DIGESTS: Final = (
    "create table if not exists queued_digests"
    " (id integer primary key autoincrement, digest text not null, attempts integer not null)"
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


class WaitingDigest(NamedTuple):
    """A session's digest the judge could not be asked about, its text already redacted.

    Attributes:
        body: the digest as the model wrote it, redacted.
        project, machine_name, session_id: the project's key or None, the machine that stores it, and the
            session it is of.
        written_at: when it was written, by the store's clock, as ISO text with its zone: the time its row
            is to carry, however late it is stored.
    """

    body: str
    project: str | None
    machine_name: str
    session_id: str
    written_at: str


# A table of its own, as `queued_turns` and `queued_digests` are: a build from before it starts no digest
# of what it holds.
_PENDING: Final = (
    "create table if not exists pending_digests"
    " (id integer primary key autoincrement, owner text not null, pending text not null)"
)
# The lock file this process holds in each Hermes home it has queued a transcript in, with the open file
# that keeps the lock. Never closed: the kernel lets the lock go when the process ends, however it ends,
# and that is what tells a later start the process is gone. Nothing reads a pid, which can be given out
# again, or a clock.
_held: Final[dict[pathlib.Path, tuple[str, TextIO]]] = {}
_holding: Final = threading.Lock()


class PendingDigest(NamedTuple):
    """A session's transcript whose digest is being written, every text already redacted.

    Attributes:
        rows: the transcript as the model is to read it, each message a `role` and its `content`.
        project, machine_name, session_id: the project's key or None, the machine that stores the digest,
            and the session it is of.
        written_at: when the session's end read the store's clock, as ISO text with its zone: the time
            the digest's row is to carry, however late it is written.
        messages, bounded: the session's messages, system prompts not counted, and how many of `rows`
            were sent as their start and their end, for the event that records the end's sizes.
    """

    rows: list[dict[str, str]]
    project: str | None
    machine_name: str
    session_id: str
    written_at: str
    messages: int
    bounded: int


def _open() -> contextlib.closing[sqlite3.Connection]:
    db = plugin_db("custom_build", _FILE)
    db.execute(_TABLE)
    db.execute(_TURNS)
    db.execute(_DIGESTS)
    db.execute(_PENDING)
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


def add_digest(digest: WaitingDigest) -> None:
    """Put `digest` in the queue, with one try counted, the one that just failed."""
    with _open() as db, db:
        db.execute("insert into queued_digests (digest, attempts) values (?, 1)", (json.dumps(digest._asdict()),))


def waiting_digests() -> list[tuple[int, WaitingDigest, int]]:
    """Every digest in the queue as (its row, the digest, its tries so far), the least tried and then the oldest first."""
    with _open() as db:
        # The cast: sqlite3 gives rows of anything, and these three columns are what the table declares.
        rows = cast(
            list[tuple[int, str, int]],
            db.execute("select id, digest, attempts from queued_digests order by attempts, id").fetchall(),
        )
    return [(row, WaitingDigest(**json.loads(text)), attempts) for row, text, attempts in rows]


def digest_done(row: int) -> None:
    """Take the digest at `row` out of the queue: it was stored or dropped, or never can be stored."""
    with _open() as db, db:
        db.execute("delete from queued_digests where id = ?", (row,))


def digest_again(row: int) -> None:
    """Count one more try for the digest at `row`, which stays in the queue."""
    with _open() as db, db:
        db.execute("update queued_digests set attempts = attempts + 1 where id = ?", (row,))


def mine() -> str | None:
    """The name of the lock file this process holds in the active Hermes home, or None when it holds none there."""
    held = _held.get(plugin_data_dir("custom_build"))
    return None if held is None else held[0]


def _own() -> str:
    """The name of this process's lock file in the active Hermes home, made and locked at its first use."""
    home = plugin_data_dir("custom_build")
    with _holding:
        if home not in _held:
            name = f"owner-{uuid.uuid4().hex}.lock"
            file = (home / name).open("a", encoding="utf-8")
            fcntl.flock(file, fcntl.LOCK_EX)
            _held[home] = (name, file)
        return _held[home][0]


def add_pending(pending: PendingDigest) -> int:
    """Put `pending` in the queue under this process's lock file, and give its row."""
    with _open() as db, db:
        row = db.execute(
            "insert into pending_digests (owner, pending) values (?, ?)", (_own(), json.dumps(pending._asdict()))
        ).lastrowid
    if row is None:
        raise RuntimeError("the insert gave no row")
    return row


def pending() -> list[tuple[int, str, PendingDigest]]:
    """Every queued transcript as (its row, its owner's lock file, the transcript), the oldest first."""
    with _open() as db:
        # The cast: sqlite3 gives rows of anything, and these three columns are what the table declares.
        rows = cast(
            list[tuple[int, str, str]],
            db.execute("select id, owner, pending from pending_digests order by id").fetchall(),
        )
    return [(row, owner, PendingDigest(**json.loads(text))) for row, owner, text in rows]


def pending_done(row: int) -> None:
    """Take the transcript at `row` out of the queue: its digest was written, or is not to be tried again."""
    with _open() as db, db:
        db.execute("delete from pending_digests where id = ?", (row,))


def take(owner: str) -> None:
    """Take the lock on the file `owner` and let it go, which only a file whose process is gone allows.

    A file that is not there has no process either. The file is removed.

    Raises: BlockingIOError while the process that made the file still runs, from that process too.
    """
    path = plugin_data_dir("custom_build") / owner
    with path.open("a", encoding="utf-8") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path.unlink(missing_ok=True)


def claim(row: int, owner: str) -> bool:
    """Make this process the owner of the transcript at `row`, if `owner` still is.

    Returns: True for exactly one of several starts that try, so that one of them writes its digest.
    """
    with _open() as db, db:
        taken = db.execute(
            "update pending_digests set owner = ? where id = ? and owner = ?", (_own(), row, owner)
        ).rowcount
    return taken == 1
