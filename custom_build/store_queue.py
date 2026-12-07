"""The queue a fact waits in when the judge could not decide on it, so that it is neither stored
unchecked nor forgotten.

It is a file of the plugin's own under the Hermes home of the machine, which a reinstall of the plugin
leaves in place. A fact is redacted before it comes here. Nothing in this module is caught: a queue that
cannot be opened or written is a crash.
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

_FILE: Final = "store_queue.db"
_TABLE: Final = (
    "create table if not exists queued (id integer primary key, fact text not null, attempts integer not null)"
)


class Waiting(NamedTuple):
    """A fact as the store function takes it: its text, already redacted, what it rests on, the project's
    key or None, the machine that stores it, the session it came from or None, and who wrote it, EXPLICIT
    or EXTRACTED, which has no default: the store trusts a fact stored on purpose most, so whoever makes
    one says which it is. `queued_at` is the time `add` put it in the queue, as ISO text with its zone,
    by this machine's clock: None for a fact that has not waited, and for one queued before the queue
    kept a time. `source_turn` is the session's user turn the fact came from, as Hermes numbers it:
    None for a fact stored before any turn started, and for one queued before the queue kept a turn."""

    body: str
    basis: str
    project: str | None
    machine_name: str
    session_id: str | None
    origin: str
    queued_at: str | None = None
    source_turn: int | None = None


def _open() -> contextlib.closing[sqlite3.Connection]:
    db = plugin_db("custom_build", _FILE)
    db.execute(_TABLE)
    return contextlib.closing(db)


def add(fact: Waiting) -> None:
    """Put `fact` in the queue, with one try counted, the one that just failed, and the time it is now
    as its `queued_at`."""
    queued = fact._replace(queued_at=datetime.datetime.now(datetime.UTC).isoformat())
    # The inner `db` commits, or rolls back when the insert raises.
    with _open() as db, db:
        db.execute("insert into queued (fact, attempts) values (?, 1)", (json.dumps(queued._asdict()),))


def waiting() -> list[tuple[int, Waiting, int]]:
    """Every fact in the queue as (its row, the fact, the tries counted so far): the facts tried least
    first, and among those the oldest, so that a fact the judge keeps failing on moves behind the others."""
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
