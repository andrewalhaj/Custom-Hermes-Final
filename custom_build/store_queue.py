"""The queue a fact waits in when the judge could not decide on it, so that it is neither stored
unchecked nor forgotten.

It is a file of the plugin's own under the Hermes home of the machine, which a reinstall of the plugin
leaves in place. A fact is redacted before it comes here. Nothing in this module is caught: a queue that
cannot be opened or written is a crash.
"""

import contextlib
import json
import sqlite3
from typing import Final, NamedTuple, cast

from plugins.plugin_storage import plugin_db

_FILE: Final = "store_queue.db"
_TABLE: Final = (
    "create table if not exists queued (id integer primary key, fact text not null, attempts integer not null)"
)


class Waiting(NamedTuple):
    """A fact as the store function takes it: its text, already redacted, what it rests on, the project's
    key or None, the machine that stores it, and the session it came from or None."""

    body: str
    basis: str
    project: str | None
    machine_name: str
    session_id: str | None


def _open() -> contextlib.closing[sqlite3.Connection]:
    db = plugin_db("custom_build", _FILE)
    db.execute(_TABLE)
    return contextlib.closing(db)


def add(fact: Waiting) -> None:
    """Put `fact` in the queue, with one try counted: the one that just failed."""
    # The inner `db` commits, or rolls back when the insert raises.
    with _open() as db, db:
        db.execute("insert into queued (fact, attempts) values (?, 1)", (json.dumps(fact._asdict()),))


def waiting() -> list[tuple[int, Waiting, int]]:
    """Every fact in the queue as (its row, the fact, the tries counted so far), in the order they were added."""
    with _open() as db:
        # The cast: sqlite3 gives rows of anything, and these three columns are what the table declares.
        rows = cast(
            list[tuple[int, str, int]], db.execute("select id, fact, attempts from queued order by id").fetchall()
        )
    return [(row, Waiting(**json.loads(text)), attempts) for row, text, attempts in rows]
