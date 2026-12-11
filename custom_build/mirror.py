"""The mirror of built-in memory: an entry Hermes writes becomes a fact stored on purpose, and a removed one retires it.

Hermes takes nothing back from a mirrored write, so nothing is returned and the caller is not told of a
failure: the events are where one shows. An error no function here names is not caught, and reaches the
boundary wrapper.
"""

from collections.abc import Callable
from typing import Final

from . import fact_store, failures, judge, store_queue

# The reason a fact is retired for when its entry is removed from built-in memory.
RETIRED_AS: Final = "removed from built-in memory"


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
    """Mirror one write Hermes committed to built-in memory.

    `action` is `add`, `replace` or `remove`, `content` the entry as it now is, `previous` the entry as it was,
    or None, and `turn` the user turn of the write.

    add, replace: the entry is stored through `fact_store.attempt`, redacted, as `user_stated`, with no
        project whatever the session's workspace, and without the pattern filter: a person approved the
        text. A replace also marks the current fact with no project that holds `previous` as superseded,
        without the judge; when none holds it, or `previous` is empty, the entry is stored as an added one.
    remove: that fact is retired with the reason RETIRED_AS, with nothing embedded and the judge not asked.
        When none holds `previous` nothing is retired, and when it is empty nothing is read or opened.

    Records: what `fact_store.attempt` and `failures.connect` record. A fact the judge could not decide on
        waits in `store_queue`.
    Raises: ValueError for any other action, before anything is read; settings.Unusable; what psycopg raises
        while the fact that holds `previous` is looked for or retired; what `fact_store.attempt` raises.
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
            # A single fact, never a session's digest: an entry of built-in memory was mirrored as a fact.
            replaces = fact_store.fact_holder(conn, failures.redact(previous).strip())
        fact = store_queue.Waiting(
            body, "user_stated", None, machine_name, session_id, store_queue.EXPLICIT, source_turn=turn
        )
        fact_store.attempt(conn, fact, url, at, replaces=replaces)
    finally:
        conn.close()


# One statement, so that no other write comes between finding the fact and retiring it. The store holds
# at most one current row of a text with no project; a session's digest that holds it is left as it is.
_RETIRE: Final = r"""
update memory.facts set retired_at = now(), retired_reason = %s
where superseded_by is null and retired_at is null and project is null and kind = 'fact'
  and body_hash = md5(lower(btrim(regexp_replace(%s, '\s+', ' ', 'g'))))
"""


def _retire(body: str, read_settings: failures.ReadSettings) -> None:
    """Retire the current fact with no project that holds `body`, case and spacing aside, with RETIRED_AS as its reason.

    None is retired when no fact holds it, or when the store cannot be opened, which `failures.connect` records.
    """
    machine_name, database_url = read_settings()
    conn = failures.connect(machine_name, database_url)[0]
    if conn is None:
        return
    try:
        conn.execute(_RETIRE, (RETIRED_AS, body))
    finally:
        conn.close()
