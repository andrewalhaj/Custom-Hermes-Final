"""The mirror of built-in memory: a write Hermes commits to `MEMORY.md` or `USER.md` becomes a fact
stored on purpose, and a removed entry retires its fact.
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
    """Mirror one write Hermes committed to built-in memory: `action` is `add`, `replace` or `remove`,
    `content` the entry as it now is, `previous` the entry as it was, or None, and `turn` the session's
    user turn the write was made in, as `tool.store_fact` takes it.

    An added or a replaced entry is stored as `tool.store_fact` stores a fact once its text is accepted,
    redacted, with the basis `user_stated` and no project, whatever the session's workspace. The pattern
    filter is not applied: a person approved the text. For a replaced entry, the current fact with no
    project that holds `previous`, redacted, is marked as superseded by the stored fact, as `fact_store`'s `_write`
    says for `replaces`, and the judge is not asked. When no current fact holds it, or `previous` is None
    or empty, the entry is stored as an added one is.

    A removed entry retires the current fact with no project that holds `previous`, redacted, with the
    reason RETIRED_AS: nothing is embedded and the judge is not asked. When no current fact holds it
    nothing is retired, and when `previous` is None or empty nothing is read or opened.

    Nothing is returned, because Hermes takes nothing back. A failure `tool.store_fact` answers with a code is
    recorded under that code, as there, a fact the judge could not decide on waits in `store_queue`, and
    the caller is not told: the events are where such a write shows. Raises ValueError for any other
    action, before anything is read. Not caught: what `tool.store_fact` does not catch, and what psycopg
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
            replaces = fact_store.holder(conn, failures.redact(previous).strip(), None)
        fact = store_queue.Waiting(
            body, "user_stated", None, machine_name, session_id, store_queue.EXPLICIT, source_turn=turn
        )
        fact_store.attempt(conn, fact, url, at, replaces=replaces)
    finally:
        conn.close()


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
