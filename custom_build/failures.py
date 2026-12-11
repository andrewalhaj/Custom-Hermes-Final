"""The failure module: the catalog of codes, the one recording helper and the two wrappers.

Every event is logged as one JSON line and written to memory.events with the same fields, through
`record`. `boundary` wraps each method Hermes calls on the memory provider, and `job` runs each scheduled
job on a host; they are the only code that catches everything. tests/test_failures.py holds the catalog
to the guide's table, tests/test_record.py drives each handler in the helper to the code it emits, and
tests/test_boundary.py and tests/test_job.py do the same for the two wrappers.
"""

import functools
import json
import logging
import sys
import traceback
from collections.abc import Callable
from typing import Final, Literal, ParamSpec, TypeVar, cast, get_args, overload

import psycopg
from psycopg.rows import TupleRow
from psycopg.types.json import Jsonb

from . import settings

logger = logging.getLogger(__name__)

# Every code an event can carry, with a short form of what it means; the table in ARCHITECTURE.md 6.1
# is the full meaning. A text that starts "Not a failure" marks an event that is recorded but is not a
# failure: it has no severity. tests/test_failures.py holds that mark to the table's.
CATALOG: Final[dict[str, str]] = {
    "embed.unavailable": "The embedding service cannot be reached",
    "embed.refused": "The hosted embedding service refuses the key: revoked, out of credit or not allowed",
    "embed.model_mismatch": "This machine's embedding build differs from the one recorded in the store",
    "db.unreachable": "The memory store cannot be reached",
    "db.auth": "The memory store refuses the role",
    "db.query": "The memory store rejects a query",
    "db.behind": "The memory store is behind the migrations the plugin needs",
    "recall.timeout": "Recall misses its deadline",
    "judge.timeout": "The judge model times out",
    "judge.error": "The judge model errors",
    "rerank.fallback": "The judge could not rerank, and the pool kept its fused order (degraded)",
    "action.skipped": "Not a failure: the action query was skipped, because the message asks for no work",
    "store.gate_error": "The judge failed during a write; the fact or the session's digest is queued, or dropped when the judge refuses the request",
    "extract.error": "The extraction model failed or answered something other than a list of facts",
    "extract.refused": "The extraction model's provider refused the account: logged out, billing, or forbidden",
    "extract.turn": "Not a failure: a turn went through extraction; detail holds its counts and sizes, never content",
    "digest.error": "The digest model failed or answered something other than a digest",
    "digest.refused": "The digest model's provider refused the account: logged out, billing, or forbidden",
    "digest.dropped": "Not a failure: a session's digest was not stored, because the judge did not keep it, or a later or concurrent digest of the session is live",
    "digest.session": "Not a failure: a session's end went through the digest; detail holds its counts and sizes, never content",
    "digest.pending": "Not a failure: at a start, a queued transcript was left where it is, because its lock is held: the process that queued it still runs, or another start is claiming it",
    "guard.bypassed": "A local session ran in safe mode or with the profile's settings ignored, or its launch policy cannot be read",
    "guard.crash": "A guard raised during a turn",
    "guard.not_loaded": "A guard's hooks or the provider were found not loaded",
    "write_gate.requested": "Not a failure: the write gate sent a call on its list to a person for approval",
    "write_gate.blocked": "Not a failure: the write gate blocked a call on its list before prompting",
    "write_gate.approved": "Not a failure: a person approved the call once",
    "write_gate.always": "Not a failure: a person approved the call and its like from now on",
    "write_gate.denied": "Not a failure: a person refused the call",
    "write_gate.unanswered": "Not a failure: nobody answered the approval request",
    "write_gate.would_ask": "Not a failure: in log mode, the write gate saw a call on its list that on would send for approval",
    "write_gate.would_block": "Not a failure: in log mode, the write gate saw a call on its list that on would block outright",
    "verify_gate.blocked": "Not a failure: the verify gate blocked a change to a listed file or setting the session never read",
    "verify_gate.withheld": "Not a failure: the verify gate withheld a reply that stated a listed file's contents the session never read",
    "verify_gate.would_block": "Not a failure: in log mode, a call would change a listed file or setting the session never read",
    "verify_gate.would_withhold": "Not a failure: in log mode, a reply stated a listed file's contents the session never read",
    "fact_gate.armed": "Not a failure: the user asked a checkable question",
    "fact_gate.would_withhold": "Not a failure: in log mode, a checkable question's reply lacked a required lookup",
    "fact_gate.withheld": "Not a failure: the fact gate withheld a reply that lacked a required lookup",
    "fact_gate.passed": "Not a failure: a checkable question's reply met the lookup rules",
    "recall_gate.armed": "Not a failure: in log mode, the user asked about past work or open work",
    "recall_gate.would_withhold": "Not a failure: in log mode, a past-work question's reply came without both the memory search and the session search",
    "recall_gate.passed": "Not a failure: in log mode, a past-work question's reply came with both searches",
    "config.unsafe": "A Hermes setting has a value the build does not support",
    "config.missing": "A setting the build needs is missing or invalid",
    "redact.failed": "The redactor raised; the text is not stored or sent",
    "memory.write_rejected": "Hermes refused a built-in memory write",
    "events.write_failed": "An events row could not be written; logged locally at ERROR",
    "job.failed": "A scheduled job failed or the startup check crashed",
    "job.missed": "A scheduled job did not run",
    "job.no_output": "A scheduled job took input and produced nothing",
    "job.succeeded": "Not a failure: a scheduled job's run finished; detail holds job and, where it has them, input and output",
    "host.missing": "An agent host on the job-health check's list wrote no heartbeat in the last 24 hours",
    "host.heartbeat": "Not a failure: an agent host's heartbeat job ran",
    "unhandled": "Anything not in the catalog, outside a guard, recorded with a sanitized diagnostic",
}

# Each failure code's severity. High: the build's protection or its record is gone. Medium: one answer
# or write is worse or delayed. Low: degraded, and the answer still came.
SEVERITY: Final[dict[str, Literal["high", "medium", "low"]]] = {
    "embed.unavailable": "medium",
    "embed.refused": "high",  # every recall and store fails until the maintainer fixes the key
    "embed.model_mismatch": "high",
    "db.unreachable": "high",
    "db.auth": "high",
    "db.query": "medium",
    "db.behind": "high",
    "recall.timeout": "medium",
    "judge.timeout": "medium",
    "judge.error": "medium",
    "rerank.fallback": "low",
    "store.gate_error": "medium",
    "extract.error": "medium",
    "extract.refused": "high",
    "digest.error": "medium",
    "digest.refused": "high",
    "guard.bypassed": "high",
    "guard.crash": "high",
    "guard.not_loaded": "high",
    "config.unsafe": "high",
    "config.missing": "high",
    "redact.failed": "high",
    "memory.write_rejected": "medium",
    "events.write_failed": "high",
    "job.failed": "high",
    "job.missed": "high",
    "job.no_output": "medium",
    "host.missing": "high",
    "unhandled": "high",
}

# The codes the build shows in a turn: what prefetch() tells a turn whose recall failed. `unhandled` is
# shown for a crash in recall only: a crash in any other provider method is raised to Hermes.
SHOWN_IN_TURN: Final = frozenset(
    {"unhandled", "db.auth", "db.unreachable", "recall.timeout", "embed.unavailable", "embed.model_mismatch"}
)

Result = Literal["ok", "empty", "failed", "degraded"]
RESULTS: Final = get_args(Result)
# What `detail` may hold, and what `_clean` returns.
type JSON = str | int | float | bool | None | list[JSON] | dict[str, JSON]
# What `_clean` takes: JSON, and the tuples it turns into lists.
type _Uncleaned = JSON | list[_Uncleaned] | tuple[_Uncleaned, ...] | dict[str, _Uncleaned]
ReadSettings = Callable[[], tuple[str, str]]
_P = ParamSpec("_P")
_R = TypeVar("_R")
_T = TypeVar("_T")
TEXT_LIMIT: Final = 500  # characters kept of any text an event carries (rule L5)
# What a store raises when it is down or closed, or refuses the row by its row policy. A wrong query or a
# malformed argument raises something else and crashes.
STORE_ERRORS: Final = (psycopg.OperationalError, psycopg.errors.InsufficientPrivilege)
_STATUS: Final = psycopg.pq.TransactionStatus
# A connection that is only busy with another thread's command is not in this list: its insert waits its turn.
OPEN_TRANSACTION: Final = (_STATUS.INTRANS, _STATUS.INERROR)
# Seconds the store is given to answer a new connection.
CONNECT_TIMEOUT: Final = 5
# How Postgres, and Supabase's pooler, word a refused login. psycopg gives no SQL state for a connection
# that failed, so the server's message is all there is to tell it by.
# shortcut: matches English server messages only, extend if a server runs another lc_messages.
REFUSED_LOGIN: Final = (
    "password authentication failed",
    "no pg_hba.conf entry",
    "pg_hba.conf rejects",
    "is not permitted to log in",
    "Tenant or user not found",
)


class UnknownCode(ValueError):
    """A code that is not in the catalog: a bug in the caller."""


def redact(text: str) -> str:
    """The recorder's forced redaction: Hermes's redactor with force on.

    It applies even on a host that switched redaction off. It masks the Supabase key formats only in a process
    where `register()` has handed Hermes the build's patterns; a caller that loads the plugin another way must
    see to that first.

    Raises: ImportError when Hermes's redactor cannot be imported. A caller that redacts before it sends or
        stores then sends and stores nothing.
    """
    # imported here, so that a redactor that cannot be imported is a failure of the write, not of the load
    from agent.redact import redact_sensitive_text

    return redact_sensitive_text(text, force=True)


@overload
def _clean(value: str) -> str: ...
@overload
def _clean(value: dict[str, _Uncleaned]) -> dict[str, JSON]: ...
@overload
def _clean(value: _Uncleaned) -> JSON: ...
def _clean(value: _Uncleaned) -> JSON:
    """Text redacted and then cut, in that order.

    Mappings and lists are walked, the rest left as it is. Two keys that are the same once cleaned become one.
    """
    if isinstance(value, str):
        return redact(value)[:TEXT_LIMIT]
    if isinstance(value, dict):
        return {_clean(key): _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


def _lost(code: str, lost: str, source: JSON, why: str, error: Exception | None = None) -> None:
    """The local fallback: one ERROR line that names the event that did not reach the store.

    It carries the type of the error that stopped it, under its OpenTelemetry name.
    """
    detail = {"lost": lost} if error is None else {"lost": lost, "error.type": type(error).__name__}
    logger.error(
        json.dumps(
            {
                "code": code,
                "source": source,
                "project": None,
                "session_id": None,
                "turn": None,
                "result": "failed",
                "reason": why,
                "detail": detail,
            }
        )
    )


def record(
    conn: psycopg.Connection[TupleRow] | None,
    code: str,
    result: Result,
    *,
    source: str,
    reason: str | None = None,
    project: str | None = None,
    session_id: str | None = None,
    turn: int | None = None,
    detail: dict[str, JSON] | None = None,
) -> bool:
    """Log one JSON line and write the matching memory.events row.

    `conn` is a psycopg connection in autocommit mode with no transaction open, so that a written row is
    committed and not waiting on a caller's transaction; or None when the store is down. It must not be
    shared with a thread that opens transactions on it. `detail` holds IDs, counts, scores and hashes, as
    values JSON and jsonb can carry, never content. Every text value, the keys of `detail` among them, is
    redacted and then cut before it is logged or stored. A failure code, or a failed or degraded result, is
    logged at WARNING; any other event at INFO.

    Returns: True when the row was written. False, the same for each case, when it was not; the code of the
        ERROR line in the log tells them apart:
        redact.failed: Hermes's redactor cannot be imported. Nothing of the event is logged or stored.
        events.write_failed: `conn` is None; or the store is down or closed, or its row policy refuses the
            row, which is logged with the error's type and SQL state, never its message. The event's own
            line is logged first.
    Raises: UnknownCode for a code outside the catalog, and ValueError for an unknown result, a connection
        not in autocommit mode, or one with a transaction open: each before anything is logged or written,
        and each a bug in the caller. Any other error from the redactor or the store, such as one for an
        argument the table cannot take.
    """
    if code not in CATALOG:
        raise UnknownCode(code)
    if result not in RESULTS:
        raise ValueError(f"result must be one of {RESULTS}, not {result!r}")
    if conn is not None and not conn.autocommit:
        raise ValueError("record needs a connection in autocommit mode, so that its row does not wait on a transaction")
    if conn is not None and conn.info.transaction_status in OPEN_TRANSACTION:
        raise ValueError("record needs a connection with no transaction open, so that its row is committed at once")
    try:
        fields = _clean(
            {
                "code": code,
                "source": source,
                "project": project,
                "session_id": session_id,
                "turn": turn,
                "result": result,
                "reason": reason,
                "detail": detail or {},
            }
        )
    except ImportError as exc:
        # the source is unredacted here, so it is left out
        _lost("redact.failed", code, None, "Hermes's redactor could not be imported", exc)
        return False
    failure = code in SEVERITY or result in ("failed", "degraded")
    logger.log(logging.WARNING if failure else logging.INFO, json.dumps(fields))
    if conn is None:
        _lost("events.write_failed", code, fields["source"], "no connection to the store")
        return False
    try:
        conn.execute(
            "insert into memory.events (source, project, session_id, turn, code, result, reason, detail)"
            " values (%s, %s, %s, %s, %s, %s, %s, %s)",
            (
                fields["source"],
                fields["project"],
                fields["session_id"],
                fields["turn"],
                code,
                result,
                fields["reason"],
                Jsonb(fields["detail"]),
            ),
        )
    except STORE_ERRORS as exc:
        # psycopg's message can quote the row, so only the type and the SQL state are kept (rule L5)
        why = f"SQL state {exc.sqlstate}" if exc.sqlstate else "the store could not be reached"
        _lost("events.write_failed", code, fields["source"], why, exc)
        return False
    return True


def connect(
    machine_name: str, database_url: str
) -> tuple[psycopg.Connection[TupleRow], None] | tuple[None, Literal["db.auth", "db.unreachable"]]:
    """A new connection to the store, in autocommit mode as `record` needs it, which the caller closes.

    Returns: the connection and None; or None and the code of why there is none, `db.auth` when the server
        answered and refused the login, `db.unreachable` for anything else, a timeout after CONNECT_TIMEOUT
        seconds among them.
    Records: that code (failed), under `machine_name`, with no reason, because psycopg's message names the
        host and the user, and with no row, there being no store to write it to: an events.write_failed
        line follows it.
    """
    try:
        return psycopg.connect(database_url, autocommit=True, connect_timeout=CONNECT_TIMEOUT), None
    except psycopg.OperationalError as exc:
        refused = any(text in str(exc) for text in REFUSED_LOGIN)
        code: Literal["db.auth", "db.unreachable"] = "db.auth" if refused else "db.unreachable"
        record(None, code, "failed", source=machine_name)
        return None, code


def _locations(exc: Exception) -> str:
    """`exc`'s type and where it passed, as "Type at file:line in function; ...".

    Never its message, a source line or a local variable: any of them can hold content or a secret.
    """
    # Innermost frame first, so that a cut keeps where it was raised.
    frames = reversed(traceback.extract_tb(exc.__traceback__))
    where = f"{type(exc).__name__} at " + "; ".join(f"{f.filename}:{f.lineno} in {f.name}" for f in frames)
    return where[:TEXT_LIMIT]


def _record_crash(code: str, where: str, read_settings: ReadSettings, session_id: str | None) -> bool:
    """Record a crash no handler caught, under the machine's name; True when its row was written.

    Raises whatever the redactor, `read_settings` or `record` raises, apart from settings.Unusable."""
    reason = redact(where)
    try:
        machine_name, database_url = read_settings()
    except settings.Unusable as unusable:
        # Without the machine's name there is no source to record under, so the helper is not called. The
        # error's text names the settings at fault and never holds a value.
        _lost("events.write_failed", code, None, f"{unusable}; the crash was: {reason}", unusable)
        return False
    conn, _ = connect(machine_name, database_url)
    try:
        return record(conn, code, "failed", source=machine_name, reason=reason, session_id=session_id)
    finally:
        if conn is not None:
            conn.close()


@overload
def boundary(read_settings: ReadSettings) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]: ...
@overload
def boundary(read_settings: ReadSettings, *, note: _R) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]: ...
def boundary(read_settings: ReadSettings, *, note: _R | None = None) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Decorator for a method Hermes calls on the memory provider: the boundary wrapper.

    The wrapped method returns what the method returns. When it raises an Exception of any type, the wrapper
    records the crash and then, with `note` given (prefetch), returns `note`, which must say that recall
    failed and carry the code; with no `note`, it raises the same exception again. Recording never changes
    what the wrapper returns or raises. `read_settings()` gives the machine's name and the store's
    connection string, or raises settings.Unusable; it is called only when the method has raised.

    Records: unhandled (failed), through a connection the wrapper opens and closes. Its reason is the
        sanitized diagnostic, the exception's type and its stack locations, never its message, redacted;
        its session is the `session_id` keyword the method was called with, if any.
        When the store cannot be opened, what `connect` records, and no row is written.
        When the event cannot be handed to the helper, one events.write_failed line at ERROR, with no
        source, naming `unhandled` as lost, the type of the error that stopped it, and the diagnostic:
        with the settings at fault when they are unusable; not redacted when the redactor, `read_settings`
        or the helper raised anything else, though it still holds the type and the locations only; the
        crash's type alone when the diagnostic cannot be built.
    """

    def contain(call: Callable[[], _T], crashed: Callable[[str, Exception], None], answer: _T | None) -> _T:
        # The build's one catch-everything handler. The wrapper runs the method through it, and then its
        # own recording, so that a recorder that raises cannot replace the failure being recorded.
        try:
            return call()
        except Exception as exc:
            crashed("unhandled", exc)
            if answer is None:
                raise
            return answer

    def wrap(method: Callable[_P, _R]) -> Callable[_P, _R]:
        @functools.wraps(method)
        def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            def crashed(code: str, exc: Exception) -> None:
                where = type(exc).__name__  # what the fallback line says if the diagnostic cannot be built

                def recording() -> bool:
                    nonlocal where
                    where = _locations(exc)
                    # Hermes passes "" for no session. The cast: Hermes declares `session_id` as text on every
                    # provider method that takes one, and a wrapper for any method cannot say so in its type.
                    session_id = cast(str | None, kwargs.get("session_id") or None)
                    return _record_crash(code, where, read_settings, session_id)

                def not_recorded(code: str, broken: Exception) -> None:
                    _lost("events.write_failed", code, None, f"recording raised; the crash was: {where}", broken)

                contain(recording, not_recorded, False)

            return contain(lambda: method(*args, **kwargs), crashed, note)

        return wrapped

    return wrap


def job(name: str, read_settings: ReadSettings, run: Callable[[psycopg.Connection[TupleRow], str], bool]) -> None:
    """The job wrapper: run a scheduled job on a host, and end the process with status 1 when it fails.

    `run(conn, machine_name)` is the job, called `name` in what is recorded and printed; `conn` is opened and
    closed here, as `connect` gives it. `run` returns whether the row of the job's own event was written.
    `read_settings` is as for `boundary`.

    Returns: when `run` returned True, having printed nothing.
    Raises: SystemExit(1), after one line to stderr, "custom-build <name> failed: <what>", where <what> is
        config.missing with each setting at fault, or db.auth or db.unreachable, and the job does not run;
        "unhandled and job.failed" when `run` raised an Exception of any type; events.write_failed when it
        returned False. Anything else `read_settings` or `connect` raises ends the process on its traceback,
        before the job has started, with nothing recorded.
    Records: unhandled and job.failed (failed) when `run` raised, each with the job's name in its detail and
        the sanitized diagnostic as its reason, after a transaction the job left open is rolled back. One
        events.write_failed line at ERROR, with no source, naming what was lost: config.missing when the
        settings are unusable, and unhandled when recording itself raised, with the diagnostic, which is
        then not redacted and still holds the type and the locations only. What `connect` records when
        the store cannot be opened.
    """

    def stop(what: str) -> SystemExit:
        print(f"custom-build {name} failed: {what}", file=sys.stderr)
        return SystemExit(1)

    try:
        machine_name, database_url = read_settings()
    except settings.Unusable as unusable:
        # The error's text names the settings at fault and never holds a value.
        _lost("events.write_failed", "config.missing", None, str(unusable), unusable)
        raise stop(str(unusable)) from unusable
    opened = connect(machine_name, database_url)
    if opened[0] is None:
        raise stop(opened[1])
    conn = opened[0]
    try:
        try:
            written = run(conn, machine_name)
        except Exception as exc:
            where = type(exc).__name__  # what the fallback line says if the diagnostic cannot be built
            try:
                where = _locations(exc)
                if not conn.closed:
                    conn.rollback()
                # Redacted here too, so that a redactor that cannot be imported reaches the handler below,
                # which keeps the diagnostic; the helper would log the loss without it.
                reason = redact(where)
                for crashed in ("unhandled", "job.failed"):
                    record(conn, crashed, "failed", source=machine_name, reason=reason, detail={"job": name})
            except Exception as broken:
                # The recorder must not replace the crash it was recording.
                _lost("events.write_failed", "unhandled", None, f"recording raised; the crash was: {where}", broken)
                raise stop("unhandled and job.failed") from broken
            raise stop("unhandled and job.failed") from exc
    finally:
        conn.close()
    if not written:
        raise stop("events.write_failed")
