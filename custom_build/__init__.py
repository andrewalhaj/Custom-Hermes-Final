"""custom_build: one Hermes plugin, which Hermes loads twice.

`register()` runs under both loads: the ordinary one, from `plugins.enabled`, and the memory-provider
one, from `memory.provider`. Both hand Hermes the key formats its redactor does not cover, so the
provider never writes without them, and the build's auxiliary task. Only the provider load registers the
provider, and only the ordinary load the `hermes custom-build` command, which scheduled jobs run under.
"""

import argparse
import json
import threading
from collections.abc import Callable, Iterable
from typing import Final, Protocol

import psycopg
from agent.memory_provider import MemoryProvider
from psycopg.rows import TupleRow

from . import digest, extraction, fact_store, failures, judge, mirror, recall, settings, tool

# Supabase API key formats (ARCHITECTURE.md section 7; rule L4).
REDACTION_PATTERNS: Final = (r"sb_secret_[A-Za-z0-9_-]{20,}", r"sb_publishable_[A-Za-z0-9_-]{20,}")
# What a turn is told when prefetch() crashed.
RECALL_CRASHED: Final = recall.failed("unhandled")
# How many started turns the provider keeps the messages of, to number a turn it is handed later.
_KEPT_TURNS: Final = 16


def _context() -> settings.SettingsContext:
    # The provider load's own context forwards registration calls only and has no `get_config`, so the
    # settings are read through a full context, built the way Hermes builds the one it forwards them to.
    from hermes_cli.plugins import PluginContext, PluginManifest, get_plugin_manager

    return PluginContext(PluginManifest(name="custom_build", key="custom_build"), get_plugin_manager())


def _read_settings() -> tuple[str, str]:
    """The machine's name and the store's connection string, or settings.Unusable, as `settings.read` gives them."""
    return settings.read(_context())


def _read_ollama_url() -> str:
    """The address of the Ollama that embeds, or settings.Unusable, as `settings.ollama_url` gives it."""
    return settings.ollama_url(_context())


def _read_judge() -> judge.At:
    """Where the judge is, with its model and key, or settings.Unusable, as `settings.judge` gives them."""
    return judge.At(judge.URL, *settings.judge(_context()))


class CustomBuildProvider(MemoryProvider):
    """The memory provider Hermes selects with `memory.provider`.

    It recalls by meaning and by words before each turn, offers two tools, `store_fact` and `search_memory`,
    keeps the turn Hermes starts, mirrors the writes Hermes reports to built-in memory, hands each
    finished turn of a primary session to extraction, and writes a primary session's digest at its end.
    Every method not defined here is Hermes's default.
    Each method Hermes calls goes through the boundary wrapper, so an unexpected exception is recorded as
    `unhandled`; `prefetch()` then returns RECALL_CRASHED, and any other method raises it again.
    """

    def __init__(self) -> None:
        super().__init__()
        # Hermes names no session with a tool call, so the last one it named is kept.
        self._session_id: str | None = None
        # Nor a turn, with a tool call or a built-in memory write: the last one it started is kept.
        self._turn: int | None = None
        # Hermes hands a finished turn over later, on a background worker, when the next may have
        # started: the turns that started are kept with their messages, the newest _KEPT_TURNS of them.
        self._started: list[tuple[int, str]] = []
        # Held for each read and change of them: the agent's thread starts a turn while Hermes's worker
        # numbers an earlier one.
        self._starts = threading.Lock()
        # Only a primary session writes what it learns; set when the session starts.
        self._primary = False

    @property
    def name(self) -> str:
        return "custom_build"

    @failures.boundary(_read_settings)
    def is_available(self) -> bool:
        return True

    @failures.boundary(_read_settings)
    def initialize(self, session_id: str, **kwargs: object) -> None:
        """Keep the session's name and, in a primary session, retry what the judge left undecided.

        The facts that wait go first, as `fact_store.retry_queued` does, then the turns, as `extraction.retry_turns`
        does, then the digests, as `digest.retry_waiting` does, unless the store could not be opened for the
        first. Last, the digest of each transcript a stopped process left queued is started on a thread of
        its own, as `digest.start_orphans` does.

        Raises: what `fact_store.retry_queued`, `extraction.retry_turns`, `digest.retry_waiting` and
            `digest.start_orphans` raise.
        """
        self._session_id = session_id or None
        # Hermes names what kind of session starts, and asks that only a primary one writes: a subagent,
        # a cron run or a flush would each retry the same queue beside the session that owns it.
        self._primary = kwargs.get("agent_context", "primary") == "primary"
        # A store that could not be opened for the facts is not waited for again by the turns. Any
        # other failure there can be one fact's own, and must not keep the turns from being retried.
        if self._primary and fact_store.retry_queued(
            read_settings=_read_settings, read_ollama_url=_read_ollama_url, read_judge=_read_judge
        ):
            extraction.retry_turns(
                read_settings=_read_settings, read_ollama_url=_read_ollama_url, read_judge=_read_judge
            )
            digest.retry_waiting(read_settings=_read_settings, read_ollama_url=_read_ollama_url, read_judge=_read_judge)
            digest.start_orphans(read_settings=_read_settings, read_ollama_url=_read_ollama_url, read_judge=_read_judge)

    @failures.boundary(_read_settings)
    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs: object,
    ) -> None:
        self._session_id = new_session_id or None
        # A reset is a session boundary, where Hermes counts the turns again from 1. Any other switch, a
        # compression among them, comes during a turn whose later facts are still that turn's.
        if reset:
            self._turn = None
            with self._starts:
                self._started.clear()

    @failures.boundary(_read_settings)
    def on_turn_start(self, turn_number: int, message: str, **kwargs: object) -> None:
        """Keep the number and the message of the user turn Hermes starts.

        The number is for the facts stored in the turn, the message for the facts extracted from it once it has ended.
        """
        self._turn = turn_number
        with self._starts:
            self._started.append((turn_number, message))
            del self._started[:-_KEPT_TURNS]

    @failures.boundary(_read_settings)
    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: list[dict[str, object]] | None = None,
        **kwargs: object,
    ) -> None:
        """Send a finished turn of a primary session to extraction, as `extraction.remember` does.

        Nothing happens in any other session. The reply, `assistant_content`, is not read.

        Raises: what `extraction.remember` raises.
        """
        if not self._primary:
            return
        extraction.remember(
            user_content,
            messages,
            session_id=session_id or self._session_id,
            turn=self._turn_of(user_content),
            read_settings=_read_settings,
            read_ollama_url=_read_ollama_url,
            read_judge=_read_judge,
        )

    @failures.boundary(_read_settings)
    def on_session_end(self, messages: list[dict[str, object]]) -> None:
        """Write a primary session's digest at its end, as `digest.at_session_end` does.

        Nothing happens in any other session. Hermes names no session with the call, at a compression or
        an idle agent's eviction either, where the session goes on: it is the one last named. At a `/new`
        Hermes v0.23.1 runs this and the switch to the new session as one task, this first, so the name
        is still the ended session's.

        Raises: what `digest.at_session_end` raises.
        """
        if not self._primary:
            return
        digest.at_session_end(
            messages,
            session_id=self._session_id,
            read_settings=_read_settings,
            read_ollama_url=_read_ollama_url,
            read_judge=_read_judge,
        )

    def _turn_of(self, message: str) -> int | None:
        """The number of the oldest kept turn that started with `message`, or None when none did.

        That turn and those kept before it are let go.
        """
        with self._starts:
            for place, (number, started) in enumerate(self._started):
                if started == message:
                    # Hermes hands turns over in the order they ended, so an older one still kept was never
                    # handed over.
                    del self._started[: place + 1]
                    return number
        return None

    @failures.boundary(_read_settings)
    def on_memory_write(
        self, action: str, target: str, content: str, metadata: dict[str, object] | None = None
    ) -> None:
        """Mirror a write Hermes committed to `MEMORY.md` or `USER.md`, as `mirror.mirror` does.

        `target` names the file, and the entry as it was is `metadata["previous_content"]`.

        Raises: what `mirror.mirror` raises.
        """
        previous = (metadata or {}).get("previous_content")
        mirror.mirror(
            action,
            content,
            # Hermes's metadata is untyped: only a text can be the entry as it was.
            previous if isinstance(previous, str) else None,
            session_id=self._session_id,
            turn=self._turn,
            read_settings=_read_settings,
            read_ollama_url=_read_ollama_url,
            read_judge=_read_judge,
        )

    @failures.boundary(_read_settings, note=RECALL_CRASHED)
    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """The recalled notes for the coming turn, as `recall.notes` gives them."""
        return recall.notes(
            query,
            session_id=session_id or self._session_id,
            read_settings=_read_settings,
            read_ollama_url=_read_ollama_url,
            read_judge=_read_judge,
        )

    @failures.boundary(_read_settings)
    def get_tool_schemas(self) -> list[dict[str, object]]:
        return [tool.SCHEMA, tool.SEARCH_SCHEMA]

    @failures.boundary(_read_settings)
    def handle_tool_call(self, tool_name: str, args: dict[str, object], **kwargs: object) -> str:
        """The tool's answer as JSON. Raises ValueError for a tool this provider does not offer."""
        if tool_name == tool.SCHEMA["name"]:
            return json.dumps(
                tool.store_fact(
                    args,
                    session_id=self._session_id,
                    turn=self._turn,
                    read_settings=_read_settings,
                    read_ollama_url=_read_ollama_url,
                    read_judge=_read_judge,
                )
            )
        if tool_name == tool.SEARCH_SCHEMA["name"]:
            return json.dumps(
                tool.search_memory(
                    args,
                    session_id=self._session_id,
                    read_settings=_read_settings,
                    read_ollama_url=_read_ollama_url,
                    read_judge=_read_judge,
                )
            )
        raise ValueError(f"custom_build offers no tool named {tool_name!r}")


def _beat(conn: psycopg.Connection[TupleRow], machine_name: str) -> bool:
    """The heartbeat: one `host.heartbeat` event under the machine's name. Whether its row was written."""
    return failures.record(conn, "host.heartbeat", "ok", source=machine_name)


def _add_subcommands(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="custom_build_command", required=True)
    commands.add_parser("heartbeat", help="Record this host's heartbeat")


def _run_command(args: argparse.Namespace) -> None:
    """Run `hermes custom-build <subcommand>`. A job that fails ends the process, as `failures.job` says."""
    # The heartbeat is the only subcommand, and the parser requires one.
    failures.job("heartbeat", _read_settings, _beat)


class RegisterContext(Protocol):
    """What `register` uses of the context Hermes passes it, under either load."""

    def register_redaction_patterns(self, patterns: Iterable[str]) -> object: ...

    def register_memory_provider(self, provider: MemoryProvider) -> None: ...

    def register_auxiliary_task(
        self,
        key: str,
        *,
        display_name: str,
        description: str,
        defaults: dict[str, object] | None = None,
        inherit_from: str | None = None,
    ) -> object: ...

    def register_cli_command(
        self,
        name: str,
        help: str,
        setup_fn: Callable[[argparse.ArgumentParser], None],
        handler_fn: Callable[[argparse.Namespace], None],
    ) -> object: ...


def register(ctx: RegisterContext) -> None:
    """Called by Hermes on each load of the plugin."""
    ctx.register_redaction_patterns(REDACTION_PATTERNS)
    # On both loads: without its task, Hermes would route a turn by its own "auto", to whatever provider
    # it finds, and the provider load must not depend on the ordinary one having happened.
    ctx.register_auxiliary_task(
        extraction.TASK,
        display_name=extraction.DISPLAY_NAME,
        description=extraction.DESCRIPTION,
        defaults=extraction.DEFAULTS,
    )
    # After the extraction task, whose route it follows: Hermes takes no task to follow that is not
    # registered yet, and would register this one with no route at all.
    ctx.register_auxiliary_task(
        digest.TASK, display_name=digest.DISPLAY_NAME, description=digest.DESCRIPTION, inherit_from=extraction.TASK
    )
    # Only the provider load's context has no `state`. Looked for on the class: reading it from the
    # ordinary load's context would build the plugin's state store as a side effect.
    if not hasattr(type(ctx), "state"):
        ctx.register_memory_provider(CustomBuildProvider())
    else:
        ctx.register_cli_command("custom-build", "The custom build's commands", _add_subcommands, _run_command)
