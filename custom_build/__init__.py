"""custom_build: one Hermes plugin, which Hermes loads twice (ARCHITECTURE.md section 1).

`register()` runs under both loads: the ordinary one, from `plugins.enabled`, and the memory-provider
one, from `memory.provider`. Both hand Hermes the key formats its redactor does not cover, so the
provider never writes without them; only the provider load registers the provider. The package also
holds the failure module (`failures`), the settings (`settings`), the project key (`project`), the
two tools (`tool`), the filter on a stored fact (`write_path`) and the search (`search`).
"""

import json
from collections.abc import Iterable
from typing import Final, Protocol

from agent.memory_provider import MemoryProvider

from . import failures, settings, tool

# Supabase API key formats (ARCHITECTURE.md section 7; rule L4).
REDACTION_PATTERNS: Final = (r"sb_secret_[A-Za-z0-9_-]{20,}", r"sb_publishable_[A-Za-z0-9_-]{20,}")
# What a turn is told when prefetch() crashed. It says the notes are unknown, so that the turn does not
# read a crash as "nothing found".
RECALL_CRASHED: Final = (
    "Recall failed (unhandled): memory could not be searched this turn, so its notes are unknown, not empty."
)


def _read_settings() -> tuple[str, str]:
    """The machine's name and the store's connection string, or settings.Unusable, as `settings.read` gives them."""
    # The provider load's own context forwards registration calls only and has no `get_config`, so the
    # settings are read through a full context, built the way Hermes builds the one it forwards them to.
    from hermes_cli.plugins import PluginContext, PluginManifest, get_plugin_manager

    return settings.read(PluginContext(PluginManifest(name="custom_build", key="custom_build"), get_plugin_manager()))


class CustomBuildProvider(MemoryProvider):
    """The memory provider Hermes selects with `memory.provider`.

    It recalls nothing on its own yet and offers two tools, `store_fact` and `search_memory`; every
    method not defined here is Hermes's default. Each method Hermes calls goes through the boundary
    wrapper, so an unexpected exception is recorded as `unhandled`; prefetch() then returns
    RECALL_CRASHED, and any other method raises it again.
    """

    def __init__(self) -> None:
        super().__init__()
        # Hermes names no session with a tool call, so the last one it named is kept.
        self._session_id: str | None = None

    @property
    def name(self) -> str:
        return "custom_build"

    @failures.boundary(_read_settings)
    def is_available(self) -> bool:
        return True

    @failures.boundary(_read_settings)
    def initialize(self, session_id: str, **kwargs: object) -> None:
        self._session_id = session_id or None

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

    @failures.boundary(_read_settings, note=RECALL_CRASHED)
    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """The recalled notes for the coming turn: none yet, which Hermes takes as the empty string."""
        return ""

    @failures.boundary(_read_settings)
    def get_tool_schemas(self) -> list[dict[str, object]]:
        return [tool.SCHEMA, tool.SEARCH_SCHEMA]

    @failures.boundary(_read_settings)
    def handle_tool_call(self, tool_name: str, args: dict[str, object], **kwargs: object) -> str:
        """The tool's answer as JSON. Raises ValueError for a tool this provider does not offer."""
        if tool_name == tool.SCHEMA["name"]:
            return json.dumps(tool.store_fact(args, session_id=self._session_id, read_settings=_read_settings))
        if tool_name == tool.SEARCH_SCHEMA["name"]:
            return json.dumps(tool.search_memory(args, session_id=self._session_id, read_settings=_read_settings))
        raise ValueError(f"custom_build offers no tool named {tool_name!r}")


class RegisterContext(Protocol):
    """What `register` uses of the context Hermes passes it, under either load."""

    def register_redaction_patterns(self, patterns: Iterable[str]) -> object: ...

    def register_memory_provider(self, provider: MemoryProvider) -> None: ...


def register(ctx: RegisterContext) -> None:
    """Called by Hermes on each load of the plugin."""
    ctx.register_redaction_patterns(REDACTION_PATTERNS)
    # Only the provider load's context has no `state`. Looked for on the class: reading it from the
    # ordinary load's context would build the plugin's state store as a side effect.
    if not hasattr(type(ctx), "state"):
        ctx.register_memory_provider(CustomBuildProvider())
