"""The build's settings (ARCHITECTURE.md section 5.5; rule C3).

The machine's name and the store's connection string, where the embedding model's Ollama is, and the
judge's model and key. Each other setting arrives with the code that reads it. This module reads and checks; it records nothing and
opens no connection.
"""

import re
from typing import Final, Protocol, cast

import psycopg
import psycopg.conninfo
from agent.secret_scope import get_secret

# In the profile's config.yaml, under plugins.entries.custom_build.settings.
MACHINE_NAME: Final = "machine_name"
# A secret, in the profile's .env.
DATABASE_URL: Final = "CUSTOM_BUILD_DATABASE_URL"
# Where the embedding model runs: `local`, an Ollama, which is also what an unset value means. It is the
# only route the build has.
EMBEDDING: Final = "embedding"
# The Ollama's address when it is not this machine's own.
OLLAMA_URL: Final = "ollama_url"
OLLAMA_HERE: Final = "http://127.0.0.1:11434"
# The judge's model, by version: an alias could move to a model whose answers the thresholds were not set for.
JUDGE_MODEL: Final = "judge_model"
# The judge's key: a secret, in the profile's .env.
JUDGE_KEY: Final = "TYPESAFE_API_KEY"
# A host name or an IPv4 address, with a port of digits if it has one. An address the client could not
# use would otherwise fail at every request and read as an Ollama that is down.
_HTTP_ADDRESS: Final = re.compile(r"https?://[^/\s:?#@]+(?::([0-9]{1,5}))?(/[^\s?#]*)?")


class SettingsContext(Protocol):
    """What `read` uses of the context Hermes passes to `register()`."""

    def get_config(self, key: str) -> object: ...


class Unusable(Exception):
    """One or both settings are missing or unusable.

    `names` lists each as a person sets it; `code` is the catalog code the caller records. The message
    holds the code and the names, never a setting's value.
    """

    def __init__(self, code: str, names: list[str]) -> None:
        super().__init__(f"{code}: {', '.join(names)}")
        self.code, self.names = code, names


def _is_text(value: object) -> bool:
    """Text with more than whitespace in it. YAML reads an unquoted number or date as something else."""
    return isinstance(value, str) and bool(value.strip())


def read(ctx: SettingsContext) -> tuple[str, str]:
    """The machine's name and the store's connection string, as Hermes v0.23.1 gives them to a plugin.

    `ctx` is the context Hermes passes to `register()`. The name comes from its `get_config`; the
    connection string from Hermes's `get_secret`, which reads the profile's `.env` as the `hermes`
    command loaded it into the process, or a variable the service set.

    Raises Unusable, with code `config.missing` and the name of each setting at fault, when the machine's
    name or the connection string is not set, is not text or is blank, or when PostgreSQL's client
    library cannot parse the connection string. Whether the string can reach a store is not checked.
    Anything else is not caught: an error from Hermes's own reading of its configuration, or the
    UnscopedSecretError `get_secret` raises in a gateway that serves several profiles.
    """
    machine_name, database_url = ctx.get_config(MACHINE_NAME), get_secret(DATABASE_URL)
    faults = [
        ("config.missing", name)
        for name, value in (
            (f"plugins.entries.custom_build.settings.{MACHINE_NAME}", machine_name),
            (DATABASE_URL, database_url),
        )
        if not _is_text(value)
    ]
    if not any(name == DATABASE_URL for _, name in faults):
        try:
            # The cast: no fault names the connection string, so it passed `_is_text`.
            psycopg.conninfo.conninfo_to_dict(cast(str, database_url))
        except psycopg.ProgrammingError:
            # Noted here and raised below, outside this handler: psycopg's message quotes the string, which
            # is a secret, and an exception raised in here would carry that error as its context (rule L5).
            faults.append(("config.missing", DATABASE_URL))
    if faults:
        raise Unusable(faults[0][0], [name for _, name in faults])
    # No fault was found, so both passed `_is_text`: pyright cannot follow that check through the list above.
    return cast(str, machine_name), cast(str, database_url)


def ollama_url(ctx: SettingsContext) -> str:
    """The address of the Ollama that embeds for this machine, with no trailing slash.

    `ctx` is as for `read`. OLLAMA_HERE unless the `ollama_url` setting names another, which has to be an
    `http://` or `https://` address: a host name or an IPv4 address, a port from 1 to 65535 if any, and
    no sign-in, query or fragment. Raises Unusable, with code `config.missing` and the name of each setting at
    fault, when `embedding` is set to anything but `local`, or `ollama_url` is set and is not such an
    address. Whether an Ollama answers there is not checked.
    """
    route, url = ctx.get_config(EMBEDDING), ctx.get_config(OLLAMA_URL)
    names: list[str] = []
    if route is not None and route != "local":
        names.append(f"plugins.entries.custom_build.settings.{EMBEDDING}")
    address = _HTTP_ADDRESS.fullmatch(url) if isinstance(url, str) else None
    port: str | None = address.group(1) if address else None
    if url is not None and (address is None or (port is not None and not 0 < int(port) < 65536)):
        names.append(f"plugins.entries.custom_build.settings.{OLLAMA_URL}")
    if names:
        raise Unusable("config.missing", names)
    # The cast: a value that is set and reached this line matched the pattern, so it is text.
    return OLLAMA_HERE if url is None else cast(str, url).rstrip("/")


def judge(ctx: SettingsContext) -> tuple[str, str]:
    """The judge's model and its key, as Hermes v0.23.1 gives them to a plugin.

    `ctx` is as for `read`. The model comes from its `get_config`, the key from Hermes's `get_secret`.
    Raises Unusable, with code `config.missing` and the name of each setting at fault, when either is
    not set, is not text or is blank. Whether the judge takes the key or has the model is not checked.
    Anything else is not caught, as for `read`.
    """
    model, key = ctx.get_config(JUDGE_MODEL), get_secret(JUDGE_KEY)
    names = [
        name
        for name, value in ((f"plugins.entries.custom_build.settings.{JUDGE_MODEL}", model), (JUDGE_KEY, key))
        if not _is_text(value)
    ]
    if names:
        raise Unusable("config.missing", names)
    # No fault was found, so both passed `_is_text`: pyright cannot follow that check through the list above.
    return cast(str, model), cast(str, key)
