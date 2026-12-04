"""The build's two settings (issue #87; ARCHITECTURE.md section 5.5; rule C3).

Each case writes a throwaway Hermes home, with a `config.yaml` and a `.env`, and reads the settings in a
process of its own through Hermes v0.23.1 itself: the `hermes` command's module, whose import loads the
profile's `.env`; ordinary plugin discovery; and a context built as Hermes builds the one `register(ctx)`
receives. Nothing here is a stand-in. Needs Hermes importable from the interpreter that runs the tests.
"""

import json

import pytest
from test_plugin_load import copy_plugin, hermes

MACHINE_NAME = "plugins.entries.custom_build.settings.machine_name"
DATABASE_URL = "CUSTOM_BUILD_DATABASE_URL"
# No password in it, so that no credential-shaped literal sits in the repository.
URL = "postgresql://host-a@db.example.test:5432/postgres?sslmode=require"
# PostgreSQL's client library names the parameter it does not know in its message; the parameter stands
# for the part of a secret that must not travel with the error.
MARKER = "marker7Qx"
UNPARSABLE = f"postgresql://host-a@db.example.test/postgres?{MARKER}=1"

SCENARIO = r"""
import importlib, json

import hermes_cli.main   # what the `hermes` command runs: importing it loads the profile's .env
from hermes_cli.plugins import PluginContext, discover_plugins, get_plugin_manager

discover_plugins()
manager = get_plugin_manager()
loaded = manager._plugins["custom_build"]
settings = importlib.import_module(loaded.module.__name__ + ".settings")
ctx = PluginContext(loaded.manifest, manager)   # as Hermes's loader builds it for register(ctx)
try:
    print(json.dumps({"read": list(settings.read(ctx))}))
except settings.Unusable as exc:
    print(json.dumps({"code": exc.code, "names": exc.names, "text": f"{exc} {exc!r} {exc.__cause__!r} {exc.__context__!r}"}))
"""


def read(tmp_path, *, machine_name=None, env=None):
    """What `settings.read` gave in a throwaway home, and everything the process printed.

    `machine_name` is the text after `machine_name:` in config.yaml, as a person would type it, or None
    for a file without the setting; `env` is the value after `CUSTOM_BUILD_DATABASE_URL=` in .env, or
    None for no .env at all.
    """
    home = tmp_path / "home"
    copy_plugin(home / "plugins" / "custom_build")
    entry = (
        ""
        if machine_name is None
        else f"  entries:\n    custom_build:\n      settings:\n        machine_name: {machine_name}\n"
    )
    (home / "config.yaml").write_text(f"plugins:\n  enabled:\n    - custom_build\n{entry}", encoding="utf-8")
    if env is not None:
        (home / ".env").write_text(f"{DATABASE_URL}={env}\n", encoding="utf-8")
    result = hermes(tmp_path, home, SCENARIO)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1]), result.stdout + result.stderr


def test_both_settings_are_read_through_hermes(tmp_path):
    answer, _ = read(tmp_path, machine_name="host-a", env=URL)
    assert answer == {"read": ["host-a", URL]}


@pytest.mark.parametrize(
    "machine_name",
    [
        None,  # not in config.yaml
        '"   "',  # blank
        "42",  # YAML reads an unquoted number as a number
        "2026-11-30",  # and an unquoted date as a date
    ],
)
def test_a_machine_name_that_is_missing_or_not_text_is_named(tmp_path, machine_name):
    answer, _ = read(tmp_path, machine_name=machine_name, env=URL)
    assert (answer["code"], answer["names"]) == ("config.missing", [MACHINE_NAME])


@pytest.mark.parametrize(
    "env",
    [
        None,  # no .env
        '"   "',  # blank
        UNPARSABLE,
        "not a connection string",
    ],
)
def test_a_connection_string_that_is_missing_or_does_not_parse_is_named(tmp_path, env):
    answer, _ = read(tmp_path, machine_name="host-a", env=env)
    assert (answer["code"], answer["names"]) == ("config.missing", [DATABASE_URL])


def test_both_are_named_when_both_are_unusable(tmp_path):
    answer, _ = read(tmp_path, machine_name="42", env=UNPARSABLE)
    assert (answer["code"], answer["names"]) == ("config.missing", [MACHINE_NAME, DATABASE_URL])


def test_the_error_carries_nothing_of_the_connection_string(tmp_path):
    # psycopg's own message quotes the string it could not parse, and the string is a secret (rule L5).
    answer, printed = read(tmp_path, machine_name="host-a", env=UNPARSABLE)
    assert answer["names"] == [DATABASE_URL] and MARKER not in printed


def test_psycopg_does_quote_the_string_it_cannot_parse():
    # The failing case for the test above: what would travel if psycopg's error were passed on.
    import psycopg

    with pytest.raises(psycopg.ProgrammingError, match=MARKER):
        psycopg.conninfo.conninfo_to_dict(UNPARSABLE)


# The judge's model and key, through the same Hermes

JUDGE_SCENARIO = SCENARIO.replace("list(settings.read(ctx))", "list(settings.judge(ctx))")
# Not a key of any service: it stands for one, and is put together here so that no key-shaped literal
# sits in the repository.
STAND_IN_KEY = "stand-in-" + "judge-key-7Qx"


def read_judge(tmp_path, *, model=None, key=None):
    """What `settings.judge` gave in a throwaway home: `model` as a person types it after `judge_model:` in
    config.yaml, `key` as the value after `TYPESAFE_API_KEY=` in .env, each None when it is not there."""
    home = tmp_path / "home"
    copy_plugin(home / "plugins" / "custom_build")
    entry = "" if model is None else f"  entries:\n    custom_build:\n      settings:\n        judge_model: {model}\n"
    (home / "config.yaml").write_text(f"plugins:\n  enabled:\n    - custom_build\n{entry}", encoding="utf-8")
    if key is not None:
        (home / ".env").write_text(f"TYPESAFE_API_KEY={key}\n", encoding="utf-8")
    result = hermes(tmp_path, home, JUDGE_SCENARIO)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_the_judges_model_and_key_are_read_through_hermes(tmp_path):
    assert read_judge(tmp_path, model="jev-1.14.0", key=STAND_IN_KEY) == {"read": ["jev-1.14.0", STAND_IN_KEY]}


def test_a_home_without_the_judges_settings_names_both(tmp_path):
    answer = read_judge(tmp_path)
    assert (answer["code"], answer["names"]) == (
        "config.missing",
        ["plugins.entries.custom_build.settings.judge_model", "TYPESAFE_API_KEY"],
    )
