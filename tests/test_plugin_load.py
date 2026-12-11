"""Load custom_build the way an agent host does.

Each case copies the plugin into a throwaway Hermes home and runs Hermes v0.23.1's ordinary discovery, its
memory-provider loader, or `hermes plugins doctor --ci`, in a process of its own, because Hermes keeps its
plugin registry per process. Needs Hermes importable from the interpreter that runs the tests.
"""

import json
import pathlib
import shutil
import subprocess
import sys

import pytest
from test_extraction import Model

import custom_build

ROOT = pathlib.Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "custom_build"
# Shaped like Supabase's documented keys. Fake values, put together at run time so that no key-shaped
# literal sits in the repository for a secret scanner to flag.
FAKE_BODY = "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
FAKE_SECRET = "sb_" + "secret_" + FAKE_BODY
FAKE_PUBLISHABLE = "sb_" + "publishable_" + FAKE_BODY
MACHINE_NAME = "plugins.entries.custom_build.settings.machine_name"
# No password in it, so that no credential-shaped literal sits in the repository.
DATABASE_URL = "postgresql://host-a@db.example.test:5432/postgres?sslmode=require"

SCENARIO = r"""
import json, sys
import plugins.memory
from hermes_cli.plugins_context import PluginContext

# Only register() may supply the provider: Hermes otherwise instantiates any MemoryProvider subclass it
# finds in the module, which would hide a register() that skips the provider.
assert hasattr(plugins.memory, "_instantiate_subclass"), "Hermes renamed its provider fallback; re-check this patch"
plugins.memory._instantiate_subclass = lambda namespace: None
ordinary_provider_calls = []
_original = PluginContext.register_memory_provider
def _counted(self, provider):
    ordinary_provider_calls.append(type(provider).__name__)
    return _original(self, provider)
PluginContext.register_memory_provider = _counted

from hermes_cli.plugins import discover_plugins, get_plugin_auxiliary_tasks, get_plugin_manager
from agent.memory_provider import MemoryProvider
from agent.redact import redact_sensitive_text

discover_plugins()
entry = next((p for p in get_plugin_manager().list_plugins() if p["name"] == "custom_build"), None)
provider = plugins.memory.load_memory_provider("custom_build") if sys.argv[1] == "provider" else None
print(json.dumps({
    **(entry or {}),
    "found": entry is not None,
    "provider": isinstance(provider, MemoryProvider) and {
        "name": provider.name,
        "available": provider.is_available(),
        # A blank message is not searched, so this needs no store: that the loaded provider answers at all.
        "notes": provider.prefetch("  ", session_id="s1"),
        "schemas": [schema["name"] for schema in provider.get_tool_schemas()],
    },
    "ordinary_provider_calls": ordinary_provider_calls,
    # Where each registered task goes, or the task whose route it follows: Hermes fills in the other keys
    # of a route with its own defaults, and gives a task that follows another no route of its own.
    "auxiliary_tasks": {
        task["key"]: {
            "provider": task["defaults"].get("provider"),
            "model": task["defaults"].get("model"),
            "follows": task.get("inherit_from"),
        }
        for task in get_plugin_auxiliary_tasks()
    },
    "redacted": redact_sensitive_text(" ".join(sys.argv[2:])),
}))
"""
# A provider method called wrongly raises a TypeError inside the boundary wrapper, with nothing stood in.
CRASH = r"""
import json
import hermes_cli.main   # what the `hermes` command runs: importing it loads the profile's .env
import plugins.memory
import pytest

provider = plugins.memory.load_memory_provider("custom_build")
note = provider.prefetch()
with pytest.raises(TypeError, match="session_id"):
    provider.initialize()
print(json.dumps({"note": note}))
"""
DOCTOR = "import sys; from hermes_cli.main import main; sys.argv = ['hermes', *sys.argv[1:]]; main()"


def copy_plugin(to):
    shutil.copytree(PLUGIN, to, ignore=shutil.ignore_patterns("__pycache__"))
    return to


def hermes(tmp_path, home, *args):
    env = {"HERMES_HOME": str(home), "HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    return subprocess.run(
        [sys.executable, "-c", *args], capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120, check=False
    )


def change(path, old, new):
    """Replace the one place `old` stands in a file of the copy."""
    text = path.read_text(encoding="utf-8")
    assert text.count(old) == 1, f"expected {old!r} once in {path.name}"
    path.write_text(text.replace(old, new), encoding="utf-8")


REGISTER = "def register(ctx: RegisterContext) -> None:\n"
ONLY_ON_THE_PROVIDER_LOAD = 'if not hasattr(type(ctx), "state"):'
REGISTERS_THE_PROVIDER = "ctx.register_memory_provider(CustomBuildProvider())"


def break_register(plugin_dir):
    """Make the copy's register() raise."""
    change(plugin_dir / "__init__.py", REGISTER, REGISTER + "    raise RuntimeError('broken on purpose')\n")
    return plugin_dir


def load(tmp_path, *, enabled=True, broken=False, provider=False, init=None, manifest=None):
    """Hermes's entry for the plugin after ordinary discovery in a throwaway home.

    With `provider`, also what its memory-provider loader gave. `init` and `manifest` are each an (old, new)
    change to the copy.
    """
    home = tmp_path / "home"
    plugin = copy_plugin(home / "plugins" / "custom_build")
    if broken:
        break_register(plugin)
    if init:
        change(plugin / "__init__.py", *init)
    if manifest:
        change(plugin / "plugin.yaml", *manifest)
    names = "\n    - custom_build\n" if enabled else " []\n"
    config = f"memory:\n  provider: custom_build\nplugins:\n  enabled:{names}"
    (home / "config.yaml").write_text(config, encoding="utf-8")
    result = hermes(tmp_path, home, SCENARIO, "provider" if provider else "ordinary", FAKE_SECRET, FAKE_PUBLISHABLE)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def ordinary_load_ok(entry):
    """The ordinary load happened, without an error, as the standalone plugin custom_build."""
    return entry["found"] and entry["error"] is None and entry["enabled"] and entry["kind"] == "standalone"


def doctor(tmp_path, plugin_dir):
    """Run `hermes plugins doctor <dir> --ci` with a throwaway home; return its exit code and output."""
    result = hermes(tmp_path, tmp_path / "doctor-home", DOCTOR, "plugins", "doctor", str(plugin_dir), "--ci")
    return result.returncode, result.stdout + result.stderr


def test_ordinary_load_succeeds(tmp_path):
    entry = load(tmp_path)
    assert ordinary_load_ok(entry), entry


def test_a_plugin_whose_register_raises_fails_the_load_check(tmp_path):
    entry = load(tmp_path, broken=True)
    assert not ordinary_load_ok(entry) and entry["error"] == "broken on purpose"


def test_a_plugin_that_is_not_enabled_fails_the_load_check(tmp_path):
    entry = load(tmp_path, enabled=False)
    assert not ordinary_load_ok(entry) and "not enabled" in entry["error"]


def test_a_manifest_without_kind_standalone_fails_the_load_check(tmp_path):
    # Hermes reads a directory whose code defines a memory provider as a provider only, and skips its
    # ordinary load, unless the manifest says otherwise.
    entry = load(tmp_path, manifest=("kind: standalone\n", ""))
    assert not ordinary_load_ok(entry) and entry["kind"] == "exclusive"


def test_the_plugin_loads_through_hermes_memory_provider_loader(tmp_path):
    entry = load(tmp_path, provider=True)
    assert ordinary_load_ok(entry) and entry["provider"]["name"] == "custom_build"


def test_a_register_that_skips_the_provider_fails_the_provider_load(tmp_path):
    # The failing case for the test above. It fails only because the scenario switches off Hermes's
    # fallback, which would build a provider from the class without register().
    assert load(tmp_path, provider=True, init=(REGISTERS_THE_PROVIDER, "pass"))["provider"] is False


def test_only_the_provider_load_registers_the_provider(tmp_path):
    assert load(tmp_path, provider=True)["ordinary_provider_calls"] == []


def test_a_register_that_does_not_tell_the_loads_apart_registers_the_provider_on_both(tmp_path):
    # The failing case for the test above.
    entry = load(tmp_path, provider=True, init=(ONLY_ON_THE_PROVIDER_LOAD, "if True:"))
    assert entry["ordinary_provider_calls"] == ["CustomBuildProvider"]


def test_the_provider_recalls_nothing_and_offers_its_two_tools(tmp_path):
    provider = load(tmp_path, provider=True)["provider"]
    assert (provider["available"], provider["notes"], provider["schemas"]) == (
        True,
        "",
        ["store_fact", "search_memory"],
    )


def test_the_provider_defines_only_what_the_interface_requires_and_prefetch():
    # Every other method is Hermes's default.
    defined = {name for name in vars(custom_build.CustomBuildProvider) if not name.startswith("_")}
    assert defined == {
        "name",
        "is_available",
        "initialize",
        "on_session_switch",
        "on_turn_start",
        "sync_turn",
        "on_session_end",
        "on_memory_write",
        "get_tool_schemas",
        "handle_tool_call",
        "prefetch",
    }


def crash(tmp_path, *, machine_name):
    """A provider loaded by Hermes whose prefetch() and initialize() are each made to raise.

    Gives prefetch's answer, and the (level, event) lines the failure module left in Hermes's own `errors.log`.
    """
    home = tmp_path / "home"
    copy_plugin(home / "plugins" / "custom_build")
    setting = f"  entries:\n    custom_build:\n      settings:\n        machine_name: {machine_name}\n"
    config = f"memory:\n  provider: custom_build\nplugins:\n  enabled:\n    - custom_build\n{setting if machine_name else ''}"
    (home / "config.yaml").write_text(config, encoding="utf-8")
    (home / ".env").write_text(f"CUSTOM_BUILD_DATABASE_URL={DATABASE_URL}\n", encoding="utf-8")
    result = hermes(tmp_path, home, CRASH)
    assert result.returncode == 0, result.stderr[-2000:]
    # Hermes writes "<date> <time> <level> <logger>: <message>", and the message is the event's JSON object.
    logged = (home / "logs" / "errors.log").read_text(encoding="utf-8").splitlines()
    events = [(line.split()[2], json.loads(line[line.index('{"code"') :])) for line in logged if '{"code"' in line]
    return json.loads(result.stdout.strip().splitlines()[-1])["note"], events


def test_a_crash_in_the_loaded_provider_is_recorded_under_the_machines_name(tmp_path):
    # The provider load's context cannot read settings, so this also proves the context the provider builds.
    note, events = crash(tmp_path, machine_name="host-a")
    assert note == custom_build.RECALL_CRASHED and "Recall failed" in note and "unhandled" in note
    # The store this profile names does not exist, so each crash is preceded by why its row could not be written.
    assert [(level, event["code"], event["source"]) for level, event in events] == [
        ("WARNING", "db.unreachable", "host-a"),
        ("ERROR", "events.write_failed", "host-a"),
        ("WARNING", "unhandled", "host-a"),
        ("ERROR", "events.write_failed", "host-a"),
    ] * 2
    assert events[2][1]["reason"].startswith("TypeError at ") and events[6][1]["reason"].startswith("TypeError at ")


def test_a_crash_with_no_machine_name_is_still_answered_and_logged(tmp_path):
    note, events = crash(tmp_path, machine_name=None)
    assert note == custom_build.RECALL_CRASHED
    assert [(level, event["code"], event["source"], event["detail"]) for level, event in events] == [
        ("ERROR", "events.write_failed", None, {"lost": "unhandled", "error.type": "Unusable"})
    ] * 2
    assert all(f"config.missing: {MACHINE_NAME}" in event["reason"] for _, event in events)


def test_the_ordinary_load_registers_the_supabase_key_patterns(tmp_path):
    # ARCHITECTURE.md section 7: Hermes's redactor has no pattern for these two key formats.
    assert FAKE_BODY not in load(tmp_path)["redacted"]


def test_the_provider_load_alone_registers_the_supabase_key_patterns(tmp_path):
    # So the provider never writes without them, even where the ordinary load did not happen.
    entry = load(tmp_path, enabled=False, provider=True)
    assert not ordinary_load_ok(entry) and entry["provider"] and FAKE_BODY not in entry["redacted"]


TASKS = {
    "custom_build_extraction": {
        "provider": "claude-subscription-directsdk-experimental",
        "model": "haiku",
        "follows": None,
    },
    "custom_build_digest": {"provider": None, "model": None, "follows": "custom_build_extraction"},
}


def test_the_ordinary_load_registers_the_extraction_task_with_its_route_and_the_digest_task_to_follow_it(tmp_path):
    assert load(tmp_path)["auxiliary_tasks"] == TASKS


def test_the_provider_load_alone_registers_the_two_tasks(tmp_path):
    # Without its task Hermes would route a request by its own "auto", to whatever provider it finds.
    entry = load(tmp_path, enabled=False, provider=True)
    assert not ordinary_load_ok(entry) and entry["auxiliary_tasks"] == TASKS


def test_without_the_plugin_hermes_has_no_such_task(tmp_path):
    # The failing case for the two tests above.
    assert load(tmp_path, enabled=False)["auxiliary_tasks"] == {}


# Where a request for each task goes, through Hermes's own `call_llm` in a process that loaded the plugin
ASK = r"""
import sys
import hermes_cli.main   # what the `hermes` command runs: importing it loads the profile's .env
from agent.auxiliary_client import call_llm
from hermes_cli.plugins import discover_plugins

discover_plugins()
call_llm(task=sys.argv[1], messages=[{"role": "user", "content": "hello"}])
"""


def asked(tmp_path, task, routes, *, enabled=True, main=None):
    """Ask `task` once from a throwaway home whose `auxiliary` section routes each task in `routes` to its server.

    `main` is the server the agent's own model is on. Returns the process that asked, once it has ended.
    """
    home = tmp_path / "home"
    if not (home / "plugins").exists():
        copy_plugin(home / "plugins" / "custom_build")
    names = "\n    - custom_build\n" if enabled else " []\n"
    lines = [f"plugins:\n  enabled:{names}auxiliary:", "  transient_retries: 0"]
    for name, server in routes.items():
        lines += [
            f"  {name}:",
            "    provider: custom",
            f"    base_url: {server.url}",
            "    model: stand-in",
            "    api_key: not-a-key",
            "    timeout: 5",
        ]
    if main:
        lines += ["model:", "  provider: custom", f"  base_url: {main.url}", "  default: main", "  api_key: not-a-key"]
    (home / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hermes(tmp_path, home, ASK, task)


@pytest.fixture
def servers():
    first, second = Model(), Model()
    yield first, second
    first.close()
    second.close()


def test_a_digest_request_goes_where_the_extraction_task_is_routed(tmp_path, servers):
    first, _ = servers
    assert asked(tmp_path, "custom_build_digest", {"custom_build_extraction": first}).returncode == 0
    ((path, body, _),) = first.sent
    assert path == "/v1/chat/completions" and body["model"] == "stand-in"


def test_a_route_of_its_own_moves_the_digest_task_alone(tmp_path, servers):
    first, second = servers
    routes = {"custom_build_extraction": first, "custom_build_digest": second}
    assert asked(tmp_path, "custom_build_digest", routes).returncode == 0
    assert first.sent == [] and len(second.sent) == 1
    assert asked(tmp_path, "custom_build_extraction", routes).returncode == 0
    assert len(first.sent) == 1 and len(second.sent) == 1


def test_with_no_route_in_the_profile_a_digest_request_takes_the_extraction_tasks_default_route(tmp_path, servers):
    # How the first deployment runs: no `auxiliary` block at all. The provider that route names is not
    # installed where the tests run, so the request fails; what is held is that the transcript is not sent to
    # the agent's own model instead, which is where Hermes takes a task that has no route.
    main, _ = servers
    refused = asked(tmp_path, "custom_build_digest", {}, main=main)
    assert refused.returncode != 0 and "claude-subscription-directsdk-experimental" in refused.stderr, refused.stderr[
        -600:
    ]
    assert main.sent == []


def test_without_the_plugin_the_same_request_goes_to_the_agents_own_model(tmp_path, servers):
    # The failing case for the test above.
    main, _ = servers
    assert asked(tmp_path, "custom_build_digest", {}, enabled=False, main=main).returncode == 0
    assert len(main.sent) == 1


def test_without_the_plugin_a_digest_request_does_not_follow_the_extraction_tasks_route(tmp_path, servers):
    # The failing case for the two tests above: no task is registered, so nothing says whose route to follow.
    first, _ = servers
    assert asked(tmp_path, "custom_build_digest", {"custom_build_extraction": first}, enabled=False).returncode != 0
    assert first.sent == []


def test_without_the_plugin_hermes_leaves_those_keys_in_the_text(tmp_path):
    # The failing case for the two tests above.
    redacted = load(tmp_path, enabled=False)["redacted"]
    assert FAKE_SECRET in redacted and FAKE_PUBLISHABLE in redacted


def test_hermes_reads_the_packages_the_plugin_declares():
    from pm.plugin_declarations import read_python_declaration

    declaration = read_python_declaration(PLUGIN)
    assert declaration.installs_packages and list(declaration.install_requirements) == ["psycopg[binary]>=3.2,<4"]


def test_doctor_passes_the_plugin(tmp_path):
    code, output = doctor(tmp_path, PLUGIN)
    assert code == 0, output
    assert "custom_build" in output and "standalone" in output


def test_doctor_fails_a_plugin_whose_register_raises(tmp_path):
    code, output = doctor(tmp_path, break_register(copy_plugin(tmp_path / "custom_build")))
    # doctor's own finding, not a crash for some other reason such as Hermes missing
    assert code != 0 and "Plugin registration failed: broken on purpose" in output, output
