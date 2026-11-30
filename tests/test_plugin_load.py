"""Load custom_build the way an agent host does (ARCHITECTURE.md section 1; CONTRIBUTING.md 8 and 8.2).

Each case copies the plugin into a throwaway Hermes home and runs Hermes v0.23.1's ordinary discovery, or
`hermes plugins doctor --ci`, in a process of its own, because Hermes keeps its plugin registry per process.
Needs Hermes importable from the interpreter that runs the tests. The memory-provider loader is not run
yet: the plugin has no provider. For the same reason nothing here proves `kind: standalone`: Hermes
reads a plugin without that line as standalone unless its code defines a memory provider.
"""

import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PLUGIN = ROOT / "custom_build"
# Shaped like Supabase's documented keys. Fake values, put together at run time so that no key-shaped
# literal sits in the repository for a secret scanner to flag.
FAKE_BODY = "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
FAKE_SECRET = "sb_" + "secret_" + FAKE_BODY
FAKE_PUBLISHABLE = "sb_" + "publishable_" + FAKE_BODY

SCENARIO = r"""
import json, sys
from hermes_cli.plugins import discover_plugins, get_plugin_manager

from agent.redact import redact_sensitive_text

discover_plugins()
entry = next((p for p in get_plugin_manager().list_plugins() if p["name"] == "custom_build"), None)
print(json.dumps({**(entry or {}), "found": entry is not None, "redacted": redact_sensitive_text(" ".join(sys.argv[1:]))}))
"""
DOCTOR = "import sys; from hermes_cli.main import main; sys.argv = ['hermes', *sys.argv[1:]]; main()"


def copy_plugin(to):
    shutil.copytree(PLUGIN, to, ignore=shutil.ignore_patterns("__pycache__"))
    return to


def hermes(tmp_path, home, *args):
    env = {"HERMES_HOME": str(home), "HOME": str(tmp_path), "PATH": "/usr/bin:/bin"}
    return subprocess.run([sys.executable, "-c", *args], capture_output=True, text=True, env=env, cwd=tmp_path,
                          timeout=120, check=False)


def break_register(plugin_dir):
    """Make the copy's register() raise."""
    init = plugin_dir / "__init__.py"
    text = init.read_text(encoding="utf-8")
    assert "def register(ctx) -> None:\n" in text
    init.write_text(text.replace("def register(ctx) -> None:\n",
                                 "def register(ctx) -> None:\n    raise RuntimeError('broken on purpose')\n"),
                    encoding="utf-8")
    return plugin_dir


def load(tmp_path, *, enabled=True, broken=False):
    """Hermes's entry for the plugin after ordinary discovery in a throwaway home."""
    home = tmp_path / "home"
    plugin = copy_plugin(home / "plugins" / "custom_build")
    if broken:
        break_register(plugin)
    names = "\n    - custom_build\n" if enabled else " []\n"
    (home / "config.yaml").write_text(f"plugins:\n  enabled:{names}", encoding="utf-8")
    result = hermes(tmp_path, home, SCENARIO, FAKE_SECRET, FAKE_PUBLISHABLE)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


def ordinary_load_ok(entry):
    """The ordinary load happened, without an error, as the standalone plugin custom_build.

    The `kind` part cannot fail yet: Hermes reads this plugin as standalone with or without the manifest's
    line, until it defines a memory provider (#62).
    """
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


def test_the_ordinary_load_registers_the_supabase_key_patterns(tmp_path):
    # ARCHITECTURE.md section 7: Hermes's redactor has no pattern for these two key formats.
    assert FAKE_BODY not in load(tmp_path)["redacted"]


def test_without_the_plugin_hermes_leaves_those_keys_in_the_text(tmp_path):
    # The failing case for the test above.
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
