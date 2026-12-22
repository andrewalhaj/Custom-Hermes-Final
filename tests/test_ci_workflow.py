"""Prove each guard step in .github/workflows/ci.yml against its failing and passing cases.

Ported from the previous repository. Each test takes a step's `run` script from the
workflow and runs it the way GitHub runs `shell: bash` (`bash --noprofile --norc -eo pipefail`) inside a
throwaway git repository built for the case. A failing case passes only if the step fails with the message
that names its cause, so a step that breaks for some other reason cannot pass a test by accident.
Needs `git`, `ruff`, `gitleaks`, `pyright`, `actionlint`, `zizmor`, `shellcheck` and `python` on PATH, as the
CI job has them.
"""

import hashlib
import json
import pathlib
import re
import shutil
import subprocess

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

NOQA = "no" + "qa"  # kept apart so the noqa ban does not match this file
TYPE_IGNORE = "type: " + "ignore"  # kept apart for the same reason, as is the next
PYRIGHT = "pyright" + ":"
# The repository's own configuration. It ends inside [tool.ruff.lint], so a case can append keys to that table.
CONFIG = (ROOT / "pyproject.toml").read_text()
CODE = "x = 1\n"
FMT = "fm" + "t"  # kept apart so the ban on formatter comments does not match this file
DOCS = "blacken-" + "docs"  # the same, for the Markdown tool's comment


def top(setting):
    """The repository's configuration with one more setting in its top-level ruff table."""
    if "[tool.ruff]\n" in CONFIG:
        return CONFIG.replace("[tool.ruff]\n", f"[tool.ruff]\n{setting}\n", 1)
    return f"[tool.ruff]\n{setting}\n" + CONFIG


def steps():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["tests"]["steps"]


def step_script(name):
    matches = [s for s in steps() if s.get("name") == name]
    assert len(matches) == 1, f"expected one step named {name!r} in {WORKFLOW}"
    assert matches[0].get("shell") == "bash", f"step {name!r} must set shell: bash, so pipefail applies"
    return matches[0]["run"]


def run_in_repo(tmp_path, script, files):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for name, body in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
        subprocess.run(["git", "-C", str(tmp_path), "add", "-f", name], check=True)
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        check=False,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )  # the exit code is the result
    return result.returncode, result.stdout + result.stderr


def check(tmp_path, script, files, expect):
    """expect is None for a case that must pass, or the message a failing case must print."""
    rc, output = run_in_repo(tmp_path, script, files)
    if expect is None:
        assert rc == 0, output
    else:
        assert rc != 0, output
        assert expect in output, output


def test_workflow_runs_on_pull_requests_and_main():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    triggers = workflow[True] if True in workflow else workflow["on"]  # YAML 1.1 reads a bare `on` key as True
    assert triggers["pull_request"]["branches"] == ["main"]
    assert triggers["push"]["branches"] == ["main"]
    assert list(workflow["jobs"]) == ["tests", "review"]  # `tests` is the status check to require (8.2)
    commands = [s.get("run", "") for s in steps()]
    assert "ruff check ." in commands
    assert "python -m pytest -q" in commands
    python = next(s for s in steps() if s.get("uses", "").startswith("actions/setup-python"))
    assert python["with"]["python-version"] == "3.14"


# Postgres 17 with pgvector, which the migrations turn on for the facts' vectors: the version the
# Supabase project has, so that the tests cannot pass on something the store lacks.
POSTGRES_IMAGE = "pgvector/pgvector:0.8.0-pg17@sha256:40b404964359299eefdd5f8518facf1886c562848cf4de13b6eaf91cb70c2b87"


def test_tests_get_a_throwaway_postgres_17_to_apply_the_migrations_to():
    job = yaml.safe_load(WORKFLOW.read_text())["jobs"]["tests"]
    service = job["services"]["postgres"]
    assert service["image"] == POSTGRES_IMAGE
    assert "5432:5432" in service["ports"]
    assert job["env"]["TEST_DATABASE_URL"].startswith("postgresql://postgres:")
    assert job["env"]["TEST_DATABASE_URL"].endswith("@localhost:5432/postgres")


def test_the_dev_tools_are_installed_from_the_pinned_group_before_they_run():
    commands = [s.get("run", "") for s in steps()]
    install = "pip install --group dev"  # ruff, pytest and PyYAML, pinned once in pyproject.toml (8.2)
    assert install in commands
    assert commands.index(install) < commands.index("ruff check .") < commands.index("python -m pytest -q")


# The dependency audit (8.2, #5): the plugin declares a package of its own, so the environment is audited.


def audit_faults(workflow):
    """What is wrong with the audit step of a workflow given as text, and the advisories it ignores.

    The step may only run `pip-audit` over the whole environment, with `--ignore-vuln <id>` for an advisory
    that a comment of the workflow names together with a link to its issue.
    """
    commands = [step.get("run", "") for step in yaml.safe_load(workflow)["jobs"]["tests"]["steps"]]
    audits = [command for command in commands if "pip-audit" in command]
    if len(audits) != 1:
        return [f"{len(audits)} steps run pip-audit"], []
    words = audits[0].split()
    ignored = words[2::2]
    faults = []
    # An option left without its id makes the two lists differ in length, so that case needs no clause of its own.
    if words[0] != "pip-audit" or words[1::2] != ["--ignore-vuln"] * len(ignored):
        faults.append(f"the audit runs as {audits[0]!r}")
    # A comment is a run of lines that each start with "#", so a reason and its link can sit on two lines.
    comments = re.findall(r"(?:^[ \t]*#.*\n)+", workflow, flags=re.MULTILINE)
    for advisory in ignored:
        named = rf"(?<![\w-]){re.escape(advisory)}(?![\w-])"  # the whole id: CVE-1 is not named by CVE-12
        if not any(re.search(named, comment) and re.search(r"/issues/\d+", comment) for comment in comments):
            faults.append(f"no comment ties {advisory} to an issue")
    return faults, ignored


def test_the_environment_the_tests_ran_in_is_audited_after_them():
    commands = [s.get("run", "") for s in steps()]
    (audit,) = [command for command in commands if command.startswith("pip-audit")]
    assert commands.index("python -m pytest -q") < commands.index(audit)


def test_the_audit_ignores_one_advisory_and_a_comment_ties_it_to_its_issue():
    assert audit_faults(WORKFLOW.read_text()) == ([], ["CVE-2026-137940"])


def audited_as(command, comment="# The whole environment."):
    """A workflow whose audit step runs `command`, under `comment`."""
    return f"jobs:\n  tests:\n    steps:\n      - run: python -m pytest -q\n      {comment}\n      - run: {command}\n"


LINK = "# https://github.com/o/r/issues/7"
TIED = f"# CVE-1 is ignored: no release fixes it. {LINK[2:]}"


@pytest.mark.parametrize(
    ("workflow", "fault"),
    [
        (audited_as("pip-audit --ignore-vuln CVE-1"), "no comment ties CVE-1 to an issue"),
        (audited_as("pip-audit --ignore-vuln CVE-1", "# CVE-1 is ignored."), "no comment ties CVE-1 to an issue"),
        (
            audited_as("pip-audit --ignore-vuln CVE-1", "# CVE-1 is ignored.") + f"      {LINK}\n      - run: echo\n",
            "no comment ties CVE-1",
        ),
        (audited_as("pip-audit --ignore-vuln CVE-1 --ignore-vuln CVE-2", TIED), "no comment ties CVE-2 to an issue"),
        (audited_as("pip-audit --ignore-vuln CVE-1 || true", TIED), "the audit runs as"),
        (audited_as("pip-audit --skip-editable", TIED), "the audit runs as"),
        (audited_as("pip-audit --ignore-vuln", TIED), "the audit runs as"),
        (audited_as("python -m pytest -q"), "0 steps run pip-audit"),
        (audited_as("pip-audit") + "      - run: pip-audit\n", "2 steps run pip-audit"),
        (audited_as("./pip-audit --ignore-vuln CVE-1", TIED), "the audit runs as"),
        (audited_as("pip-audit --ignore-vuln CVE-1", TIED.replace("CVE-1", "CVE-12")), "no comment ties CVE-1 to"),
    ],
)
def test_an_audit_step_that_ignores_more_than_it_may_is_refused(workflow, fault):
    faults, _ = audit_faults(workflow)
    assert any(fault in found for found in faults)


def test_an_audit_step_with_an_advisory_tied_to_its_issue_over_two_comment_lines_is_taken():
    two_lines = "# CVE-1 is ignored: no release fixes it.\n      # https://github.com/o/r/issues/7"
    assert audit_faults(audited_as("pip-audit --ignore-vuln CVE-1", two_lines)) == ([], ["CVE-1"])


def test_an_audit_step_that_ignores_nothing_is_taken():
    assert audit_faults(audited_as("pip-audit")) == ([], [])


def test_the_audit_tool_is_pinned_with_the_other_dev_tools():
    import tomllib

    dev = tomllib.loads(CONFIG)["dependency-groups"]["dev"]
    assert [tool for tool in dev if tool.startswith("pip-audit==")] and all("==" in tool for tool in dev)


NOQA_STEP = "no noqa that can silence a protected rule"
NOQA_CASES = [
    ("clean", {"a.py": CODE}, None),
    ("another rule only", {"a.py": f"import os  # {NOQA}: F401\n"}, None),
    ("names BLE001", {"a.py": f"x = 1  # {NOQA}: BLE001\n"}, "git grep exited 0"),
    ("names S110 in another case", {"a.py": f"x = 1  # {NOQA.upper()}: s110\n"}, "git grep exited 0"),
    ("lists E722 after another rule", {"a.py": f"x = 1  # {NOQA}: F401, E722\n"}, "git grep exited 0"),
    ("bare", {"a.py": f"x = 1  # {NOQA}\n"}, "git grep exited 0"),
    ("bare, no space, trailing text", {"a.py": f"x = 1  #{NOQA}  because\n"}, "git grep exited 0"),
    ("file-level ruff", {"a.py": f"# ruff: {NOQA}\nx = 1\n"}, "git grep exited 0"),
    ("file-level flake8", {"a.py": f"# flake8: {NOQA}\nx = 1\n"}, "git grep exited 0"),
    ("names S112", {"a.py": f"x = 1  # {NOQA}: S112\n"}, "git grep exited 0"),
    ("names a G code", {"a.py": f"x = 1  # {NOQA}: G004\n"}, "git grep exited 0"),
    ("names a LOG code, no space", {"a.py": f"x = 1  # {NOQA}:LOG015\n"}, "git grep exited 0"),
    ("names TID251 after another rule", {"a.py": f"x = 1  # {NOQA}: F401,TID251\n"}, "git grep exited 0"),
    ("another rule that only ends like a code", {"a.py": f"x = 1  # {NOQA}: PLC0415, RUF100\n"}, None),
    # The same step refuses a comment that silences pyright, on a line or for a whole file.
    ("a type comment that ignores nothing", {"a.py": "x = []  # type: list[int]\n"}, None),
    ("a type-ignore comment", {"a.py": f"x = 1  # {TYPE_IGNORE}\n"}, "git grep exited 0"),
    (
        "a type-ignore comment naming a rule",
        {"a.py": f"x = 1  #{TYPE_IGNORE.upper()}[assignment]\n"},
        "git grep exited 0",
    ),
    ("a comment that only mentions pyright", {"a.py": "x = 1  # pyright checks this in strict mode\n"}, None),
    ("a pyright ignore comment", {"a.py": f"x = 1  # {PYRIGHT} ignore[reportReturnType]\n"}, "git grep exited 0"),
    ("a file-level pyright mode", {"a.py": f"# {PYRIGHT} basic\nx = 1\n"}, "git grep exited 0"),
    ("a file-level pyright rule switch", {"a.py": f"#{PYRIGHT} reportReturnType=false\nx = 1\n"}, "git grep exited 0"),
]


@pytest.mark.parametrize("label,files,expect", NOQA_CASES, ids=[c[0] for c in NOQA_CASES])
def test_noqa_ban(tmp_path, label, files, expect):
    check(tmp_path, step_script(NOQA_STEP), files, expect)


def test_noqa_ban_fails_when_git_fails(tmp_path):
    script = step_script(NOQA_STEP).replace("git grep -n", "git --not-a-real-option grep -n")
    check(tmp_path, script, {"a.py": CODE}, "git grep exited 129")


# ruff honours more suppression forms than the pattern above knows, so a second step asks ruff itself:
# with every suppression comment ignored, none of the protected rules may fire anywhere.
UNSUPPRESSED_STEP = "no protected rule fires once every suppression comment is ignored"
BROAD = {
    "BLE001": "try:\n    x = 1\nexcept Exception:{line}\n    x = 2\n",
    "S110": "try:\n    x = 1\nexcept Exception:{line}\n    pass{line}\n",
    "E722": "try:\n    x = 1\nexcept:{line}\n    x = 2\n",
    # the rules #16 added (C2, L1); a comment must not silence them either (#19)
    "S112": "for i in ():\n    try:\n        x = 1\n    except Exception:{line}\n        continue{line}\n",
    "G004": 'import logging\n\nlogging.getLogger(__name__).warning(f"{{__name__}}"){line}\n',
    "LOG015": 'import logging\n\nlogging.info("x"){line}\n',
    "TID251": "import contextlib\n\nwith contextlib.suppress(ValueError):{line}\n    x = 1\n",
}
LINE_FORMS = [f"# {NOQA} : {{rule}}", "# ruff: ignore[{rule}]"]
FILE_FORMS = ["# ruff: disable[{rule}]", "# ruff: file-ignore[{rule}]", f"# ruff : {NOQA}", f"# flake8 : {NOQA}"]
UNSUPPRESSED_CASES = [
    ("clean", {"pyproject.toml": CONFIG, "a.py": CODE}, None),
    ("another rule suppressed", {"pyproject.toml": CONFIG, "a.py": f"import os  # {NOQA}: F401\n"}, None),
]
UNSUPPRESSED_CASES += [
    (
        "a nested file",
        {
            "pyproject.toml": CONFIG,
            "a.py": CODE,
            "pkg/sub/b.py": "# ruff: file-ignore[BLE001]\n" + BROAD["BLE001"].format(line=""),
        },
        ": BLE001 ",
    ),
    (
        "ruff cannot read its configuration",
        {"pyproject.toml": "[tool.ruff.lint]\nselect = 1\n", "a.py": CODE},
        "ruff exited 2",
    ),
    # The ban is on the use, not only the import: inside Hermes `logging.config` is already loaded (#17).
    (
        "logging.config used through a plain import",
        {"pyproject.toml": CONFIG, "a.py": "import logging\n\nlogging.config.dictConfig({})\n"},
        ": TID251 ",
    ),
]
for rule, body in BROAD.items():
    UNSUPPRESSED_CASES += [
        (
            f"{rule} under {form}",
            {"pyproject.toml": CONFIG, "a.py": body.format(line="  " + form.format(rule=rule))},
            f": {rule} ",
        )
        for form in LINE_FORMS
    ]
    UNSUPPRESSED_CASES += [
        (
            f"{rule} under {form}",
            {"pyproject.toml": CONFIG, "a.py": form.format(rule=rule) + "\n" + body.format(line="")},
            f": {rule} ",
        )
        for form in FILE_FORMS
    ]


@pytest.mark.parametrize("label,files,expect", UNSUPPRESSED_CASES, ids=[c[0] for c in UNSUPPRESSED_CASES])
def test_no_broad_catch_survives_under_a_suppression_comment(tmp_path, label, files, expect):
    check(tmp_path, step_script(UNSUPPRESSED_STEP), files, expect)


def test_the_unsuppressed_lint_fails_when_ruff_is_missing(tmp_path):
    script = step_script(UNSUPPRESSED_STEP).replace("ruff check", "/nonexistent/ruff check")
    check(tmp_path, script, {"pyproject.toml": CONFIG, "a.py": CODE}, "ruff exited 127")


PROBE_STEP = "the error-handling rules are switched on"
PROBE_CASES = [
    ("configured", {"pyproject.toml": CONFIG}, None),
    ("ignore BLE001", {"pyproject.toml": CONFIG + 'ignore = ["BLE001"]\n'}, "ruff no longer reports BLE001"),
    ("extend-ignore prefix E", {"pyproject.toml": CONFIG + 'extend-ignore = ["E"]\n'}, "ruff no longer reports E722"),
    ("select replaces defaults", {"pyproject.toml": '[tool.ruff.lint]\nselect = ["F"]\n'}, "ruff exited 0"),
    ("top-level ignore E722", {"pyproject.toml": top('ignore = ["E722"]')}, "ruff no longer reports E722"),
    (
        "root ruff.toml ignores S110",
        {"pyproject.toml": CONFIG, "ruff.toml": '[lint]\nextend-select = ["BLE001", "S110"]\nignore = ["S110"]\n'},
        "ruff no longer reports S110",
    ),
    ("ignore S112", {"pyproject.toml": CONFIG + 'ignore = ["S112"]\n'}, "ruff no longer reports S112"),
    ("ignore G004", {"pyproject.toml": CONFIG + 'ignore = ["G004"]\n'}, "ruff no longer reports G004"),
    ("ignore prefix LOG", {"pyproject.toml": CONFIG + 'extend-ignore = ["LOG"]\n'}, "ruff no longer reports LOG002"),
    ("ignore G001", {"pyproject.toml": CONFIG + 'ignore = ["G001"]\n'}, "ruff no longer reports G001"),
    ("ignore G003", {"pyproject.toml": CONFIG + 'ignore = ["G003"]\n'}, "ruff no longer reports G003"),
    ("ignore LOG002", {"pyproject.toml": CONFIG + 'ignore = ["LOG002"]\n'}, "ruff no longer reports LOG002"),
    ("ignore LOG015", {"pyproject.toml": CONFIG + 'ignore = ["LOG015"]\n'}, "ruff no longer reports LOG015"),
    (
        "suppress no longer banned",
        {"pyproject.toml": CONFIG.replace('"contextlib.suppress".msg', '"contextlib.nullcontext".msg')},
        "ruff no longer bans contextlib.suppress",
    ),
    (
        "basicConfig no longer banned",
        {"pyproject.toml": CONFIG.replace('"logging.basicConfig"', '"logging.shutdown"')},
        "ruff no longer bans logging.basicConfig",
    ),
    (
        "logging.config no longer banned",
        {"pyproject.toml": CONFIG.replace('"logging.config"', '"logging.handlers"')},
        "ruff no longer bans logging.config",
    ),
    (
        "QueueListener no longer banned",
        {"pyproject.toml": CONFIG.replace('"logging.handlers.QueueListener"', '"logging.handlers.SocketHandler"')},
        "ruff no longer bans logging.handlers.QueueListener",
    ),
]


@pytest.mark.parametrize("label,files,expect", PROBE_CASES, ids=[c[0] for c in PROBE_CASES])
def test_probe(tmp_path, label, files, expect):
    check(tmp_path, step_script(PROBE_STEP), files, expect)


def test_probe_fails_when_ruff_is_missing(tmp_path):
    script = step_script(PROBE_STEP)
    assert script.count("out=$(ruff check") == 1
    check(
        tmp_path,
        script.replace("out=$(ruff check", "out=$(/nonexistent/ruff check"),
        {"pyproject.toml": CONFIG},
        "ruff exited 127",
    )


COVERAGE_STEP = "ruff lints every tracked Python file"
COVERAGE_CASES = [
    (
        "every file, nested and tests",
        {"pyproject.toml": CONFIG, "a.py": CODE, "pkg/b.py": CODE, "tests/test_c.py": CODE},
        None,
    ),
    (
        "include narrows to src",
        {"pyproject.toml": top('include = ["src/**/*.py"]'), "a.py": CODE, "src/b.py": CODE},
        "does not lint:\na.py",
    ),
    ("default exclude dist", {"pyproject.toml": CONFIG, "dist/y.py": CODE}, "does not lint:\ndist/y.py"),
    (
        "gitignore matches a tracked file",
        {"pyproject.toml": CONFIG, ".gitignore": "ignored.py\n", "a.py": CODE, "ignored.py": CODE},
        "does not lint:\nignored.py",
    ),
    (
        "extend-exclude",
        {"pyproject.toml": top('extend-exclude = ["pkg/"]'), "a.py": CODE, "pkg/b.py": CODE},
        "does not lint:\npkg/b.py",
    ),
]


@pytest.mark.parametrize("label,files,expect", COVERAGE_CASES, ids=[c[0] for c in COVERAGE_CASES])
def test_coverage(tmp_path, label, files, expect):
    check(tmp_path, step_script(COVERAGE_STEP), files, expect)


@pytest.mark.parametrize("tool,old", [("ruff", 'run("ruff",'), ("git", 'run("git",')])
def test_coverage_fails_when_a_tool_is_missing(tmp_path, tool, old):
    script = step_script(COVERAGE_STEP).replace(old, f'run("/nonexistent/{tool}",')
    check(tmp_path, script, {"pyproject.toml": CONFIG, "a.py": CODE}, f"/nonexistent/{tool}")


FORMAT_STEP = "every Python file is formatted"
WIDE = "x = [" + ", ".join(["1111111111"] * 8) + "]\n"  # 100 characters: over ruff's default of 88, under 120
TOO_WIDE = "x = [" + ", ".join(["1111111111"] * 11) + "]\n"  # 136 characters
FORMAT_CASES = [
    (
        "formatted, nested and tests",
        {"pyproject.toml": CONFIG, "a.py": CODE, "pkg/b.py": CODE, "tests/test_c.py": CODE},
        None,
    ),
    ("a line of 100 characters stays", {"pyproject.toml": CONFIG, "a.py": WIDE}, None),
    ("a line over 120 is split", {"pyproject.toml": CONFIG, "a.py": TOO_WIDE}, "--> a.py:"),
    ("no spaces round an operator", {"pyproject.toml": CONFIG, "a.py": "x=1\n"}, "--> a.py:"),
    ("a nested file", {"pyproject.toml": CONFIG, "a.py": CODE, "pkg/b.py": "x=1\n"}, "--> pkg/b.py:"),
    (
        "a test file",
        {"pyproject.toml": CONFIG, "tests/test_c.py": "def f( a ):\n    return a\n"},
        "--> tests/test_c.py:",
    ),
    (
        "a block switched off",
        {"pyproject.toml": CONFIG, "a.py": f"# {FMT}: off\nx  =  1\n# {FMT}: on\n"},
        "a comment switches the formatter off",
    ),
    (
        "a line skipped",
        {"pyproject.toml": CONFIG, "a.py": f"x  =  1  # {FMT}: skip\n"},
        "a comment switches the formatter off",
    ),
    (
        "the other tool's comment",
        {"pyproject.toml": CONFIG, "a.py": "# ya" + "pf: disable\nx  =  1\n"},
        "a comment switches the formatter off",
    ),
    (
        "the word in prose",
        {"pyproject.toml": CONFIG, "a.py": '"""Ruff can skip a line, and a format can be off."""\n'},
        None,
    ),
    (
        "a Python example in a guide",
        {"pyproject.toml": CONFIG, "a.py": CODE, "GUIDE.md": "# Guide\n\n```python\nx=1\n```\n"},
        "--> GUIDE.md:",
    ),
    (
        "a formatted example in a guide",
        {"pyproject.toml": CONFIG, "GUIDE.md": "# Guide\n\n```python\nx = 1\n```\n"},
        None,
    ),
    (
        "a block switched off in a guide's example",
        {"pyproject.toml": CONFIG, "GUIDE.md": f"# Guide\n\n```python\n# {FMT}: off\nx  =  1\n# {FMT}: on\n```\n"},
        "a comment switches the formatter off",
    ),
    (
        "a line skipped in a guide's example",
        {"pyproject.toml": CONFIG, "GUIDE.md": f"# Guide\n\n```python\nx  =  1  # {FMT}: skip\n```\n"},
        "a comment switches the formatter off",
    ),
    (
        "a guide that names the comments in its prose",
        {"pyproject.toml": CONFIG, "GUIDE.md": f"# Guide\n\nDo not write `{FMT}: off` or `{FMT}: skip`.\n"},
        None,
    ),
    (
        "an example switched off by the guide's own comment",
        {
            "pyproject.toml": CONFIG,
            "GUIDE.md": f"# Guide\n\n<!-- {FMT}:off -->\n```python\nx  =  1\n```\n<!-- {FMT}:on -->\n",
        },
        "a comment switches the formatter off",
    ),
    (
        "the same with a space",
        {
            "pyproject.toml": CONFIG,
            "GUIDE.md": f"# Guide\n\n<!-- {FMT}: off -->\n```python\nx  =  1\n```\n<!-- {FMT}: on -->\n",
        },
        "a comment switches the formatter off",
    ),
    (
        "the other tool's comment in a guide",
        {
            "pyproject.toml": CONFIG,
            "GUIDE.md": f"# Guide\n\n<!-- {DOCS}:off -->\n```python\nx  =  1\n```\n<!-- {DOCS}:on -->\n",
        },
        "a comment switches the formatter off",
    ),
]


@pytest.mark.parametrize("label,files,expect", FORMAT_CASES, ids=[c[0] for c in FORMAT_CASES])
def test_format(tmp_path, label, files, expect):
    check(tmp_path, step_script(FORMAT_STEP), files, expect)


@pytest.mark.parametrize(
    "old,expect",
    [("ruff format", "format check: the formatter exited 127"), ("git grep", "format check: git exited 127")],
)
def test_format_fails_when_a_tool_is_missing(tmp_path, old, expect):
    # "Nothing to reformat" and "the tool did not run" must not look alike, and each names the tool that failed.
    script = step_script(FORMAT_STEP).replace(old, f"/nonexistent/{old}")
    code, output = run_in_repo(tmp_path, script, {"pyproject.toml": CONFIG, "a.py": CODE})
    assert code != 0 and expect in output and "a comment switches the formatter off" not in output, output


def test_the_format_check_runs_after_the_dev_tools_and_before_the_tests():
    commands = [s.get("run", "") for s in steps()]
    script = step_script(FORMAT_STEP)
    assert commands.index("pip install --group dev") < commands.index(script) < commands.index("python -m pytest -q")


def test_this_repository_is_formatted_at_120_columns():
    import tomllib

    assert tomllib.loads(CONFIG)["tool"]["ruff"]["line-length"] == 120
    result = subprocess.run(
        ["ruff", "format", "--check", "--no-cache", "."], cwd=ROOT, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr


CONFIG_STEP = "ruff configuration lives in the root pyproject.toml and narrows nothing"
OUTSIDE = "ruff configuration outside the root pyproject.toml: "
CONFIG_CASES = [
    ("root pyproject only", {"pyproject.toml": CONFIG, "a.py": CODE}, None),
    (
        "per-file ignore for another rule",
        {"pyproject.toml": CONFIG + '[tool.ruff.lint.per-file-ignores]\n"tests/*" = ["F401"]\n'},
        None,
    ),
    (
        "nested ruff.toml",
        {"pyproject.toml": CONFIG, "pkg/ruff.toml": '[lint]\nignore = ["BLE001"]\n'},
        OUTSIDE + "pkg/ruff.toml",
    ),
    (
        "nested .ruff.toml",
        {"pyproject.toml": CONFIG, "pkg/.ruff.toml": '[lint]\nignore = ["BLE001"]\n'},
        OUTSIDE + "pkg/.ruff.toml",
    ),
    (
        "nested pyproject.toml",
        {"pyproject.toml": CONFIG, "pkg/pyproject.toml": '[tool.ruff.lint]\nignore = ["E722"]\n'},
        OUTSIDE + "pkg/pyproject.toml",
    ),
    ("root ruff.toml", {"pyproject.toml": CONFIG, "ruff.toml": "line-length = 100\n"}, OUTSIDE + "ruff.toml"),
    ("tool.ruff extend-exclude", {"pyproject.toml": top('extend-exclude = ["pkg/"]')}, "extend-exclude: pkg/"),
    ("tool.ruff.lint exclude", {"pyproject.toml": CONFIG + 'exclude = ["x.py"]\n'}, "exclude: x.py"),
    (
        "per-file ignore S110",
        {"pyproject.toml": CONFIG + '[tool.ruff.lint.per-file-ignores]\n"tests/*" = ["S110"]\n'},
        "per-file-ignores: tests/*: S110",
    ),
    (
        "per-file ignore ALL",
        {"pyproject.toml": CONFIG + '[tool.ruff.lint.per-file-ignores]\n"tests/*" = ["ALL"]\n'},
        "per-file-ignores: tests/*: ALL",
    ),
    (
        "extend-per-file ignore prefix E",
        {"pyproject.toml": CONFIG + '[tool.ruff.lint.extend-per-file-ignores]\n"x.py" = ["E"]\n'},
        "extend-per-file-ignores: x.py: E",
    ),
    ("no pyproject.toml", {"a.py": CODE}, "no pyproject.toml at the repository root"),
    (
        "ignore a LOG code the probe does not test",
        {"pyproject.toml": CONFIG + 'ignore = ["LOG001"]\n'},
        "ignore: LOG001",
    ),
    (
        "extend-ignore a G code the probe does not test",
        {"pyproject.toml": CONFIG + 'extend-ignore = ["G010"]\n'},
        "extend-ignore: G010",
    ),
    ("ignore another rule", {"pyproject.toml": CONFIG + 'ignore = ["F401"]\n'}, None),
    ("extend loads another settings file", {"pyproject.toml": top('extend = "base.toml"')}, "extend: base.toml"),
    ("select narrows the rules", {"pyproject.toml": CONFIG + 'select = ["E", "G004"]\n'}, "select: E"),
    ("top-level select", {"pyproject.toml": top('select = ["G004"]')}, "select: G004"),
    ("include leaves Markdown out", {"pyproject.toml": top('include = ["*.py"]')}, "include: *.py"),
    ("extend-include adds a file type", {"pyproject.toml": top('extend-include = ["*.pyw"]')}, None),
    (
        "the formatter excludes a folder",
        {"pyproject.toml": '[tool.ruff.format]\nexclude = ["pkg/"]\n' + CONFIG},
        "exclude: pkg/",
    ),
    (
        "per-file ignore G",
        {"pyproject.toml": CONFIG + '[tool.ruff.lint.per-file-ignores]\n"pkg/*" = ["G"]\n'},
        "per-file-ignores: pkg/*: G",
    ),
    (
        "per-file ignore LOG015",
        {"pyproject.toml": CONFIG + '[tool.ruff.lint.per-file-ignores]\n"pkg/*" = ["LOG015"]\n'},
        "per-file-ignores: pkg/*: LOG015",
    ),
    (
        "per-file ignore TID251 and S112",
        {"pyproject.toml": CONFIG + '[tool.ruff.lint.per-file-ignores]\n"pkg/*" = ["TID251", "S112"]\n'},
        "per-file-ignores: pkg/*: TID251",
    ),
]


@pytest.mark.parametrize("label,files,expect", CONFIG_CASES, ids=[c[0] for c in CONFIG_CASES])
def test_config_location(tmp_path, label, files, expect):
    check(tmp_path, step_script(CONFIG_STEP), files, expect)


# BLE001 skips a broad handler that re-raises or logs the exception; C2 bans those too outside the two wrappers
# (CONTRIBUTING.md 5.4). L1 bans adding log handlers, which no ruff rule sees.
HANDLER_STEP = "no broad handler outside the two wrappers, and no added log handlers"
BROAD_FORMS = {
    "re-raises": "def f():\n    try:\n        x = 1\n    except Exception:\n        raise\n",
    "logs the exception": "def f(log):\n    try:\n        x = 1\n    except BaseException:\n        log.exception('x')\n",
    "bare": "def f():\n    try:\n        x = 1\n    except:\n        raise\n",
    "in a tuple": "def f():\n    try:\n        x = 1\n    except (ValueError, Exception):\n        raise\n",
    "except star": "def f():\n    try:\n        x = 1\n    except* Exception:\n        raise\n",
    "by module path": "import builtins\ndef f():\n    try:\n        x = 1\n    except builtins.Exception:\n        raise\n",
    "at module level": "try:\n    x = 1\nexcept Exception:\n    raise\n",
}
HANDLER_CASES = [
    ("clean", {"a.py": CODE}, None),
    ("a named exception", {"a.py": "def f():\n    try:\n        x = 1\n    except ValueError:\n        raise\n"}, None),
    (
        "a name that only contains Exception",
        {"a.py": "def f():\n    try:\n        x = 1\n    except ExceptionGroup:\n        raise\n"},
        None,
    ),
]
HANDLER_CASES += [
    (f"broad, {label}", {"pkg/a.py": body}, "broad handler outside the wrappers: pkg/a.py:")
    for label, body in BROAD_FORMS.items()
]
HANDLER_CASES += [
    (
        "addHandler",
        {"a.py": "import logging\nlogging.getLogger(__name__).addHandler(logging.NullHandler())\n"},
        "log handler added: a.py:2",
    ),
    ("not Python", {"a.py": "def f(:\n"}, "SyntaxError"),
    # A handler put straight into a logger's list, without addHandler (#17).
    (
        "handlers.append",
        {"a.py": "import logging\nlogging.root.handlers.append(logging.NullHandler())\n"},
        "a `.handlers` list changed: a.py:2",
    ),
    (
        "handlers.extend",
        {"a.py": "def f(log, h):\n    log.handlers.extend([h])\n"},
        "a `.handlers` list changed: a.py:2",
    ),
    (
        "handlers.insert",
        {"a.py": "def f(log, h):\n    log.handlers.insert(0, h)\n"},
        "a `.handlers` list changed: a.py:2",
    ),
    ("handlers assigned", {"a.py": "def f(log, h):\n    log.handlers = [h]\n"}, "a `.handlers` list changed: a.py:2"),
    (
        "handlers added to in place",
        {"a.py": "def f(log, h):\n    log.handlers += [h]\n"},
        "a `.handlers` list changed: a.py:2",
    ),
    (
        "handlers assigned with an annotation",
        {"a.py": "def f(log, h):\n    log.handlers: list = [h]\n"},
        "a `.handlers` list changed: a.py:2",
    ),
    # Rarer ways to install a handler (#40).
    (
        "the last-resort handler replaced",
        {"a.py": "import logging\nlogging.lastResort = logging.NullHandler()\n"},
        "`lastResort` assigned: a.py:2",
    ),
    (
        "logging.config imported by name",
        {"a.py": "import importlib\nimportlib.import_module('logging.config').dictConfig({})\n"},
        "logging.config imported by name: a.py:2",
    ),
    (
        "logging.config imported by __import__",
        {"a.py": "__import__('logging.config')\n"},
        "logging.config imported by name: a.py:1",
    ),
    ("another module imported by name", {"a.py": "import importlib\nimportlib.import_module('json')\n"}, None),
    (
        "a module name not known until run time",
        {"a.py": "import importlib\ndef f(n):\n    return importlib.import_module(n)\n"},
        None,
    ),
    # Each refusal names its own cause, and the list one says what to do when the list is not a logger's (#39).
    (
        "a registry of its own called handlers",
        {"a.py": "class Bus:\n    def __init__(self):\n        self.handlers = {}\n"},
        "a `.handlers` list changed: a.py:3 (L1: no log handler is added by hand; rename the attribute if it is not a logger's)",
    ),
    (
        "the last-resort handler switched off",
        {"a.py": "import logging\nlogging.lastResort = None\n"},
        "`lastResort` assigned: a.py:2",
    ),
    ("the last-resort handler only read", {"a.py": "import logging\nx = logging.lastResort\n"}, None),
    ("handlers only read", {"a.py": "def f(log):\n    return len(log.handlers), list(log.handlers)\n"}, None),
    ("another list appended to", {"a.py": "def f(items, x):\n    items.append(x)\n    items.rows.append(x)\n"}, None),
    (
        "a file name with a space",
        {"my mod.py": BROAD_FORMS["re-raises"]},
        "broad handler outside the wrappers: my mod.py:4 in f",
    ),
]


# A broad handler written through another name is still broad (#18). The check follows assignments and
# imports anywhere in the file, whatever their scope, so it errs toward refusing.
HANDLER = "def f():\n    try:\n        x = 1\n    except {name}:\n        raise\n"
ALIAS_FORMS = {
    "an assignment": "E = Exception\n" + HANDLER.format(name="E"),
    "a chain of assignments": "A = BaseException\nB = A\n" + HANDLER.format(name="B"),
    "a chain written backwards": "def g():\n    return B\nB = A\nA = Exception\n" + HANDLER.format(name="B"),
    "a tuple held in a name": "ERRORS = (ValueError, Exception)\n" + HANDLER.format(name="ERRORS"),
    "an alias inside a tuple": "E = Exception\n" + HANDLER.format(name="(ValueError, E)"),
    "an annotated assignment": "E: type = Exception\n" + HANDLER.format(name="E"),
    "an import under another name": "from builtins import Exception as E\n" + HANDLER.format(name="E"),
    "an assignment inside the function": "def f():\n    E = Exception\n    try:\n        x = 1\n    except E:\n        raise\n",
    "a walrus": "if (E := Exception):\n    pass\n" + HANDLER.format(name="E"),
    "a chain through an import": "E = Exception\nfrom m import E as F\n"
    + HANDLER.format(name="F"),  # by name: m.E need not be this E (#37)
}
HANDLER_CASES += [
    (f"alias, {label}", {"pkg/a.py": body}, "broad handler outside the wrappers: pkg/a.py:")
    for label, body in ALIAS_FORMS.items()
]
HANDLER_CASES += [
    ("a name for a named exception", {"a.py": "E = ValueError\n" + HANDLER.format(name="E")}, None),
    (
        "a name for a tuple of named exceptions",
        {"a.py": "E = (ValueError, KeyError)\n" + HANDLER.format(name="E")},
        None,
    ),
    ("a subclass of Exception", {"a.py": "class Mine(Exception):\n    pass\n" + HANDLER.format(name="Mine")}, None),
    ("an alias never used in a handler", {"a.py": "E = Exception\nraise E('x')\n"}, None),
    ("an annotation with no value", {"a.py": "E: type\n" + HANDLER.format(name="E")}, None),
    # A target that is not a plain name must not crash the check (#37). The handler here is narrow, so this
    # does not show whether such a target is followed; it is not (CONTRIBUTING.md 5.4).
    (
        "an attribute given Exception",
        {"a.py": "class C:\n    def m(self):\n        self.E = Exception\n" + HANDLER.format(name="ValueError")},
        None,
    ),
    (
        "a plain import, then a handler that is not a name",
        {"a.py": "from builtins import Exception\nERRS = (ValueError,)\n" + HANDLER.format(name="ERRS[0]")},
        None,
    ),
]


@pytest.mark.parametrize(
    "source", ["import logging\nlogging.lastResort = None\n", "def f(log, h):\n    log.handlers = [h]\n"]
)
def test_a_refusal_that_is_not_an_added_handler_does_not_say_one_was_added(tmp_path, source):
    code, output = run_in_repo(tmp_path, step_script(HANDLER_STEP), {"a.py": source})  # the wrong cause #39 reported
    assert code != 0 and "log handler added" not in output


@pytest.mark.parametrize("label,files,expect", HANDLER_CASES, ids=[c[0] for c in HANDLER_CASES])
def test_handler_check(tmp_path, label, files, expect):
    check(tmp_path, step_script(HANDLER_STEP), files, expect)


FAILURE_MODULE = "custom_build/failures.py"
BOUNDARY = f"{FAILURE_MODULE}:boundary.contain"  # the function that holds the boundary wrapper's handler
JOB = f"{FAILURE_MODULE}:job"  # the job wrapper is one function, which holds its own handler


def test_the_allow_list_admits_only_the_two_wrappers_by_their_qualified_names(tmp_path):
    # The boundary wrapper wraps each function Hermes calls (ARCHITECTURE.md section 2), so it is a decorator
    # with the handler in an inner function; a method of the same name in a class is not the wrapper.
    script = step_script(HANDLER_STEP)
    assert f'ALLOWED = {{"{BOUNDARY}", "{JOB}"}}' in script
    decorator = (
        "def boundary(fn):\n    def contain(*a):\n        try:\n            return fn(*a)\n"
        "        except BaseException:\n            raise\n    return contain\n"
    )
    job = "def job(run):\n    try:\n        run()\n    except Exception:\n        return 1\n    return 0\n"
    check(tmp_path, script, {FAILURE_MODULE: decorator + job}, None)
    method = "class Other:\n    def boundary(self):\n        try:\n            x = 1\n        except Exception:\n            raise\n"
    check(
        tmp_path / "method",
        script,
        {FAILURE_MODULE: decorator + method},
        f"broad handler outside the wrappers: {FAILURE_MODULE}:12 in Other.boundary",
    )
    nested = (
        "def outer():\n    def job():\n        try:\n            x = 1\n        except Exception:\n            raise\n"
    )
    check(
        tmp_path / "nested",
        script,
        {FAILURE_MODULE: decorator + nested},  # a function of the job wrapper's name inside another is not it
        f"broad handler outside the wrappers: {FAILURE_MODULE}:12 in outer.job",
    )
    check(
        tmp_path / "elsewhere",
        script,
        {"custom_build/other.py": decorator + job},  # the same names in another file are not them
        "broad handler outside the wrappers: custom_build/other.py:5 in boundary.contain",
    )


def refused_handlers(tmp_path, script, module):
    """The step's exit code and its refusals of a broad handler, for a repository holding the failure module."""
    code, output = run_in_repo(tmp_path, script, {FAILURE_MODULE: module})
    return code, [line for line in output.splitlines() if line.startswith("broad handler outside the wrappers: ")]


def test_the_failure_module_passes_with_its_wrapper_and_no_other_broad_handler(tmp_path):
    script = step_script(HANDLER_STEP)
    module = (ROOT / FAILURE_MODULE).read_text(encoding="utf-8")
    assert refused_handlers(tmp_path / "as it is", script, module) == (0, [])
    # The failing cases. Without its entry each wrapper is refused, and alone: so the module has their
    # handlers to admit and no other, and each entry is what admits its own. The job wrapper has two: one
    # around the job, and one around the recording of its crash.
    for entry, name, handlers in ((BOUNDARY, "boundary.contain", 1), (JOB, "job", 2)):
        code, refused = refused_handlers(tmp_path / name, script.replace(f'"{entry}"', '"-"'), module)
        assert code != 0 and len(refused) == handlers, refused
        assert all(line.endswith(f" in {name}") for line in refused), refused
    # And a third broad handler in the same file is refused beside the wrappers.
    other = "\n\ndef other():\n    try:\n        x = 1\n    except Exception:\n        raise\n"
    code, refused = refused_handlers(tmp_path / "beside", script, module + other)
    assert code != 0 and len(refused) == 1 and refused[0].endswith(" in other"), refused


def test_the_handler_check_fails_when_git_is_missing(tmp_path):
    script = step_script(HANDLER_STEP).replace('["git", "ls-files"', '["/nonexistent/git", "ls-files"')
    check(tmp_path, script, {"a.py": CODE}, "/nonexistent/git")


def test_config_location_fails_when_git_is_missing(tmp_path):
    script = step_script(CONFIG_STEP).replace('["git", "ls-files"', '["/nonexistent/git", "ls-files"')
    check(tmp_path, script, {"pyproject.toml": CONFIG}, "/nonexistent/git")


# The type check: pyright in strict mode over custom_build, with the repository's own configuration.

TYPE_STEP = "custom_build type-checks under pyright strict"
TYPE_CASES = [
    ("annotated", "def f(x: int) -> str:\n    return str(x)\n", None),
    ("a type error", "def f(x: int) -> str:\n    return x\n", "reportReturnType"),
    # Basic mode accepts this one, so it is the case that proves strict mode is what runs.
    ("no annotations", "def f(x):\n    return x\n", "reportMissingParameterType"),
]


@pytest.mark.parametrize("label,source,expect", TYPE_CASES, ids=[c[0] for c in TYPE_CASES])
def test_type_check(tmp_path, label, source, expect):
    check(tmp_path, step_script(TYPE_STEP), {"pyproject.toml": CONFIG, "custom_build/a.py": source}, expect)


def test_the_type_check_fails_when_pyright_is_missing(tmp_path):
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step_script(TYPE_STEP)],
        check=False,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},  # the system's own tools only: no pyright
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "type check: pyright is not installed" in result.stdout


def test_the_type_check_runs_after_the_lint_and_before_the_tests():
    order = [s.get("name") or s.get("run", "") for s in steps()]
    assert order.index("ruff check .") < order.index(TYPE_STEP) < order.index("python -m pytest -q")


def test_pyright_is_pinned_and_strict_over_custom_build_with_nothing_excluded():
    import tomllib

    config = tomllib.loads(CONFIG)
    assert [tool for tool in config["dependency-groups"]["dev"] if tool.startswith("pyright==")]
    pyright = config["tool"]["pyright"]
    assert pyright["typeCheckingMode"] == "strict" and pyright["include"] == ["custom_build"]
    assert "exclude" not in pyright


# The secret scan (CONTRIBUTING.md section 8, W13): gitleaks in CI over the whole history, and as a
# pre-commit hook over what is staged.

GITLEAKS_VERSION = "8.30.1"
HOOK = WORKFLOW.parent.parent.parent / ".githooks" / "pre-commit"
SCAN_STEP = "no secret in the repository's history"
TOKEN_FILE = "leaky.py"  # the redacted findings must name it


def fake_token():
    # A GitHub token's shape, put together at run time so no key-shaped literal sits in the repository.
    return "gh" + "p_" + "R8vXq2LmT5wZ9kPa3Nc7Jd1Hf6Gs4Bt0Yu2E"


def git(repo, *args):
    subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
        check=True,
        capture_output=True,
    )


def committed_repo(tmp_path, files):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for name, body in files.items():
        (tmp_path / name).write_text(body)
        git(tmp_path, "add", "-f", name)
    git(tmp_path, "commit", "-q", "-m", "x")


def merge_brings_in_a_token(tmp_path):
    # The merge commit adds a file neither parent has; plain `git log -p` shows merges without a diff.
    subprocess.run(["git", "init", "-q", "-b", "main", str(tmp_path)], check=True)
    for branch, name in (("main", "a.py"), ("side", "b.py"), ("main", "c.py")):
        if branch == "side":
            git(tmp_path, "switch", "-q", "-c", "side")
        elif name == "c.py":
            git(tmp_path, "switch", "-q", "main")
        (tmp_path / name).write_text(CODE)
        git(tmp_path, "add", name)
        git(tmp_path, "commit", "-q", "-m", name)
    git(tmp_path, "merge", "-q", "--no-commit", "--no-ff", "side")
    (tmp_path / TOKEN_FILE).write_text(f'token = "{fake_token()}"\n')
    git(tmp_path, "add", TOKEN_FILE)
    git(tmp_path, "commit", "-q", "-m", "merge")


def run_scan(cwd, path=None):
    env = None if path is None else {"PATH": path, "HOME": str(cwd)}
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step_script(SCAN_STEP)],
        check=False,
        cwd=cwd,
        capture_output=True,
        text=True,
        env=env,
    )
    return result.returncode, result.stdout + result.stderr


def test_the_scan_passes_a_clean_history(tmp_path):
    committed_repo(tmp_path, {"a.py": CODE})
    code, output = run_scan(tmp_path)
    assert code == 0, output


def test_the_scan_refuses_a_committed_token_and_names_its_file_redacted(tmp_path):
    committed_repo(tmp_path, {TOKEN_FILE: f'token = "{fake_token()}"\n'})
    code, output = run_scan(tmp_path)
    assert code != 0 and "gitleaks found a secret" in output, output
    assert TOKEN_FILE in output and fake_token() not in output


def test_the_scan_refuses_a_token_a_merge_commit_brings_in(tmp_path):
    merge_brings_in_a_token(tmp_path)
    code, output = run_scan(tmp_path)
    assert code != 0 and TOKEN_FILE in output, output
    assert fake_token() not in output


def test_the_scan_fails_when_git_cannot_read_the_history(tmp_path):
    # gitleaks itself exits 0 when git fails; that is no scan, not a clean history.
    code, output = run_scan(tmp_path)  # not a repository
    assert code != 0 and "reported an error" in output, output


def test_the_scan_fails_when_gitleaks_is_missing(tmp_path):
    committed_repo(tmp_path, {"a.py": CODE})
    code, output = run_scan(tmp_path, path="/usr/bin:/bin")
    assert code != 0 and "gitleaks is not installed" in output, output


def test_ci_installs_a_pinned_gitleaks_checked_against_its_checksum_before_the_tests():
    install = step_script(f"install gitleaks {GITLEAKS_VERSION}, checked against its published checksum")
    assert f"v{GITLEAKS_VERSION}/gitleaks_{GITLEAKS_VERSION}_linux_x64.tar.gz" in install
    assert "sha256sum -c" in install
    checkout = next(s for s in steps() if s.get("uses", "").startswith("actions/checkout"))
    assert checkout.get("with", {}).get("fetch-depth") == 0  # the scan reads the whole history
    commands = [s.get("run", "") for s in steps()]
    assert commands.index(install) < commands.index(step_script(SCAN_STEP)) < commands.index("python -m pytest -q")


def run_hook(cwd, path, files=None):
    if files is not None:
        subprocess.run(["git", "init", "-q", str(cwd)], check=True)
        for name, body in files.items():
            (cwd / name).write_text(body)
            git(cwd, "add", "-f", name)
    result = subprocess.run(
        [str(HOOK)], check=False, cwd=cwd, capture_output=True, text=True, env={"PATH": path, "HOME": str(cwd)}
    )
    return result.returncode, result.stdout + result.stderr


def tools_path(tmp_path, *tools):
    """A PATH with only the named tools beside the system's own, so a case can leave one out."""
    bin_dir = tmp_path.parent / f"{tmp_path.name}-bin"
    bin_dir.mkdir(exist_ok=True)
    for tool in tools:
        found = shutil.which(tool)
        assert found, (
            f"{tool} is not on PATH; the suite needs it there, as the CI job has it (CONTRIBUTING.md 4.4 and 8.2)"
        )
        if not (bin_dir / tool).exists():  # a test that runs the hook twice asks for the same tools twice
            (bin_dir / tool).symlink_to(found)
    return f"{bin_dir}:/usr/bin:/bin"


def hook_path(tmp_path):
    return tools_path(tmp_path, "gitleaks", "ruff")


def test_the_hook_refuses_a_staged_token_and_names_its_file_redacted(tmp_path):
    code, output = run_hook(tmp_path, hook_path(tmp_path), {TOKEN_FILE: f'token = "{fake_token()}"\n'})
    assert code != 0 and "gitleaks found a secret" in output, output
    assert TOKEN_FILE in output and fake_token() not in output


def test_the_hook_passes_a_clean_commit(tmp_path):
    code, output = run_hook(tmp_path, hook_path(tmp_path), {"a.py": CODE})
    assert code == 0, output


def test_the_hook_refuses_when_gitleaks_is_missing(tmp_path):
    code, output = run_hook(tmp_path, "/usr/bin:/bin", {"a.py": CODE})
    assert code != 0 and "gitleaks is not installed" in output, output


def test_the_hook_refuses_a_file_the_formatter_would_change_and_names_it(tmp_path):
    code, output = run_hook(tmp_path, hook_path(tmp_path), {"a.py": CODE, "b.py": "x=1\n"})
    assert code != 0 and "not formatted: b.py" in output and "nothing was committed" in output, output


def test_the_hook_refuses_an_unformatted_example_in_a_guide(tmp_path):
    code, output = run_hook(tmp_path, hook_path(tmp_path), {"GUIDE.md": "# Guide\n\n```python\nx=1\n```\n"})
    assert code != 0 and "not formatted: GUIDE.md" in output, output


def test_the_hook_judges_what_is_staged_not_what_is_on_disk(tmp_path):
    # Staged unformatted, then fixed on disk and not added again: the commit would carry the unformatted text.
    run_hook(tmp_path, hook_path(tmp_path), {"a.py": "x=1\n"})
    (tmp_path / "a.py").write_text(CODE)
    code, output = run_hook(tmp_path, hook_path(tmp_path))
    assert code != 0 and "not formatted: a.py" in output and "nothing was committed" in output, output


def test_the_hook_leaves_a_file_that_is_not_staged_alone(tmp_path):
    # A scratch file, or an edit not added yet, is not part of the commit.
    run_hook(tmp_path, hook_path(tmp_path), {"a.py": CODE})
    (tmp_path / "scratch.py").write_text("x=1\n")
    (tmp_path / "a.py").write_text("x=1\n")
    code, output = run_hook(tmp_path, hook_path(tmp_path))
    assert code == 0, output


def test_the_hook_refuses_a_staged_file_ruff_cannot_read(tmp_path):
    # A formatter that could not read the file has not checked it.
    code, output = run_hook(tmp_path, hook_path(tmp_path), {"a.py": "def f(:\n"})
    assert code != 0 and "ruff format exited 2 on the staged a.py" in output, output
    assert "a.py:1:" in output, output  # ruff's own error, with the line it stopped at


def failing_git(path, when):
    """Put a git first on `path` that exits 3 when its arguments hold `when`, and is the real git otherwise."""
    real = shutil.which("git")
    stub = pathlib.Path(path.split(":")[0]) / "git"
    stub.write_text(f'#!/bin/sh\ncase " $* " in *"{when}"*) exit 3 ;; esac\nexec {real} "$@"\n')
    stub.chmod(0o755)


def test_the_hook_refuses_when_git_cannot_list_what_is_staged(tmp_path):
    # gitleaks has passed by then, so this is the formatting half's own refusal.
    path = hook_path(tmp_path)
    failing_git(path, " --name-only ")
    code, output = run_hook(tmp_path, path, {"a.py": CODE})
    assert code != 0 and "git could not list what is staged" in output, output


def test_the_hook_refuses_when_git_cannot_read_a_staged_file(tmp_path):
    # Without the file's staged text the formatter would be shown nothing, and nothing is always formatted.
    path = hook_path(tmp_path)
    failing_git(path, " show :")
    code, output = run_hook(tmp_path, path, {"a.py": CODE})
    assert code != 0 and "git could not read the staged a.py" in output, output


def test_the_hook_reads_a_staged_file_whose_name_is_not_ascii(tmp_path):
    # git prints such a name quoted and escaped unless it is told not to, and the quoted name is no path.
    code, output = run_hook(tmp_path, hook_path(tmp_path), {"caf\u00e9.py": CODE})
    assert code == 0, output
    code, output = run_hook(tmp_path, hook_path(tmp_path), {"na\u00efve.py": "x=1\n"})
    assert code != 0 and "not formatted: na\u00efve.py" in output, output


def test_the_hook_refuses_when_ruff_is_missing(tmp_path):
    # Without the formatter nothing was checked, which must not look like a clean commit.
    code, output = run_hook(tmp_path, tools_path(tmp_path, "gitleaks"), {"a.py": CODE})
    assert code != 0 and "ruff is not installed" in output, output


def test_the_hook_reports_a_secret_before_it_looks_at_formatting(tmp_path):
    files = {TOKEN_FILE: f'token = "{fake_token()}"\n', "b.py": "x=1\n"}
    code, output = run_hook(tmp_path, hook_path(tmp_path), files)
    assert code != 0 and "gitleaks found a secret" in output and "not formatted" not in output, output


def test_the_hook_refuses_when_git_cannot_read_what_is_staged(tmp_path):
    code, output = run_hook(tmp_path, hook_path(tmp_path))  # not a repository
    assert code != 0 and "reported an error" in output, output


# The independent review in CI (CONTRIBUTING.md W6, issue #32): scripts/review.py on the pull request's branch,
# on the Claude subscription. It is not a required check.

REVIEW_TOKEN = "CLAUDE_CODE_OAUTH_TOKEN"
ISSUE_STEP = "find the issue this pull request closes"


def review_job():
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["review"]


def review_step(name):
    matches = [s for s in review_job()["steps"] if s.get("name") == name]
    assert len(matches) == 1, f"expected one review step named {name!r}"
    assert matches[0].get("shell") == "bash"
    return matches[0]


def test_the_review_runs_only_where_the_secret_can_be_read():
    condition = review_job()["if"]
    assert "github.event_name == 'pull_request'" in condition
    assert "github.event.pull_request.head.repo.full_name == github.repository" in condition  # not a fork
    # Who opened it, not who triggered this run: a maintainer's push to Dependabot's branch must not start it.
    assert "github.event.pull_request.user.login != 'dependabot[bot]'" in condition
    assert " || " not in condition  # every condition must hold


def holds(condition, event):
    """Evaluate the job's `if:`: clauses of `a == b` or `a != b` joined by `&&`, against a sample event.

    This is this file's reading of the expression, not GitHub's evaluator: GitHub compares strings without
    regard to case, for one. It catches a dropped, flipped or re-joined clause, which a text match does not.
    """

    def value(term):
        return term.strip("'") if term.startswith("'") else event[term]

    results = []
    for clause in condition.split("&&"):
        left, operator, right = re.fullmatch(r"\s*(\S+)\s*(==|!=)\s*(\S+)\s*", clause).groups()
        results.append((value(left) == value(right)) == (operator == "=="))
    return all(results)


OURS = {
    "github.event_name": "pull_request",
    "github.repository": "o/r",
    "github.event.pull_request.head.repo.full_name": "o/r",
    "github.event.pull_request.user.login": "a-person",
}


@pytest.mark.parametrize(
    "label,change,runs",
    [
        ("a branch of this repository", {}, True),
        ("a fork", {"github.event.pull_request.head.repo.full_name": "someone/r"}, False),
        ("opened by Dependabot", {"github.event.pull_request.user.login": "dependabot[bot]"}, False),
        ("a push to main", {"github.event_name": "push"}, False),
    ],
)
def test_the_review_condition_is_evaluated_against_sample_events(label, change, runs):
    assert holds(review_job()["if"], {**OURS, **change}) is runs


def test_the_review_job_can_only_read():
    assert review_job()["permissions"] == {"contents": "read", "issues": "read", "pull-requests": "read"}


def test_the_token_reaches_only_the_step_that_runs_the_review():
    assert WORKFLOW.read_text().count(REVIEW_TOKEN) == 2  # the name and the secret, on one line
    step = review_step("review the branch")
    assert step["env"][REVIEW_TOKEN] == "${{ secrets.CLAUDE_CODE_OAUTH_TOKEN }}"
    assert 'python scripts/review.py "$BRANCH" "$ISSUE"' in step["run"]
    assert step["env"]["BRANCH"] == "${{ github.event.pull_request.head.ref }}"  # in env, never in the script
    assert "${{" not in step["run"]
    # The reviewer's own environment holds the subscription token and nothing else that is secret (#35).
    assert sorted(step["env"]) == ["BRANCH", REVIEW_TOKEN, "ISSUE"]
    assert '--issue-file "$RUNNER_TEMP/issue.txt"' in step["run"]
    assert "--check-tools" in step["run"]  # each run checks the reviewer's tool limit still holds (#45)


def test_the_issue_text_is_fetched_in_its_own_step_with_the_github_token():
    step = review_step("read the issue")
    assert step["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "ISSUE": "${{ steps.issue.outputs.issue }}",
        "BRANCH": "${{ github.event.pull_request.head.ref }}",
    }
    # The script writes the issue's text, comments included, so CI and a local run give the reviewer the same.
    assert step["run"].strip() == 'python scripts/review.py "$BRANCH" "$ISSUE" --print-issue > "$RUNNER_TEMP/issue.txt"'
    names = [s.get("name") for s in review_job()["steps"]]
    assert names.index(ISSUE_STEP) < names.index("read the issue") < names.index("review the branch")


def test_the_review_checks_out_the_branch_with_its_history_and_a_pinned_claude_code():
    job = review_job()
    checkout = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout"))
    # The commit this run is for, then named as the branch, which the script requires. A re-run after a newer
    # push must not review the newer code under the older commit's check.
    # persist-credentials false: the job's token must not sit in .git/config, where the reviewer can read it.
    assert checkout["with"] == {
        "ref": "${{ github.event.pull_request.head.sha }}",
        "fetch-depth": 0,
        "persist-credentials": False,
    }
    name = review_step("name the checkout as the branch")
    assert name["env"] == {"BRANCH": "${{ github.event.pull_request.head.ref }}"}
    commands = [s.get("run", "") for s in job["steps"]]
    assert "npm install --global @anthropic-ai/claude-code@2.1.322" in commands


def name_branch(tmp_path, branch):
    committed_repo(tmp_path, {"a.py": CODE})
    result = subprocess.run(
        [
            "bash",
            "--noprofile",
            "--norc",
            "-eo",
            "pipefail",
            "-c",
            review_step("name the checkout as the branch")["run"],
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={
            "PATH": "/usr/bin:/bin:" + str(pathlib.Path(shutil.which("git")).parent),
            "HOME": str(tmp_path),
            "BRANCH": branch,
        },
    )
    current = subprocess.run(
        ["git", "-C", str(tmp_path), "branch", "--show-current"], check=True, capture_output=True, text=True
    ).stdout.strip()
    return result.returncode, result.stdout + result.stderr, current


def test_the_checkout_is_named_as_the_branch(tmp_path):
    code, output, current = name_branch(tmp_path, "feat/x")
    assert code == 0 and current == "feat/x", output


@pytest.mark.parametrize("branch", ["-f", "--orphan", "-"])
def test_a_branch_name_git_would_read_as_an_option_is_refused(tmp_path, branch):
    code, output, current = name_branch(tmp_path, branch)
    assert code != 0 and "begins with a dash" in output
    assert current != branch


def find_issue(tmp_path, body):
    output = tmp_path / "output"
    output.write_text("")
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", review_step(ISSUE_STEP)["run"]],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={
            "PATH": "/usr/bin:/bin:" + str(pathlib.Path(shutil.which("python")).parent),
            "BODY": body,
            "GITHUB_OUTPUT": str(output),
        },
    )
    return result.returncode, result.stdout + result.stderr, output.read_text()


@pytest.mark.parametrize(
    "body,issue", [("Closes #12\n\nText.", "12"), ("Intro.\ncloses #7\n", "7"), ("Closes #3\nCloses #4\n", "3")]
)
def test_the_issue_is_read_from_the_closes_line(tmp_path, body, issue):
    code, output, written = find_issue(tmp_path, body)
    assert code == 0, output
    assert written == f"issue={issue}\n"


@pytest.mark.parametrize("body", ["", "No issue here.", "This mentions Closes #5 mid-line.", "Closes #x"])
def test_a_body_without_a_closes_line_fails_the_job(tmp_path, body):
    code, output, written = find_issue(tmp_path, body)
    assert code != 0 and "no 'Closes #<n>' line" in output
    assert written == ""


def test_the_issue_step_takes_the_body_from_the_environment():
    step = review_step(ISSUE_STEP)
    assert step["env"] == {"BODY": "${{ github.event.pull_request.body }}"} and "${{" not in step["run"]
    assert (
        review_step("review the branch")["env"]["ISSUE"] == "${{ steps.issue.outputs.issue }}" and step["id"] == "issue"
    )


def run_review_step(tmp_path, exit_with, filler=0, char="x"):
    """Run the review step's script with a stand-in for scripts/review.py that prints to both streams and exits."""
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "review.py").write_text(
        f"import sys\nprint('C3   fail   returns [] on a timeout')\nprint('```text a quoted fence')\n"
        f"print('~' * 12)\nprint('::warning::a forged annotation')\nsys.stdout.flush()\n"
        f"sys.stdout.buffer.write(({char!r} * {filler} + chr(10)).encode('utf-8', 'surrogateescape'))\nprint('the last line')\n"
        f"print('not a complete review: F3: no answer', file=sys.stderr)\nsys.exit({exit_with})\n"
    )
    summary = tmp_path / "summary.md"
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", review_step("review the branch")["run"]],
        check=False,
        capture_output=True,
        text=True,
        errors="replace",
        cwd=tmp_path,  # the log is raw
        env={
            "PATH": "/usr/bin:/bin:" + str(pathlib.Path(shutil.which("python")).parent),
            "BRANCH": "feat/x",
            "ISSUE": "7",
            "GITHUB_STEP_SUMMARY": str(summary),
            "RUNNER_TEMP": str(tmp_path),
        },
    )
    return result.returncode, result.stdout + result.stderr, summary.read_bytes().decode("utf-8")  # must be valid


@pytest.mark.parametrize("exit_with", [3, 4, 1])  # fix first, an incomplete report, a crash
def test_a_review_that_does_not_ship_fails_the_step_and_still_reaches_the_summary(tmp_path, exit_with):
    code, log, summary = run_review_step(tmp_path, exit_with)
    assert code == exit_with
    for text in ("C3   fail   returns [] on a timeout", "not a complete review: F3: no answer"):  # stdout and stderr
        assert text in log and text in summary
    # One block, so the lines stay lines. Its fence is tildes, longer than any run of tildes in the report, so
    # neither a quoted ``` fence nor a line of tildes can close it.
    lines = summary.splitlines()
    fence = lines[-1]
    assert set(fence) == {"~"} and len(fence) > 12 and lines[0] == fence + "text"
    assert "```text a quoted fence" in lines and "~" * 12 in lines
    # The report is model output: the runner must not act on a line that looks like a workflow command.
    stop = next(line for line in log.splitlines() if line.startswith("::stop-commands::"))
    token = stop.removeprefix("::stop-commands::")
    assert len(token) >= 32
    assert log.index(stop) < log.index("::warning::a forged annotation") < log.index(f"::{token}::")


def test_a_review_that_ships_passes_the_step(tmp_path):
    assert run_review_step(tmp_path, 0)[0] == 0


def test_a_report_too_big_for_the_summary_is_cut_there_and_whole_in_the_log(tmp_path):
    # GitHub refuses a step summary over about 1 MiB; the upload failing would hide the result.
    code, log, summary = run_review_step(tmp_path, 3, filler=1_200_000)
    assert code == 3
    assert len(summary.encode()) < 1_000_000 and "report cut here" in summary and "the last line" not in summary
    assert "the last line" in log and "C3   fail" in summary
    lines = summary.splitlines()
    assert set(lines[-1]) == {"~"} and lines[0] == lines[-1] + "text"  # still one closed block


@pytest.mark.parametrize("char", ["é", "€", "𝄞"])  # two, three and four bytes: one of them is cut mid-character
def test_a_cut_inside_a_character_leaves_a_valid_summary(tmp_path, char):
    code, _, summary = run_review_step(tmp_path, 3, filler=600_000, char=char)  # run_review_step decodes it
    assert code == 3 and "report cut here" in summary and len(summary.encode()) < 1_000_000


def test_a_byte_that_is_not_utf8_shows_in_the_summary_and_is_not_dropped(tmp_path):
    code, _, summary = run_review_step(tmp_path, 3, filler=1, char="\udcff")  # written as the lone byte 0xff
    assert code == 3 and "\ufffd" in summary and "the last line" in summary


def fills_the_cap(summary):
    """A cut summary is as long as the step's limit of 900,000 bytes allows, and no longer."""
    return 899_000 < len(summary.encode()) <= 900_000


def test_a_summary_over_or_far_under_the_cap_does_not_fill_it():
    # The failing cases for fills_the_cap: a cap that is not applied, and a cut that stops early.
    assert not fills_the_cap("x" * 900_001) and not fills_the_cap("x" * 450_000) and fills_the_cap("x" * 900_000)


def test_bytes_that_are_not_utf8_are_counted_as_the_three_bytes_each_becomes(tmp_path):
    # 600,000 input bytes are under the cap, but each becomes U+FFFD, three bytes, in the summary (#44).
    code, _, summary = run_review_step(tmp_path, 3, filler=600_000, char="\udcff")
    assert code == 3 and "\ufffd" in summary and "report cut here" in summary
    assert fills_the_cap(summary)


def test_a_long_run_of_tildes_is_cut_so_that_the_two_fences_fit_too(tmp_path):
    # The fence is one tilde longer than the report's longest run, and the summary holds it twice (#44).
    code, _, summary = run_review_step(tmp_path, 3, filler=500_000, char="~")
    assert code == 3 and "report cut here" in summary and fills_the_cap(summary)
    lines = summary.splitlines()
    assert set(lines[-1]) == {"~"} and lines[0] == lines[-1] + "text"  # still one closed block
    assert all(len(run) < len(lines[-1]) for line in lines[1:-1] for run in re.findall("~+", line))


def test_a_cut_keeps_the_replacement_characters_the_report_itself_holds(tmp_path):
    # These are whole characters in the report, not the halves of one a cut left behind (#44).
    code, _, summary = run_review_step(tmp_path, 3, filler=400_000, char="\ufffd")
    assert code == 3 and fills_the_cap(summary)
    assert summary.split("\n[report cut here")[0].endswith("\ufffd") and summary.count("\ufffd") > 250_000


def read_issue(tmp_path, gh_exit):
    """Run the step that fetches the issue, with the real script and a stand-in `gh` that prints an issue as JSON."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    issue = {
        "title": "t",
        "body": "the body",
        "comments": [{"author": {"login": "a"}, "authorAssociation": "NONE", "body": "a comment"}],
    }
    (bin_dir / "gh").write_text(f"#!/bin/sh\ncat <<'JSON'\n{json.dumps(issue)}\nJSON\nexit {gh_exit}\n")
    (bin_dir / "gh").chmod(0o755)
    (tmp_path / "scripts").mkdir()
    shutil.copy(ROOT / "scripts" / "review.py", tmp_path / "scripts" / "review.py")
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", review_step("read the issue")["run"]],
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={
            "PATH": f"{bin_dir}:{pathlib.Path(shutil.which('python')).parent}:/usr/bin:/bin",
            "ISSUE": "7",
            "BRANCH": "feat/x",
            "RUNNER_TEMP": str(tmp_path),
        },
    )
    return result.returncode, (tmp_path / "issue.txt").read_text(), result.stderr


def test_the_issue_step_writes_the_issue_with_its_comments_and_fails_when_gh_fails(tmp_path):
    code, text, _ = read_issue(tmp_path, 0)
    assert code == 0 and "the body" in text and "[comment 1 by a, NONE: a note only]" in text and "> a comment" in text
    # A fetch that fails must fail the step: an issue with an empty comments section reads as "none" (C3).
    (tmp_path / "failed").mkdir()
    code, _, errors = read_issue(tmp_path / "failed", 1)
    assert code == 1 and "CalledProcessError" in errors  # the script's own crash on gh failing, not another cause


def test_the_review_job_cannot_hang_or_pile_up():
    job = review_job()
    assert job["timeout-minutes"] == 30
    assert job["concurrency"] == {"group": "review-${{ github.event.pull_request.number }}", "cancel-in-progress": True}


# Hermes on the runner (8.2): tests/test_plugin_load.py loads the plugin through Hermes v0.23.1 itself.
HERMES_COMMIT = "3b421578588243f920886e6fe79a6faa87ea026e"


def test_hermes_is_installed_from_its_own_pins_before_the_tests_run():
    script = step_script("install Hermes v0.23.1 from its own lock file")
    # the tag is checked against the pinned commit, because a tag can be moved to other code
    assert "--branch v0.23.1 https://github.com/NousResearch/hermes-agent" in script
    assert f'rev-parse HEAD)" = {HERMES_COMMIT} ]' in script and "exit 1" in script
    # its locked pins, then Hermes itself, neither resolved again
    # every pinned package is checked against a hash in the file, so the index is not trusted for them (#63)
    assert "pip install --require-hashes --no-deps -r hermes-requirements.txt" in script
    assert 'pip install --no-deps -e "$RUNNER_TEMP/hermes-agent"' in script
    commands = [s.get("run", "") for s in steps()]
    assert commands.index(script) < commands.index("python -m pytest -q")


def test_every_pin_carries_a_hash_but_the_git_url_that_no_runner_installs():
    pins = (ROOT / "hermes-requirements.txt").read_text(encoding="utf-8").replace("\\\n", "")  # one line per pin
    unhashed = [line for line in pins.splitlines() if line and not line.startswith(("#", " ")) and not hashed(line)]
    # A git URL cannot carry a hash, and pip refuses one under --require-hashes; it reads the line only where
    # its marker is true, which is on Android, so there the install fails and says so.
    assert [line for line in unhashed if not android_only_git_url(line)] == []


def android_only_git_url(line):
    """True for a git URL whose marker ends by limiting it to Android, so no runner reads the line."""
    return bool(re.search(r" @ git\+\S+ ; (?:(?! or ).)* and sys_platform == 'android'$", line.strip()))


@pytest.mark.parametrize(
    "line",
    [
        "foo @ git+https://example.com/foo@abc ; python_full_version >= '3.14' and sys_platform == 'linux'",
        "foo @ git+https://example.com/foo@abc ; sys_platform == 'android' or sys_platform == 'linux'",
        "foo @ git+https://example.com/foo@abc",
        "foo==1.0 ; python_full_version >= '3.14' and sys_platform == 'android'",
    ],
)
def test_a_line_a_runner_would_read_is_not_exempt_from_the_hash_check(line):
    assert not android_only_git_url(line)


def hashed(line):
    """True when a pin, with its continuation lines joined, carries at least one whole sha256 hash."""
    return bool(re.search(r" --hash=sha256:[0-9a-f]{64}(\s|$)", line))


@pytest.mark.parametrize(
    "line",
    [
        "foo==1.0 ; sys_platform == 'linux'",
        "foo==1.0 --hash=sha256:abc",
        "foo==1.0 --hash=md5:" + "0" * 32,
        "foo==1.0 # --hash=sha256:" + "0" * 63,
    ],
)
def test_a_pin_without_a_whole_sha256_hash_is_not_hashed(line):
    assert not hashed(line)


def test_a_pin_with_a_sha256_hash_is_hashed():
    assert hashed("foo==1.0 ; sys_platform == 'linux' --hash=sha256:" + "0" * 64)


PINS_STEP = "Hermes's pins are still the versions installed"
INSTALLED_PYTEST = __import__("importlib.metadata").metadata.version("pytest")


def run_pins_step(tmp_path, pins):
    """The step run in a repository whose pins file is `pins`, against the interpreter running the tests."""
    return run_in_repo(tmp_path, step_script(PINS_STEP), {"hermes-requirements.txt": pins, "code.py": CODE})


def test_the_pins_are_checked_after_the_dev_tools_are_installed_and_before_the_tests():
    # The dev group resolves its own dependencies afresh, and could move a package Hermes pinned (#5).
    commands = [s.get("run", "") for s in steps()]
    script = step_script(PINS_STEP)
    assert commands.index("pip install --group dev") < commands.index(script) < commands.index("python -m pytest -q")


def test_a_pin_that_is_installed_at_its_version_passes(tmp_path):
    code, output = run_pins_step(
        tmp_path, f"pytest=={INSTALLED_PYTEST} ; python_full_version >= '3.14' \\\n    --hash=sha256:{'0' * 64}\n"
    )
    assert code == 0, output


def test_a_pin_that_was_moved_fails_and_names_both_versions(tmp_path):
    code, output = run_pins_step(tmp_path, "pytest==0.0.1 \\\n    --hash=sha256:" + "0" * 64 + "\n")
    assert code == 1 and f"pytest: pinned 0.0.1, installed {INSTALLED_PYTEST}" in output


def test_a_moved_pin_written_as_the_real_file_writes_it_fails_too(tmp_path):
    # Every line of the real file has a marker and hash lines; a check that skipped such lines would pass it whole.
    pins = (
        "pytest==0.0.1 ; python_full_version >= '3.14' \\\n    --hash=sha256:"
        + "0" * 64
        + " \\\n    --hash=sha256:"
        + "1" * 64
        + "\n"
    )
    code, output = run_pins_step(tmp_path, pins)
    assert code == 1 and f"pytest: pinned 0.0.1, installed {INSTALLED_PYTEST}" in output


def test_a_pin_that_is_not_installed_fails(tmp_path):
    code, output = run_pins_step(tmp_path, "no-such-package-here==1.0\n")
    assert code == 1 and "no-such-package-here: pinned 1.0, not installed" in output


def test_a_pin_for_another_platform_and_a_git_url_are_not_checked(tmp_path):
    pins = (
        f"pytest=={INSTALLED_PYTEST}\n"
        "pytest==0.0.1 ; sys_platform == 'no-such-platform'\n"
        "foo @ git+https://example.com/foo@" + "a" * 40 + " ; sys_platform == 'android'\n"
    )
    code, output = run_pins_step(tmp_path, pins)
    assert code == 0, output


def test_a_pins_file_with_no_pin_in_it_fails(tmp_path):
    # A file the step cannot read a single pin from would otherwise pass as "nothing moved".
    code, output = run_pins_step(tmp_path, "# nothing here\n")
    assert code == 1 and "no pin was read" in output


def test_the_pins_file_names_the_commit_the_workflow_installs_and_pins_every_package_exactly():
    pins = (ROOT / "hermes-requirements.txt").read_text(encoding="utf-8")
    assert HERMES_COMMIT in pins.splitlines()[1]
    lines = [line for line in pins.splitlines() if line and not line.startswith(("#", " "))]
    assert len(lines) > 50 and [line for line in lines if not pinned(line)] == []


def pinned(line):
    """True for `name==version` or `name @ git+<url>@<full commit>`, read before any `;` marker."""
    requirement = line.split(";")[0].strip()
    return bool(re.fullmatch(r"[\w.\[\]-]+==[\w.+!]+|[\w.-]+ @ git\+\S+@[0-9a-f]{40}", requirement))


@pytest.mark.parametrize(
    "line", ["foo ; sys_platform == 'linux'", "foo>=1.0", "foo @ git+https://example.com/foo@main"]
)
def test_a_loose_pin_is_not_pinned(line):
    assert not pinned(line)


# The workflow linters: actionlint over the workflows, with ShellCheck for the
# shell in their run steps, zizmor over the workflows and Dependabot's file, and ShellCheck over the hook.

ACTIONLINT_VERSION = "1.7.12"
ZIZMOR_VERSION = "1.33.1"
SHELLCHECK_VERSION = "0.12.0"
LINTERS = ("actionlint", "zizmor", "shellcheck")
LINT_INSTALL = (
    f"install actionlint {ACTIONLINT_VERSION}, zizmor {ZIZMOR_VERSION} and shellcheck {SHELLCHECK_VERSION},"
    " each checked against its published checksum"
)
LINT_STEP = "the workflows and the hook pass their linters"
CHECKOUT = "actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1   # v7.0.1"
SOUND_WORKFLOW = f"""name: CI
on:
  pull_request:
    branches: [main]
permissions:
  contents: read
jobs:
  tests:
    runs-on: ubuntu-latest
    steps:
      - uses: {CHECKOUT}
        with: {{ persist-credentials: false }}
      - run: echo "checked"
"""
SOUND_HOOK = '#!/bin/sh\necho "checked"\n'
# Dependabot's file as it was: a release of an action is proposed the day it is out.
AT_ONCE = "version: 2\nupdates:\n  - package-ecosystem: github-actions\n    directory: /\n    schedule:\n      interval: weekly\n"
# What the stand-in curl below downloads, whichever archive is asked for.
NOT_THE_ARCHIVE = b"not the archive the release published\n"


def lint(tmp_path, *, workflow=SOUND_WORKFLOW, hook=SOUND_HOOK, dependabot=None, path=None):
    """The lint step's exit code and output in a repository that holds one workflow and the hook.

    Dependabot's file is there too when `dependabot` gives its text. `path` is the whole PATH the step runs
    with.
    """
    # actionlint finds the workflows from the repository's root, which it takes from git.
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    files = {".github/workflows/ci.yml": workflow, ".githooks/pre-commit": hook}
    if dependabot is not None:
        files[".github/dependabot.yml"] = dependabot
    for name, body in files.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(body)
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step_script(LINT_STEP)],
        check=False,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=None if path is None else {"PATH": path, "HOME": str(tmp_path)},
    )
    return result.returncode, result.stdout + result.stderr


def test_a_sound_workflow_and_hook_pass_the_linters(tmp_path):
    code, output = lint(tmp_path)
    assert code == 0, output


def test_the_repositorys_own_workflows_and_hook_pass_the_linters():
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step_script(LINT_STEP)],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_a_workflow_actionlint_refuses_fails_the_step(tmp_path):
    workflow = SOUND_WORKFLOW.replace('echo "checked"', 'echo "${{ nothing.named.this }}"')
    code, output = lint(tmp_path, workflow=workflow)
    assert code != 0 and "workflow lint: actionlint did not pass" in output, output
    assert "undefined variable" in output, output


def test_shell_in_a_run_step_that_shellcheck_refuses_fails_the_step(tmp_path):
    # actionlint leaves the shell in run steps unread when it finds no ShellCheck, without saying so.
    workflow = SOUND_WORKFLOW.replace('echo "checked"', "echo $HOME")
    code, output = lint(tmp_path, workflow=workflow)
    assert code != 0 and "workflow lint: actionlint did not pass" in output, output
    assert "SC2086" in output, output


def test_a_workflow_zizmor_refuses_fails_the_step(tmp_path):
    # The token a checkout leaves in its git configuration, which every later step of the job can read.
    workflow = SOUND_WORKFLOW.replace("        with: { persist-credentials: false }\n", "")
    code, output = lint(tmp_path, workflow=workflow)
    assert code != 0 and "workflow lint: zizmor did not pass" in output, output
    assert "artipacked" in output and "actionlint did not pass" not in output, output


def test_a_hook_shellcheck_refuses_fails_the_step(tmp_path):
    code, output = lint(tmp_path, hook="#!/bin/sh\necho $1\n")
    assert code != 0 and "workflow lint: shellcheck did not pass" in output, output
    assert "SC2086" in output and "actionlint did not pass" not in output, output


def test_a_dependabot_file_zizmor_refuses_fails_the_step(tmp_path):
    code, output = lint(tmp_path, dependabot=AT_ONCE)
    assert code != 0 and "workflow lint: zizmor did not pass" in output, output
    assert "dependabot-cooldown" in output, output
    code, output = lint(tmp_path, dependabot=AT_ONCE + "    cooldown:\n      default-days: 7\n")
    assert code == 0, output


def test_zizmor_reads_both_files_under_the_repositorys_own_ignore_file(tmp_path):
    # The ignore file refuses everything and then lets paths back in, and zizmor leaves out what it ignores.
    (tmp_path / ".gitignore").write_text((ROOT / ".gitignore").read_text())
    workflow = SOUND_WORKFLOW.replace("        with: { persist-credentials: false }\n", "")
    code, output = lint(tmp_path, workflow=workflow, dependabot=AT_ONCE)
    assert code != 0 and "artipacked" in output and "dependabot-cooldown" in output, output


@pytest.mark.parametrize("missing", LINTERS)
def test_the_step_fails_when_a_linter_is_missing(tmp_path, missing):
    # Only the folder of links, with bash to run the step: a runner's own /usr/bin can hold a ShellCheck.
    path = tools_path(tmp_path, "bash", *(tool for tool in LINTERS if tool != missing)).split(":")[0]
    code, output = lint(tmp_path, path=path)
    assert code != 0 and f"workflow lint: {missing} is not installed" in output, output


def test_ci_installs_the_pinned_linters_checked_against_their_checksums_before_they_run():
    install = step_script(LINT_INSTALL)
    for asset in (
        f"rhysd/actionlint/releases/download/v{ACTIONLINT_VERSION}/actionlint_{ACTIONLINT_VERSION}_linux_amd64.tar.gz",
        f"zizmorcore/zizmor/releases/download/v{ZIZMOR_VERSION}/zizmor-x86_64-unknown-linux-gnu.tar.gz",
        f"koalaman/shellcheck/releases/download/v{SHELLCHECK_VERSION}/shellcheck-v{SHELLCHECK_VERSION}.linux.x86_64.tar.gz",
    ):
        assert asset in install
    assert install.count("sha256sum -c") == 3
    commands = [s.get("run", "") for s in steps()]
    assert commands.index(install) < commands.index(step_script(LINT_STEP)) < commands.index("python -m pytest -q")


def install_linters(tmp_path, matching):
    """The install step's exit code, its output, how many archives it downloaded and what it added to PATH.

    It is run with a curl that writes NOT_THE_ARCHIVE for every download and a tar that unpacks nothing. The
    first `matching` of the step's three checksums are replaced by that file's own, so that the step reaches
    the check after them.
    """
    script = step_script(LINT_INSTALL)
    pinned = re.findall(r"\b[0-9a-f]{64}\b", script)
    assert len(pinned) == len(LINTERS)
    for checksum in pinned[:matching]:
        script = script.replace(checksum, hashlib.sha256(NOT_THE_ARCHIVE).hexdigest())
    stubs, served, added = tmp_path / "stubs", tmp_path / "served", tmp_path / "github_path"
    stubs.mkdir()
    (tmp_path / "runner").mkdir()
    served.write_bytes(NOT_THE_ARCHIVE)
    for name, body in (
        ("curl", f'while [ "$1" != "-o" ]; do shift; done\ncp "{served}" "$2"\necho "$2" >> "{served}.log"\n'),
        ("tar", "exit 0\n"),
    ):
        (stubs / name).write_text("#!/bin/sh\n" + body)
        (stubs / name).chmod(0o755)
    sums = pathlib.Path(shutil.which("sha256sum") or "").parent
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script],
        check=False,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={
            "PATH": f"{stubs}:{sums}:/usr/bin:/bin",
            "RUNNER_TEMP": str(tmp_path / "runner"),
            "GITHUB_PATH": str(added),
        },
    )
    log = pathlib.Path(f"{served}.log")
    downloads = len(log.read_text().splitlines()) if log.exists() else 0
    return result.returncode, result.stdout + result.stderr, downloads, added.read_text() if added.exists() else ""


@pytest.mark.parametrize("matching", range(len(LINTERS)))
def test_an_archive_that_is_not_the_one_published_stops_the_install(tmp_path, matching):
    code, output, downloads, added = install_linters(tmp_path, matching)
    assert code != 0 and f"{LINTERS[matching]}.tar.gz: FAILED" in output, output
    # It stops at that archive: a step that went on would be failed by a later check, and prove nothing of this one.
    assert downloads == matching + 1, output
    assert added == ""  # nothing of it is put on the job's PATH


def test_the_install_puts_the_linters_on_the_jobs_path_when_every_archive_matches(tmp_path):
    # The same stand-ins, so the case above fails for the checksum and for nothing else they do.
    code, output, downloads, added = install_linters(tmp_path, len(LINTERS))
    assert code == 0 and downloads == len(LINTERS), output
    assert added.strip().endswith("workflow-lint-bin")


def test_no_checkout_leaves_its_token_in_the_checkout():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    checkouts = [s for job in jobs.values() for s in job["steps"] if s.get("uses", "").startswith("actions/checkout")]
    assert checkouts
    assert all(s.get("with", {}).get("persist-credentials") is False for s in checkouts)
