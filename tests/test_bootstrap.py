"""Prove the bootstrap repository guards (CONTRIBUTING.md section 8, issue #3).

The guide links resolve, the allow-list `.gitignore` hides what must never be committed and shows what may
be, every action is pinned to a commit SHA, and Dependabot keeps those pins current.
"""

import pathlib
import re
import subprocess

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=False, capture_output=True, text=True)


# Guide links ------------------------------------------------------------------------------------------

FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
LINK = re.compile(r"\]\(([^)\s]+)\)")
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)


def slug(heading):
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces to hyphens."""
    return re.sub(r"[^\w\- ]", "", heading.replace("`", "").lower()).replace(" ", "-")


def prose(path):
    return FENCE.sub("", path.read_text(encoding="utf-8"))  # links and headings inside code blocks are examples


def guides():
    result = git("ls-files", "*.md")
    assert result.returncode == 0, result.stderr
    return [ROOT / name for name in result.stdout.split()]


def broken_links(path):
    broken = []
    for target in LINK.findall(prose(path)):
        if re.match(r"[a-z]+:", target):  # https:, mailto: and the like are not checked here
            continue
        file, _, anchor = target.partition("#")
        linked = (path.parent / file).resolve() if file else path
        if not linked.is_file():
            broken.append(f"{target}: no such file")
        elif anchor and anchor not in {slug(h) for h in HEADING.findall(prose(linked))}:
            broken.append(f"{target}: no such heading")
    return broken


def test_there_are_guides_to_check():
    assert {p.name for p in guides()} >= {"AGENTS.md", "CONTRIBUTING.md", "ARCHITECTURE.md", "OPERATIONS.md"}


@pytest.mark.parametrize("guide", [p.name for p in guides()])
def test_every_relative_link_and_anchor_in_the_guide_resolves(guide):
    assert broken_links(ROOT / guide) == []


def test_the_link_check_finds_a_missing_file_and_a_missing_heading(tmp_path):
    page = tmp_path / "page.md"
    page.write_text("# Top\n\n[ok](#top) [file](missing.md) [anchor](#nowhere)\n\n```\n[example](gone.md)\n```\n")
    assert broken_links(page) == ["missing.md: no such file", "#nowhere: no such heading"]


@pytest.mark.parametrize(
    "heading,anchor",
    [
        ("1. Hermes Agent, and where to ask about it", "1-hermes-agent-and-where-to-ask-about-it"),
        ("8.1 Repository settings", "81-repository-settings"),
        ("Lexical recall baseline", "lexical-recall-baseline"),
    ],
)
def test_slug_matches_github_anchors(heading, anchor):
    assert slug(heading) == anchor


# The allow-list .gitignore ----------------------------------------------------------------------------
# `git check-ignore` answers for a path that need not exist: 0 when it is ignored, 1 when not, 128 on error.

HIDDEN = [
    ".env",
    "secrets.json",
    "notes.md",
    "key.pem",
    ".serena/project.yml",
    ".venv/bin/python",
    ".pytest_cache/README.md",
    ".ruff_cache/CACHEDIR.TAG",
    "tests/.env",
    "tests/notes.json",
    "tests/key.pem",
    "tests/__pycache__/test_bootstrap.cpython-314.pyc",
    ".github/.env",
    ".github/workflows/token.txt",
    ".githooks/.env",
    ".githooks/notes.md",
    "scripts/.env",
    "scripts/notes.md",
    "migrations/.env",
    "migrations/notes.md",
    "custom_build/.env",
    "custom_build/notes.md",
    "custom_build/notes.txt",
    "custom_build/__pycache__/failures.cpython-314.pyc",
    "requirements.txt",
]
VISIBLE = [
    ".gitignore",
    "AGENTS.md",
    "ARCHITECTURE.md",
    "CONTRIBUTING.md",
    "OPERATIONS.md",
    "pyproject.toml",
    "STATUS.md",
    ".github/dependabot.yml",
    ".github/workflows/ci.yml",
    ".github/workflows/new.yml",
    ".githooks/pre-commit",
    "tests/test_new.py",
    "tests/eval_guides.json",
    "scripts/review.py",
    "migrations/0001_memory_store.sql",
    "migrations/0002_next.sql",
    "custom_build/__init__.py",
    "custom_build/plugin.yaml",
    "custom_build/write_path.toml",
    "hermes-requirements.txt",
]


@pytest.mark.parametrize("path", HIDDEN)
def test_credential_and_runtime_files_are_ignored(path):
    result = git("check-ignore", "-q", "--no-index", path)
    assert result.returncode == 0, (
        f"{path} would show as untracked: check-ignore exited {result.returncode} {result.stderr}"
    )


@pytest.mark.parametrize("path", VISIBLE)
def test_accepted_paths_stay_visible(path):
    result = git("check-ignore", "-q", "--no-index", path)
    assert result.returncode == 1, f"{path} would be hidden: check-ignore exited {result.returncode} {result.stderr}"


def test_no_tracked_file_is_ignored():
    result = git("ls-files", "-ci", "--exclude-standard")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "", f"tracked files the .gitignore hides:\n{result.stdout}"


# Action pins and Dependabot -------------------------------------------------------------------------


def unpinned_actions(directory):
    """Each `uses:` in the directory's workflow files, on a step or a whole job, that is not a full commit SHA."""
    found = []
    for path in sorted(directory.glob("*.yml")):
        for job in yaml.safe_load(path.read_text())["jobs"].values():
            for used in [job.get("uses"), *(step.get("uses") for step in job.get("steps", []))]:
                if used and not re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", used):
                    found.append(f"{path.name}: {used}")
    return found


def test_every_action_is_pinned_to_a_full_commit_sha():
    steps = yaml.safe_load((WORKFLOWS / "ci.yml").read_text())["jobs"]["tests"]["steps"]
    assert any("uses" in step for step in steps)  # there is something to check
    assert unpinned_actions(WORKFLOWS) == []


def test_the_pin_check_reads_every_workflow_file(tmp_path):
    (tmp_path / "ci.yml").write_text("jobs:\n  a:\n    steps:\n      - uses: actions/checkout@" + "3" * 40 + "\n")
    (tmp_path / "release.yml").write_text(
        "jobs:\n  b:\n    steps:\n      - uses: actions/checkout@v7\n"
        "  c:\n    uses: owner/repo/.github/workflows/shared.yml@main\n"
    )
    assert unpinned_actions(tmp_path) == [
        "release.yml: actions/checkout@v7",
        "release.yml: owner/repo/.github/workflows/shared.yml@main",
    ]


def test_dependabot_keeps_the_pinned_actions_current():
    config = yaml.safe_load((ROOT / ".github" / "dependabot.yml").read_text())
    assert config["version"] == 2
    actions = next(u for u in config["updates"] if u["package-ecosystem"] == "github-actions")
    assert actions["directory"] == "/"
    assert actions["schedule"]["interval"] == "weekly"
    assert actions["commit-message"]["prefix"] == "ci"  # its title becomes a conventional commit on main (4.8)
    # A release is proposed once it has been out a week, so one that was tampered with has time to be caught.
    assert actions["cooldown"]["default-days"] >= 7


# The instruction-file contract (CONTRIBUTING.md section 9, issue #21) ---------------------------------
# The root agent guide points at the three guides, repeats the error-handling rule word for word, and is the
# only instruction file Hermes would load from this repository.

GUIDES = ("CONTRIBUTING.md", "ARCHITECTURE.md", "OPERATIONS.md")
AGENT_GUIDE = "AGENTS.md"
BANNED_NAMES = {".hermes.md", "hermes.md", "agents.override.md", "claude.md", ".cursorrules", "soul.md"}


def missing_guides(root):
    text = prose(root / AGENT_GUIDE)  # a link inside a code block is an example, not a pointer
    return [g for g in GUIDES if f"]({g})" not in text or not (root / g).is_file()]


def error_handling_rule(contributing):
    """The one quoted line in section 9 that every brief ends with."""
    section = contributing[contributing.index("\n## 9. ") :]
    rules = re.findall(r"^[ \t]*> (Error handling rule: .+(?:\n[ \t]*> .+)*)$", section, re.MULTILINE)
    assert len(rules) == 1, f"expected one quoted error-handling rule in section 9, found {len(rules)}"
    return re.sub(r"\n[ \t]*> ", " ", rules[0])  # the quote may wrap over several lines


def repeats_rule(agent_guide, rule):
    # The agent guide wraps the line and puts it in double quotes; the quotes make it the whole rule, not a piece.
    return f'"{" ".join(rule.split())}"' in " ".join(agent_guide.split())


def competing_instruction_files(tracked):
    """Tracked paths Hermes would load instead of, or beside, the root agent guide, at any depth."""
    found = []
    for path in tracked:
        name = path.rsplit("/", 1)[-1].lower()
        if name in BANNED_NAMES or ".cursor/" in f"/{path}".lower() or (name == "agents.md" and path != AGENT_GUIDE):
            found.append(path)
    return found


def test_the_agent_guide_links_each_guide_and_each_exists():
    assert missing_guides(ROOT) == []


def test_the_agent_guide_repeats_the_error_handling_rule_word_for_word():
    rule = error_handling_rule((ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8"))
    assert repeats_rule((ROOT / AGENT_GUIDE).read_text(encoding="utf-8"), rule)


def test_no_competing_instruction_file_is_tracked():
    result = git("ls-files", "-z")  # -z: git quotes a non-ASCII path otherwise, which would hide its name
    assert result.returncode == 0, result.stderr
    assert AGENT_GUIDE in result.stdout.split("\0")
    assert competing_instruction_files(result.stdout.split("\0")) == []


def guide_copy(tmp_path):
    for name in (AGENT_GUIDE, *GUIDES):
        (tmp_path / name).write_text((ROOT / name).read_text(encoding="utf-8"), encoding="utf-8")
    return tmp_path


def test_a_removed_pointer_and_a_missing_guide_fail(tmp_path):
    root = guide_copy(tmp_path)
    assert missing_guides(root) == []
    (root / "OPERATIONS.md").unlink()
    assert missing_guides(root) == ["OPERATIONS.md"]
    assert "OPERATIONS.md: no such file" in broken_links(root / AGENT_GUIDE)  # the broken link fails too
    agent_guide = (root / AGENT_GUIDE).read_text(encoding="utf-8")
    (root / AGENT_GUIDE).write_text(agent_guide.replace("](ARCHITECTURE.md)", "]"), encoding="utf-8")
    assert missing_guides(root) == ["ARCHITECTURE.md", "OPERATIONS.md"]


def test_a_changed_rule_fails_in_either_file():
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    agent_guide = (ROOT / AGENT_GUIDE).read_text(encoding="utf-8")
    rule = error_handling_rule(contributing)
    assert not repeats_rule(agent_guide.replace("by name", "by type"), rule)
    assert not repeats_rule(agent_guide, error_handling_rule(contributing.replace("by name. Never", "by type. Never")))
    assert not repeats_rule(agent_guide, rule.split(" Never")[0])  # a shortened rule
    assert not repeats_rule(agent_guide.replace('crash."', 'crash, usually."'), rule)  # an extended one
    wrapped = contributing.replace("by name. Never", "by name.\n  > Never")
    assert error_handling_rule(wrapped) == rule
    assert error_handling_rule(contributing.replace(rule, rule + "\n\n  > A note quoted under the rule.")) == rule
    with pytest.raises(AssertionError, match="found 0"):
        error_handling_rule(contributing.replace("> Error handling rule:", "> Rule:"))


@pytest.mark.parametrize(
    "path",
    [
        ".hermes.md",
        "HERMES.md",
        "AGENTS.override.md",
        "CLAUDE.md",
        ".cursorrules",
        "SOUL.md",
        "Agents.md",
        "custom_build/AGENTS.md",
        "custom_build/claude.md",
        ".cursor/rules/style.mdc",
        "tests/.cursor/rules/x.mdc",
    ],
)
def test_a_banned_instruction_file_fails(path):
    assert competing_instruction_files([AGENT_GUIDE, "tests/test_bootstrap.py", path]) == [path]


# The three guides are instructions and playbooks only; what is built, applied and planned is in STATUS.md (#73).
STATUS_FILE = "STATUS.md"
# A paragraph, list item or quote that opens with a bold "Status" label: **Status.**, **Status:**, **Status**.
STATUS_LABEL = re.compile(r"\s*(?:[-*+]\s+|\d+\.\s+|>\s*)*\*\*Status\b[.:]?\*\*", re.IGNORECASE)


def status_paragraphs(text):
    return [line.strip()[:40] for line in text.splitlines() if STATUS_LABEL.match(line)]


@pytest.mark.parametrize(
    "line",
    [
        "**Status.** Built.",
        "**Status:** built",
        "**Status** built",
        "- **Status.** Built.",
        "3. **Status.** Built.",
        "> **Status.** Built.",
        "   **status.** built",
    ],
)
def test_a_status_paragraph_is_found(line):
    # The failing cases for test_a_guide_holds_no_status_paragraph.
    assert status_paragraphs(f"Intro.\n\n{line}\n\nNo status here.\n") == [line.strip()]


@pytest.mark.parametrize(
    "line", ["The status of a job is in `events`.", "**Statusline.** Not a label.", "A `**Status.**` in code."]
)
def test_a_line_that_only_mentions_status_is_not_one(line):
    assert status_paragraphs(line) == []


@pytest.mark.parametrize("guide", GUIDES)
def test_a_guide_holds_no_status_paragraph(guide):
    assert status_paragraphs((ROOT / guide).read_text(encoding="utf-8")) == []


def points_to_status(text):
    # The link's text only; test_every_relative_link_and_anchor_in_the_guide_resolves fails when the file is missing.
    return f"]({STATUS_FILE})" in text


def test_a_guide_without_the_pointer_is_found():
    # The failing case for the test below.
    assert not points_to_status("Progress is tracked somewhere. See STATUS.md.\n")
    assert points_to_status("What is done is in [STATUS.md](STATUS.md).\n")


@pytest.mark.parametrize("guide", GUIDES)
def test_each_guide_points_to_the_status_file(guide):
    assert points_to_status((ROOT / guide).read_text(encoding="utf-8"))


# The agent guide holds no status either, and points to STATUS.md in place of a README that does not exist (#77).


def test_the_agent_guide_points_to_the_status_file():
    assert points_to_status((ROOT / AGENT_GUIDE).read_text(encoding="utf-8"))


def left_over(text):
    """The words of the two sentences #77 removed that are still in the text."""
    return [word for word in ("readme.md", "milestone") if word in text.lower()]


def test_the_agent_guide_names_no_milestone_and_no_readme():
    assert left_over((ROOT / AGENT_GUIDE).read_text(encoding="utf-8")) == [], "see #77: progress lives in STATUS.md"


def test_a_milestone_or_a_readme_line_is_found():
    # The failing case for the test above.
    assert left_over("`README.md` is only an index. Milestone one is a saved fact.") == ["readme.md", "milestone"]
