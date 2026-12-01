"""The project key (issue #110; ARCHITECTURE.md section 2).

A fact's project is a SHA-256 digest of its repository's normalised `origin`, so it is the same on every
machine and the store never holds a URL. Each case builds a throwaway repository with git itself and sets
its origin in the repository's own configuration; no remote is contacted. The cases for the active session
declare the workspace through Hermes v0.23.1's own `agent.runtime_cwd`, so Hermes must be importable.
"""

import hashlib
import os
import shutil
import subprocess

import pytest
from agent.runtime_cwd import reset_session_cwd, set_session_cwd

from custom_build import project

PUBLIC_HOSTS = ("github.com", "gitlab.com", "bitbucket.org")


def digest(canonical):
    return hashlib.sha256(canonical.encode()).hexdigest()


def git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True)


@pytest.fixture(autouse=True)
def no_outside_git_config(monkeypatch):
    """The developer's own git configuration, a URL rewrite in it above all, stays out of every case."""
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.delenv("TERMINAL_CWD", raising=False)


@pytest.fixture
def repo(tmp_path):
    def make(name, origin=None):
        path = tmp_path / name
        path.mkdir()
        git(path, "init", "-q")
        if origin is not None:
            git(path, "config", "remote.origin.url", origin)
        return path

    return make


@pytest.fixture
def declared():
    """Declare the session's workspace as Hermes does, and take the declaration back afterwards."""
    tokens = []

    def declare(path):
        tokens.append(set_session_cwd(str(path)))

    yield declare
    for token in reversed(tokens):
        reset_session_cwd(token)


@pytest.mark.parametrize("host", PUBLIC_HOSTS)
@pytest.mark.parametrize(
    "spelling",
    [
        "https://{host}/Team/Project.git",
        "https://{host}//Team/Project.git",
        "https://{host}/team/PROJECT.git",  # these hosts tell no two names apart by their case
        "https://fixture-user:fixture-pass@{upper}:443/Team/Project.git/?x=fixture#piece",
        "http://{host}:80/Team/Project",
        "ssh://fixture-user@{upper}:22/Team/Project.git",
        "fixture-user@{upper}:Team/Project.git",
        "git://{host}:9418/Team/Project.git",
        "git+ssh://git@{host}/Team/Project.git",  # git reads both as ssh; npm writes the first
        "ssh+git://git@{host}/Team/Project.git",
    ],
)
def test_every_spelling_of_a_repository_on_a_public_host_gives_one_key(repo, host, spelling):
    work = repo("work", spelling.format(host=host, upper=host.upper()))
    assert project.key(work) == digest(f"{host}/team/project")


def test_a_subdirectory_has_its_repository_key(repo):
    work = repo("work", "https://github.com/Team/Project.git")
    (work / "src" / "deep").mkdir(parents=True)
    assert project.key(work / "src" / "deep") == digest("github.com/team/project")


@pytest.mark.parametrize("port", [2200, 2201])
def test_a_port_that_is_not_the_default_stays_in_the_key(repo, port):
    origin = f"ssh://github.com:{port}/Team/Project.git"
    assert project.key(repo("work", origin)) == digest(origin.removesuffix(".git"))


@pytest.mark.parametrize(
    ("origin", "canonical"),
    [
        ("ssh://alice@GIT.EXAMPLE:22/srv/project.git", "ssh://git.example/srv/project"),
        ("alice@git.example:/srv/project.git", "ssh://git.example/srv/project"),
        ("h:/srv/project.git", "ssh://h/srv/project"),  # a one-letter ssh alias, not a Windows drive
        ("ssh://alice@git.example/srv/project", "ssh://git.example/srv/project"),
        ("https://git.example/srv/project.git?key=fixture#part", "https://git.example/srv/project"),
        ("https://git.example/srv/project.git/", "https://git.example/srv/project"),
        ("https://git.example/srv/project/", "https://git.example/srv/project"),
    ],
)
def test_a_generic_host_keeps_its_transport_and_path(repo, origin, canonical):
    assert project.key(repo("work", origin)) == digest(canonical)


def test_a_generic_host_keeps_the_case_of_its_path(repo):
    # Such a server may tell two names apart by their case, so the key does too.
    assert project.key(repo("upper", "https://git.example/Team/Project")) != project.key(
        repo("lower", "https://git.example/team/project")
    )


def test_a_percent_sign_in_an_scp_path_is_a_literal_one(repo):
    # git decodes the path of an ssh:// URL and reads an scp-style path as written.
    scp = project.key(repo("scp", "git@git.example:/srv/project%20one.git"))
    assert scp != project.key(repo("space", "ssh://git@git.example/srv/project%20one.git"))
    assert scp == project.key(repo("percent", "ssh://git@git.example/srv/project%2520one.git"))


def test_a_directory_that_is_not_a_repository_has_no_project(tmp_path):
    assert project.key(tmp_path) is None


def test_a_repository_with_no_origin_has_no_project(repo):
    assert project.key(repo("work")) is None


@pytest.mark.parametrize(
    "origin",
    ["/path/to/project.git", "../project.git", "./local:project", "/odd://name", "file://host/path/project.git"],
)
def test_a_repository_whose_origin_is_not_on_a_network_has_no_project(repo, origin):
    assert project.key(repo("work", origin)) is None


@pytest.mark.parametrize(
    "origin",
    [
        "alice@git.example:Team/Project.git",
        "ssh://alice@git.example/~/Team/Project.git",
        "ssh://bob@git.example/%7E/Team/Project.git",
    ],
)
def test_a_home_relative_ssh_path_on_a_generic_host_raises(repo, origin):
    # The path depends on which account logs in, so two users' origins could name two repositories.
    with pytest.raises(ValueError, match="^Ambiguous Git SSH origin path$"):
        project.key(repo("work", origin))


@pytest.mark.parametrize(
    "origin",
    [
        "custom://git.example/Team/Project",
        "codecommit::us-east-1://my-repo",  # git's remote-helper form, `helper::address`
        "hg::https://git.example/Team/Project",
    ],
)
def test_an_unknown_transport_raises(repo, origin):
    with pytest.raises(ValueError, match="^Unsupported Git network transport$"):
        project.key(repo("work", origin))


def test_an_origin_git_would_not_read_as_a_path_never_reads_as_no_project(repo):
    # A colon before the first slash makes it a remote to git, whatever else is wrong with it.
    with pytest.raises(ValueError, match="^Invalid Git network origin$"):
        project.key(repo("work", "alice@git.example::Team/Project"))


@pytest.mark.parametrize(
    "origin",
    [
        "https://fixture-user:private-content@[private-host]/project",
        "https://fixture-user:private-content/project",  # no `@`, so the password sits where a port would
        "https://git.example",
        "https://github.com/",
        "https://git.example/.git",
        "https://git.example/",
    ],
)
def test_a_malformed_url_raises_without_the_origin_in_the_error(repo, origin):
    with pytest.raises(ValueError, match="^Invalid Git network origin$") as caught:
        project.key(repo("work", origin))
    # A parser's own error would quote the URL, credentials included, and travel with this one.
    assert caught.value.__context__ is None
    assert caught.value.__cause__ is None


def test_another_git_failure_raises_without_git_output(tmp_path):
    missing = tmp_path / "private-name"
    with pytest.raises(subprocess.CalledProcessError) as caught:
        project.key(missing)
    assert caught.value.stdout is None
    assert caught.value.stderr is None
    assert "private-name" not in str(caught.value)


@pytest.mark.parametrize(
    ("variable", "points_at"), [("GIT_DIR", ".git"), ("GIT_COMMON_DIR", ".git"), ("GIT_CONFIG", ".git/config")]
)
def test_git_environment_cannot_point_the_lookup_at_another_repository(repo, monkeypatch, variable, points_at):
    requested = repo("requested", "https://git.example/Team/Requested")
    other = repo("other", "https://git.example/Team/Other")
    monkeypatch.setenv(variable, str(other / points_at))
    assert project.key(requested) == digest("https://git.example/Team/Requested")


def test_a_repository_git_refuses_to_open_raises(repo, monkeypatch):
    # git refuses a repository another account owns. Its config command reports that as "no repository".
    work = repo("work", "https://github.com/Team/Project.git")
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    with pytest.raises(subprocess.CalledProcessError):
        project.key(work)


def test_an_origin_with_two_urls_is_keyed_by_the_one_git_fetches_from(repo):
    # A second URL is a common way to push to a mirror; git fetches from the first.
    work = repo("work", "https://github.com/Team/Project.git")
    git(work, "remote", "set-url", "--add", "origin", "https://gitlab.com/Team/Mirror.git")
    assert project.key(work) == digest("github.com/team/project")


def test_a_worktree_whose_repository_is_gone_raises(repo, tmp_path):
    # git's message for it starts like the one for a directory outside any repository.
    main = repo("main", "https://github.com/Team/Project.git")
    git(
        main,
        "-c",
        "user.name=fixture",
        "-c",
        "user.email=fixture@example.test",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "x",
    )
    git(main, "worktree", "add", "-q", str(tmp_path / "linked"))
    shutil.rmtree(main / ".git" / "worktrees" / "linked")
    with pytest.raises(subprocess.CalledProcessError):
        project.key(tmp_path / "linked")


def test_git_environment_cannot_hide_the_repository(repo, monkeypatch):
    # With the ceiling at the repository's root, git finds no repository from a directory inside it.
    work = repo("work", "https://github.com/Team/Project.git")
    (work / "src").mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(work))
    assert project.key(work / "src") == digest("github.com/team/project")


def test_a_url_rewrite_in_the_environment_does_not_change_the_key(repo, monkeypatch):
    # Holds because the configured value is read: `git remote get-url` would apply the rewrite.
    work = repo("work", "https://github.com/Team/Project.git")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "url.https://alternate.example/.insteadOf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "https://github.com/")
    assert project.key(work) == digest("github.com/team/project")


def test_the_session_key_is_the_declared_workspace_s(repo, declared, monkeypatch):
    monkeypatch.chdir(repo("launch", "https://github.com/Team/Launch"))
    monkeypatch.setenv("TERMINAL_CWD", str(repo("terminal", "https://github.com/Team/Terminal")))
    declared(repo("session", "https://github.com/Team/Session"))
    assert project.current() == digest("github.com/team/session")


def test_without_a_declared_workspace_the_session_key_is_the_terminal_directory_s(repo, monkeypatch):
    monkeypatch.chdir(repo("launch", "https://github.com/Team/Launch"))
    monkeypatch.setenv("TERMINAL_CWD", str(repo("terminal", "https://github.com/Team/Terminal")))
    assert project.current() == digest("github.com/team/terminal")


@pytest.mark.parametrize("placeholder", ["auto", "cwd", ".", "./"])
def test_a_terminal_directory_hermes_reads_as_not_configured_is_no_directory(repo, monkeypatch, placeholder):
    # Hermes's own file tools take these values of `terminal.cwd` to mean that none is set.
    monkeypatch.chdir(repo("launch", "https://github.com/Team/Launch"))
    monkeypatch.setenv("TERMINAL_CWD", placeholder)
    assert project.current() == digest("github.com/team/launch")


def test_with_neither_the_session_key_is_the_launch_directory_s(repo, monkeypatch):
    monkeypatch.chdir(repo("launch", "https://github.com/Team/Launch"))
    assert project.current() == digest("github.com/team/launch")


def test_a_declared_workspace_that_does_not_exist_raises_and_never_falls_back(repo, declared, tmp_path, monkeypatch):
    monkeypatch.chdir(repo("launch", "https://github.com/Team/Launch"))
    declared(tmp_path / "gone")
    with pytest.raises(subprocess.CalledProcessError):
        project.current()


# A stand-in for git, for the answers no test can make the real one give. It records the environment it
# was run in, then answers as STAND_IN says.
STAND_IN_GIT = """#!/bin/sh
env > "$STAND_IN_ENV"
case "$STAND_IN:$*" in
  mount:*) echo "fatal: not a git repository (or any parent up to mount point /)" >&2; exit 128 ;;
  *rev-parse*) echo .git; exit 0 ;;
  config:*) echo "error: private-name" >&2; exit 2 ;;
  *) exit 1 ;;
esac
"""


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """Put the stand-in first on PATH; returns what to call with a mode, giving the file its environment lands in."""
    folder = tmp_path / "stand-in"
    folder.mkdir()
    (folder / "git").write_text(STAND_IN_GIT, encoding="utf-8")
    (folder / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("STAND_IN_ENV", str(tmp_path / "environment"))

    def answer(mode):
        monkeypatch.setenv("STAND_IN", mode)
        return tmp_path / "environment"

    return answer


def test_git_runs_in_english_and_looks_across_filesystems(stand_in, tmp_path):
    seen = stand_in("no-origin")
    assert project.key(tmp_path) is None
    environment = seen.read_text(encoding="utf-8").splitlines()
    assert "LC_ALL=C" in environment  # the messages compared are the English ones
    assert "GIT_DISCOVERY_ACROSS_FILESYSTEM=1" in environment  # a repository may sit above a mount


def test_stopping_at_a_mount_boundary_raises(stand_in, tmp_path):
    # git's message for it starts like the one for finding nothing, and a repository may sit above.
    stand_in("mount")
    with pytest.raises(subprocess.CalledProcessError):
        project.key(tmp_path)


def test_a_failed_read_of_the_origin_raises_without_git_output(stand_in, tmp_path):
    stand_in("config")
    with pytest.raises(subprocess.CalledProcessError) as caught:
        project.key(tmp_path)
    assert caught.value.returncode == 2
    assert caught.value.stderr is None
    assert "private-name" not in str(caught.value)


def test_a_terminal_directory_that_does_not_exist_raises(repo, tmp_path, monkeypatch):
    monkeypatch.chdir(repo("launch", "https://github.com/Team/Launch"))
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path / "gone"))
    with pytest.raises(subprocess.CalledProcessError):
        project.current()
