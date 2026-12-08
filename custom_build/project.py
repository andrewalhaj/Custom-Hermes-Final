"""The project a fact belongs to: an opaque key derived from its repository's `origin`.

The key is a SHA-256 digest of the normalised origin, so it is the same on every machine that works in
the repository and the store never holds a URL. `None` means the workspace has no project. An origin that
cannot be keyed, a workspace that cannot be inspected and any other git failure raise: a caller that read
one as "no project" would write the fact into the wrong scope.
"""

import hashlib
import os
import re
import subprocess
from pathlib import Path, PureWindowsPath
from typing import Final
from urllib.parse import quote, unquote

from agent.runtime_cwd import resolve_agent_cwd, scope_terminal_cwd, scoped_session_cwd

_DEFAULT_PORTS: Final = {"http": 80, "https": 443, "ssh": 22, "git": 9418}
# Hosts where one repository answers on every transport under one path, so its spellings share a key.
_PUBLIC_HOSTS: Final = frozenset({"github.com", "gitlab.com", "bitbucket.org"})
# git's scp-style origin, `[user@]host:path`: a colon before any slash.
_SCP_ORIGIN: Final = re.compile(r"((?:[^@:/\\]+@)?(?:\[[^\]]+\]|[^@:/\\]+)):(?!:)(.+)", re.DOTALL)
# What git takes for a URL's scheme, or for the helper in its `helper::address` form; anything else in
# front of "://" is part of a path.
_URL_SCHEME: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9+.-]*:(?://|:)")
# scheme://[userinfo@]host[:port]/path, with any query or fragment left out of every group. Parsed here
# and not with urllib, whose errors quote the URL, credentials included.
_URL_ORIGIN: Final = re.compile(
    r"[^:]+://(?:[^/?#]*@)?(\[[0-9A-Fa-f:.]+\]|[^/?#@:\[\]]+)(?::(\d*))?(/[^?#]*)(?:[?#].*)?", re.DOTALL
)
# git's own variables that would point the lookup at another repository, or hide the one that is there.
_GIT_OVERRIDES: Final = ("GIT_DIR", "GIT_COMMON_DIR", "GIT_CONFIG", "GIT_CEILING_DIRECTORIES")
# Values of `terminal.cwd` that Hermes v0.23.1's own file tools (`tools/file_tools_paths.py`) take to mean
# no directory is configured.
_NO_TERMINAL_DIRECTORY: Final = frozenset({"", ".", "./", "auto", "cwd"})


def current() -> str | None:
    """The key of the active session's workspace, or None when it has no project.

    The workspace is the one the session declared, else the profile's terminal directory, else the directory
    Hermes resolves for the agent. A relative one is taken from the process's directory, as Hermes takes it.

    Raises: what `key` raises; CalledProcessError for a declared directory that does not exist, which is
        never replaced by the launch directory.
    """
    declared = scoped_session_cwd()
    if not declared:
        terminal = scope_terminal_cwd().strip()
        declared = "" if terminal in _NO_TERMINAL_DIRECTORY else terminal
    return key(Path(declared).expanduser() if declared else resolve_agent_cwd())


def key(cwd: Path) -> str | None:
    """The key of the repository holding `cwd`, or None.

    Spellings of one repository share a key: a trailing `/` or `.git` never changes it, and on a known
    public host neither does the transport or the letter case of the owner and repository names. Any other
    host keeps its transport and the case of its path.

    Returns: the key; None for a directory outside any repository, and for a repository whose origin is
        missing, a local path or a file URL.
    Raises: ValueError, with a fixed message that never carries the origin, for an origin that cannot be
        keyed: an unknown transport, a malformed URL, or an SSH path relative to a login's home on a host
        that is not a known public one. CalledProcessError, without git's output, for any other git failure.
        FileNotFoundError when git is not installed.
    """
    # git's messages are translated; the one compared below is the English one.
    env = {name: value for name, value in os.environ.items() if name not in _GIT_OVERRIDES}
    # Without the second, git stops looking at a mount boundary, with a repository perhaps above it.
    env |= {"LC_ALL": "C", "GIT_DISCOVERY_ACROSS_FILESYSTEM": "1"}

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=False, env=env)

    # Asked first, because the config command also answers "no repository" for one git refuses to open,
    # such as a checkout another account owns. This command fails on such a repository instead.
    found = git("rev-parse", "--git-dir")
    # Only git's message for finding nothing, here or in any parent. Its message for a repository whose
    # git directory is gone, a worktree's above all, starts the same and ends in a path; so does the one
    # for stopping at a mount boundary.
    if found.returncode == 128 and found.stderr.startswith("fatal: not a git repository (or any of the parent"):
        return None
    if found.returncode != 0:
        raise subprocess.CalledProcessError(found.returncode, ["git", "rev-parse", "--git-dir"])
    # The configured value, not `git remote get-url`: a URL rewrite must not move a repository's facts.
    # Every value, to take the first: git fetches from it, and `--get` alone answers with the last.
    origin = git("config", "--local", "--get-all", "remote.origin.url")
    if origin.returncode == 1 and not origin.stderr.strip():  # the repository has no origin
        return None
    if origin.returncode != 0:
        raise subprocess.CalledProcessError(
            origin.returncode, ["git", "config", "--local", "--get-all", "remote.origin.url"]
        )
    canonical = _canonical(origin.stdout.partition("\n")[0].strip())
    return None if canonical is None else hashlib.sha256(canonical.encode()).hexdigest()


def _canonical(origin: str) -> str | None:
    """One spelling for every origin that names the same repository, or None for one not on a network."""
    relative_scp = False
    if _URL_SCHEME.match(origin) is None:
        # git's own test for a path: no colon before the first slash. Only git for Windows also reads
        # `c:/path` as a drive; elsewhere that is ssh to a host named `c`.
        if ":" not in origin.split("/", 1)[0] or (os.name == "nt" and PureWindowsPath(origin).is_absolute()):
            return None
        scp = _SCP_ORIGIN.fullmatch(origin)
        if scp is None:
            raise ValueError("Invalid Git network origin")
        authority: str = scp.group(1)
        path: str = scp.group(2)
        relative_scp = not path.startswith("/")
        # git reads an scp-style path as written and decodes the path of an ssh:// URL.
        origin = f"ssh://{authority}/{quote(path.lstrip('/'), safe='/')}"

    scheme = origin.partition("://")[0].lower()
    if scheme in ("git+ssh", "ssh+git"):  # git's own aliases of ssh
        scheme = "ssh"
    if scheme == "file":  # git opens file://host/path as a local path
        return None
    if scheme not in _DEFAULT_PORTS:
        raise ValueError("Unsupported Git network transport")
    url = _URL_ORIGIN.fullmatch(origin)
    if url is None:
        raise ValueError("Invalid Git network origin")
    host: str = url.group(1).lower()
    port_text: str | None = url.group(2)
    url_path: str = url.group(3)

    default_port = not port_text or int(port_text) == _DEFAULT_PORTS[scheme]
    public = host in _PUBLIC_HOSTS and default_port
    # `~` and a relative scp path start at the home of whoever logs in, so two users' origins could name
    # two repositories. A known public host has one namespace for every login.
    if scheme == "ssh" and (unquote(url_path).lstrip("/").startswith("~") or (relative_scp and not public)):
        raise ValueError("Ambiguous Git SSH origin path")
    # A trailing slash and `.git` are spellings of the same repository on every host.
    name = url_path.rstrip("/").removesuffix(".git").rstrip("/")
    if not name:
        raise ValueError("Invalid Git network origin")
    if public:
        # These hosts tell no two names apart by their case. Another server may, so its case is kept.
        return f"{host}/{name.strip('/').lower()}"
    return f"{scheme}://{host}{'' if default_port else f':{port_text}'}{name}"
