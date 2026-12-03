"""The write path's values: the pattern filter on a fact the agent stores on purpose, and when a new fact
supersedes a stored one.

They are in `write_path.toml`, beside this module, read and checked once when the module is imported. A
file that is missing, is not TOML, or holds a value that would switch the filter off, break it, or make
every fact or no fact supersede its nearest stops the plugin from loading.
"""

import pathlib
import re
import tomllib
from typing import Final, cast


def load(path: pathlib.Path) -> tuple[int, tuple[re.Pattern[str], ...], float, int]:
    """The minimum length, the narration patterns, and the similarity and the short length of
    `[supersede]`, in the file at `path`.

    Raises ValueError, with a message that begins "write_path.toml: " and says what is wrong, when
    `min_length` is not a whole number above 0, `narration` is not a list of at least one pattern,
    each of them text that is not empty, `supersede.similarity` is not a number above 0 and at most 1,
    or `supersede.short_chars` is not a whole number above 0. Not caught: the OSError of a file that
    cannot be read, tomllib's error for one that is not TOML, and `re.error` for a pattern that does not
    compile.
    """
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    min_length: object = config.get("min_length")
    # A TOML boolean is an int to Python, and `true` would read as a length of 1.
    if not isinstance(min_length, int) or isinstance(min_length, bool) or min_length < 1:
        raise ValueError("write_path.toml: min_length must be a whole number above 0")
    narration: object = config.get("narration")
    if not isinstance(narration, list) or not narration:
        raise ValueError("write_path.toml: narration must be a list of at least one pattern")
    patterns: list[re.Pattern[str]] = []
    # The cast: `isinstance` proves a list and says nothing of what it holds, which the loop checks.
    for pattern in cast(list[object], narration):
        if not isinstance(pattern, str) or not pattern:  # an empty pattern matches every text
            raise ValueError("write_path.toml: each narration pattern must be text that is not empty")
        # MULTILINE, so that a pattern anchored with `^` also finds narration that begins a later line.
        patterns.append(re.compile(pattern, re.IGNORECASE | re.MULTILINE))
    table: object = config.get("supersede")
    # The cast: `isinstance` proves a table and says nothing of its values, which the lines below check.
    supersede = cast(dict[str, object], table) if isinstance(table, dict) else {}
    similarity: object = supersede.get("similarity")
    # At 0 every fact would supersede its nearest, and no cosine is above 1.
    if not isinstance(similarity, (int, float)) or isinstance(similarity, bool) or not 0 < similarity <= 1:
        raise ValueError("write_path.toml: supersede.similarity must be a number above 0 and at most 1")
    short_chars: object = supersede.get("short_chars")
    if not isinstance(short_chars, int) or isinstance(short_chars, bool) or short_chars < 1:
        raise ValueError("write_path.toml: supersede.short_chars must be a whole number above 0")
    return min_length, tuple(patterns), float(similarity), short_chars


_LOADED: Final = load(pathlib.Path(__file__).with_name("write_path.toml"))
MIN_LENGTH: Final = _LOADED[0]
NARRATION: Final = _LOADED[1]
# A new fact supersedes its nearest live fact at this cosine similarity or above, when both texts are
# SHORT_CHARS characters or fewer.
SUPERSEDE_SIMILARITY: Final = _LOADED[2]
SHORT_CHARS: Final = _LOADED[3]


def refusal(text: str) -> str | None:
    """Why `text` is not stored, in words for the agent, or None when it passes.

    `text` is taken as given: the caller drops the surrounding whitespace first.
    """
    if len(text) < MIN_LENGTH:
        return f"shorter than {MIN_LENGTH} characters"
    if any(pattern.search(text) for pattern in NARRATION):
        return "narration, not a fact: it says how the agent felt or what it is about to do"
    return None
