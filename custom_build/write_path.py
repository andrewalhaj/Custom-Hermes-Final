"""The pattern filter on a fact the agent stores on purpose.

Its values are in `write_path.toml`, beside this module, read once when the module is imported: a file
that is missing, is not TOML or lacks a value stops the plugin from loading. A value of the wrong type is
not checked for; it refuses facts or raises at the first call, and never lets one through unfiltered.
"""

import pathlib
import re
import tomllib
from typing import Final

_CONFIG: Final = tomllib.loads(pathlib.Path(__file__).with_name("write_path.toml").read_text(encoding="utf-8"))
MIN_LENGTH: Final[int] = _CONFIG["min_length"]
NARRATION: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(pattern, re.IGNORECASE) for pattern in _CONFIG["narration"]
)


def refusal(text: str) -> str | None:
    """Why `text` is not stored, in words for the agent, or None when it passes.

    `text` is taken as given: the caller drops the surrounding whitespace first.
    """
    if len(text) < MIN_LENGTH:
        return f"shorter than {MIN_LENGTH} characters"
    if any(pattern.search(text) for pattern in NARRATION):
        return "narration, not a fact: it says how the agent felt or what it is about to do"
    return None
