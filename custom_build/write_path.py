"""The write path's values: the pattern filter on a fact the agent stores on purpose, when a new fact
supersedes a stored one, how the judge is asked to rerank what a search found, and its gate and support
check on a fact the extraction model proposes.

They are in `write_path.toml`, beside this module, read and checked once when the module is imported. A
file that is missing, is not TOML, or holds a value that would switch the filter off, break it, or make
every fact or no fact supersede its nearest, or leave the rerank without its question or its floor, or
the gate or the support check without its question or a value, stops the plugin from loading.
"""

import pathlib
import re
import tomllib
from typing import Final, NamedTuple, cast

from . import judge


class Values(NamedTuple):
    """What the file holds, checked."""

    min_length: int
    narration: tuple[re.Pattern[str], ...]
    supersede_similarity: float
    short_chars: int
    ask_judge_from: float
    judge_threshold: float
    same_subject: judge.Question
    supersedes: judge.Question
    rerank_floor: float
    rerank_question: judge.Question
    gate_drop_score: float
    gate_question: judge.Question
    support_threshold: float
    part_chars: int
    request_chars: int
    support_question: judge.Question


def _question(table: object, name: str, *, holds: tuple[str, ...] = ()) -> judge.Question:
    """The question in `table`, a TOML table, or a ValueError that calls it `name`. Its instructions must
    hold each of `holds`."""
    # The casts: `isinstance` proves a table and says nothing of its values, which the lines below check.
    asked = cast(dict[str, object], table) if isinstance(table, dict) else {}
    inner = asked.get("criteria")
    criteria = cast(dict[str, object], inner) if isinstance(inner, dict) else {}
    instructions, true, false = asked.get("instructions"), criteria.get("true"), criteria.get("false")
    if not isinstance(instructions, str) or not instructions or any(part not in instructions for part in holds):
        raise ValueError(
            f"write_path.toml: {name}.instructions must be text"
            + (f" with {' and '.join(holds)} in it" if holds else "")
        )
    if not isinstance(true, str) or not true or not isinstance(false, str) or not false:
        raise ValueError(f"write_path.toml: {name}.criteria needs text for true and for false")
    return judge.Question(instructions=instructions, true=true, false=false)


def load(path: pathlib.Path) -> Values:
    """The values in the file at `path`: the minimum length, the narration patterns, what `[supersede]`
    holds for a pair of facts, the floor and the question of `[rerank]`, the drop score and the question
    of `[gate]`, and the threshold, the two sizes and the question of `[support]`.

    Raises ValueError, with a message that begins "write_path.toml: " and says what is wrong, when
    `min_length` is not a whole number above 0, `narration` is not a list of at least one pattern,
    each of them text that is not empty, `supersede.similarity` is not a number above 0 and at most 1,
    `supersede.short_chars` is not a whole number above 0, `supersede.ask_judge_from` is not a number
    above 0 and at most `supersede.similarity`, `supersede.judge_threshold` is not a number above 0 and
    at most 1, either question of `supersede.questions`, `same_subject` and `supersedes`, lacks its
    instructions or the text of a criterion, `rerank.floor` is not a number above 0 and at most 1,
    `rerank.question` lacks instructions with `{note}` in them or the text of either criterion,
    `gate.drop_score` is not a number above 0 and under 1, `support.threshold` is not a number above 0
    and at most 1, `gate.question` lacks
    its instructions or the text of a criterion, `support.part_chars` is not a whole number above 0,
    `support.request_chars` is not a whole number of at least `support.part_chars`, or `support.question`
    lacks instructions with `{label}` and `{text}` in them or the text of either criterion. Not caught:
    the OSError of a file that cannot be read, tomllib's error for one that is not TOML, and `re.error`
    for a pattern that does not compile.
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
    ask_from: object = supersede.get("ask_judge_from")
    # At 0 every pair would go to the judge; above the similarity, none that it is meant for would.
    if not isinstance(ask_from, (int, float)) or isinstance(ask_from, bool) or not 0 < ask_from <= similarity:
        raise ValueError(
            "write_path.toml: supersede.ask_judge_from must be a number above 0 and at most supersede.similarity"
        )
    threshold: object = supersede.get("judge_threshold")
    # At 0 any answer of the judge's would supersede, and no probability is above 1.
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not 0 < threshold <= 1:
        raise ValueError("write_path.toml: supersede.judge_threshold must be a number above 0 and at most 1")
    table = supersede.get("questions")
    pair = cast(dict[str, object], table) if isinstance(table, dict) else {}
    same_subject = _question(pair.get("same_subject"), "supersede.questions.same_subject")
    supersedes = _question(pair.get("supersedes"), "supersede.questions.supersedes")
    table = config.get("rerank")
    rerank = cast(dict[str, object], table) if isinstance(table, dict) else {}
    floor: object = rerank.get("floor")
    # Above 1 no fact would pass; at 0 the judge's "no" would drop nothing.
    if not isinstance(floor, (int, float)) or isinstance(floor, bool) or not 0 < floor <= 1:
        raise ValueError("write_path.toml: rerank.floor must be a number above 0 and at most 1")
    table = config.get("gate")
    gate = cast(dict[str, object], table) if isinstance(table, dict) else {}
    drop_score: object = gate.get("drop_score")
    # At 0 every fact would be dropped; at 1 only a fact the judge gives no worth at all, and above it none.
    # A TOML boolean is 0 or 1 to Python, which the range refuses.
    if not isinstance(drop_score, (int, float)) or not 0 < drop_score < 1:
        raise ValueError("write_path.toml: gate.drop_score must be a number above 0 and under 1")
    table = config.get("support")
    support = cast(dict[str, object], table) if isinstance(table, dict) else {}
    supported: object = support.get("threshold")
    # At 0 any answer of the judge's would support a fact, and no probability is above 1.
    if not isinstance(supported, (int, float)) or isinstance(supported, bool) or not 0 < supported <= 1:
        raise ValueError("write_path.toml: support.threshold must be a number above 0 and at most 1")
    part_chars: object = support.get("part_chars")
    if not isinstance(part_chars, int) or isinstance(part_chars, bool) or part_chars < 1:
        raise ValueError("write_path.toml: support.part_chars must be a whole number above 0")
    request_chars: object = support.get("request_chars")
    # A request that could not hold one whole piece would be sent over its own limit.
    if not isinstance(request_chars, int) or isinstance(request_chars, bool) or request_chars < part_chars:
        raise ValueError("write_path.toml: support.request_chars must be a whole number of at least support.part_chars")
    return Values(
        min_length=min_length,
        narration=tuple(patterns),
        supersede_similarity=float(similarity),
        short_chars=short_chars,
        ask_judge_from=float(ask_from),
        judge_threshold=float(threshold),
        same_subject=same_subject,
        supersedes=supersedes,
        rerank_floor=float(floor),
        rerank_question=_question(rerank.get("question"), "rerank.question", holds=("{note}",)),
        gate_drop_score=float(drop_score),
        gate_question=_question(gate.get("question"), "gate.question"),
        support_threshold=float(supported),
        part_chars=part_chars,
        request_chars=request_chars,
        support_question=_question(support.get("question"), "support.question", holds=("{label}", "{text}")),
    )


_LOADED: Final = load(pathlib.Path(__file__).with_name("write_path.toml"))
MIN_LENGTH: Final = _LOADED.min_length
NARRATION: Final = _LOADED.narration
# A new fact supersedes its nearest current fact at this cosine similarity or above, when both texts are
# SHORT_CHARS characters or fewer.
SUPERSEDE_SIMILARITY: Final = _LOADED.supersede_similarity
SHORT_CHARS: Final = _LOADED.short_chars
# From this similarity up, a pair that does not supersede outright goes to the judge, and the new fact
# supersedes when both of the judge's answers reach JUDGE_THRESHOLD.
ASK_JUDGE_FROM: Final = _LOADED.ask_judge_from
JUDGE_THRESHOLD: Final = _LOADED.judge_threshold
SAME_SUBJECT: Final = _LOADED.same_subject
SUPERSEDES: Final = _LOADED.supersedes
# A fact the judge gives a lower probability of helping to answer the message is not given to the turn.
RERANK_FLOOR: Final = _LOADED.rerank_floor
RERANK_QUESTION: Final = _LOADED.rerank_question
# A fact the extraction model proposes is dropped when 1 minus the judge's probability that it is worth
# keeping is at GATE_DROP_SCORE or higher, and kept only when one part of the turn it came from supports
# it with a probability of SUPPORT_THRESHOLD or higher.
GATE_DROP_SCORE: Final = _LOADED.gate_drop_score
GATE_QUESTION: Final = _LOADED.gate_question
SUPPORT_THRESHOLD: Final = _LOADED.support_threshold
# Characters: a part of a turn longer than PART_CHARS is asked about in pieces of that size, and the parts
# in one request to the judge hold at most REQUEST_CHARS.
PART_CHARS: Final = _LOADED.part_chars
REQUEST_CHARS: Final = _LOADED.request_chars
SUPPORT_QUESTION: Final = _LOADED.support_question


def refusal(text: str) -> str | None:
    """Why `text` is not stored, in words for the agent, or None when it passes.

    `text` is taken as given: the caller drops the surrounding whitespace first.
    """
    if len(text) < MIN_LENGTH:
        return f"shorter than {MIN_LENGTH} characters"
    if any(pattern.search(text) for pattern in NARRATION):
        return "narration, not a fact: it says how the agent felt or what it is about to do"
    return None


def kept(worth_keeping: float, supported: float) -> bool:
    """Whether a proposed fact is kept, from the two probabilities `judge.keep` gives for it: the gate
    does not drop it, and one part of its turn supports it."""
    return 1 - worth_keeping < GATE_DROP_SCORE and supported >= SUPPORT_THRESHOLD
