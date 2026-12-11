"""The write path's values, read from `write_path.toml` and checked.

They are the pattern filter on a fact the agent stores on purpose, when a new fact supersedes a stored
one, how the judge is asked to rerank what a search found, its gate and support check on a fact the
extraction model proposes, how long a session is before it gets a digest, how much of one message its
digest's transcript holds, and what the judge is asked about a digest. They are in `write_path.toml`,
beside this module, read and checked once when the module is imported. A file that is
missing, is not TOML, or holds a value `load` refuses stops the plugin from loading: such a value would
switch a check off, break it, or leave the judge without a question.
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
    support_question: judge.Question
    long_session: int
    message_chars: int
    message_head: int
    message_tail: int
    digest_question: judge.Question


def _question(table: object, name: str, *, holds: tuple[str, ...] = ()) -> judge.Question:
    """The question in `table`, a TOML table, or a ValueError that calls it `name`.

    Its instructions must hold each of `holds`.
    """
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
    """The values in the file at `path`, each checked.

    Raises: ValueError, with a message that begins "write_path.toml: " and says what is wrong, when a value
        is missing or is not:
        `min_length`, `supersede.short_chars`, `support.part_chars`, `digest.long_session`,
            `digest.message_chars`, `digest.message_head`, `digest.message_tail`: a whole number above 0,
            the last two together under `digest.message_chars`.
        `narration`: a list of at least one pattern, each of them text that is not empty.
        `supersede.similarity`, `supersede.judge_threshold`, `rerank.floor`, `support.threshold`: a number
            above 0 and at most 1. `supersede.ask_judge_from`: above 0 and at most `supersede.similarity`.
            `gate.drop_score`: above 0 and under 1.
        Each question, `supersede.questions.same_subject` and `.supersedes`, `rerank.question`,
            `gate.question`, `support.question` and `digest.question`: its instructions and the text of each
            criterion, with `{note}` in the rerank's instructions and `{label}` in the support check's.
        Also the OSError of a file that cannot be read, tomllib's error for one that is not TOML, and
        `re.error` for a pattern that does not compile.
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
    table = config.get("digest")
    digest = cast(dict[str, object], table) if isinstance(table, dict) else {}
    long_session: object = digest.get("long_session")
    # At 0 every session would get a digest, the ones with nothing in them too.
    if not isinstance(long_session, int) or isinstance(long_session, bool) or long_session < 1:
        raise ValueError("write_path.toml: digest.long_session must be a whole number above 0")
    bound: dict[str, int] = {}
    for name in ("message_chars", "message_head", "message_tail"):
        size: object = digest.get(name)
        # At 0: every message would be bounded, one would lose its start, or, for the end, be sent whole
        # again after its start and the note, since the last 0 characters of a text are all of it.
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            raise ValueError(f"write_path.toml: digest.{name} must be a whole number above 0")
        bound[name] = size
    # Otherwise a message just over the bound would be sent whole and with a note that says it was cut.
    if bound["message_head"] + bound["message_tail"] >= bound["message_chars"]:
        raise ValueError(
            "write_path.toml: digest.message_head and digest.message_tail must together be under digest.message_chars"
        )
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
        support_question=_question(support.get("question"), "support.question", holds=("{label}",)),
        long_session=long_session,
        message_chars=bound["message_chars"],
        message_head=bound["message_head"],
        message_tail=bound["message_tail"],
        digest_question=_question(digest.get("question"), "digest.question"),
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
# Characters: a part of a turn longer than PART_CHARS is asked about in pieces of that size.
PART_CHARS: Final = _LOADED.part_chars
SUPPORT_QUESTION: Final = _LOADED.support_question
# Messages, its system prompts not counted: a session of this many or more gets a digest at its end.
LONG_SESSION: Final = _LOADED.long_session
# Characters: a message of a digest's transcript over MESSAGE_CHARS is sent as its first MESSAGE_HEAD and its
# last MESSAGE_TAIL.
MESSAGE_CHARS: Final = _LOADED.message_chars
MESSAGE_HEAD: Final = _LOADED.message_head
MESSAGE_TAIL: Final = _LOADED.message_tail
# What the judge is asked about a session's digest, which is dropped at GATE_DROP_SCORE as a fact is.
DIGEST_QUESTION: Final = _LOADED.digest_question


def refusal(text: str) -> str | None:
    """Why `text` is not stored, in words for the agent, or None when it passes.

    `text` is taken as given: the caller drops the surrounding whitespace first.
    """
    if len(text) < MIN_LENGTH:
        return f"shorter than {MIN_LENGTH} characters"
    if any(pattern.search(text) for pattern in NARRATION):
        return "narration, not a fact: it says how the agent felt or what it is about to do"
    return None


def keeps_digest(worth_keeping: float) -> bool:
    """Whether a session's digest is kept, from the probability `judge.digest_worth` gives for it.

    It is kept when the gate does not drop it. A digest has no support check.
    """
    return 1 - worth_keeping < GATE_DROP_SCORE


def kept(worth_keeping: float, supported: float) -> bool:
    """Whether a proposed fact is kept, from the two probabilities `judge.keep` gives for it.

    It is kept when the gate does not drop it and one part of its turn supports it.
    """
    return 1 - worth_keeping < GATE_DROP_SCORE and supported >= SUPPORT_THRESHOLD
