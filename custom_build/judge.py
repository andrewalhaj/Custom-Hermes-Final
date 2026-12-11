"""The judge: a hosted model that answers typed questions about a state with a probability for each.

Every failure is raised with its catalog code, and with a message that holds nothing that was sent, no
address, no key and nothing the judge answered: a caller records the code and answers with it. What the
probabilities mean for a decision is the caller's, in code.
"""

import http.client
import json
import urllib.error
import urllib.request
from typing import ClassVar, Final, NamedTuple, TypedDict, cast

from . import failures

URL: Final = "https://api.typesafe.ai"
# Seconds one request to the judge may take.
DEADLINE: Final = 2.0
# The judge's name for a request over one of its context limits, in the body of its refusal.
_OVER_CONTEXT: Final = "max_tokens_exceeded"
# What a part of a turn is called in the support check's question.
MESSAGE_LABEL: Final = "the user's message"
RESULT_LABEL: Final = "a tool result"


class At(NamedTuple):
    """Where the judge is and how it is asked: its address, the model's name, and the key."""

    url: str
    model: str
    key: str


class Question(TypedDict):
    """The wording of one yes-or-no question: what is asked, and what counts as yes and as no."""

    instructions: str
    true: str
    false: str


class Verdict(NamedTuple):
    """What the judge says of a fact proposed from one turn.

    Attributes:
        worth: the probability that it is worth keeping.
        supported: the highest probability, of the parts asked about, that a part of the turn states it.
        stated_by: the part that reached the threshold it was asked against, MESSAGE_LABEL or RESULT_LABEL, or
            None when none did.
        requests: the requests it took.
    """

    worth: float
    supported: float
    stated_by: str | None
    requests: int


class Timeout(Exception):
    """The judge did not answer in time. `code` is the catalog code."""

    code: ClassVar[str] = "judge.timeout"

    def __init__(self, why: str) -> None:
        super().__init__(f"{self.code}: {why}")


class Failed(Exception):
    """The judge could not be asked, refused, or did not give what was asked for. `code` is the catalog code."""

    code: ClassVar[str] = "judge.error"

    def __init__(self, why: str) -> None:
        super().__init__(f"{self.code}: {why}")


class Refused(Failed):
    """The judge refused the request as over its context, which the same request would get again.

    A Failed, with its code: a caller that does not tell them apart treats it as any other failure.
    """


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is not followed: its own status reaches the caller as an error.

    The request carries the key and the text, and urllib would send both on to the address the answer names.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> None:
        return None


_OPENER: Final = urllib.request.build_opener(_NoRedirect)


def relevance(
    message: str, notes: list[str], question: Question, *, url: str, key: str, model: str, timeout: float
) -> list[float]:
    """The judge's probability that each of `notes` helps answer `message`, in the notes' order.

    One request to the judge at `url`, as `model`, with `key`: the message is the state, and each note is in
    a question of its own, `question` with the note's text in place of `{note}` in its instructions. The
    message and each note go through `failures.redact` first. No request is made for no notes. The connect and each read
    wait at most `timeout` seconds; looking the host's name up is not bounded, and neither is an answer that
    keeps arriving slowly.

    Raises:
        Timeout (judge.timeout): the judge does not answer in time.
        Failed (judge.error): it cannot be reached, answers with an error status or a redirect, or does not
            answer with one probability from 0 to 1 for each note.
        Refused, a Failed: it refuses the request as over its context.
        ValueError: `url` is not an `http://` or `https://` address. Raised before anything is sent.
    """
    _check(url)
    if not notes:
        return []
    criteria = {"true": question["true"], "false": question["false"]}
    questions: dict[str, object] = {
        f"c{place}": {
            "type": "noul",
            "instructions": question["instructions"].replace("{note}", failures.redact(note)),
            "criteria": criteria,
        }
        for place, note in enumerate(notes)
    }
    return _probabilities(url, {"message": failures.redact(message)}, questions, key, model, timeout)


def supersede(
    stored: str,
    new: str,
    same_subject: Question,
    supersedes: Question,
    *,
    url: str,
    key: str,
    model: str,
    timeout: float,
) -> tuple[float, float]:
    """The judge's two probabilities about a stored fact and a new one.

    They are that the two are about the same subject, and that the new one replaces what the stored one
    says. One request, as for `relevance`: the two texts are the state, as `stored` and `new`, redacted
    first, and the questions are asked as worded.

    Raises: what `relevance` raises.
    """
    questions: dict[str, object] = {
        name: {
            "type": "noul",
            "instructions": question["instructions"],
            "criteria": {"true": question["true"], "false": question["false"]},
        }
        for name, question in (("same_subject", same_subject), ("supersedes", supersedes))
    }
    state = {"stored": failures.redact(stored), "new": failures.redact(new)}
    same, replaces = _probabilities(url, state, questions, key, model, timeout)
    return same, replaces


def keep(
    fact: str,
    message: str,
    tool_results: list[str],
    worth_keeping: Question,
    supports: Question,
    *,
    drop_score: float,
    support_threshold: float,
    part_chars: int,
    url: str,
    key: str,
    model: str,
    timeout: float,
) -> Verdict:
    """The judge's verdict on whether a fact proposed from one turn is worth keeping and a part of the turn states it.

    `worth_keeping` is asked first, as worded, with the fact alone as the state. No part is asked about when
    1 minus the fact's worth is at `drop_score` or higher. Otherwise `supports` is asked once for each part,
    `message` and then each of `tool_results`, an empty one left out, in a request of its own whose state is
    the fact and that part, as `part`. A part longer than `part_chars` characters is asked about in pieces
    of that size, and the asking stops with the first part that reaches `support_threshold`. The question's
    instructions get MESSAGE_LABEL or RESULT_LABEL in place of `{label}`, and never a part's text: a part is
    text from outside, which inside a question could pass for the question. The fact and each part are
    redacted first, before a part is cut.

    Returns: the Verdict. Its support is the highest of the parts asked about so far, and 0.0 when the gate
        dropped the fact or the turn has no part.
    Raises: what `relevance` raises, for any of the requests, and gives no verdict then.
    """
    state = {"fact": failures.redact(fact)}
    gate: dict[str, object] = {
        "worth_keeping": {
            "type": "noul",
            "instructions": worth_keeping["instructions"],
            "criteria": {"true": worth_keeping["true"], "false": worth_keeping["false"]},
        }
    }
    (worth,) = _probabilities(url, state, gate, key, model, timeout)
    supported, requests = 0.0, 1
    if 1 - worth >= drop_score:
        return Verdict(worth, supported, None, requests)
    criteria = {"true": supports["true"], "false": supports["false"]}
    for label, part in ((MESSAGE_LABEL, message), *((RESULT_LABEL, result) for result in tool_results)):
        text = failures.redact(part)
        question: dict[str, object] = {
            "supports": {
                "type": "noul",
                "instructions": supports["instructions"].replace("{label}", label),
                "criteria": criteria,
            }
        }
        for at in range(0, len(text), part_chars):
            (answer,) = _probabilities(
                url, {**state, "part": text[at : at + part_chars]}, question, key, model, timeout
            )
            supported, requests = max(supported, answer), requests + 1
            if supported >= support_threshold:
                return Verdict(worth, supported, label, requests)
    return Verdict(worth, supported, None, requests)


def digest_worth(digest: str, worth_keeping: Question, *, url: str, key: str, model: str, timeout: float) -> float:
    """The judge's probability that a session's digest is worth keeping.

    One request, `worth_keeping` as worded, with the digest alone as the state, through `failures.redact`
    first.

    Raises: what `relevance` raises, and gives no probability then.
    """
    question: dict[str, object] = {
        "worth_keeping": {
            "type": "noul",
            "instructions": worth_keeping["instructions"],
            "criteria": {"true": worth_keeping["true"], "false": worth_keeping["false"]},
        }
    }
    (worth,) = _probabilities(url, {"digest": failures.redact(digest)}, question, key, model, timeout)
    return worth


def _probabilities(
    url: str, state: dict[str, str], questions: dict[str, object], key: str, model: str, timeout: float
) -> list[float]:
    """The judge's probability for each of `questions` about `state`, in the questions' order."""
    _check(url)
    answer = _ask(url, {"model": model, "state": state, "questions": questions}, key, timeout)
    # The casts in this module each follow an `isinstance` that proves a container and says nothing of
    # what it holds, which the lines after it check.
    given = cast(dict[str, object], answer).get("answers") if isinstance(answer, dict) else None
    answers = cast(dict[str, object], given) if isinstance(given, dict) else {}
    probabilities: list[float] = []
    for name in questions:
        one = answers.get(name)
        noul = cast(dict[str, object], one).get("noul") if isinstance(one, dict) else None
        # A bool is an int to Python, and JSON as Python reads it has NaN, which no comparison admits.
        if isinstance(noul, bool) or not isinstance(noul, (int, float)) or not 0 <= noul <= 1:
            raise Failed("the judge did not answer with a probability for each question")
        probabilities.append(float(noul))
    return probabilities


def _check(url: str) -> None:
    """Raise ValueError for an address urllib would open as a file, or could not open at all.

    urllib's own error for an address with no scheme quotes the address.
    """
    if not url.startswith(("http://", "https://")):
        raise ValueError("the judge's address is not an http or https address")


def _ask(url: str, body: dict[str, object], key: str, timeout: float) -> object:
    """What the judge at `url` answers to `body`, as parsed JSON.

    Raises Timeout; Refused when the judge refuses the request as over its context; Failed for any other failure.
    """
    request = urllib.request.Request(
        url + "/v1/systemone",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    failed = ""
    answer: object = None
    refusal: urllib.error.HTTPError | None = None
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            answer = json.load(response)
    # A timeout while the answer is read is a TimeoutError; one while connecting is urllib's URLError
    # around it. Each is noted here and raised below, outside the handler: the error names the address and
    # can quote what was sent or answered, and an exception raised in here would carry it as its context.
    except TimeoutError:
        failed = "judge.timeout"
    except urllib.error.HTTPError as error:
        failed = "judge.error"
        # A 400 is kept to be read below: its body says whether the same request would be refused again.
        if error.code == 400:
            refusal = error
        else:
            error.close()
    except urllib.error.URLError as error:
        failed = "judge.timeout" if isinstance(error.reason, TimeoutError) else "judge.error"
    # Any other failure to connect or to read is an OSError; an answer cut off or garbled as it is read
    # is http.client's; one that is not JSON, or not text, is a ValueError.
    except (OSError, http.client.HTTPException, ValueError):
        failed = "judge.error"
    told: object = None
    if refusal is not None:
        try:
            told = json.load(refusal)
        except (OSError, http.client.HTTPException, ValueError):
            # A refusal that cannot be read is not known to repeat, so it stays an ordinary failure.
            failed = "judge.error"
        finally:
            refusal.close()
    detail = cast(dict[str, object], told).get("detail") if isinstance(told, dict) else None
    # Only the judge's own name for the cause is read: the rest of the body is its text, and can repeat the request's.
    if isinstance(detail, dict) and cast(dict[str, object], detail).get("error_type") == _OVER_CONTEXT:
        raise Refused("the judge refused the request as over its context")
    if failed == "judge.timeout":
        raise Timeout("the judge did not answer in time")
    if failed:
        raise Failed("the judge did not answer the request")
    return answer
