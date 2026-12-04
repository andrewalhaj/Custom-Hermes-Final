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


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect is not followed: the request carries the key and the text, and urllib would send both on
    to whatever address the answer names. The redirect's own status then reaches the caller as an error."""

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

    One request to the judge at `url`, as `model`, with `key`: the message is the state, and each note is
    in a question of its own, `question` with the note's text in place of `{note}` in its instructions.
    The message and each note go through the forced redaction first, as `failures.redact` gives it. No
    request is made for no notes. The connect and each read wait at most `timeout` seconds; looking the
    host's name up is not bounded, and neither is an answer that keeps arriving slowly.

    Raises Timeout when the judge does not answer in time; Failed when it cannot be reached, answers with
    an error status or a redirect, or does not answer with one probability from 0 to 1 for each note;
    ValueError, before anything is sent, when `url` is not an `http://` or `https://` address. An
    ImportError when Hermes's redactor cannot be imported is not caught, and nothing is sent.
    """
    if not url.startswith(("http://", "https://")):
        raise ValueError("the judge's address is not an http or https address")
    if not notes:
        return []
    criteria = {"true": question["true"], "false": question["false"]}
    questions = {
        f"c{place}": {
            "type": "noul",
            "instructions": question["instructions"].replace("{note}", failures.redact(note)),
            "criteria": criteria,
        }
        for place, note in enumerate(notes)
    }
    answer = _ask(
        url, {"model": model, "state": {"message": failures.redact(message)}, "questions": questions}, key, timeout
    )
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


def _ask(url: str, body: dict[str, object], key: str, timeout: float) -> object:
    """What the judge at `url` answers to `body`, as parsed JSON. Raises Timeout for a request that times
    out, and Failed for one that fails, is answered with an error status, or with something that is not
    JSON."""
    request = urllib.request.Request(
        url + "/v1/systemone",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    failed = ""
    answer: object = None
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            answer = json.load(response)
    # A timeout while the answer is read is a TimeoutError; one while connecting is urllib's URLError
    # around it. Each is noted here and raised below, outside the handler: the error names the address and
    # can quote what was sent or answered, and an exception raised in here would carry it as its context.
    except TimeoutError:
        failed = "judge.timeout"
    except urllib.error.URLError as error:
        failed = "judge.timeout" if isinstance(error.reason, TimeoutError) else "judge.error"
    # Any other failure to connect or to read is an OSError; an answer cut off or garbled as it is read
    # is http.client's; one that is not JSON, or not text, is a ValueError.
    except (OSError, http.client.HTTPException, ValueError):
        failed = "judge.error"
    if failed == "judge.timeout":
        raise Timeout("the judge did not answer in time")
    if failed:
        raise Failed("the judge did not answer the request")
    return answer
