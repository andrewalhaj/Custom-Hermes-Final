"""Embedding through one model on an Ollama: the build it serves, a vector for each text, and the
vector a store may keep.

Every failure is raised with its catalog code, and with a message that holds nothing that was sent, no
address and nothing the Ollama answered: a caller records the code and answers with it. There is no
substitute model: an Ollama that cannot embed means no vector.
"""

import http.client
import json
import sys
import urllib.request
from typing import ClassVar, Final, cast

import psycopg
from psycopg.rows import TupleRow

from . import failures

MODEL: Final = "qwen3-embedding:4b"
# The size of the model's vectors, which the store's column and its index are made for.
DIMENSIONS: Final = 2560
# How long each connect to the Ollama and each read from it may take for a caller inside a turn: the
# two tools, the mirror, the queue's retry and recall. It does not bound a request as a whole, nor the
# three a fact takes: `embed` says what is left.
EMBED_SECONDS: Final = 5.0
# A request carries the text it embeds, and the Ollama is on this machine or on the tailnet, so no request
# goes through a proxy the environment or the system names.
_DIRECT: Final = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Unavailable(Exception):
    """The Ollama could not be asked, or did not give what was asked for. `code` is the catalog code."""

    code: ClassVar[str] = "embed.unavailable"

    def __init__(self, why: str) -> None:
        super().__init__(f"{self.code}: {why}")


class Mismatch(Exception):
    """The Ollama answered as some other model would. `code` is the catalog code."""

    code: ClassVar[str] = "embed.model_mismatch"

    def __init__(self, why: str) -> None:
        super().__init__(f"{self.code}: {why}")


def build(url: str, *, timeout: float) -> str:
    """The build of the model that the Ollama at `url` serves, as it is stored with each of its vectors:
    `<model>@sha256:<digest>`, from the Ollama's list of models.

    Raises Unavailable when the Ollama cannot be asked or does not list the model, and ValueError when
    `url` is not an `http://` or `https://` address. `timeout` is as for `embed`.
    """
    answer = _ask(url, "/api/tags", None, timeout=timeout)
    # The casts in this module each follow an `isinstance` that proves a container and says nothing of
    # what it holds, which the lines after it check.
    models = cast(dict[str, object], answer).get("models") if isinstance(answer, dict) else None
    for model in cast(list[object], models) if isinstance(models, list) else []:
        if isinstance(model, dict):
            entry = cast(dict[str, object], model)
            digest = entry.get("digest")
            if entry.get("name") == MODEL and isinstance(digest, str) and digest:
                return f"{MODEL}@sha256:{digest}"
    raise Unavailable("the Ollama does not list the model")


def embed(url: str, texts: list[str], *, timeout: float) -> list[list[float]]:
    """One vector of DIMENSIONS numbers for each of `texts`, in their order, from the Ollama at `url`.

    The texts go to wherever `url` is, which may be another machine, so each goes through the forced
    redaction first, as `failures.redact` gives it: the vector is of the text with its secrets masked,
    which is also how a fact is stored. Each connect and each read waits at most `timeout` seconds. Looking the host's
    name up is not bounded, and neither is an answer that keeps arriving slowly, so a caller that
    cannot wait bounds the whole call itself.

    Raises Unavailable when the Ollama cannot be asked, or does not answer with one vector of finite
    numbers for each text, as when a text is longer than the model takes; Mismatch when a vector is not
    DIMENSIONS numbers long, which is another model's answer; ValueError, before anything is sent, when
    `url` is not an `http://` or `https://` address. An ImportError when Hermes's redactor cannot be
    imported is not caught, and nothing is sent.
    """
    # Without `truncate` off, Ollama embeds the start of a text longer than the model takes and answers
    # as if it had embedded all of it.
    masked = [failures.redact(text) for text in texts]
    answer = _ask(url, "/api/embed", {"model": MODEL, "input": masked, "truncate": False}, timeout=timeout)
    given = cast(dict[str, object], answer).get("embeddings") if isinstance(answer, dict) else None
    if not isinstance(given, list) or len(cast(list[object], given)) != len(texts):
        raise Unavailable("the Ollama did not answer with one vector for each text")
    vectors: list[list[float]] = []
    for vector in cast(list[object], given):
        if not isinstance(vector, list) or not all(_is_number(number) for number in cast(list[object], vector)):
            raise Unavailable("the Ollama answered with something that is not a vector of numbers")
        if len(cast(list[object], vector)) != DIMENSIONS:
            raise Mismatch(f"the Ollama answered with a vector that is not {DIMENSIONS} numbers long")
        vectors.append(cast(list[float], vector))
    return vectors


def for_store(conn: psycopg.Connection[TupleRow], url: str, text: str, *, timeout: float) -> tuple[list[float], str]:
    """The vector of `text` and the build that made it, for a fact about to be written through `conn`, or
    for a query about to be searched through it.

    A store keeps one build's vectors, because another build's cannot be compared with them. The store's
    build is the one its facts record: a store with no fact, or none that has a vector, holds no build
    yet. The Ollama is asked for its build before the vector and after it, so each call makes three
    requests, each bounded by `timeout` as `embed` says.

    Raises Mismatch when the store holds a vector from a build other than the Ollama's, before anything
    is sent to be embedded, or when the Ollama's build is another one once the vector is made; and what
    `build` and `embed` raise. Not caught: an error from the store.
    """
    served = build(url, timeout=timeout)
    other = conn.execute(
        "select embedding_model from memory.facts where embedding_model <> %s limit 1", (served,)
    ).fetchone()
    if other is not None:
        raise Mismatch(f"the Ollama serves {served}; the store holds vectors from {other[0]}")
    (vector,) = embed(url, [text], timeout=timeout)
    # A model replaced while the vector was made: the vector is one build's or the other's.
    if (now := build(url, timeout=timeout)) != served:
        raise Mismatch(f"the Ollama's build changed from {served} to {now} while the vector was made")
    return vector, served


def _is_number(value: object) -> bool:
    # JSON as Python reads it has NaN, the infinities and whole numbers of any size, none of which a vector
    # column takes. The comparison is false for each of them, and never converts a whole number.
    largest = sys.float_info.max
    return isinstance(value, (int, float)) and not isinstance(value, bool) and -largest <= value <= largest


def _ask(url: str, path: str, body: dict[str, object] | None, *, timeout: float) -> object:
    """What the Ollama at `url` answers on `path`, as parsed JSON. Raises Unavailable for a request that
    fails, times out, is answered with an error status, or is answered with something that is not JSON."""
    # Checked here, with a message of its own: urllib would open a file or an ftp address too, and its
    # error for an address with no scheme quotes the address.
    if not url.startswith(("http://", "https://")):
        raise ValueError("the Ollama's address is not an http or https address")
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    failed = ""
    answer: object = None
    try:
        with _DIRECT.open(request, timeout=timeout) as response:
            answer = json.load(response)
    # urllib's errors, an error status among them, and a timeout are OSError; an answer cut off or
    # garbled as it is read is http.client's; one that is not JSON, or not text, is a ValueError.
    except (OSError, http.client.HTTPException, ValueError):
        # Noted here and raised below, outside this handler: the error names the address and can quote
        # what was sent or answered, and an exception raised in here would carry it as its context.
        failed = "embed.unavailable"
    if failed:
        raise Unavailable("the Ollama did not answer the request")
    return answer
