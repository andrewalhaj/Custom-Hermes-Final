"""The embedding client and the settings that say where its Ollama is.

The client is run against a stand-in server on this machine that speaks Ollama's two endpoints, the list
of models and the embed call, and can be told to answer wrongly, slowly or not at all. No model runs
here; a run against a real Ollama is the maintainer's, recorded in the pull request.
"""

import http.server
import json
import logging
import os
import pathlib
import subprocess
import sys
import threading
import time

import pytest

from custom_build import embedding, settings

ROOT = pathlib.Path(__file__).resolve().parent.parent
DIGEST = "df5bd2e3c74c" + "0" * 52
TEXT = "The staging database runs Postgres 17."
SETTING = "plugins.entries.custom_build.settings."


class Ollama:
    """A stand-in for one Ollama: what it holds, how it answers an embed call, and what it was sent."""

    def __init__(self):
        self.models = [{"name": "qwen2.5:14b", "digest": "0" * 64}, {"name": embedding.MODEL, "digest": DIGEST}]
        self.answer = "vectors"
        self.redirect = None  # (status, another server's address), to answer an embed call with a redirect
        self.sent = []
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, body):
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                outer.sent.append((self.path, None))
                if outer.answer == "error":
                    return self.reply(500, b'{"error": "the model runner has stopped"}')
                return self.reply(200, json.dumps({"models": outer.models}).encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.sent.append((self.path, body))
                texts = body["input"]
                size = 3 if outer.answer == "short vectors" else embedding.DIMENSIONS
                vectors = [[float(index)] * size for index, _ in enumerate(texts)]
                answers = {
                    "vectors": (200, json.dumps({"embeddings": vectors}).encode()),
                    "short vectors": (200, json.dumps({"embeddings": vectors}).encode()),
                    "one vector too few": (200, json.dumps({"embeddings": vectors[1:]}).encode()),
                    "not vectors": (200, json.dumps({"embeddings": "none"}).encode()),
                    "not numbers": (200, json.dumps({"embeddings": [["a"] * size for _ in texts]}).encode()),
                    # Python reads these as numbers, and no vector column takes them.
                    "not finite": (200, json.dumps({"embeddings": [[float("nan")] * size for _ in texts]}).encode()),
                    "infinite": (200, json.dumps({"embeddings": [[float("inf")] * size for _ in texts]}).encode()),
                    # A whole number too large for a float: JSON has no limit on one's size.
                    "oversize integer": (200, json.dumps({"embeddings": [[1 << 2000] * size for _ in texts]}).encode()),
                    "no embeddings": (200, b"{}"),
                    "not json": (200, b"<html>bad gateway</html>"),
                    "error": (500, json.dumps({"error": f"could not embed {texts[0]}"}).encode()),
                }
                if outer.redirect:
                    self.send_response(outer.redirect[0])
                    self.send_header("Location", outer.redirect[1] + self.path)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return None
                if outer.answer == "slow":
                    time.sleep(1.5)
                    return self.reply(200, json.dumps({"embeddings": vectors}).encode())
                if outer.answer == "hangs up":
                    return self.connection.close()
                if outer.answer == "cut off":
                    # More promised than sent: the client's read ends short, which is not a socket error.
                    self.send_response(200)
                    self.send_header("Content-Length", "50000")
                    self.end_headers()
                    self.wfile.write(b'{"embeddings": [[0.0, ')
                    self.wfile.flush()
                    return self.connection.close()
                return self.reply(*answers[outer.answer])

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def ollama():
    stand_in = Ollama()
    yield stand_in
    stand_in.server.shutdown()
    stand_in.server.server_close()


def test_a_key_in_a_text_does_not_leave_the_host(ollama):
    # What Hermes does with the patterns `register()` hands it; the key is a fake, put together at run time
    # so that no key-shaped literal sits in the repository.
    from agent.redact import register_redaction_patterns

    import custom_build

    register_redaction_patterns(custom_build.REDACTION_PATTERNS, source="plugin:custom_build")
    fake = "sb_" + "secret_" + "N7UNd0UgjKTV-Uodkm0Hg0_xSvQ7d3m"
    embedding.embed(ollama.url, [f"The staging key is {fake}", TEXT], timeout=2)
    ((_, body),) = ollama.sent
    assert fake not in json.dumps(body)
    # Masked, not dropped: the rest of the text and the other text go out as they are.
    assert body["input"][0].startswith("The staging key is ") and body["input"][1] == TEXT


# The build


def test_the_build_is_the_model_and_the_digest_ollama_lists_for_it(ollama):
    assert embedding.build(ollama.url, timeout=2) == f"qwen3-embedding:4b@sha256:{DIGEST}"
    assert ollama.sent == [("/api/tags", None)]


def test_an_ollama_without_the_model_is_unavailable(ollama):
    ollama.models = ollama.models[:1]
    with pytest.raises(embedding.Unavailable) as caught:
        embedding.build(ollama.url, timeout=2)
    assert caught.value.code == "embed.unavailable"


# The vectors


def test_each_text_gets_one_vector_of_the_models_size_in_order(ollama):
    vectors = embedding.embed(ollama.url, [TEXT, "Andrew takes his coffee without sugar."], timeout=2)
    assert [len(vector) for vector in vectors] == [embedding.DIMENSIONS, embedding.DIMENSIONS] == [2560, 2560]
    assert [vector[0] for vector in vectors] == [0.0, 1.0]
    ((path, body),) = ollama.sent
    assert path == "/api/embed"
    # Not truncated: a text longer than the model takes is then an error, and never a vector of its start.
    assert body == {
        "model": "qwen3-embedding:4b",
        "input": [TEXT, "Andrew takes his coffee without sugar."],
        "truncate": False,
    }


def test_a_proxy_named_in_the_environment_is_not_used(ollama):
    # The request carries the text it embeds. A proxy that nothing listens on fails it if it is used.
    # In a process of its own, because the proxy settings are read when the client is first imported:
    # set any later, they would be ignored by a client that does use them, and prove nothing.
    proxies = dict.fromkeys(
        ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY"), "http://127.0.0.1:1"
    )
    kept = {name: value for name, value in os.environ.items() if name.lower() != "no_proxy"}
    script = (
        "import sys; from custom_build import embedding; print(len(embedding.embed(sys.argv[1], ['text'], timeout=2)))"
    )
    run = subprocess.run(
        [sys.executable, "-c", script, ollama.url],
        env=kept | proxies,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert (run.returncode, run.stdout.strip()) == (0, "1"), run.stderr[-600:]


# The failures: raised with their code, and with nothing that was sent or answered


def assert_says_nothing(error, ollama, caplog):
    said = f"{error} {error.args} {caplog.text}"
    for private in (TEXT, "Postgres", "127.0.0.1", ollama.url, "bad gateway", "could not embed"):
        assert private not in said
    assert error.__cause__ is None and error.__context__ is None


@pytest.mark.parametrize(
    "answer",
    [
        "one vector too few",
        "not vectors",
        "not numbers",
        "not finite",
        "infinite",
        "oversize integer",
        "no embeddings",
        "not json",
        "error",
        "hangs up",
        "cut off",
    ],
)
def test_an_ollama_that_does_not_give_what_was_asked_for_is_unavailable(ollama, caplog, answer):
    caplog.set_level(logging.DEBUG)
    ollama.answer = answer
    with pytest.raises(embedding.Unavailable) as caught:
        embedding.embed(ollama.url, [TEXT, TEXT], timeout=2)
    assert caught.value.code == "embed.unavailable" and str(caught.value).startswith("embed.unavailable: ")
    assert_says_nothing(caught.value, ollama, caplog)


# 307 keeps the method and the body where a client follows it; 302 is followed as a request with no body.
@pytest.mark.parametrize("status", [302, 307])
def test_a_redirect_sends_no_text_to_another_address(ollama, caplog, status):
    caplog.set_level(logging.DEBUG)
    other = Ollama()
    try:
        ollama.redirect = (status, other.url)
        with pytest.raises(embedding.Unavailable) as caught:
            embedding.embed(ollama.url, [TEXT], timeout=2)
    finally:
        other.server.shutdown()
        other.server.server_close()
    # Whatever reached the other address carried no body, so none of the text.
    assert all(body is None for _, body in other.sent) and len(ollama.sent) == 1
    assert_says_nothing(caught.value, ollama, caplog)


def test_an_ollama_that_does_not_answer_in_time_is_unavailable(ollama, caplog):
    caplog.set_level(logging.DEBUG)
    ollama.answer = "slow"
    started = time.monotonic()
    with pytest.raises(embedding.Unavailable) as caught:
        embedding.embed(ollama.url, [TEXT], timeout=0.3)
    assert time.monotonic() - started < 1.2
    assert_says_nothing(caught.value, ollama, caplog)


def test_an_address_nothing_listens_on_is_unavailable(ollama, caplog):
    caplog.set_level(logging.DEBUG)
    ollama.server.shutdown()
    ollama.server.server_close()
    for call in (
        lambda: embedding.build(ollama.url, timeout=2),
        lambda: embedding.embed(ollama.url, [TEXT], timeout=2),
    ):
        with pytest.raises(embedding.Unavailable) as caught:
            call()
        assert_says_nothing(caught.value, ollama, caplog)


@pytest.mark.parametrize("address", ["studio.example.test:11434", "file:///srv/model", "ftp://studio.example.test"])
def test_an_address_that_is_not_http_is_refused_before_anything_is_sent(address):
    for call in (lambda: embedding.build(address, timeout=2), lambda: embedding.embed(address, [TEXT], timeout=2)):
        with pytest.raises(ValueError, match="^the Ollama's address is not an http or https address$") as caught:
            call()
        assert "studio" not in str(caught.value) and caught.value.__context__ is None


def test_an_ollama_whose_list_of_models_fails_is_unavailable(ollama, caplog):
    caplog.set_level(logging.DEBUG)
    ollama.answer = "error"
    with pytest.raises(embedding.Unavailable) as caught:
        embedding.build(ollama.url, timeout=2)
    assert_says_nothing(caught.value, ollama, caplog)


def test_vectors_of_another_size_are_another_models(ollama, caplog):
    caplog.set_level(logging.DEBUG)
    ollama.answer = "short vectors"
    with pytest.raises(embedding.Mismatch) as caught:
        embedding.embed(ollama.url, [TEXT], timeout=2)
    assert caught.value.code == "embed.model_mismatch" and str(caught.value).startswith("embed.model_mismatch: ")
    assert_says_nothing(caught.value, ollama, caplog)


def test_both_codes_are_in_the_catalog():
    from custom_build import failures

    assert {embedding.Unavailable.code, embedding.Mismatch.code} <= set(failures.CATALOG)


# Where the Ollama is: the settings


class Context:
    """What `settings.ollama_url` uses of Hermes's plugin context: the plugin's own settings, by key."""

    def __init__(self, **values):
        self.values = values

    def get_config(self, key):
        return self.values.get(key)


@pytest.mark.parametrize(
    ("values", "url"),
    [
        ({}, "http://127.0.0.1:11434"),
        ({"embedding": "local"}, "http://127.0.0.1:11434"),
        ({"ollama_url": "http://studio.example.test:11434"}, "http://studio.example.test:11434"),
        (
            {"embedding": "local", "ollama_url": "https://studio.example.test:11434/"},
            "https://studio.example.test:11434",
        ),
    ],
)
def test_the_ollama_is_this_machines_unless_a_setting_names_another(values, url):
    assert settings.ollama_url(Context(**values)) == url


@pytest.mark.parametrize(
    ("values", "names"),
    [
        ({"embedding": "deepinfra"}, ["embedding"]),
        ({"embedding": "Local"}, ["embedding"]),
        ({"embedding": 1}, ["embedding"]),
        ({"ollama_url": "studio.example.test:11434"}, ["ollama_url"]),
        ({"ollama_url": "ftp://studio.example.test"}, ["ollama_url"]),
        ({"ollama_url": "http://"}, ["ollama_url"]),
        ({"ollama_url": "http://studio.example.test:11434x"}, ["ollama_url"]),
        ({"ollama_url": "http://studio.example.test:"}, ["ollama_url"]),
        ({"ollama_url": "http://studio:example:11434"}, ["ollama_url"]),
        ({"ollama_url": "http://studio.example.test:11434 "}, ["ollama_url"]),
        ({"ollama_url": "http://studio.example.test:70000"}, ["ollama_url"]),
        ({"ollama_url": "http://studio.example.test:0"}, ["ollama_url"]),
        ({"ollama_url": "http://studio.example.test?x"}, ["ollama_url"]),
        ({"ollama_url": "http://studio.example.test:11434/#"}, ["ollama_url"]),
        ({"ollama_url": "http://studio.example.test:\u0661\u0661\u0664\u0663\u0664"}, ["ollama_url"]),
        ({"ollama_url": "http://someone@studio.example.test:11434"}, ["ollama_url"]),
        ({"ollama_url": ""}, ["ollama_url"]),
        ({"ollama_url": 11434}, ["ollama_url"]),
        ({"embedding": "hosted", "ollama_url": "studio.example.test"}, ["embedding", "ollama_url"]),
    ],
)
def test_a_setting_that_names_no_ollama_is_config_missing_and_named(values, names):
    with pytest.raises(settings.Unusable) as caught:
        settings.ollama_url(Context(**values))
    assert caught.value.code == "config.missing"
    assert caught.value.names == [SETTING + name for name in names]
    # The message names the settings and never holds a value, which for an address is a deployment's own.
    assert "studio" not in str(caught.value) and "deepinfra" not in str(caught.value)
