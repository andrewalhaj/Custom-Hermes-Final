"""The throwaway database the store tests run against, and stand-ins for the Ollama and the judge.

`db` gives each test an empty database with every migration applied in order, a login that joins
`memory_agent` the way a maintainer adds a machine, and a login that joins no group. The tests need a
Postgres 17 server named by TEST_DATABASE_URL, a superuser connection; they fail, never skip, without
it. Roles are server-wide, so the server must be a throwaway one used by one test run at a time. The
fixture fails before creating anything when the server already has one of its roles, including one left
over from an interrupted run, and drops only the roles it created.

`ollama` gives a test a stand-in for the Ollama that embeds: a server on this machine that speaks
Ollama's two endpoints, the list of models and the embed call. `judge` gives one for the judge: a server
that speaks its one endpoint. No model runs here.
"""

import http.server
import json
import os
import pathlib
import threading
import time
import uuid

import psycopg
import pytest
from psycopg import sql

from custom_build import embedding

MIGRATIONS = sorted((pathlib.Path(__file__).resolve().parent.parent / "migrations").glob("*.sql"))
GROUP_ROLES = ("memory_agent", "memory_maintenance")
AGENT = "host-a"  # a machine's login is named as the machine


@pytest.fixture(autouse=True)
def hermes_home(tmp_path, monkeypatch):
    """A Hermes home of the test's own.

    A provider that starts reads the queue of facts kept there, and without this it would read, and could
    empty, the one of whoever runs the tests.
    """
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))


def refuse_existing_roles(admin):
    """Fail before anything is created when the server already has a role the tests make."""
    found = admin.execute(
        "select rolname from pg_roles where rolname = any(%s) order by rolname", ([AGENT, *GROUP_ROLES],)
    ).fetchall()
    if found:
        pytest.fail(f"the server already has {', '.join(r for (r,) in found)}: use a throwaway Postgres")


def _drop_roles(admin, names):
    for name in names:
        admin.execute(sql.SQL("drop role if exists {}").format(sql.Identifier(name)))


@pytest.fixture
def db():
    """Connection strings for the database's owner, an agent login and a login outside every group."""
    yield from database(MIGRATIONS)


@pytest.fixture
def db_before_newest():
    """As `db`, with every migration but the newest applied.

    It is the store a plugin runs against in the time before the newest one reaches it.
    """
    yield from database(MIGRATIONS[:-1])


def database(migrations):
    """Make a throwaway database with `migrations` applied and its logins, give their connection strings, then drop it.

    A generator: what a fixture yields from, and what a run of the eval takes one of for each question.
    """
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.fail("TEST_DATABASE_URL is not set: these tests need a Postgres 17 superuser connection")
    if not MIGRATIONS:
        pytest.fail("no migration files found under migrations/")
    name = f"t_{uuid.uuid4().hex[:12]}"
    outsider = f"{name}_outsider"
    password = uuid.uuid4().hex  # a throwaway login's password, so servers that require one (CI's) accept it
    info = psycopg.conninfo.conninfo_to_dict(url)

    def dsn(**kw):
        return psycopg.conninfo.make_conninfo(**{**info, "dbname": name, **kw})

    with psycopg.connect(url, autocommit=True) as admin:
        refuse_existing_roles(admin)  # so the cleanup below drops only roles this run created
        admin.execute(sql.SQL("create database {}").format(sql.Identifier(name)))
        try:
            with psycopg.connect(dsn(), autocommit=True) as owner:
                for migration in migrations:
                    owner.execute(migration.read_text(encoding="utf-8"))
                owner.execute(
                    sql.SQL("create role {} login password {} in role memory_agent").format(
                        sql.Identifier(AGENT), sql.Literal(password)
                    )
                )
                owner.execute(
                    sql.SQL("create role {} login password {}").format(sql.Identifier(outsider), sql.Literal(password))
                )
            yield {
                "owner": dsn(),
                "agent": dsn(user=AGENT, password=password),
                "outsider": dsn(user=outsider, password=password),
            }
        finally:
            admin.execute(sql.SQL("drop database if exists {} with (force)").format(sql.Identifier(name)))
            _drop_roles(admin, (AGENT, outsider, *GROUP_ROLES))


# Stands for the digest an Ollama lists for the embedding model.
DIGEST = "df5bd2e3c74c" + "0" * 52


def point(weights):
    """A vector of the model's size that is `weights[axis]` along each axis named and nothing along the rest.

    Two such vectors are as near in meaning, to the store, as the axes they share.
    """
    return [float(weights.get(axis, 0)) for axis in range(embedding.DIMENSIONS)]


class Ollama:
    """A stand-in for one Ollama: what it holds, how it answers an embed call, and what it was sent."""

    def __init__(self):
        self.models = [{"name": "qwen2.5:14b", "digest": "0" * 64}, {"name": embedding.MODEL, "digest": DIGEST}]
        self.answer = "vectors"
        self.redirect = None  # (status, another server's address), to answer an embed call with a redirect
        self.vectors = {}  # the vector this server gives a text, where a case chooses one
        self.replaced_by = None  # the digest the model has once the next embed call has reached this server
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
                if outer.replaced_by:
                    outer.models = [{"name": embedding.MODEL, "digest": outer.replaced_by}]
                texts = body["input"]
                size = 3 if outer.answer == "short vectors" else embedding.DIMENSIONS
                vectors = [outer.vectors.get(text, [float(index)] * size) for index, text in enumerate(texts)]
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


class Judge:
    """A stand-in for the judge: how it answers a request, and what it was sent."""

    def __init__(self):
        self.answer = "scores"
        self.scores = {}  # the probability this server gives a question when its instructions, or the state's `part`, hold a text
        self.redirect = None  # (status, another server's address), to answer a request with a redirect
        self.sent = []  # (path, the body, the Authorization header) of each request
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
                outer.sent.append((self.path, None, self.headers.get("Authorization")))
                return self.reply(405, b"{}")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.sent.append((self.path, body, self.headers.get("Authorization")))
                if outer.redirect:
                    self.send_response(outer.redirect[0])
                    self.send_header("Location", outer.redirect[1] + self.path)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return None

                def score(question):
                    part = body["state"].get("part", "")
                    held = [
                        value
                        for text, value in outer.scores.items()
                        if text in question["instructions"] or text in part
                    ]
                    return held[0] if held else 0.5

                nouls = {name: {"type": "noul", "noul": score(asked)} for name, asked in body["questions"].items()}
                first = next(iter(nouls))

                def answers(given):
                    whole = {"model": body["model"], "answers": given, "usage": {"input_tokens": 1, "output_tokens": 1}}
                    return (200, json.dumps(whole).encode())

                replies = {
                    "scores": answers(nouls),
                    "one answer too few": answers({name: noul for name, noul in nouls.items() if name != first}),
                    "not a probability": answers({**nouls, first: {"type": "noul", "noul": "likely"}}),
                    "a boolean": answers({**nouls, first: {"type": "noul", "noul": True}}),
                    "above one": answers({**nouls, first: {"type": "noul", "noul": 1.5}}),
                    "another type": answers({**nouls, first: {"type": "choice", "choice": "yes"}}),
                    "answers not a mapping": answers(["high"]),
                    "no answers": (200, b"{}"),
                    "not json": (200, b"<html>bad gateway</html>"),
                    # A request over the judge's context, which the same request would get again.
                    "too big": (400, json.dumps({"detail": {"error_type": "max_tokens_exceeded"}}).encode()),
                    "bad request": (400, json.dumps({"detail": {"error_type": "invalid_question"}}).encode()),
                    "a refusal that is not json": (400, b"<html>bad request</html>"),
                    "a refusal with no type": (400, json.dumps({"detail": f"too long: {body['state']}"}).encode()),
                    # The service's refusals can repeat what was sent.
                    "error": (500, json.dumps({"detail": f"could not read {body['state']}"}).encode()),
                    "refused": (
                        401,
                        json.dumps({"detail": f"no such key: {self.headers.get('Authorization')}"}).encode(),
                    ),
                }
                if outer.answer == "slow":
                    time.sleep(1.5)
                    return self.reply(*replies["scores"])
                if outer.answer == "hangs up":
                    return self.connection.close()
                if outer.answer == "cut off":
                    # More promised than sent: the client's read ends short, which is not a socket error.
                    self.send_response(200)
                    self.send_header("Content-Length", "50000")
                    self.end_headers()
                    self.wfile.write(b'{"answers": {"c0": ')
                    self.wfile.flush()
                    return self.connection.close()
                return self.reply(*replies[outer.answer])

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


def judge_at(judge):
    """Where a test's judge is, as the provider hands it to a search: its address, a model and a key."""
    from custom_build import judge as client

    return client.At(judge.url, "jev-0.0.0", "a-key-" + "for-the-stand-in")


@pytest.fixture
def judge():
    stand_in = Judge()
    yield stand_in
    stand_in.stop()
