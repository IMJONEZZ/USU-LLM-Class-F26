"""HTTP boundary tests without a GPU or real inference worker."""

import http.client
import json
import threading
from http.server import ThreadingHTTPServer

import pytest

from src.translator.server import WorkerBusy, WorkerError, create_handler


class FakeManager:
    def __init__(self):
        self.requests = []

    def status(self):
        return {"state": "ready", "pending_requests": 0}

    def start(self):
        return self.status()

    def stop(self):
        if self.requests:
            raise WorkerBusy("Translations are active or queued")
        return {"state": "stopped"}

    def translate(self, sentence, aspect, on_progress=None):
        self.requests.append((sentence, aspect))
        if sentence == "worker error":
            raise WorkerError("worker unavailable")
        if sentence == "invalid analysis":
            return {"ok": False, "error": "invalid analysis"}
        if on_progress:
            on_progress({"stage": "Structural analysis", "state": "start"})
        return {"ok": True, "result": {"translation": "Hola"}}


@pytest.fixture
def server(tmp_path):
    cases = tmp_path / "cases.jsonl"
    cases.write_text('{"id":"one"}\n')
    manager = FakeManager()
    http = ThreadingHTTPServer(
        ("127.0.0.1", 0), create_handler(manager, {"https://trusted.test"}, cases)
    )
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    yield http, manager
    http.shutdown()
    http.server_close()
    thread.join(timeout=2)


def request(server, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=3)
    try:
        connection.request(method, path, body=body, headers=headers or {})
        response = connection.getresponse()
        return response.status, dict(response.getheaders()), response.read()
    finally:
        connection.close()


@pytest.mark.parametrize(
    ("body", "headers", "status"),
    [
        ("{", {"Content-Type": "application/json"}, 400),
        ("[]", {"Content-Type": "application/json"}, 400),
        ('{"sentence":" "}', {"Content-Type": "application/json"}, 400),
        ('{"sentence":42}', {"Content-Type": "application/json"}, 400),
        (
            json.dumps({"sentence": "a" * 2001}),
            {"Content-Type": "application/json"},
            400,
        ),
        (
            '{"sentence":"Hello.","past_aspect":"future"}',
            {"Content-Type": "application/json"},
            400,
        ),
        ('{"sentence":"Hello."}', {"Content-Type": "text/plain"}, 415),
        ("", {"Content-Length": "16385"}, 413),
        (
            '{"sentence":"Hello."}',
            {"Content-Type": "application/json", "Origin": "https://untrusted.test"},
            403,
        ),
    ],
)
def test_translation_rejects_invalid_requests_without_starting_worker(
    server, body, headers, status
):
    http, manager = server
    actual, _, data = request(http, "POST", "/api/translate", body, headers)
    assert actual == status
    assert json.loads(data)["error"]
    assert manager.requests == []


def test_translation_forwards_aspect_and_reports_worker_failures(server):
    http, manager = server
    headers = {"Content-Type": "application/json", "Origin": "https://trusted.test"}
    status, response_headers, body = request(
        http,
        "POST",
        "/api/translate",
        '{"sentence":"  She read.  ","past_aspect":"imperfect"}',
        headers,
    )
    assert status == 200 and json.loads(body)["result"]["translation"] == "Hola"
    assert response_headers["Access-Control-Allow-Origin"] == "https://trusted.test"
    assert manager.requests == [("She read.", "imperfect")]
    status, _, body = request(
        http, "POST", "/api/translate", '{"sentence":"invalid analysis"}', headers
    )
    assert status == 422 and json.loads(body)["error"] == "invalid analysis"
    status, _, body = request(
        http, "POST", "/api/translate", '{"sentence":"worker error"}', headers
    )
    assert status == 503 and json.loads(body)["worker"]["state"] == "ready"


def test_stream_emits_worker_errors_after_http_headers(server):
    http, _ = server
    status, headers, body = request(
        http,
        "POST",
        "/api/translate-stream",
        '{"sentence":"worker error"}',
        {"Content-Type": "application/json"},
    )
    assert status == 200 and headers["Content-Type"].startswith("text/event-stream")
    assert json.loads(body.decode().removeprefix("data: ").strip()) == {
        "type": "error",
        "error": "worker unavailable",
    }


def test_missing_static_route_and_corrupt_demo_return_errors(server, tmp_path):
    http, _ = server
    status, _, body = request(http, "GET", "/missing")
    assert status == 404 and json.loads(body)["error"] == "Not found"
    (tmp_path / "cases.jsonl").write_text("not json\n")
    status, _, body = request(http, "GET", "/api/demo")
    assert status == 500 and "Could not load demo cases" in json.loads(body)["error"]


def test_presentation_is_available_on_direct_navigation(server):
    http, _ = server
    status, headers, body = request(http, "GET", "/presentation")
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert b'id="presentation-page"' in body
    assert b'id="presentation-form"' in body


def test_stop_endpoint_reports_status_and_rejects_busy_worker(server):
    http, manager = server
    status, _, body = request(http, "POST", "/api/stop")
    assert status == 200 and json.loads(body)["state"] == "stopped"
    manager.requests.append(("in progress", None))
    status, _, body = request(http, "POST", "/api/stop")
    assert status == 409 and "active or queued" in json.loads(body)["error"]
