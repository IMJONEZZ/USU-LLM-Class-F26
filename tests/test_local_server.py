import http.client
import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from src.translator.server import WorkerBusy, WorkerError, WorkerManager, create_handler
from src.translator.worker import extract_result

FAKE_WORKER = r"""
import json, os, sys, time
print(json.dumps({"event":"ready", "device":"fake"}), flush=True)
for line in sys.stdin:
    request=json.loads(line)
    print(json.dumps({"id":request["id"],"event":"progress","stage":"Structural analysis","state":"start","elapsed_seconds":None}),flush=True)
    if request["sentence"] == "artifacts": print(json.dumps({"id":request["id"],"event":"artifact","stage":"Structural analysis","data":{"structure":{"text":"artifacts"}}}),flush=True)
    if request["sentence"] == "wait": time.sleep(.2)
    print(json.dumps({"id":request["id"],"event":"progress","stage":"Structural analysis","state":"finished","elapsed_seconds":0.2}),flush=True)
    if request["sentence"] == "failure":
        print(json.dumps({"id":request["id"],"ok":False,"error":"unsupported"}), flush=True)
    else:
        print(json.dumps({"id":request["id"],"ok":True,"result":{"translation":request["sentence"],"pid":os.getpid()}}),flush=True)
"""


def wait_for(predicate, timeout=5):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for state")


def test_worker_on_demand_reuse_idle_shutdown_and_restart():
    manager = WorkerManager(
        [sys.executable, "-u", "-c", FAKE_WORKER],
        idle_seconds=0.3,
        startup_timeout=3,
        request_timeout=3,
    )
    try:
        assert manager.status()["state"] == "stopped"
        first = manager.translate("first")
        second = manager.translate("second")
        assert first["result"]["pid"] == second["result"]["pid"]
        assert manager.translate("failure")["error"] == "unsupported"
        wait_for(lambda: manager.status()["state"] == "stopped")
        third = manager.translate("third")
        assert third["result"]["pid"] != first["result"]["pid"]
    finally:
        manager.close()


def test_worker_not_stopped_while_translating():
    manager = WorkerManager(
        [sys.executable, "-u", "-c", FAKE_WORKER],
        idle_seconds=0.05,
        startup_timeout=3,
        request_timeout=3,
    )
    try:
        assert manager.translate("wait")["ok"] is True
        wait_for(lambda: manager.status()["state"] == "stopped")
    finally:
        manager.close()


def test_manual_stop_rejects_active_translation_and_allows_restart():
    manager = WorkerManager(
        [sys.executable, "-u", "-c", FAKE_WORKER],
        idle_seconds=5,
        startup_timeout=3,
        request_timeout=3,
    )
    results = []
    try:
        thread = threading.Thread(
            target=lambda: results.append(manager.translate("wait"))
        )
        thread.start()
        wait_for(lambda: manager.status()["state"] == "busy")
        with pytest.raises(WorkerBusy):
            manager.stop()
        thread.join(timeout=3)
        assert results[0]["ok"]
        assert manager.stop()["state"] == "stopped"
        assert manager.translate("after stop")["ok"]
    finally:
        manager.close()


def test_concurrent_requests_share_one_worker_and_are_serialized():
    manager = WorkerManager(
        [sys.executable, "-u", "-c", FAKE_WORKER],
        idle_seconds=5,
        startup_timeout=3,
        request_timeout=3,
    )
    barrier = threading.Barrier(3)
    events = []
    results = {}
    errors = []

    def translate(label):
        try:
            barrier.wait(timeout=3)
            results[label] = manager.translate(
                "wait",
                on_progress=lambda event: events.append(
                    (label, event.get("stage"), event.get("state"))
                ),
            )
        except Exception as exc:  # noqa: BLE001 - report thread failures in the test
            errors.append(exc)

    threads = [
        threading.Thread(target=translate, args=(label,)) for label in ("a", "b")
    ]
    try:
        for thread in threads:
            thread.start()
        barrier.wait(timeout=3)
        for thread in threads:
            thread.join(timeout=5)
        assert not errors
        assert all(not thread.is_alive() for thread in threads)
        assert set(results) == {"a", "b"}
        assert results["a"]["result"]["pid"] == results["b"]["result"]["pid"]
        structural = [
            (label, state)
            for label, stage, state in events
            if stage == "Structural analysis"
        ]
        assert len(structural) == 4
        first, second = structural[0][0], structural[2][0]
        assert first != second
        assert structural == [
            (first, "start"),
            (first, "finished"),
            (second, "start"),
            (second, "finished"),
        ]
        assert manager.status()["pending_requests"] == 0
    finally:
        manager.close()


def test_worker_reports_live_progress_without_changing_regular_response():
    manager = WorkerManager(
        [sys.executable, "-u", "-c", FAKE_WORKER],
        idle_seconds=5,
        startup_timeout=3,
        request_timeout=3,
    )
    events = []
    try:
        result = manager.translate("wait", on_progress=events.append)
        assert result["ok"]
        assert [(event["stage"], event["state"]) for event in events] == [
            ("Worker / queue", "start"),
            ("Worker / queue", "finished"),
            ("Structural analysis", "start"),
            ("Structural analysis", "finished"),
        ]
    finally:
        manager.close()


def test_worker_forwards_artifacts_without_treating_them_as_final():
    manager = WorkerManager(
        [sys.executable, "-u", "-c", FAKE_WORKER],
        idle_seconds=5,
        startup_timeout=3,
        request_timeout=3,
    )
    events = []
    try:
        result = manager.translate("artifacts", on_progress=events.append)
        assert result["result"]["translation"] == "artifacts"
        artifact = next(event for event in events if event.get("event") == "artifact")
        assert artifact["data"]["structure"]["text"] == "artifacts"
    finally:
        manager.close()


def test_worker_startup_failure_reported():
    manager = WorkerManager(
        [
            sys.executable,
            "-u",
            "-c",
            'print(\'{"event":"startup_error","error":"bad model"}\', flush=True)',
        ],
        idle_seconds=1,
        startup_timeout=3,
        request_timeout=3,
    )
    try:
        with pytest.raises(WorkerError, match="bad model"):
            manager.translate("sentence")
    finally:
        manager.close()


def test_unattended_startup_timeout_stops_worker():
    manager = WorkerManager(
        [sys.executable, "-u", "-c", "import time; time.sleep(10)"],
        idle_seconds=0.05,
        startup_timeout=0.15,
        request_timeout=1,
    )
    try:
        manager.start()
        wait_for(lambda: manager.status()["state"] == "error")
        assert "startup timed out" in manager.status()["error"]
        assert manager.process is None
    finally:
        manager.close()


def test_request_timeout_stops_worker():
    manager = WorkerManager(
        [sys.executable, "-u", "-c", FAKE_WORKER],
        idle_seconds=1,
        startup_timeout=3,
        request_timeout=0.05,
    )
    try:
        with pytest.raises(WorkerError, match="timed out"):
            manager.translate("wait")
        assert manager.status()["state"] == "stopped"
        assert manager.translate("next")["ok"]
    finally:
        manager.close()


def test_http_endpoints_serve_ui_cases_and_translate(tmp_path):
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps({"id": "one", "sentence": "Hello", "references": ["Hola"]}) + "\n"
    )
    manager = WorkerManager(
        [sys.executable, "-u", "-c", FAKE_WORKER],
        idle_seconds=5,
        startup_timeout=3,
        request_timeout=3,
    )
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), create_handler(manager, {"https://example.test"}, cases)
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        conn.request("GET", "/api/status")
        assert json.loads(conn.getresponse().read())["state"] == "stopped"
        conn.request("GET", "/")
        assert b"Grounded" in conn.getresponse().read()
        conn.request("GET", "/api/demo")
        assert json.loads(conn.getresponse().read())["cases"][0]["id"] == "one"
        conn.request("POST", "/api/start", "{}", {"Content-Type": "application/json"})
        response = conn.getresponse()
        assert response.status == 202
        assert json.loads(response.read())["state"] in {"starting", "ready"}
        conn.request(
            "POST",
            "/api/translate",
            json.dumps({"sentence": "Hello"}),
            {"Content-Type": "application/json"},
        )
        result = conn.getresponse()
        assert result.status == 200
        assert json.loads(result.read())["result"]["translation"] == "Hello"
        conn.request(
            "POST",
            "/api/translate-stream",
            json.dumps({"sentence": "wait"}),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        assert response.status == 200
        assert response.getheader("Content-Type").startswith("text/event-stream")
        frames = []
        while line := response.readline():
            if line.startswith(b"data: "):
                frames.append(json.loads(line[6:]))
        assert [(event.get("stage"), event.get("state")) for event in frames[:-1]] == [
            ("Worker / queue", "start"),
            ("Worker / queue", "finished"),
            ("Structural analysis", "start"),
            ("Structural analysis", "finished"),
        ]
        assert frames[-1]["payload"]["result"]["translation"] == "wait"
        conn.request(
            "POST",
            "/api/translate-stream",
            json.dumps({"sentence": "artifacts"}),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        frames = [
            json.loads(line[6:]) for line in response if line.startswith(b"data: ")
        ]
        assert any(
            event.get("type") == "artifact"
            and event["data"]["structure"]["text"] == "artifacts"
            for event in frames
        )
        assert frames[-1]["payload"]["result"]["translation"] == "artifacts"
        conn.request(
            "POST",
            "/api/translate",
            json.dumps({"sentence": "x"}),
            {"Content-Type": "application/json", "Origin": "https://evil.test"},
        )
        response = conn.getresponse()
        assert response.status == 403
        response.read()
        conn.request(
            "OPTIONS", "/api/translate", headers={"Origin": "https://example.test"}
        )
        response = conn.getresponse()
        assert (
            response.getheader("Access-Control-Allow-Origin") == "https://example.test"
        )
        response.read()
        conn.close()
    finally:
        server.shutdown()
        server.server_close()
        manager.close()
        thread.join(timeout=2)


def test_worker_extracts_default_and_alternatives():
    log = (
        'Grounded semantic analysis:\n{"text":"Hello"}\n'
        "sentence.subject.head: resolved: A person.\n"
        'Sense usage metadata:\n[{"occurrence_id":"sentence.subject.head","tags":[],"topics":["medicine"]}]\n'
        'Alternatives and uncertainty:\n{"translations":["Hola","Buenas"],"decisions":[],"truncated":false}\n'
    )
    result = extract_result(log, "Hola")
    assert result["translations"] == ["Hola", "Buenas"]
    assert result["structure"]["text"] == "Hello"
    assert result["senses"][0]["gloss"] == "A person."
    assert result["sense_metadata"][0]["topics"] == ["medicine"]


def test_worker_progress_uses_protocol_stream_during_stdout_capture(monkeypatch):
    import contextlib
    import io

    from src.translator import worker

    protocol, captured = io.StringIO(), io.StringIO()
    monkeypatch.setattr(worker, "PROTOCOL_OUT", protocol)
    with contextlib.redirect_stdout(captured):
        worker.send({"event": "progress", "stage": "Structural analysis"})
        print("diagnostic")
    assert json.loads(protocol.getvalue())["event"] == "progress"
    assert captured.getvalue().strip() == "diagnostic"


def test_worker_error_retains_unresolved_dictionary_candidates():
    from src.translator.dictionary import DictionaryError, SpanishCandidate
    from src.translator.worker import failure_payload

    error = DictionaryError(
        "No supported match",
        reason="no_plausible_candidate",
        alternatives=[SpanishCandidate("cero", 0.0, True, (), (), ())],
    )
    result = failure_payload("one", error, "analysis", 1.25)
    assert result["reason"] == "no_plausible_candidate"
    assert result["alternatives"][0]["lemma"] == "cero"
    assert result["alternatives"][0]["score"] == 0.0
