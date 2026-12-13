"""Local CPU-only HTTP server supervising an on-demand inference subprocess."""

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
WEB = Path(__file__).resolve().parent / "web"
DEFAULT_MODEL = str(ROOT / "models/pythia-structure-english-aspect-lora")
DEFAULT_GLOSS = str(ROOT / "models/pythia-gloss-grounded-lora")


class WorkerError(Exception):
    pass


class WorkerBusy(WorkerError):
    pass


class WorkerManager:
    """One persistent worker; requests are serialized and idle time starts at completion."""

    def __init__(
        self,
        command,
        *,
        idle_seconds=1800,
        startup_timeout=240,
        request_timeout=300,
        env=None,
    ):
        if idle_seconds <= 0 or startup_timeout <= 0 or request_timeout <= 0:
            raise ValueError("Timeouts must be positive")
        self.command = command
        self.env = env
        self.idle_seconds = idle_seconds
        self.startup_timeout = startup_timeout
        self.request_timeout = request_timeout
        self.condition = threading.Condition(threading.RLock())
        self.request_lock = threading.Lock()
        self.process = None
        self.state = "stopped"
        self.last_error = None
        self.device = None
        self.last_activity = time.monotonic()
        self.waiting = 0
        self.pending = {}
        self.closed = False
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()

    def status(self):
        with self.condition:
            idle_remaining = None
            if self.state == "ready" and not self.waiting:
                idle_remaining = max(
                    0,
                    round(
                        self.idle_seconds - (time.monotonic() - self.last_activity), 1
                    ),
                )
            return {
                "state": self.state,
                "device": self.device,
                "idle_timeout_seconds": self.idle_seconds,
                "idle_seconds_remaining": idle_remaining,
                "pending_requests": self.waiting,
                "error": self.last_error,
            }

    def start(self):
        with self.condition:
            if self.closed:
                raise WorkerError("Server is shutting down")
            if self.state in {"starting", "ready", "busy"}:
                return self.status()
            if self.process is not None and self.process.poll() is None:
                raise WorkerError(
                    self.last_error or "Previous inference worker is exiting"
                )
            self.last_error = None
            try:
                process = subprocess.Popen(
                    self.command,
                    cwd=ROOT,
                    env=self.env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=None,
                    text=True,
                    bufsize=1,
                )
            except OSError as exc:
                self.state = "error"
                self.last_error = str(exc)
                raise WorkerError(f"Unable to start inference worker: {exc}") from exc
            self.process = process
            self.state = "starting"
            self.device = None
            self.last_activity = time.monotonic()
            threading.Thread(target=self._read, args=(process,), daemon=True).start()
            self.condition.notify_all()
            return self.status()

    def _read(self, process):
        try:
            for line in process.stdout:
                try:
                    message = json.loads(line)
                    if not isinstance(message, dict):
                        raise TypeError("Worker message is not an object")
                except ValueError, TypeError:
                    continue
                with self.condition:
                    if process is not self.process:
                        return
                    if message.get("event") == "ready":
                        self.state = "ready"
                        self.device = message.get("device")
                        self.last_activity = time.monotonic()
                    elif message.get("event") == "startup_error":
                        self.state = "error"
                        self.last_error = message.get("error", "Worker failed to start")
                    elif message.get("id") in self.pending:
                        self.pending[message["id"]].put(message)
                    self.condition.notify_all()
        finally:
            code = process.wait()
            process.stdout.close()
            with self.condition:
                if process is self.process:
                    self.process = None
                    if self.state not in {"stopped", "error"}:
                        self.state = "error"
                        self.last_error = (
                            f"Inference worker exited unexpectedly (code {code})"
                        )
                    for response in self.pending.values():
                        response.put(
                            {
                                "ok": False,
                                "error": self.last_error or "Inference worker stopped",
                            }
                        )
                    self.condition.notify_all()

    def _terminate(self):
        with self.condition:
            process = self.process
            self.process = None
            self.state = "stopped"
            self.device = None
            for response in self.pending.values():
                response.put({"ok": False, "error": "Inference worker stopped"})
            self.condition.notify_all()
        if process is not None and process.stdin:
            process.stdin.close()
        if process is not None and process.poll() is None:
            # An idle worker exits on stdin EOF, allowing CUDA cleanup. A busy or
            # stuck worker is terminated if it does not stop promptly.
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)

    def stop(self):
        with self.condition:
            if self.waiting:
                raise WorkerBusy(
                    "Cannot stop models while translations are active or queued"
                )
            self._terminate()
            return self.status()

    def translate(self, sentence, past_aspect=None, on_progress=None):
        prepare_started = time.monotonic()

        def progress(message):
            if on_progress is not None:
                try:
                    on_progress(message)
                except OSError, ConnectionError:
                    # Finish the work and release the worker even if the browser disconnects.
                    pass

        progress({"stage": "Worker / queue", "state": "start", "elapsed_seconds": None})
        prepared = False
        with self.condition:
            self.waiting += 1
            self.last_activity = time.monotonic()
        try:
            with self.request_lock:
                self.start()
                deadline = time.monotonic() + self.startup_timeout
                with self.condition:
                    while self.state == "starting":
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self.condition.wait(remaining)
                    state = self.state
                    error = self.last_error
                if state == "starting":
                    self._terminate()
                    raise WorkerError("Inference worker startup timed out")
                if state != "ready":
                    raise WorkerError(error or "Inference worker is unavailable")
                progress(
                    {
                        "stage": "Worker / queue",
                        "state": "finished",
                        "elapsed_seconds": time.monotonic() - prepare_started,
                    }
                )
                prepared = True
                request_id = uuid.uuid4().hex
                response = queue.Queue()
                with self.condition:
                    self.pending[request_id] = response
                    self.state = "busy"
                    process = self.process
                    try:
                        process.stdin.write(
                            json.dumps(
                                {
                                    "id": request_id,
                                    "action": "translate",
                                    "sentence": sentence,
                                    "past_aspect": past_aspect,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        process.stdin.flush()
                    except (OSError, ValueError, AttributeError) as exc:
                        self.pending.pop(request_id, None)
                        raise WorkerError(
                            f"Inference worker connection failed: {exc}"
                        ) from exc
                try:
                    deadline = time.monotonic() + self.request_timeout
                    while True:
                        message = response.get(
                            timeout=max(0, deadline - time.monotonic())
                        )
                        if message.get("event") in {"progress", "artifact"}:
                            progress(message)
                        else:
                            break
                except queue.Empty as exc:
                    self._terminate()
                    raise WorkerError(
                        "Translation timed out; inference worker stopped"
                    ) from exc
                finally:
                    with self.condition:
                        self.pending.pop(request_id, None)
                        if self.state == "busy":
                            self.state = "ready"
                        self.last_activity = time.monotonic()
                        self.condition.notify_all()
                return message
        finally:
            if not prepared:
                progress(
                    {
                        "stage": "Worker / queue",
                        "state": "failed",
                        "elapsed_seconds": time.monotonic() - prepare_started,
                    }
                )
            with self.condition:
                self.waiting -= 1
                self.last_activity = time.monotonic()
                self.condition.notify_all()

    def _monitor(self):
        while True:
            with self.condition:
                if self.closed:
                    return
                if (
                    self.state == "starting"
                    and not self.waiting
                    and time.monotonic() - self.last_activity >= self.startup_timeout
                ):
                    self._terminate()
                    self.state = "error"
                    self.last_error = "Inference worker startup timed out"
                elif (
                    self.state == "ready"
                    and not self.waiting
                    and time.monotonic() - self.last_activity >= self.idle_seconds
                ):
                    # Hold the condition until the worker has been detached, preventing a start/request race.
                    self._terminate()
                self.condition.wait(timeout=min(1, self.idle_seconds))

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self._terminate()
        self.monitor.join(timeout=2)


def create_handler(manager, origins, eval_file):
    class Handler(BaseHTTPRequestHandler):
        def _cors(self):
            origin = self.headers.get("Origin")
            if origin in origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send(self, status, body, content_type="application/json; charset=utf-8"):
            data = (
                json.dumps(body, ensure_ascii=False).encode()
                if isinstance(body, dict)
                else body
            )
            self.send_response(status)
            self._cors()
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):
            self._send(HTTPStatus.NO_CONTENT, b"")

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/status":
                return self._send(200, manager.status())
            if path == "/api/demo":
                try:
                    cases = [
                        json.loads(line)
                        for line in eval_file.read_text(encoding="utf-8").splitlines()
                        if line.strip()
                    ]
                except (OSError, ValueError) as exc:
                    return self._send(
                        500, {"error": f"Could not load demo cases: {exc}"}
                    )
                return self._send(200, {"cases": cases})
            static = {
                "/": ("index.html", "text/html"),
                "/demo": ("index.html", "text/html"),
                "/presentation": ("index.html", "text/html"),
                "/app.js": ("app.js", "text/javascript"),
                "/style.css": ("style.css", "text/css"),
            }
            if path not in static:
                return self._send(404, {"error": "Not found"})
            name, mime = static[path]
            return self._send(200, (WEB / name).read_bytes(), mime + "; charset=utf-8")

        def do_POST(self):
            path = urlsplit(self.path).path
            if path not in {
                "/api/start",
                "/api/stop",
                "/api/translate",
                "/api/translate-stream",
            }:
                return self._send(404, {"error": "Not found"})
            origin = self.headers.get("Origin")
            if (
                origin
                and origin not in origins
                and urlsplit(origin).netloc != self.headers.get("Host")
            ):
                return self._send(403, {"error": "Origin is not allowed"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > 16384:
                    return self._send(413, {"error": "Request body too large"})
                if length and self.headers.get_content_type() != "application/json":
                    return self._send(415, {"error": "Expected application/json"})
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise TypeError("Expected a JSON object")
                if path == "/api/start":
                    return self._send(202, manager.start())
                if path == "/api/stop":
                    return self._send(200, manager.stop())
                sentence = body.get("sentence")
                aspect = body.get("past_aspect")
                if (
                    not isinstance(sentence, str)
                    or not sentence.strip()
                    or len(sentence) > 2000
                ):
                    raise ValueError("sentence must contain 1 to 2000 characters")
                if aspect is not None and aspect not in {"preterite", "imperfect"}:
                    raise ValueError("past_aspect must be preterite or imperfect")
                if path == "/api/translate-stream":
                    return self._stream_translation(sentence.strip(), aspect)
                result = manager.translate(sentence.strip(), aspect)
                return self._send(200 if result.get("ok") else 422, result)
            except (
                json.JSONDecodeError,
                UnicodeDecodeError,
                ValueError,
                TypeError,
            ) as exc:
                return self._send(400, {"error": str(exc)})
            except WorkerBusy as exc:
                return self._send(409, {"error": str(exc), "worker": manager.status()})
            except WorkerError as exc:
                return self._send(503, {"error": str(exc), "worker": manager.status()})

        def _stream_translation(self, sentence, aspect):
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache, no-transform")
            self.send_header("Connection", "close")
            self.end_headers()

            def emit(event):
                data = json.dumps(event, ensure_ascii=False).encode("utf-8")
                self.wfile.write(b"data: " + data + b"\n\n")
                self.wfile.flush()

            try:
                result = manager.translate(
                    sentence,
                    aspect,
                    on_progress=lambda event: emit(
                        {
                            "type": "artifact"
                            if event.get("event") == "artifact"
                            else "progress",
                            **event,
                        }
                    ),
                )
                emit({"type": "result", "payload": result})
            except WorkerError as exc:
                try:
                    emit({"type": "error", "error": str(exc)})
                except OSError:
                    pass
            except OSError:
                # The client may disconnect while the GPU worker finishes.
                pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--gloss-model", default=DEFAULT_GLOSS)
    parser.add_argument("--idle-seconds", type=float, default=1800)
    parser.add_argument("--startup-timeout", type=float, default=240)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument(
        "--cors-origin",
        action="append",
        default=[],
        help="Allow a specific external frontend origin; repeat as needed",
    )
    args = parser.parse_args()
    if not 0 <= args.port <= 65535 or args.max_new_tokens < 1:
        parser.error("Invalid port or max-new-tokens")
    command = [
        sys.executable,
        "-u",
        "-m",
        "translator.worker",
        "--model",
        args.model,
        "--gloss-model",
        args.gloss_model,
        "--max-new-tokens",
        str(args.max_new_tokens),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT / "src"), env.get("PYTHONPATH", "")])
    )
    try:
        manager = WorkerManager(
            command,
            idle_seconds=args.idle_seconds,
            startup_timeout=args.startup_timeout,
            request_timeout=args.request_timeout,
            env=env,
        )
    except ValueError as exc:
        parser.error(str(exc))
    server = ThreadingHTTPServer(
        (args.host, args.port),
        create_handler(
            manager,
            set(args.cors_origin),
            ROOT / "data/heldout_evaluation/sentences.jsonl",
        ),
    )

    # shutdown() must run on a different thread from serve_forever().
    def stop_server(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, stop_server)
    print(f"Translator UI and API: http://{args.host}:{server.server_port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        # A terminal interrupt is also delivered to the worker's process group;
        # ignore further interrupts while reaping it.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        server.server_close()
        manager.close()


if __name__ == "__main__":
    main()
