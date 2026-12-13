# HTTP API

The built-in server provides JSON HTTP endpoints and a streaming endpoint. By default the base URL is `http://127.0.0.1:8000`. For remote deployment see [deployment](deployment.md). Calls are serialized through one inference worker; a cold request can include model startup. Sentence input must be a nonblank string of at most 2,000 characters; request bodies are limited to 16,384 bytes.

| Method and path | Behavior |
| --- | --- |
| `GET /api/status` | Returns `state`, `device`, `idle_timeout_seconds`, `idle_seconds_remaining`, `pending_requests`, and `error`. |
| `POST /api/start` | Requests asynchronous worker startup; returns status with HTTP 202. |
| `POST /api/stop` | Stops the worker and returns status; returns HTTP 409 if translations are active or queued. The CPU server remains running. |
| `POST /api/translate` | Waits and returns one JSON result. |
| `POST /api/translate-stream` | Streams progress, stage artifacts and final result as server-sent events (SSE). |
| `GET /api/demo` | Returns `{ "cases": [...] }` for the current development/demo examples. |

Example, using a sentence that still depends on model and dictionary behavior:

```bash
curl -sS http://127.0.0.1:8000/api/status
curl -sS -X POST http://127.0.0.1:8000/api/start
curl -sS -X POST http://127.0.0.1:8000/api/translate \
  -H 'Content-Type: application/json' \
  -d '{"sentence":"The girl reads the letter."}'
```

The translation request also accepts `"past_aspect": "preterite"` or `"imperfect"` when an explicit past interpretation is needed. Success has `ok: true` and `result` with `translation` (default string), `translations`, `decisions`, `variants`, `truncated`, `structure`, `senses`, `sense_metadata`, `stages`, `word_trace` and `elapsed_seconds`. Other fields may be added; read the source for the authoritative contract. There is currently no translation-only endpoint, but clients can extract `result.translation`.

Translation failures return HTTP 422 with `ok: false`, `error`, `error_type`, elapsed time, and possibly `analysis_log`, `stages`, or dictionary alternatives. Invalid input returns 400, oversized bodies 413, wrong media type 415, and worker startup/communication failures 503. Other unexpected server failures are not guaranteed to have a documented JSON response. Always check status and `ok` before reading a translation.

## Streaming

```bash
curl -N -X POST http://127.0.0.1:8000/api/translate-stream \
  -H 'Content-Type: application/json' \
  -d '{"sentence":"The girl reads the letter."}'
```

Each SSE frame is `data: <JSON>\n\n`. A `type: progress` event carries `stage`, `state` (`start`, `finished`, `failed`) and completion duration; `Worker / queue` measures waiting and startup. A `type: artifact` event carries a stage and current `data`, potentially more than once as it progresses. A final `type: result` carries `payload`, the same worker success/failure shape as the non-streaming endpoint; a `type: error` signals worker failure. HTTP 200 is sent before execution, so inspect the final event rather than treating the HTTP status as success. A disconnected browser does not guarantee cancellation of the active worker request.

Stage artifacts include generated structure, considered senses, adapted semantics, dictionary choices, GF grammar details and realizations where available. Trace source/target offsets are Unicode code-point offsets; matches are inferred from dictionary forms, not guaranteed alignments. When a later step fails, available partial stage artifacts may remain in the error result.

Same-origin frontend access is allowed. External browser origins need the exact `--cors-origin` setting; CORS is not authentication. The development server has no authentication, TLS termination, bounded public queue, or public rate limiting. Do not expose it to untrusted clients without an access-control and deployment design.
