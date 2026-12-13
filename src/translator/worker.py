"""GPU worker; communicates with the lightweight server over JSON lines."""

import argparse
import contextlib
import io
import json
import re
import sys
import traceback
from dataclasses import asdict
from time import perf_counter

from .dictionary import DictionaryError

PROTOCOL_OUT = sys.stdout
DISPLAY_PHASES = {
    "Structural analysis",
    "Meaning disambiguation",
    "GF adapter",
    "Spanish word selection",
    "GF cache lookup/build and loading",
    "GF realization",
}


def send(payload):
    print(json.dumps(payload, ensure_ascii=False), file=PROTOCOL_OUT, flush=True)


def failure_payload(request_id, exc, log, elapsed, stages=None):
    failure = {
        "id": request_id,
        "ok": False,
        "error": str(exc),
        "error_type": type(exc).__name__,
        "analysis_log": log,
        "elapsed_seconds": round(elapsed, 3),
    }
    if isinstance(exc, DictionaryError):
        failure["reason"] = exc.reason
        failure["alternatives"] = [asdict(item) for item in exc.alternatives]
    if stages:
        failure["stages"] = stages
    return failure


def extract_result(log, translation):
    details = {
        "translations": [translation],
        "decisions": [],
        "variants": [],
        "truncated": False,
    }
    marker = "Alternatives and uncertainty:\n"
    if marker in log:
        value, _ = json.JSONDecoder().raw_decode(log.split(marker, 1)[1].lstrip())
        details.update(value)
    structure = None
    marker = "Grounded semantic analysis:\n"
    if marker in log:
        structure, _ = json.JSONDecoder().raw_decode(log.split(marker, 1)[1].lstrip())
    metadata = []
    marker = "Sense usage metadata:\n"
    if marker in log:
        metadata, _ = json.JSONDecoder().raw_decode(log.split(marker, 1)[1].lstrip())
    senses = re.findall(
        r"(?m)^(sentence\.[^\n]+): (resolved|ambiguous|uncertain|missing_entry|no_usable_gloss|only_excluded_senses): (.*)$",
        log,
    )
    return {
        "translation": translation,
        **details,
        "structure": structure,
        "sense_metadata": metadata,
        "senses": [
            {
                "occurrence_id": occurrence,
                "status": status,
                "gloss": gloss if gloss != "None" else None,
            }
            for occurrence, status, gloss in senses
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--gloss-model", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    try:
        # stdout is reserved for the protocol, including while importing/loading.
        with contextlib.redirect_stdout(sys.stderr):
            from . import cli
            from .constrained_generation import TransformersConstrainedDecoder
            from .gf_cache import GFCacheSession
            from .timing import PhaseTimes

            decoder = TransformersConstrainedDecoder.from_pretrained(
                args.model, max_new_tokens=args.max_new_tokens
            )
            gloss = (
                None
                if args.gloss_model == args.model
                else TransformersConstrainedDecoder.from_pretrained(
                    args.gloss_model, max_new_tokens=args.max_new_tokens
                )
            )
            gf_session = GFCacheSession()
        send({"event": "ready", "device": str(decoder.model.device)})
    except Exception as exc:  # noqa: BLE001 - isolate worker startup and requests
        traceback.print_exc(file=sys.stderr)
        send({"event": "startup_error", "error": str(exc)})
        return 1
    for line in sys.stdin:
        request_id = None
        log = io.StringIO()
        stages = {}
        started = perf_counter()
        try:
            request = json.loads(line)
            request_id = request["id"]
            if request.get("action") != "translate":
                raise ValueError("Unsupported worker action")

            def report_phase(name, state, elapsed, event_id=request_id):
                if name in DISPLAY_PHASES:
                    send(
                        {
                            "id": event_id,
                            "event": "progress",
                            "stage": name,
                            "state": state,
                            "elapsed_seconds": elapsed,
                        }
                    )

            def report_artifact(name, data, event_id=request_id, stage_data=stages):
                stage_data[name] = data
                send({"id": event_id, "event": "artifact", "stage": name, "data": data})

            with contextlib.redirect_stdout(log):
                result = cli._translate(
                    request["sentence"],
                    args.model,
                    None,
                    args.max_new_tokens,
                    args.gloss_model,
                    PhaseTimes(on_phase=report_phase, on_artifact=report_artifact),
                    request.get("past_aspect"),
                    loaded_decoders=(decoder, gloss),
                    gf_session=gf_session,
                )
            answer = extract_result(log.getvalue(), result)
            answer["stages"] = stages
            answer["word_trace"] = stages.get("Word trace", {}).get("words", [])
            answer["elapsed_seconds"] = round(perf_counter() - started, 3)
            send({"id": request_id, "ok": True, "result": answer})
        except Exception as exc:  # noqa: BLE001 - isolate worker startup and requests
            traceback.print_exc(file=sys.stderr)
            send(
                failure_payload(
                    request_id, exc, log.getvalue(), perf_counter() - started, stages
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
