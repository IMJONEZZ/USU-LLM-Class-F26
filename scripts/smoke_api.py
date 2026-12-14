"""End-to-end verification script for the deployed Modal FastAPI service.

Usage:
  MODAL_API_URL=https://... uv run python scripts/smoke_api.py --save-fallback results/demo_fallback.md
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api_client import SpeculativeApiClient, get_api_base_url
from src.prompts import BENCHMARK_PROMPTS

DEFAULT_DEMO_PAIR = BENCHMARK_PROMPTS[1]  # p02_solar


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test deployed Modal API.")
    parser.add_argument("--api-url", default="", help="Override MODAL_API_URL")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument(
        "--save-fallback",
        default="",
        help="Optional path to save Markdown fallback table + sample outputs.",
    )
    args = parser.parse_args()

    url = get_api_base_url(args.api_url or None)
    client = SpeculativeApiClient(url, timeout=300.0)

    print(f"Checking GET {url}/health ...")
    health = client.health()
    print(json.dumps(health.model_dump(), indent=2))

    cases = [
        (
            "EN auto",
            {
                "prompt": DEFAULT_DEMO_PAIR.en,
                "mode": "auto",
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
            },
        ),
        (
            "UR auto",
            {
                "prompt": DEFAULT_DEMO_PAIR.ur,
                "mode": "auto",
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
            },
        ),
        (
            "UR forced EAGLE-3",
            {
                "prompt": DEFAULT_DEMO_PAIR.ur,
                "mode": "speculative",
                "k": 5,
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
            },
        ),
    ]

    rows: list[str] = [
        "| Case | tok/s | chars/s | accept_len | Router Decision |",
        "|---|---:|---:|---:|---|",
    ]
    sample_sections: list[str] = []

    for label, kwargs in cases:
        resp = client.generate(**kwargs)
        s = resp.stats
        r = resp.routing
        accept_str = f"{s.accept_length:.2f}" if s.accept_length is not None else "—"
        path_desc = (
            f"{r.requested_mode} -> {r.resolved_path} (k={r.k})"
            if r.k is not None
            else f"{r.requested_mode} -> {r.resolved_path}"
        )
        rows.append(
            f"| {label} | {s.tokens_per_sec:.1f} | {s.chars_per_sec:.1f} | "
            f"{accept_str} | `{path_desc}` ({r.detected_language}, "
            f"Arabic-script {r.arabic_script_ratio:.0%}) |"
        )
        sample_sections.append(
            f"### {label}\n"
            f"- **Prompt:** {kwargs['prompt']}\n"
            f"- **Router:** `{path_desc}` — {r.reason}\n"
            f"- **Metrics:** `{s.tokens_per_sec:.1f} tok/s`, `{s.chars_per_sec:.1f} chars/s`, "
            f"`accept_len={accept_str}`, `{s.generated_tokens} tokens`, `{s.output_chars} chars`, "
            f"`{s.tokens_per_char:.3f} tok/char`, `{s.latency_seconds:.2f} s`\n\n"
            f"> {resp.text.replace(chr(10), chr(10) + '> ')}\n"
        )

    table_md = "\n".join(rows)
    print("\n" + table_md + "\n")

    if args.save_fallback:
        out_path = Path(args.save_fallback)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%SZ")
        content = (
            "# Live Demo Fallback Results\n\n"
            f"- **Recorded (UTC):** `{ts}`\n"
            f"- **Live URL:** `{url}`\n"
            f"- **GPU / Models:** `{health.gpu}` · `{health.target_model}` + `{health.draft_model}`\n"
            f"- **Settings:** matched `{DEFAULT_DEMO_PAIR.pair_id}` pair, greedy (`do_sample=False`), "
            f"`max_new_tokens={args.max_new_tokens}`\n\n"
            f"{table_md}\n\n"
            "## Captured Outputs\n\n" + "\n".join(sample_sections)
        )
        out_path.write_text(content, encoding="utf-8")
        print(f"Saved fallback backup to {out_path}")


if __name__ == "__main__":
    main()
