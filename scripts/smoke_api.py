"""End-to-end verification script for the deployed Modal FastAPI service.

Usage:
  MODAL_API_URL=https://... uv run python scripts/smoke_api.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api_client import SpeculativeApiClient, get_api_base_url


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test deployed Modal API.")
    parser.add_argument("--api-url", default="", help="Override MODAL_API_URL")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()

    url = get_api_base_url(args.api_url or None)
    client = SpeculativeApiClient(url, timeout=300.0)

    print(f"Checking GET {url}/health ...")
    health = client.health()
    print(json.dumps(health.model_dump(), indent=2))

    cases = [
        (
            "EN auto (greedy)",
            {
                "prompt": "Explain in two sentences how solar panels generate electricity.",
                "mode": "auto",
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
            },
        ),
        (
            "EN speculative k=1 (greedy)",
            {
                "prompt": "Explain in two sentences how solar panels generate electricity.",
                "mode": "speculative",
                "k": 1,
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
            },
        ),
        (
            "UR auto (greedy)",
            {
                "prompt": "دو جملوں میں بتائیں کہ سولر پینل بجلی کیسے بناتے ہیں۔",
                "mode": "auto",
                "max_new_tokens": args.max_new_tokens,
                "do_sample": False,
            },
        ),
        (
            "UR speculative k=2 (nucleus sampling)",
            {
                "prompt": "دو جملوں میں بتائیں کہ سولر پینل بجلی کیسے بناتے ہیں۔",
                "mode": "speculative",
                "k": 2,
                "max_new_tokens": args.max_new_tokens,
                "do_sample": True,
                "temperature": 0.7,
                "top_p": 0.9,
            },
        ),
    ]

    for label, kwargs in cases:
        print(f"\n--- {label} ---")
        resp = client.generate(**kwargs)
        print(
            f"path={resp.routing.resolved_path} (k={resp.routing.k}) | "
            f"lang={resp.routing.detected_language} ({resp.routing.arabic_script_ratio:.0%}) | "
            f"tok/s={resp.stats.tokens_per_sec} | chars/s={resp.stats.chars_per_sec} | "
            f"tok/ch={resp.stats.tokens_per_char} | sampling={resp.stats.sampling_method}"
        )
        print(f"reason: {resp.routing.reason}")
        print(f"text: {resp.text[:220]}")


if __name__ == "__main__":
    main()
