"""Run dictionary-grounded English analysis without invoking GF."""

import argparse
import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from .constrained_generation import TransformersConstrainedDecoder
from .semantic_analysis import SemanticAnalyzer

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sentence")
    parser.add_argument("--model", default="EleutherAI/pythia-410m")
    parser.add_argument(
        "--gloss-model", help="Separate checkpoint for dictionary sense selection"
    )
    parser.add_argument(
        "--dictionary", type=Path, default=ROOT / "data" / "dictionary.db"
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    if not args.dictionary.is_file():
        parser.error(f"dictionary not found: {args.dictionary}")
    decoder = TransformersConstrainedDecoder.from_pretrained(
        args.model, max_new_tokens=args.max_new_tokens
    )
    gloss_decoder = (
        TransformersConstrainedDecoder.from_pretrained(
            args.gloss_model, max_new_tokens=args.max_new_tokens
        )
        if args.gloss_model and args.gloss_model != args.model
        else None
    )
    with sqlite3.connect(
        args.dictionary.resolve().as_uri() + "?mode=ro", uri=True
    ) as dictionary:
        result = SemanticAnalyzer(dictionary, decoder, gloss_decoder).analyze(
            args.sentence
        )
    print(
        json.dumps(
            {
                "structure": result.structure.model_dump(),
                "senses": [asdict(s) for s in result.senses],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
