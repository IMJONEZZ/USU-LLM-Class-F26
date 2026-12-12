"""Evaluate the English structure and gloss adapters sequentially."""

import argparse
import gc
import json
import sqlite3
import sys
from pathlib import Path

from evaluate_gloss import evaluate as evaluate_gloss
from evaluate_structure import evaluate as evaluate_structure
from training import (
    DEFAULT_DATA,
    DEFAULT_GLOSS_DATA,
    ROOT,
    load_examples,
    load_gloss_examples,
)
from translator.constrained_generation import TransformersConstrainedDecoder
from translator.semantic_analysis import _Selector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structure-model", required=True)
    parser.add_argument("--gloss-model", required=True)
    parser.add_argument(
        "--structure-data", type=Path, default=DEFAULT_DATA / "validation.jsonl"
    )
    parser.add_argument(
        "--gloss-data", type=Path, default=DEFAULT_GLOSS_DATA / "validation.jsonl"
    )
    parser.add_argument(
        "--dictionary", type=Path, default=ROOT / "data" / "dictionary.db"
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.dictionary.is_file():
        parser.error(f"Dictionary not found: {args.dictionary}")
    rows = load_examples(args.structure_data)
    print("Loading structure model...", file=sys.stderr, flush=True)
    decoder = TransformersConstrainedDecoder.from_pretrained(
        args.structure_model, max_new_tokens=1024
    )
    structure = evaluate_structure(rows, decoder)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "structure_evaluation.json").write_text(
        json.dumps(structure, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"structure: {structure['exact']}/{structure['total']} exact; {structure['errors']} errors"
    )
    del decoder
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    with sqlite3.connect(
        args.dictionary.resolve().as_uri() + "?mode=ro", uri=True
    ) as connection:
        load_gloss_examples(args.gloss_data, connection)
        rows = [
            json.loads(line)
            for line in args.gloss_data.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        print("Loading English gloss selector...", file=sys.stderr, flush=True)
        decoder = TransformersConstrainedDecoder.from_pretrained(
            args.gloss_model, max_new_tokens=512
        )
        gloss = evaluate_gloss(rows, connection, _Selector(decoder))
    (args.output_dir / "gloss_validation.json").write_text(
        json.dumps(gloss, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"gloss: {gloss['correct']}/{gloss['total']} exact; {gloss['skipped']} skipped; {gloss['errors']} errors"
    )


if __name__ == "__main__":
    main()
