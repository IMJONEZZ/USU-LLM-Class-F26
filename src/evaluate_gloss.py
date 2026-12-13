"""Evaluate dictionary-grounded English gloss selection."""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from training import DEFAULT_GLOSS_DATA, ROOT, load_gloss_examples
from translator.constrained_generation import (
    ConstrainedGenerationError,
    TransformersConstrainedDecoder,
)
from translator.semantic_analysis import AnalysisError, _Selector
from translator.sense_candidates import get_sense_candidates
from translator.sense_resolution import allowed_candidates, resolve_occurrence
from translator.structural_schema import LexicalOccurrence


def evaluate(rows, connection, selector):
    results = []
    skipped = 0
    for index, row in enumerate(rows, 1):
        print(
            f"Evaluating English gloss {index}/{len(rows)}", file=sys.stderr, flush=True
        )
        if "redirect" in row:
            skipped += 1
            continue
        occurrence = LexicalOccurrence.model_validate(row["target"])
        candidates = allowed_candidates(
            get_sense_candidates(connection, occurrence.lemma, occurrence.pos)
        )
        uncertain = row.get("status") == "uncertain"
        expected = "__uncertain__" if uncertain else row["gloss"]
        if not uncertain and not any(
            candidate.gloss == expected for candidate in candidates
        ):
            skipped += 1
            continue
        try:
            result = resolve_occurrence(
                row["sentence"], occurrence, candidates, selector, entry_exists=True
            )
            results.append(
                {
                    "sentence": row["sentence"],
                    "target": occurrence.model_dump(),
                    "expected": expected,
                    "prediction": "__uncertain__"
                    if result.status == "uncertain"
                    else result.gloss,
                    "status": result.status,
                    "correct": result.status == "uncertain"
                    if uncertain
                    else result.gloss == expected,
                }
            )
        except (
            ConstrainedGenerationError,
            AnalysisError,
            ValueError,
            TypeError,
        ) as exc:
            results.append(
                {
                    "sentence": row["sentence"],
                    "target": occurrence.model_dump(),
                    "expected": expected,
                    "prediction": None,
                    "status": "error",
                    "correct": False,
                    "error": str(exc),
                }
            )
    if not results:
        raise ValueError("No usable gloss examples to evaluate")
    uncertain_cases = [item for item in results if item["expected"] == "__uncertain__"]
    answerable_cases = [item for item in results if item["expected"] != "__uncertain__"]
    return {
        "total": len(results),
        "skipped": skipped,
        "correct": sum(item["correct"] for item in results),
        "accuracy": sum(item["correct"] for item in results) / len(results),
        "ambiguous": sum(item["status"] == "ambiguous" for item in results),
        "abstentions": sum(item["status"] == "uncertain" for item in results),
        "uncertain_cases": len(uncertain_cases),
        "correct_abstentions": sum(
            item["status"] == "uncertain" for item in uncertain_cases
        ),
        "unnecessary_abstentions": sum(
            item["status"] == "uncertain" for item in answerable_cases
        ),
        "errors": sum(item["status"] == "error" for item in results),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_GLOSS_DATA / "validation.jsonl"
    )
    parser.add_argument(
        "--dictionary", type=Path, default=ROOT / "data" / "dictionary.db"
    )
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.dictionary.is_file():
        parser.error(f"Dictionary not found: {args.dictionary}")
    with sqlite3.connect(
        args.dictionary.resolve().as_uri() + "?mode=ro", uri=True
    ) as connection:
        load_gloss_examples(args.data, connection)
        rows = [
            json.loads(line)
            for line in args.data.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        print(f"Loading gloss model {args.model}...", file=sys.stderr, flush=True)
        decoder = TransformersConstrainedDecoder.from_pretrained(
            args.model, max_new_tokens=args.max_new_tokens
        )
        report = json.dumps(
            evaluate(rows, connection, _Selector(decoder)), ensure_ascii=False, indent=2
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(report + "\n", encoding="utf-8")
        print(report)


if __name__ == "__main__":
    main()
