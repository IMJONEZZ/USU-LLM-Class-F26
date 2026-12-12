"""Evaluate structural generation against labeled JSONL examples."""

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from training import DEFAULT_DATA, load_examples
from translator.constrained_generation import (
    ConstrainedGenerationError,
    TransformersConstrainedDecoder,
)
from translator.semantic_analysis import structural_prompt
from translator.structural_constraints import assign_occurrence_ids, generation_schema
from translator.structural_schema import StructuralSentence


def _structure(data, sentence):
    value = json.loads(json.dumps(data))
    value["text"] = sentence
    assign_occurrence_ids(value)
    return StructuralSentence.model_validate(value).model_dump()


def evaluate(rows, decoder):
    results = []
    fields = ("tense", "past_aspect", "polarity", "subject", "predicate")
    for index, row in enumerate(rows, 1):
        print(f"Evaluating structure {index}/{len(rows)}", file=sys.stderr, flush=True)
        expected = _structure(row["analysis"], row["sentence"])
        try:
            raw = decoder.generate(
                structural_prompt(row["sentence"]), generation_schema(row["sentence"])
            )
            predicted = _structure(json.loads(raw), row["sentence"])
            scores = {field: predicted[field] == expected[field] for field in fields}
            results.append(
                {
                    "sentence": row["sentence"],
                    "exact": predicted == expected,
                    "fields": scores,
                    "expected": expected,
                    "prediction": predicted,
                }
            )
        except (
            ConstrainedGenerationError,
            ValidationError,
            ValueError,
            TypeError,
            KeyError,
        ) as exc:
            results.append(
                {
                    "sentence": row["sentence"],
                    "exact": False,
                    "fields": {field: False for field in fields},
                    "expected": expected,
                    "prediction": None,
                    "error": str(exc),
                }
            )
    if not results:
        raise ValueError("No examples to evaluate")
    return {
        "total": len(results),
        "exact": sum(item["exact"] for item in results),
        "field_correct": {
            field: sum(item["fields"][field] for item in results) for field in fields
        },
        "errors": sum("error" in item for item in results),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA / "validation.jsonl")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N examples; 0 evaluates all",
    )
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be 0 or greater")
    rows = load_examples(args.data)
    if args.limit:
        rows = rows[: args.limit]
    print(f"Loading structure model {args.model}...", file=sys.stderr, flush=True)
    decoder = TransformersConstrainedDecoder.from_pretrained(
        args.model, max_new_tokens=args.max_new_tokens
    )
    report = json.dumps(evaluate(rows, decoder), ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
