"""Compare two structure adapters on the same development examples."""

import argparse
import gc
import json
import sqlite3
import sys
from pathlib import Path

from evaluate_structure import evaluate
from training import ROOT, load_examples
from translator.constrained_generation import TransformersConstrainedDecoder
from translator.source_grounding import SourceCoverageError, check_source_coverage
from translator.structural_schema import StructuralSentence


def add_coverage(report, connection):
    passed = 0
    for item in report["results"]:
        prediction = item.get("prediction")
        if prediction is None:
            item["source_coverage"] = {
                "passed": False,
                "reason": "No structural prediction",
            }
            continue
        try:
            check_source_coverage(
                StructuralSentence.model_validate(prediction), connection
            )
        except SourceCoverageError as exc:
            item["source_coverage"] = {"passed": False, "reason": str(exc)}
        else:
            item["source_coverage"] = {"passed": True, "reason": None}
            passed += 1
    report["source_coverage_passed"] = passed
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data/heldout_evaluation/dev_structure.jsonl",
    )
    parser.add_argument("--dictionary", type=Path, default=ROOT / "data/dictionary.db")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = load_examples(args.data)
    result = {
        "dataset": str(args.data),
        "note": "Development examples have been inspected and are not an unbiased final test.",
        "models": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(
        args.dictionary.resolve().as_uri() + "?mode=ro", uri=True
    ) as connection:
        for label, model in (
            ("baseline", args.baseline),
            ("candidate", args.candidate),
        ):
            print(
                f"Loading {label} structure adapter: {model}",
                file=sys.stderr,
                flush=True,
            )
            decoder = TransformersConstrainedDecoder.from_pretrained(
                model, max_new_tokens=args.max_new_tokens
            )
            report = add_coverage(evaluate(rows, decoder), connection)
            result["models"][label] = {"model": model, **report}
            args.output.write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"{label}: {report['exact']}/{report['total']} exact; {report['source_coverage_passed']} source-covered; {report['errors']} generation errors",
                flush=True,
            )
            del decoder
            gc.collect()
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print(f"Saved comparison: {args.output}")


if __name__ == "__main__":
    main()
