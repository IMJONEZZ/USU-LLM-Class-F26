"""Compare English gloss models using gold structure on inspected development cases."""

import argparse
import gc
import json
import sqlite3
import sys
from pathlib import Path

from evaluate_structure import _structure
from evaluate_translations import DEFAULT_SET, read_jsonl, validate_rows
from training import ROOT, load_examples
from translator.constrained_generation import TransformersConstrainedDecoder
from translator.semantic_analysis import _Selector
from translator.sense_candidates import dictionary_pos, get_sense_candidates
from translator.sense_resolution import resolve_occurrence
from translator.structural_schema import StructuralSentence


def evaluate(cases, structures, connection, selector):
    by_sentence = {row["sentence"]: row for row in structures}
    if len(by_sentence) != len(structures):
        raise ValueError("Structure examples contain duplicate sentences")
    cache = {}
    results = []
    for case in cases:
        row = by_sentence.get(case["sentence"])
        if row is None:
            raise ValueError(f"No gold structure for {case['id']}")
        structure = StructuralSentence.model_validate(
            _structure(row["analysis"], row["sentence"])
        )
        for target in case.get("sense_targets", []):
            words = [
                word
                for word in structure.occurrences()
                if word.lemma == target["lemma"] and word.pos == target["pos"]
            ]
            if len(words) != 1:
                raise ValueError(
                    f"Expected one matching target for {case['id']}: {target['lemma']}/{target['pos']}"
                )
            word = words[0]
            key = (word.lemma, word.pos)
            if key not in cache:
                candidates = get_sense_candidates(connection, *key)
                exists = bool(
                    connection.execute(
                        "SELECT 1 FROM entries WHERE word=? AND lang_code='en' AND pos=? LIMIT 1",
                        (word.lemma, dictionary_pos(word.pos)),
                    ).fetchone()
                )
                cache[key] = (candidates, exists)
            candidates, exists = cache[key]
            print(
                f"Evaluating {case['id']} {word.lemma}/{word.pos}",
                file=sys.stderr,
                flush=True,
            )
            try:
                chosen = resolve_occurrence(
                    case["sentence"], word, candidates, selector, entry_exists=exists
                )
                result = {
                    "id": case["id"],
                    "sentence": case["sentence"],
                    "lemma": word.lemma,
                    "pos": word.pos,
                    "expected_meaning": target["intended_meaning"],
                    "acceptable_glosses": target["acceptable_glosses"],
                    "status": chosen.status,
                    "gloss": chosen.gloss,
                    "exact_gloss_match": chosen.gloss in target["acceptable_glosses"],
                }
            except Exception as exc:  # noqa: BLE001 - preserve a per-target evaluation failure
                result = {
                    "id": case["id"],
                    "sentence": case["sentence"],
                    "lemma": word.lemma,
                    "pos": word.pos,
                    "expected_meaning": target["intended_meaning"],
                    "acceptable_glosses": target["acceptable_glosses"],
                    "status": "error",
                    "gloss": None,
                    "exact_gloss_match": False,
                    "error": str(exc),
                }
            results.append(result)
    if not results:
        raise ValueError("No sense targets")
    return {
        "total": len(results),
        "exact_gloss_matches": sum(row["exact_gloss_match"] for row in results),
        "resolved_matches": sum(
            row["exact_gloss_match"] and row["status"] == "resolved" for row in results
        ),
        "errors": sum(row["status"] == "error" for row in results),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_SET)
    parser.add_argument(
        "--structures",
        type=Path,
        default=ROOT / "data/heldout_evaluation/dev_structure.jsonl",
    )
    parser.add_argument("--dictionary", type=Path, default=ROOT / "data/dictionary.db")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = validate_rows(read_jsonl(args.data))
    structures = load_examples(args.structures)
    report = {
        "dataset": str(args.data),
        "note": "Uses assistant-authored gold structure and glosses on inspected development cases; not an unbiased final test.",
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
                f"Loading {label} gloss adapter: {model}", file=sys.stderr, flush=True
            )
            decoder = TransformersConstrainedDecoder.from_pretrained(
                model, max_new_tokens=args.max_new_tokens
            )
            result = evaluate(cases, structures, connection, _Selector(decoder))
            report["models"][label] = {"model": model, **result}
            args.output.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(
                f"{label}: {result['exact_gloss_matches']}/{result['total']} exact glosses; {result['errors']} errors",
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
