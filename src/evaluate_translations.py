"""Audit held-out vocabulary and compare translator outputs with reference sentences."""

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import unicodedata
from pathlib import Path

from training import ROOT, load_gloss_examples

DEFAULT_SET = ROOT / "data" / "heldout_evaluation" / "sentences.jsonl"
TRAINING_DIRS = (
    "structural_examples",
    "gloss_examples",
    "lexical_examples",
    "placement_examples",
)


def read_jsonl(path):
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
    return rows


def tokens(text):
    return set(re.findall(r"[^\W\d_]+", text.casefold(), flags=re.UNICODE))


def normalize(text):
    """Ignore case, punctuation and whitespace; keep accents and word order."""
    text = unicodedata.normalize("NFC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", text, flags=re.UNICODE))


def validate_rows(rows):
    if not rows:
        raise ValueError("Evaluation set is empty")
    seen = set()
    for row in rows:
        if not isinstance(row.get("id"), str) or not row["id"] or row["id"] in seen:
            raise ValueError("Each case must have a unique nonempty id")
        seen.add(row["id"])
        if not isinstance(row.get("sentence"), str) or not row["sentence"].strip():
            raise ValueError(f"{row['id']}: sentence is required")
        if (
            not isinstance(row.get("references"), list)
            or not row["references"]
            or any(not isinstance(x, str) or not x.strip() for x in row["references"])
        ):
            raise ValueError(f"{row['id']}: references must be nonempty strings")
        if row.get("expected_support") not in {"supported", "unsupported"}:
            raise ValueError(f"{row['id']}: invalid expected_support")
        if not isinstance(row.get("content_words"), list) or not row["content_words"]:
            raise ValueError(f"{row['id']}: content_words are required")
        for word in row["content_words"]:
            if not isinstance(word, dict) or not all(
                isinstance(word.get(k), str) and word[k] for k in ("surface", "lemma")
            ):
                raise ValueError(f"{row['id']}: invalid content word")
            if word["surface"].casefold() not in tokens(row["sentence"]):
                raise ValueError(f"{row['id']}: content surface is not in the sentence")
    return rows


def audit_vocabulary(rows, training_root, dictionary_path):
    """Audit surface and annotated lemma against all project training rows and gloss prompts."""
    vocabulary = set()
    sources = []
    experimental_gloss_paths = []
    for name in TRAINING_DIRS:
        for split in ("train", "validation", "test"):
            path = training_root / name / f"{split}.jsonl"
            if not path.is_file():
                raise FileNotFoundError(f"Missing training data: {path}")
            sources.append(str(path))
            vocabulary.update(tokens(path.read_text(encoding="utf-8")))
    # Experimental adapters are training too, even when they are not the
    # server default. Include any local experiment splits in the same audit.
    for name in ("structural_experiments", "gloss_experiments"):
        experiment_dir = training_root / name
        if not experiment_dir.is_dir():
            continue
        for path in sorted(experiment_dir.rglob("*.jsonl")):
            if path.name not in {"train.jsonl", "validation.jsonl", "test.jsonl"}:
                continue
            sources.append(str(path))
            vocabulary.update(tokens(path.read_text(encoding="utf-8")))
            if name == "gloss_experiments":
                experimental_gloss_paths.append(path)
    if not dictionary_path.is_file():
        raise FileNotFoundError(f"Missing dictionary: {dictionary_path}")
    gloss_count = 0
    skipped = {}
    with sqlite3.connect(
        dictionary_path.resolve().as_uri() + "?mode=ro", uri=True
    ) as connection:
        gloss_paths = [
            (split, training_root / "gloss_examples" / f"{split}.jsonl")
            for split in ("train", "validation", "test")
        ] + [(str(path), path) for path in experimental_gloss_paths]
        for label, path in gloss_paths:
            gloss_rows, skipped[label] = load_gloss_examples(path, connection)
            gloss_count += len(gloss_rows)
            for row in gloss_rows:
                vocabulary.update(tokens(row["prompt"]))
                vocabulary.update(tokens(json.dumps(row["target"], ensure_ascii=False)))
    overlaps = []
    for row in rows:
        for word in row["content_words"]:
            for kind in ("surface", "lemma"):
                if word[kind].casefold() in vocabulary:
                    overlaps.append({"id": row["id"], "kind": kind, "word": word[kind]})
    return {
        "training_files": sources,
        "gloss_prompts_checked": gloss_count,
        "gloss_rows_skipped": skipped,
        "overlaps": overlaps,
    }


def extract_sense_observations(output):
    """Read model-selected English meanings from the CLI's recorded analysis."""
    if not isinstance(output, str) or "Grounded semantic analysis:\n" not in output:
        return []
    try:
        structure, _ = json.JSONDecoder().raw_decode(
            output.split("Grounded semantic analysis:\n", 1)[1].lstrip()
        )
    except ValueError, TypeError:
        return []
    occurrences = {}

    def visit(value):
        if isinstance(value, dict):
            if all(key in value for key in ("occurrence_id", "lemma", "pos")):
                occurrences[value["occurrence_id"]] = (value["lemma"], value["pos"])
            for nested in value.values():
                visit(nested)
        elif isinstance(value, list):
            for nested in value:
                visit(nested)

    visit(structure)
    observations = []
    for occurrence, status, gloss in re.findall(
        r"(?m)^(sentence\.[A-Za-z0-9_.]+): ([a-z_]+): (.*)$", output
    ):
        if occurrence in occurrences:
            lemma, pos = occurrences[occurrence]
            observations.append(
                {
                    "occurrence_id": occurrence,
                    "lemma": lemma,
                    "pos": pos,
                    "status": status,
                    "gloss": None if gloss == "None" else gloss,
                }
            )
    return observations


def compare(rows, predictions):
    by_id = {}
    for prediction in predictions:
        identifier = prediction.get("id")
        if identifier in by_id:
            raise ValueError(f"Duplicate prediction id: {identifier}")
        by_id[identifier] = prediction
    unexpected = sorted(set(by_id) - {row["id"] for row in rows})
    if unexpected:
        raise ValueError(f"Unknown prediction IDs: {unexpected}")
    cases = []
    for row in rows:
        prediction = by_id.get(row["id"], {})
        outputs = prediction.get("translations", [])
        if not isinstance(outputs, list) or any(
            not isinstance(x, str) for x in outputs
        ):
            raise ValueError(f"{row['id']}: translations must be a list of strings")
        refs = {normalize(ref) for ref in row["references"]}
        matched = [output for output in outputs if normalize(output) in refs]
        observations = extract_sense_observations(prediction.get("stdout", ""))
        sense_results = []
        for target in row.get("sense_targets", []):
            observed = [
                item
                for item in observations
                if item["lemma"] == target["lemma"] and item["pos"] == target["pos"]
            ]
            acceptable = target.get("acceptable_glosses", [])
            sense_results.append(
                {
                    **target,
                    "observed": observed,
                    "exact_gloss_match": any(
                        item["gloss"] in acceptable for item in observed
                    )
                    if observed and acceptable
                    else None,
                }
            )
        cases.append(
            {
                "id": row["id"],
                "sentence": row["sentence"],
                "expected_support": row["expected_support"],
                "references": row["references"],
                "predictions": outputs,
                "matched_references": matched,
                "exact_reference_match": bool(matched) if outputs else None,
                "default_reference_match": normalize(outputs[0]) in refs
                if outputs
                else None,
                "status": prediction.get("status", "missing"),
                "error": prediction.get("error"),
                "notes": row.get("notes"),
                "features": row.get("features", []),
                "sense_targets": row.get("sense_targets", []),
                "sense_results": sense_results,
                "gender_ambiguous": row.get("gender_ambiguous", False),
            }
        )
    return {
        "total": len(cases),
        "cases_with_output": sum(bool(c["predictions"]) for c in cases),
        "exact_reference_matches": sum(
            c["exact_reference_match"] is True for c in cases
        ),
        "default_reference_matches": sum(
            c["default_reference_match"] is True for c in cases
        ),
        "alternative_only_reference_matches": sum(
            c["exact_reference_match"] is True and c["default_reference_match"] is False
            for c in cases
        ),
        "target_senses_observed": sum(
            bool(sense["observed"]) for case in cases for sense in case["sense_results"]
        ),
        "target_sense_exact_gloss_matches": sum(
            sense["exact_gloss_match"] is True
            for case in cases
            for sense in case["sense_results"]
        ),
        "cases": cases,
        "interpretation": "Exact-reference matches are not semantic accuracy: unlisted valid translations, ambiguous senses, and appropriate refusals require human review.",
    }


def parse_output(output):
    match = re.search(r"(?m)^Spanish: (.+)$", output)
    if not match:
        return []
    default = match.group(1).strip()
    marker = "Alternatives and uncertainty:\n"
    if marker in output:
        value, _ = json.JSONDecoder().raw_decode(output.split(marker, 1)[1].lstrip())
        choices = value.get("translations", [])
        if isinstance(choices, list) and all(
            isinstance(choice, str) for choice in choices
        ):
            return list(dict.fromkeys([default, *choices]))
    return [default]


def run_cases(rows, model, gloss_model, max_new_tokens, timeout, save_path):
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(ROOT / "src"), env.get("PYTHONPATH", "")])
    )
    predictions = []
    for index, row in enumerate(rows, 1):
        print(
            f"Running {row['id']} ({index}/{len(rows)}): {row['sentence']}",
            file=sys.stderr,
            flush=True,
        )
        command = [
            sys.executable,
            "-m",
            "translator.cli",
            row["sentence"],
            "--model",
            model,
            "--gloss-model",
            gloss_model,
            "--max-new-tokens",
            str(max_new_tokens),
        ]
        try:
            proc = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            try:
                outputs = parse_output(proc.stdout)
            except (ValueError, TypeError) as exc:
                outputs = []
                proc_error = f"Could not parse CLI output: {exc}"
            else:
                proc_error = ""
            result = {
                "id": row["id"],
                "translations": outputs,
                "status": "ok" if proc.returncode == 0 and outputs else "error",
                "stdout": proc.stdout,
            }
            if proc.returncode or not outputs:
                result["error"] = (
                    proc_error or proc.stderr[-4000:] or "No translation in CLI output"
                )
        except (subprocess.TimeoutExpired, OSError) as exc:
            result = {
                "id": row["id"],
                "translations": [],
                "status": "timeout"
                if isinstance(exc, subprocess.TimeoutExpired)
                else "error",
                "error": f"Exceeded {timeout}s"
                if isinstance(exc, subprocess.TimeoutExpired)
                else str(exc),
            }
        predictions.append(result)
        if save_path:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_text(
                "".join(
                    json.dumps(item, ensure_ascii=False) + "\n" for item in predictions
                ),
                encoding="utf-8",
            )
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_SET)
    parser.add_argument("--training-root", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--dictionary", type=Path, default=ROOT / "data" / "dictionary.db"
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        help="JSONL containing id, translations, and optional status/error",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run CLI for each case; reloads models each time",
    )
    parser.add_argument(
        "--model", default="models/pythia-structure-english-aspect-lora"
    )
    parser.add_argument("--gloss-model", default="models/pythia-gloss-grounded-lora")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Evaluate only the first N cases; 0 uses all ten",
    )
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument(
        "--predictions-out",
        type=Path,
        help="Save each completed prediction during --run",
    )
    parser.add_argument("--output", type=Path, help="Save comparison report as JSON")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit cannot be negative")
    if args.limit and not args.run:
        parser.error("--limit requires --run")
    if args.run and args.predictions:
        parser.error("Choose --run or --predictions")
    if args.predictions_out and not args.run:
        parser.error("--predictions-out requires --run")
    rows = validate_rows(read_jsonl(args.data))
    audit = audit_vocabulary(rows, args.training_root, args.dictionary)
    if audit["overlaps"]:
        raise ValueError(
            f"Held-out content words overlap training data: {audit['overlaps']}"
        )
    if args.limit:
        rows = rows[: args.limit]
    report = {"vocabulary_audit": audit}
    if args.run:
        predictions = run_cases(
            rows,
            args.model,
            args.gloss_model,
            args.max_new_tokens,
            args.timeout,
            args.predictions_out,
        )
        report["comparison"] = compare(rows, predictions)
    elif args.predictions:
        report["comparison"] = compare(rows, read_jsonl(args.predictions))
    else:
        report["message"] = (
            "Vocabulary audit passed. Supply --run or --predictions to compare translations."
        )
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
