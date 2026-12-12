"""Create reproducible, vocabulary-disjoint pre-verbal-adverb training examples."""

import argparse
import copy
import json
from pathlib import Path

from evaluate_translations import read_jsonl, tokens, validate_rows
from training import DEFAULT_DATA, ROOT, load_examples

ADVERBS = ("carefully", "quietly", "quickly")


def augment_row(row, adverb):
    """Insert an adverb between the existing subject and simple present predicate."""
    analysis = row["analysis"]
    subject = analysis["subject"]
    predicate = analysis["predicate"]
    text = row["sentence"]
    subject_text = subject["text"]
    if (
        analysis["tense"] != "present"
        or analysis["polarity"] != "positive"
        or predicate.get("object") is None
        or predicate.get("adverbs")
        or not text.casefold().startswith(subject_text.casefold() + " ")
    ):
        return None
    tail = text[len(subject_text) :]
    # Do not pretend that an auxiliary has the same syntax as a lexical verb.
    if tail.strip().casefold().split(maxsplit=1)[0] in {
        "do",
        "does",
        "did",
        "will",
        "can",
        "could",
        "would",
        "should",
    }:
        return None
    result = copy.deepcopy(row)
    result["sentence"] = text[: len(subject_text)] + " " + adverb + tail
    result["analysis"]["predicate"]["adverbs"] = [{"lemma": adverb, "pos": "adverb"}]
    result["augmentation"] = "preverbal_adverb_v1"
    return result


def make_split(rows, adverbs=ADVERBS):
    augmented = []
    seen = {row["sentence"].casefold() for row in rows}
    for row in rows:
        for adverb in adverbs:
            candidate = augment_row(row, adverb)
            if candidate and candidate["sentence"].casefold() not in seen:
                seen.add(candidate["sentence"].casefold())
                augmented.append(candidate)
    return list(rows) + augmented, augmented


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--heldout", type=Path, default=ROOT / "data/heldout_evaluation/sentences.jsonl"
    )
    args = parser.parse_args()
    if args.output_dir.resolve() == args.input_dir.resolve():
        parser.error("Output directory must differ from the original data directory")
    heldout = validate_rows(read_jsonl(args.heldout))
    heldout_words = {
        word[field].casefold()
        for row in heldout
        for word in row["content_words"]
        for field in ("surface", "lemma")
    }
    prepared = {}
    for split in ("train", "validation", "test"):
        path = args.input_dir / f"{split}.jsonl"
        rows = read_jsonl(path)
        combined, additions = make_split(rows)
        if split == "train":
            overlaps = sorted(
                heldout_words.intersection(
                    tokens(json.dumps(additions, ensure_ascii=False))
                )
            )
            if overlaps:
                raise ValueError(
                    f"Augmentation contains held-out content words: {overlaps}"
                )
        prepared[split] = (combined, len(additions))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for split, (rows, added) in prepared.items():
        output = args.output_dir / f"{split}.jsonl"
        output.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        load_examples(output)
        print(
            f"{split}: {len(rows)} examples ({added} synthetic pre-verbal adverb variants)"
        )


if __name__ == "__main__":
    main()
