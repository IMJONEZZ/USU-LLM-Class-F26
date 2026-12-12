import json

import pytest

from src.training import load_examples, tokenize_example


class TinyTokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(char) + 1 for char in text]


def test_masks_prompt_and_preserves_output():
    example = {"sentence": "A bird sings.", "analysis": {"tense": "present"}}
    tokens = tokenize_example(example, TinyTokenizer(), 1000)
    first_label = next(i for i, label in enumerate(tokens["labels"]) if label != -100)
    target = json.dumps(example["analysis"], separators=(",", ":"))
    assert tokens["input_ids"][first_label:-1] == TinyTokenizer().encode(target)
    assert tokens["labels"][-1] == 0
    with pytest.raises(ValueError, match="exceeds"):
        tokenize_example(example, TinyTokenizer(), 5)


def test_dataset_load_and_validation(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps({"sentence": "Example", "analysis": {}}) + "\n")
    with pytest.raises(ValueError, match="Invalid example"):
        load_examples(path)
    assert (
        len(
            load_examples(
                __import__("src.training", fromlist=["DEFAULT_DATA"]).DEFAULT_DATA
                / "train.jsonl"
            )
        )
        == 463
    )


def test_structural_training_data_rejects_cross_field_contradictions(tmp_path):
    from src.training import DEFAULT_DATA

    row = json.loads(
        (DEFAULT_DATA / "train.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    row["analysis"]["tense"] = "past"
    row["analysis"]["past_aspect"] = "not_applicable"
    path = tmp_path / "invalid.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid example"):
        load_examples(path)


def test_sentence_splits_do_not_overlap():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "data"
    for dataset in ("structural_examples", "lexical_examples", "placement_examples"):
        splits = {
            split: {
                json.loads(line)["sentence"]
                for line in (root / dataset / f"{split}.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            }
            for split in ("train", "validation", "test")
        }
        assert not splits["train"] & splits["validation"]
        assert not splits["train"] & splits["test"]
        assert not splits["validation"] & splits["test"]


def test_structural_data_has_person_and_nonperson_noun_referents():
    from src.training import DEFAULT_DATA

    rows = [
        json.loads(line)
        for line in (DEFAULT_DATA / "train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    example = next(
        row for row in rows if row["sentence"] == "The coach trains the player."
    )
    assert example["analysis"]["subject"]["referent_type"] == "person"
    assert example["analysis"]["predicate"]["object"]["referent_type"] == "person"
    example = next(
        row for row in rows if row["sentence"] == "The girl reads the letter."
    )
    assert example["analysis"]["subject"]["referent_type"] == "person"
    assert example["analysis"]["predicate"]["object"]["referent_type"] == "nonperson"


def test_gloss_training_uses_runtime_candidates_and_prompt(tmp_path):
    import sqlite3

    from src.training import load_gloss_examples, tokenize_gloss_examples
    from translator.sense_candidates import get_sense_candidates

    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)")
    entry = {
        "senses": [
            {"glosses": ["A river edge."]},
            {"glosses": ["Old use."], "tags": ["obsolete"]},
        ]
    }
    db.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        ("bank", "en", "noun", json.dumps(entry)),
    )
    candidate = next(
        c
        for c in get_sense_candidates(db, "bank", "noun")
        if c.gloss == "A river edge."
    )
    row = {
        "sentence": "The bank is steep.",
        "target": {"lemma": "bank", "pos": "noun", "occurrence_id": "one"},
        "gloss": candidate.gloss,
        "sense_candidates": [
            {"entry_id": candidate.entry_id, "sense_index": candidate.sense_index}
        ],
    }
    path = tmp_path / "gloss.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    examples, skipped = load_gloss_examples(path, db)
    assert skipped == {"redirect": 0, "excluded": 0}
    assert "A river edge." in examples[0]["prompt"]
    assert "Old use." not in examples[0]["prompt"]
    assert examples[0]["target"] == {"gloss": "A river edge."}
    encoded, too_long = tokenize_gloss_examples(examples, TinyTokenizer(), 10000)
    assert len(encoded) == 1 and too_long == 0
    assert tokenize_gloss_examples(examples, TinyTokenizer(), 5)[1] == 1


def test_gloss_training_accepts_explicit_uncertainty(tmp_path):
    import sqlite3

    from src.training import load_gloss_examples, tokenize_grounded_gloss_examples

    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)")
    db.execute(
        "INSERT INTO entries VALUES (?, ?, ?, ?)",
        (
            "bank",
            "en",
            "noun",
            json.dumps(
                {
                    "senses": [
                        {"glosses": ["A river edge."]},
                        {"glosses": ["A financial institution."]},
                    ]
                }
            ),
        ),
    )
    row = {
        "sentence": "She saw the bank.",
        "target": {"occurrence_id": "object", "lemma": "bank", "pos": "noun"},
        "status": "uncertain",
    }
    path = tmp_path / "examples.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf8")
    examples, skipped = load_gloss_examples(path, db)
    assert skipped == {"redirect": 0, "excluded": 0}
    assert examples[0]["target"] == {"gloss": "__uncertain__"}
    tokens, overlong, chunked = tokenize_grounded_gloss_examples(
        examples, TinyTokenizer(), 2000
    )
    assert (len(tokens), overlong, chunked) == (1, 0, 0)


def test_prompt_and_target_are_encoded_as_separate_segments():
    from src.training import tokenize_completion

    class BoundaryTokenizer(TinyTokenizer):
        def encode(self, text, add_special_tokens=False):
            if text == 'prompt{"gloss":"meaning"}':
                return [999]  # Simulate a token spanning the prompt boundary.
            return super().encode(text, add_special_tokens=add_special_tokens)

    tokenizer = BoundaryTokenizer()
    result = tokenize_completion("prompt", {"gloss": "meaning"}, tokenizer, 1000)
    prefix = tokenizer.encode("prompt")
    answer = tokenizer.encode('{"gloss":"meaning"}')
    assert result["input_ids"] == prefix + answer + [tokenizer.eos_token_id]
    assert result["labels"] == [-100] * len(prefix) + answer + [tokenizer.eos_token_id]
