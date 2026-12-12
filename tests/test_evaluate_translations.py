import json
from types import SimpleNamespace

import pytest

from src.evaluate_translations import (
    DEFAULT_SET,
    audit_vocabulary,
    compare,
    normalize,
    parse_output,
    read_jsonl,
    run_cases,
    validate_rows,
)


def test_dataset_has_ten_unique_cases_with_annotated_content_words():
    rows = validate_rows(read_jsonl(DEFAULT_SET))
    assert len(rows) == 10
    assert all(row["expected_support"] == "supported" for row in rows)
    assert sum(row["gender_ambiguous"] for row in rows) == 1
    assert any("duck animal" in row["features"] for row in rows)
    assert any("duck action" in row["features"] for row in rows)
    assert any("adverb" in row["features"] for row in rows)
    assert any("negation" in row["features"] for row in rows)
    assert "proper name" in rows[0]["features"]
    assert rows[0]["content_words"][0] == {"surface": "Sofia", "lemma": "Sofia"}
    function_words = {"the", "does", "do", "not", "will", "he", "she"}
    from src.evaluate_translations import tokens

    for row in rows:
        annotated = {item["surface"].casefold() for item in row["content_words"]}
        assert tokens(row["sentence"]) - annotated <= function_words
        assert all(item["lemma"] for item in row["content_words"])
        assert row["sense_targets"]


def test_predictions_from_previous_set_are_rejected():
    rows = read_jsonl(DEFAULT_SET)
    with pytest.raises(ValueError, match="Unknown prediction IDs"):
        compare(rows, [{"id": "oov01", "translations": ["old result"]}])


def test_development_structures_match_evaluation_sentences():
    from src.training import load_examples

    examples = read_jsonl(DEFAULT_SET)
    structures = load_examples(DEFAULT_SET.parent / "dev_structure.jsonl")
    assert [(row["id"], row["sentence"]) for row in examples] == [
        (row["group"], row["sentence"]) for row in structures
    ]


def test_vocabulary_audit_checks_existing_splits_and_gloss_prompts():
    root = DEFAULT_SET.parents[2]
    database = root / "data/dictionary.db"
    if not database.exists():
        pytest.skip("local dictionary is unavailable")
    rows = read_jsonl(DEFAULT_SET)
    report = audit_vocabulary(rows, root / "data", database)
    assert report["overlaps"] == []
    assert report["gloss_prompts_checked"] > 0
    for name in ("structural_experiments", "gloss_experiments"):
        if (root / "data" / name).exists():
            assert any(name in path for path in report["training_files"])
    rows[0]["content_words"][0]["lemma"] = "girl"
    assert any(
        entry["word"] == "girl"
        for entry in audit_vocabulary(rows, root / "data", database)["overlaps"]
    )


def test_comparison_tracks_alternatives_and_missing_without_equating_accents():
    rows = [
        {
            "id": "one",
            "sentence": "A.",
            "references": ["El delfín."],
            "expected_support": "supported",
        },
        {
            "id": "two",
            "sentence": "B.",
            "references": ["El gato."],
            "expected_support": "unsupported",
        },
    ]
    result = compare(
        rows,
        [{"id": "one", "translations": ["el delfin", "EL DELFÍN!"], "status": "ok"}],
    )
    assert result["exact_reference_matches"] == 1
    assert result["default_reference_matches"] == 0
    assert result["alternative_only_reference_matches"] == 1
    assert result["cases"][0]["matched_references"] == ["EL DELFÍN!"]
    assert result["cases"][1]["exact_reference_match"] is None
    assert normalize("delfín") != normalize("delfin")
    with pytest.raises(ValueError, match="Duplicate"):
        compare(rows, [{"id": "one"}, {"id": "one"}])


def test_comparison_reports_english_sense_even_if_translation_failed():
    row = {
        "id": "one",
        "sentence": "The duck eats.",
        "expected_support": "supported",
        "references": ["El pato come."],
        "sense_targets": [
            {"lemma": "duck", "pos": "noun", "acceptable_glosses": ["A bird."]}
        ],
    }
    structure = {
        "subject": {
            "head": {
                "occurrence_id": "sentence.subject.head",
                "lemma": "duck",
                "pos": "noun",
            }
        }
    }
    output = (
        "Grounded semantic analysis:\n"
        + json.dumps(structure)
        + "\nsentence.subject.head: resolved: A medical urinal.\n"
    )
    report = compare(
        [row], [{"id": "one", "status": "error", "translations": [], "stdout": output}]
    )
    assert report["target_senses_observed"] == 1
    assert report["target_sense_exact_gloss_matches"] == 0
    assert (
        report["cases"][0]["sense_results"][0]["observed"][0]["gloss"]
        == "A medical urinal."
    )


def test_parse_cli_alternatives():
    output = 'Spanish: la buena niña\n\nAlternatives and uncertainty:\n{"translations":["la buena niña","la niña buena"]}\n\nTiming summary:'
    assert parse_output(output) == ["la buena niña", "la niña buena"]
    assert parse_output("failure") == []


def test_run_captures_partial_failures_and_saves(monkeypatch, tmp_path):
    from src import evaluate_translations

    outputs = iter(
        [
            SimpleNamespace(stdout="Spanish: correcto\n", stderr="", returncode=0),
            SimpleNamespace(stdout="", stderr="unsupported", returncode=1),
        ]
    )
    monkeypatch.setattr(
        evaluate_translations.subprocess, "run", lambda *args, **kwargs: next(outputs)
    )
    rows = [{"id": "one", "sentence": "A"}, {"id": "two", "sentence": "B"}]
    path = tmp_path / "predictions.jsonl"
    predictions = run_cases(rows, "model", "gloss", 64, 30, path)
    assert predictions[0]["translations"] == ["correcto"]
    assert predictions[1]["status"] == "error"
    assert predictions[1]["error"] == "unsupported"
    assert [json.loads(line)["id"] for line in path.read_text().splitlines()] == [
        "one",
        "two",
    ]
