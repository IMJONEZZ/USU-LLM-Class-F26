"""CLI-level checks for evaluation and data-generation workflows."""

import json
import sqlite3
import sys
from types import SimpleNamespace

import pytest

from src import (
    augment_gloss,
    augment_structure,
    evaluate_gloss,
    evaluate_phase,
    evaluate_sense_comparison,
    evaluate_structure,
    evaluate_structure_comparison,
    evaluate_translations,
    training,
)
from translator.sense_candidates import get_sense_candidates


@pytest.fixture
def evaluation_inputs(tmp_path):
    structure = json.loads(
        (training.DEFAULT_DATA / "train.jsonl").read_text().splitlines()[0]
    )
    structure_file = tmp_path / "structure.jsonl"
    structure_file.write_text(json.dumps(structure) + "\n")
    dictionary = tmp_path / "dictionary.db"
    with sqlite3.connect(dictionary) as db:
        db.execute(
            "CREATE TABLE entries (word TEXT, lang_code TEXT, pos TEXT, data TEXT)"
        )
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
        candidate = next(
            c
            for c in get_sense_candidates(db, "bank", "noun")
            if c.gloss == "A river edge."
        )
    row = {
        "sentence": "The bank is steep.",
        "target": {"occurrence_id": "head", "lemma": "bank", "pos": "noun"},
        "gloss": candidate.gloss,
        "sense_candidates": [
            {"entry_id": candidate.entry_id, "sense_index": candidate.sense_index}
        ],
    }
    gloss_file = tmp_path / "gloss.jsonl"
    gloss_file.write_text(json.dumps(row) + "\n")
    return structure, structure_file, dictionary, gloss_file


class FakeDecoder:
    def __init__(self, structure):
        self.structure = structure

    def generate(self, prompt, schema):
        if "gloss" in schema.get("properties", {}):
            return json.dumps({"gloss": "A river edge."})
        return json.dumps(self.structure)


def test_structure_evaluation_cli_writes_predictions(
    monkeypatch, tmp_path, evaluation_inputs
):
    row, data, _, _ = evaluation_inputs
    monkeypatch.setattr(
        evaluate_structure.TransformersConstrainedDecoder,
        "from_pretrained",
        lambda *a, **kw: FakeDecoder(row["analysis"]),
    )
    out = tmp_path / "nested" / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_structure",
            "--model",
            "fixture",
            "--data",
            str(data),
            "--output",
            str(out),
            "--limit",
            "1",
        ],
    )
    evaluate_structure.main()
    result = json.loads(out.read_text())
    assert result["exact"] == 1 and result["errors"] == 0
    assert result["results"][0]["sentence"] == row["sentence"]


def test_gloss_evaluation_cli_scores_dictionary_gloss(
    monkeypatch, tmp_path, evaluation_inputs
):
    row, _, database, data = evaluation_inputs
    monkeypatch.setattr(
        evaluate_gloss.TransformersConstrainedDecoder,
        "from_pretrained",
        lambda *a, **kw: FakeDecoder(row["analysis"]),
    )
    out = tmp_path / "nested" / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_gloss",
            "--model",
            "fixture",
            "--data",
            str(data),
            "--dictionary",
            str(database),
            "--output",
            str(out),
        ],
    )
    evaluate_gloss.main()
    result = json.loads(out.read_text())
    assert result["total"] == result["correct"] == 1
    assert result["results"][0]["prediction"] == "A river edge."


def test_phase_workflow_saves_both_reports(monkeypatch, tmp_path, evaluation_inputs):
    row, data, database, gloss = evaluation_inputs
    monkeypatch.setattr(
        evaluate_phase.TransformersConstrainedDecoder,
        "from_pretrained",
        lambda *a, **kw: FakeDecoder(row["analysis"]),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    out = tmp_path / "reports"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_phase",
            "--structure-model",
            "fixture-structure",
            "--gloss-model",
            "fixture-gloss",
            "--structure-data",
            str(data),
            "--gloss-data",
            str(gloss),
            "--dictionary",
            str(database),
            "--output-dir",
            str(out),
        ],
    )
    evaluate_phase.main()
    assert json.loads((out / "structure_evaluation.json").read_text())["exact"] == 1
    assert json.loads((out / "gloss_validation.json").read_text())["correct"] == 1


def test_structure_comparison_cli_runs_both_models(
    monkeypatch, tmp_path, evaluation_inputs
):
    row, data, database, _ = evaluation_inputs
    monkeypatch.setattr(
        evaluate_structure_comparison.TransformersConstrainedDecoder,
        "from_pretrained",
        lambda *a, **kw: FakeDecoder(row["analysis"]),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    out = tmp_path / "comparison.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "comparison",
            "--baseline",
            "first",
            "--candidate",
            "second",
            "--data",
            str(data),
            "--dictionary",
            str(database),
            "--output",
            str(out),
        ],
    )
    evaluate_structure_comparison.main()
    report = json.loads(out.read_text())
    assert (
        report["models"]["baseline"]["exact"]
        == report["models"]["candidate"]["exact"]
        == 1
    )
    assert report["models"]["baseline"]["model"] == "first"
    assert report["models"]["candidate"]["model"] == "second"


def test_sense_comparison_cli_saves_model_results(
    monkeypatch, tmp_path, evaluation_inputs
):
    _, _, database, _ = evaluation_inputs
    structure = {
        "sentence": "The cat eats the bank.",
        "analysis": {
            "tense": "present",
            "past_aspect": "not_applicable",
            "polarity": "positive",
            "subject": {
                "text": "The cat",
                "head": {"lemma": "cat", "pos": "noun"},
                "determiner": "definite",
                "number": "singular",
            },
            "predicate": {
                "head": {"lemma": "eat", "pos": "verb"},
                "object": {
                    "text": "the bank",
                    "head": {"lemma": "bank", "pos": "noun"},
                    "determiner": "definite",
                    "number": "singular",
                },
            },
        },
    }
    case = {
        "id": "one",
        "expected_support": "supported",
        "sentence": structure["sentence"],
        "references": ["El gato come el banco."],
        "content_words": [{"surface": "bank", "lemma": "bank"}],
        "sense_targets": [
            {
                "lemma": "bank",
                "pos": "noun",
                "intended_meaning": "river",
                "acceptable_glosses": ["A river edge."],
            }
        ],
    }
    data, structures, out = (
        tmp_path / "cases.jsonl",
        tmp_path / "structures.jsonl",
        tmp_path / "out.json",
    )
    data.write_text(json.dumps(case) + "\n")
    structures.write_text(json.dumps(structure) + "\n")
    monkeypatch.setattr(
        evaluate_sense_comparison.TransformersConstrainedDecoder,
        "from_pretrained",
        lambda *a, **kw: FakeDecoder(structure["analysis"]),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "comparison",
            "--baseline",
            "first",
            "--candidate",
            "second",
            "--data",
            str(data),
            "--structures",
            str(structures),
            "--dictionary",
            str(database),
            "--output",
            str(out),
        ],
    )
    evaluate_sense_comparison.main()
    report = json.loads(out.read_text())
    assert report["models"]["baseline"]["resolved_matches"] == 1
    assert report["models"]["candidate"]["resolved_matches"] == 1


def test_augmentation_workflow_preserves_splits_and_rejects_overwrite(
    monkeypatch, tmp_path, evaluation_inputs
):
    row, _, _, _ = evaluation_inputs
    inputs, output = tmp_path / "input", tmp_path / "output"
    inputs.mkdir()
    for split in ("train", "validation", "test"):
        (inputs / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(
        json.dumps(
            {
                "id": "x",
                "expected_support": "supported",
                "sentence": "A whale swims.",
                "references": ["Una ballena nada."],
                "content_words": [{"surface": "whale", "lemma": "whale"}],
            }
        )
        + "\n"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "augment",
            "--input-dir",
            str(inputs),
            "--output-dir",
            str(output),
            "--heldout",
            str(heldout),
        ],
    )
    augment_structure.main()
    assert len((output / "train.jsonl").read_text().splitlines()) == 4
    monkeypatch.setattr(
        sys,
        "argv",
        ["augment", "--input-dir", str(inputs), "--output-dir", str(inputs)],
    )
    with pytest.raises(SystemExit):
        augment_structure.main()


def test_translation_evaluation_cli_rejects_conflicting_arguments(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_translations", "--run", "--predictions", "existing.jsonl"],
    )
    with pytest.raises(SystemExit):
        evaluate_translations.main()


def test_contrastive_gloss_augmentation_uses_dictionary_and_keeps_splits(
    monkeypatch, tmp_path, evaluation_inputs
):
    _, _, database, gloss = evaluation_inputs
    inputs, output = tmp_path / "input", tmp_path / "output"
    inputs.mkdir()
    for split in ("train", "validation", "test"):
        (inputs / f"{split}.jsonl").write_text(gloss.read_text())
    heldout = tmp_path / "heldout.jsonl"
    heldout.write_text(
        json.dumps(
            {
                "id": "x",
                "sentence": "A whale swims.",
                "references": ["Una ballena nada."],
                "expected_support": "supported",
                "content_words": [{"surface": "whale", "lemma": "whale"}],
            }
        )
        + "\n"
    )
    monkeypatch.setattr(
        augment_gloss,
        "CONTRASTS",
        {("bank", "A river edge."): ["We walked by the bank."]},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "augment_gloss",
            "--input-dir",
            str(inputs),
            "--output-dir",
            str(output),
            "--dictionary",
            str(database),
            "--heldout",
            str(heldout),
        ],
    )
    augment_gloss.main()
    train = [
        json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()
    ]
    assert len(train) == 2
    assert train[1]["gloss"] == "A river edge."
    assert train[1]["sense_candidates"] == train[0]["sense_candidates"]
    assert (output / "validation.jsonl").read_text() == gloss.read_text()
    assert (output / "test.jsonl").read_text() == gloss.read_text()


def test_translation_evaluation_cli_compares_saved_predictions(monkeypatch, tmp_path):
    case = {
        "id": "one",
        "sentence": "A whale swims.",
        "references": ["Una ballena nada."],
        "expected_support": "supported",
        "content_words": [{"surface": "whale", "lemma": "whale"}],
    }
    cases, predictions, output = (
        tmp_path / "cases.jsonl",
        tmp_path / "predictions.jsonl",
        tmp_path / "result.json",
    )
    cases.write_text(json.dumps(case) + "\n")
    predictions.write_text(
        json.dumps({"id": "one", "translations": ["Una ballena nada."], "status": "ok"})
        + "\n"
    )
    monkeypatch.setattr(
        evaluate_translations, "audit_vocabulary", lambda *args: {"overlaps": []}
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_translations",
            "--data",
            str(cases),
            "--predictions",
            str(predictions),
            "--output",
            str(output),
        ],
    )
    evaluate_translations.main()
    report = json.loads(output.read_text())
    assert report["comparison"]["total"] == 1
    assert report["comparison"]["exact_reference_matches"] == 1


def test_vocabulary_audit_catches_candidates_from_fixture_dictionary(
    tmp_path, evaluation_inputs
):
    _, _, database, gloss = evaluation_inputs
    root = tmp_path / "datasets"
    for name in evaluate_translations.TRAINING_DIRS:
        directory = root / name
        directory.mkdir(parents=True)
        for split in ("train", "validation", "test"):
            (directory / f"{split}.jsonl").write_text(
                gloss.read_text() if name == "gloss_examples" else "{}\n"
            )
    case = {
        "id": "one",
        "sentence": "A whale swims.",
        "references": ["Una ballena nada."],
        "expected_support": "supported",
        "content_words": [{"surface": "whale", "lemma": "whale"}],
    }
    report = evaluate_translations.audit_vocabulary([case], root, database)
    assert report["overlaps"] == []
    assert report["gloss_prompts_checked"] == 3
    case["content_words"] = [{"surface": "bank", "lemma": "bank"}]
    report = evaluate_translations.audit_vocabulary([case], root, database)
    assert {entry["word"] for entry in report["overlaps"]} == {"bank"}


def test_evaluation_run_records_timeout_and_continues(monkeypatch, tmp_path):
    import subprocess

    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(command, 2)
        return SimpleNamespace(stdout="Spanish: bien\n", stderr="", returncode=0)

    monkeypatch.setattr(evaluate_translations.subprocess, "run", run)
    output = tmp_path / "predictions.jsonl"
    predictions = evaluate_translations.run_cases(
        [{"id": "first", "sentence": "One."}, {"id": "second", "sentence": "Two."}],
        "structure",
        "gloss",
        32,
        2,
        output,
    )
    assert predictions[0]["status"] == "timeout"
    assert predictions[1]["translations"] == ["bien"]
    assert [json.loads(line)["id"] for line in output.read_text().splitlines()] == [
        "first",
        "second",
    ]
