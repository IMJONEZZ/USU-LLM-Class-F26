"""Exercise training orchestration without downloading models or requiring a GPU."""

import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from src import training
from translator.sense_candidates import get_sense_candidates


class CharacterTokenizer:
    eos_token_id = 0
    eos_token = "<eos>"
    pad_token_id = None

    def encode(self, text, add_special_tokens=False):
        return [ord(char) + 1 for char in text]

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "tokenizer.saved").write_text("saved")


@pytest.fixture
def training_inputs(tmp_path):
    structure = json.loads(
        (training.DEFAULT_DATA / "train.jsonl").read_text().splitlines()[0]
    )
    files = {}
    for split in ("train", "validation", "test"):
        path = tmp_path / f"structure-{split}.jsonl"
        path.write_text(json.dumps(structure) + "\n")
        files[split] = path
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
    gloss_dir = tmp_path / "gloss"
    gloss_dir.mkdir()
    row = {
        "sentence": "The bank is steep.",
        "target": {"occurrence_id": "one", "lemma": "bank", "pos": "noun"},
        "gloss": candidate.gloss,
        "sense_candidates": [
            {"entry_id": candidate.entry_id, "sense_index": candidate.sense_index}
        ],
    }
    for split in files:
        (gloss_dir / f"{split}.jsonl").write_text(json.dumps(row) + "\n")
    return files, dictionary, gloss_dir


@pytest.fixture
def fake_training_dependencies(monkeypatch):
    recorded = {}
    tokenizer = CharacterTokenizer()
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="gpt_neox", use_cache=True),
        print_trainable_parameters=lambda: None,
    )

    def factory(value):
        return SimpleNamespace(from_pretrained=lambda name: value)

    class Arguments:
        def __init__(self, **kwargs):
            recorded["arguments"] = kwargs

    class FakeTrainer:
        def __init__(self, **kwargs):
            recorded["trainer"] = kwargs
            self.state = SimpleNamespace(
                best_metric=0.25, best_model_checkpoint="checkpoint-best"
            )

        def train(self):
            recorded["trained"] = True
            return SimpleNamespace(metrics={"train_loss": 0.5})

        def log_metrics(self, name, metrics):
            recorded.setdefault("logged", {})[name] = metrics

        def save_metrics(self, name, metrics):
            recorded.setdefault("saved", {})[name] = metrics

        def save_model(self, path):
            recorded["model_path"] = path

        def evaluate(self, *, eval_dataset, metric_key_prefix):
            recorded.setdefault("evaluated", {})[metric_key_prefix] = eval_dataset
            return {f"{metric_key_prefix}_loss": 0.75}

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda: True)
    )
    fake_peft = SimpleNamespace(
        LoraConfig=lambda **kwargs: recorded.setdefault("lora", kwargs),
        TaskType=SimpleNamespace(CAUSAL_LM="causal"),
        get_peft_model=lambda model, config: model,
    )
    fake_transformers = SimpleNamespace(
        AutoConfig=factory(SimpleNamespace(max_position_embeddings=4096)),
        AutoModelForCausalLM=factory(model),
        AutoTokenizer=factory(tokenizer),
        DataCollatorForSeq2Seq=lambda tokenizer, **kwargs: kwargs,
        EarlyStoppingCallback=lambda **kwargs: kwargs,
        Trainer=FakeTrainer,
        TrainingArguments=Arguments,
        set_seed=lambda seed: recorded.setdefault("seed", seed),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return recorded, fake_torch, model


@pytest.mark.parametrize(
    "task, expected_splits",
    [
        ("structure", {"test_structure"}),
        ("gloss", {"test_gloss"}),
        ("both", {"test_structure", "test_gloss"}),
    ],
)
def test_training_workflow_saves_best_and_evaluates_task_splits(
    monkeypatch,
    tmp_path,
    training_inputs,
    fake_training_dependencies,
    task,
    expected_splits,
):
    files, dictionary, gloss_dir = training_inputs
    recorded, _, model = fake_training_dependencies
    output = tmp_path / "adapter"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "training.py",
            "--task",
            task,
            "--model",
            "fixture",
            "--train-file",
            str(files["train"]),
            "--validation-file",
            str(files["validation"]),
            "--test-file",
            str(files["test"]),
            "--dictionary",
            str(dictionary),
            "--gloss-dir",
            str(gloss_dir),
            "--output-dir",
            str(output),
            "--epochs",
            "10",
            "--early-stopping-patience",
            "5",
        ],
    )
    training.main()
    assert recorded["trained"] is True
    assert recorded["arguments"]["load_best_model_at_end"] is True
    assert recorded["arguments"]["metric_for_best_model"] == "eval_loss"
    assert recorded["trainer"]["callbacks"] == [{"early_stopping_patience": 5}]
    assert recorded["saved"]["validation_best"] == {"loss": 0.25}
    assert set(recorded["evaluated"]) == expected_splits
    assert all(len(dataset) == 1 for dataset in recorded["evaluated"].values())
    assert len(recorded["trainer"]["train_dataset"]) == len(expected_splits)
    assert recorded["lora"]["target_modules"] == ["query_key_value"]
    assert model.config.use_cache is False
    assert (output / "tokenizer.saved").exists()


def test_training_reports_missing_cuda(monkeypatch, fake_training_dependencies, capsys):
    _, fake_torch, _ = fake_training_dependencies
    fake_torch.cuda.is_available = lambda: False
    monkeypatch.setattr(sys, "argv", ["training.py", "--task", "structure"])
    with pytest.raises(SystemExit):
        training.main()
    assert "CUDA is unavailable" in capsys.readouterr().err
