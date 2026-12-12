"""Turn answer history into training data, score predictions and time training steps."""

import math
import time

import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from tqdm import tqdm
from transformers import AutoTokenizer, TrainerCallback

from src.client_script import transform_for_api
from src.config import (
    BATCH_SIZE,
    NO_TOKEN_ID,
    TEST_FRAC,
    VAL_FRAC,
    YES_TOKEN_ID,
)
from src.prompts import prompt_to_user_message, return_string
from src.schemas import Inputs, Question


def build_examples(history_path):
    """Build one training example for each non-skipped history record.

    The prompt holds up to the 5 records before it as history, then the
    question. The completion is ``" Yes"`` if the user answered correctly and
    ``" No"`` if not.

    Args:
        history_path: Path of the JSONL history file.

    Returns:
        A list of dicts with the keys ``prompt`` and ``completion``.
    """
    records = transform_for_api(history_path)
    examples = []
    for i, past in enumerate(records):
        if past.skipped:
            continue
        target = Question(question=past.question, topic=past.topic)
        inputs = Inputs(
            candidate_questions=[target], history=records[max(0, i - 5) : i]
        )
        examples.append(
            {
                "prompt": prompt_to_user_message(inputs)[0],
                "completion": " " + return_string(past.correct),
            }
        )
    return examples


def create_train_test_split(history_path) -> DatasetDict:
    """Oldest examples train, the next ones validate, the newest test."""
    dataset = Dataset.from_list(build_examples(history_path))
    n = len(dataset)
    n_test = math.ceil(TEST_FRAC * n)
    n_val = math.ceil(VAL_FRAC * n)
    n_train = n - n_val - n_test
    return DatasetDict(
        {
            "train": dataset.select(range(n_train)),
            "validation": dataset.select(range(n_train, n_train + n_val)),
            "test": dataset.select(range(n_train + n_val, n)),
        }
    )


def time_folds(history_path, n_folds) -> list:
    """Forward-chaining folds over everything except the test set.

    Fold k trains on all examples before its validation chunk, so a prompt
    never contains an answer from its own future.
    """
    dataset = Dataset.from_list(build_examples(history_path))
    dev = dataset.select(range(len(dataset) - math.ceil(TEST_FRAC * len(dataset))))
    chunk = len(dev) // (n_folds + 1)
    first = len(dev) - n_folds * chunk
    folds = []
    for k in range(n_folds):
        end = first + k * chunk
        folds.append((dev.select(range(end)), dev.select(range(end, end + chunk))))
    return folds


def evaluate_dataset(dataset, tokenizer, model) -> pd.DataFrame:
    """Predict Yes or No for every prompt in a dataset.

    Runs the model in batches and compares the Yes and No logits at the last
    token. The prediction is Yes when the Yes logit is higher.

    Args:
        dataset: Has the columns ``prompt`` and ``completion``.
        tokenizer: Must pad on the left, so the last position is a real token.
        model: The language model.

    Returns:
        A table with one row per prompt and the columns ``true_yes``,
        ``pred_yes``, ``yes_logit`` and ``no_logit``.
    """
    test_prompts = dataset["prompt"]

    test_pred_yes = []
    test_yes_logits = []
    test_no_logits = []

    for start in tqdm(range(0, len(test_prompts), BATCH_SIZE)):
        batch_enc = tokenizer(
            test_prompts[start : start + BATCH_SIZE], padding=True, return_tensors="pt"
        ).to(model.device)
        with torch.no_grad():
            batch_last = model(**batch_enc).logits[:, -1, :].float()
        test_yes_logits += batch_last[:, YES_TOKEN_ID].tolist()
        test_no_logits += batch_last[:, NO_TOKEN_ID].tolist()
        test_pred_yes += (
            batch_last[:, YES_TOKEN_ID] > batch_last[:, NO_TOKEN_ID]
        ).tolist()

    test_true_yes = [c.strip() == "Yes" for c in dataset["completion"]]
    test_results = pd.DataFrame(
        {
            "true_yes": test_true_yes,
            "pred_yes": test_pred_yes,
            "yes_logit": test_yes_logits,
            "no_logit": test_no_logits,
        }
    )
    return test_results


def score_predictions(results: pd.DataFrame) -> dict:
    """Accuracy, plus precision and recall for Yes (0.0 when undefined)."""
    tp = int((results.true_yes & results.pred_yes).sum())
    fp = int((~results.true_yes & results.pred_yes).sum())
    fn = int((results.true_yes & ~results.pred_yes).sum())
    return {
        "n": len(results),
        "true_yes": int(results.true_yes.sum()),
        "pred_yes": int(results.pred_yes.sum()),
        "accuracy": float((results.true_yes == results.pred_yes).mean()),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


class StepTimer(TrainerCallback):
    """Wall time and peak GPU memory of the optimizer steps, excluding evaluation."""

    def __init__(self):
        self.times = []
        self.peak_allocated = 0  # bytes tensors use
        self.peak_reserved = 0  # bytes the process holds, closer to nvidia-smi

    def on_step_begin(self, args, state, control, **kwargs):
        """Reset the memory peaks and start the clock."""
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        self.start = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        """Record the step's wall time and update the memory peaks."""
        torch.cuda.synchronize()
        self.times.append(time.perf_counter() - self.start)
        self.peak_allocated = max(
            self.peak_allocated, torch.cuda.max_memory_allocated()
        )
        self.peak_reserved = max(self.peak_reserved, torch.cuda.max_memory_reserved())


def compute_max_length(model_path, history_path):
    """Tokens in the longest prompt + completion, plus 1 for the end token."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    examples = build_examples(history_path)
    return (
        max(len(tokenizer(e["prompt"] + e["completion"]).input_ids) for e in examples)
        + 1
    )
