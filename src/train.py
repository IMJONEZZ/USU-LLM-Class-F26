import pandas as pd
import torch
from datasets import Dataset, DatasetDict
from tqdm import tqdm

from src.client_script import transform_for_api
from src.config import BATCH_SIZE, NO_TOKEN_ID, YES_TOKEN_ID
from src.prompts import prompt_to_user_message, return_string
from src.schemas import Inputs, Question


def build_examples(history_path):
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


def create_train_test_split(history_path) -> dict:
    dataset = Dataset.from_list(build_examples(history_path))

    train_temp = dataset.train_test_split(test_size=0.2, seed=42)
    val_test = train_temp["test"].train_test_split(test_size=0.5, seed=42)

    final_splits = DatasetDict(
        {
            "train": train_temp["train"],
            "validation": val_test["train"],
            "test": val_test["test"],
        }
    )
    return final_splits


def evaluate_dataset(dataset, tokenizer, model) -> pd.DataFrame:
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
