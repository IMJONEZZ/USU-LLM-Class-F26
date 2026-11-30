from src.schemas import Inputs, Question
from src.prompts import prompt_to_user_message, return_string
from src.client_script import transform_for_api
from datasets import Dataset, DatasetDict


def build_examples(history_path):
    records = transform_for_api(history_path)
    examples = []
    for i, past in enumerate(records):
        if past.skipped:
            continue
        target = Question(question=past.question, topic=past.topic)
        inputs = Inputs(candidate_questions=[target], history=records[:i])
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
