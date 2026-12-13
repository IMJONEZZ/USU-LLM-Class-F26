"""Fine-tune a Pythia LoRA adapter on structure and dictionary gloss selection."""

import argparse
import copy
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "structural_examples"
DEFAULT_GLOSS_DATA = ROOT / "data" / "gloss_examples"


@contextmanager
def preparation_step(description: str):
    """Show progress even when preparation takes a long time or fails."""
    print(f"[preparation] {description}...", flush=True)
    started = perf_counter()
    try:
        yield
    except Exception:
        print(
            f"[preparation] {description} failed after {perf_counter() - started:.1f}s",
            flush=True,
        )
        raise
    else:
        print(
            f"[preparation] {description} done ({perf_counter() - started:.1f}s)",
            flush=True,
        )


def prompt_for_sentence(sentence: str) -> str:
    from translator.semantic_analysis import structural_prompt

    return structural_prompt(sentence)


def load_examples(path: Path) -> list[dict]:
    from jsonschema import Draft202012Validator

    from translator.structural_constraints import (
        assign_occurrence_ids,
        generation_schema,
    )
    from translator.structural_schema import StructuralSentence

    validator = Draft202012Validator(generation_schema())
    examples = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if (
                    not isinstance(record["sentence"], str)
                    or not record["sentence"].strip()
                ):
                    raise ValueError("sentence must be a nonempty string")
                validator.validate(record["analysis"])
                normalized = copy.deepcopy(record["analysis"])
                normalized["text"] = record["sentence"]
                assign_occurrence_ids(normalized)
                StructuralSentence.model_validate(normalized)
            except Exception as exc:
                raise ValueError(f"Invalid example at {path}:{number}: {exc}") from exc
            examples.append(record)
    if not examples:
        raise ValueError(f"No examples in {path}")
    return examples


def tokenize_example(example: dict, tokenizer, max_length: int) -> dict:
    prompt = prompt_for_sentence(example["sentence"])
    return tokenize_completion(prompt, example["analysis"], tokenizer, max_length)


def tokenize_completion(
    prompt: str, target_data: dict, tokenizer, max_length: int
) -> dict:
    target = json.dumps(target_data, ensure_ascii=False, separators=(",", ":"))
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    # Generation starts with the prompt already tokenized. Encode the answer
    # separately so BPE merges cannot cross that inference-time boundary.
    target_ids = tokenizer.encode(target, add_special_tokens=False)
    input_ids = prompt_ids + target_ids + [tokenizer.eos_token_id]
    if len(input_ids) > max_length:
        raise ValueError(f"Example exceeds max length {max_length}")
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": [-100] * len(prompt_ids) + input_ids[len(prompt_ids) :],
    }


def load_gloss_examples(
    path: Path, connection: sqlite3.Connection
) -> tuple[list[dict], dict[str, int]]:
    from translator.semantic_analysis import UNCERTAIN_GLOSS, gloss_prompt
    from translator.sense_candidates import get_sense_candidates
    from translator.sense_resolution import allowed_candidates
    from translator.structural_schema import LexicalOccurrence

    examples = []
    skipped = {"redirect": 0, "excluded": 0}
    cache = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "redirect" in row:
                skipped["redirect"] += 1
                continue
            occurrence = LexicalOccurrence.model_validate(row["target"])
            key = (occurrence.lemma, occurrence.pos)
            if key not in cache:
                cache[key] = allowed_candidates(get_sense_candidates(connection, *key))
            candidates = cache[key]
            if row.get("status") == "uncertain":
                if len({c.gloss for c in candidates}) < 2:
                    raise ValueError(
                        f"Uncertain label requires multiple glosses at {path}:{number}"
                    )
                target = UNCERTAIN_GLOSS
            else:
                matches = [c for c in candidates if c.gloss == row["gloss"]]
                if not matches:
                    # Labels referencing obsolete/archaic senses cannot be generated.
                    all_candidates = get_sense_candidates(connection, *key)
                    if any(c.gloss == row["gloss"] for c in all_candidates):
                        skipped["excluded"] += 1
                        continue
                    raise ValueError(
                        f"Dictionary gloss missing or changed at {path}:{number}"
                    )
                stored = {
                    (c["entry_id"], c["sense_index"]) for c in row["sense_candidates"]
                }
                if not {(c.entry_id, c.sense_index) for c in matches}.issubset(stored):
                    raise ValueError(
                        f"Dictionary sense identities changed at {path}:{number}"
                    )
                target = row["gloss"]
            examples.append(
                {
                    "prompt": gloss_prompt(row["sentence"], occurrence, candidates),
                    "target": {"gloss": target},
                    "sentence": row["sentence"],
                    "occurrence": occurrence,
                    "candidates": candidates,
                }
            )
    return examples, skipped


def tokenize_gloss_examples(examples: list[dict], tokenizer, max_length: int):
    result = []
    skipped = 0
    for example in examples:
        try:
            result.append(
                tokenize_completion(
                    example["prompt"], example["target"], tokenizer, max_length
                )
            )
        except ValueError as exc:
            if "exceeds max length" not in str(exc):
                raise
            skipped += 1
    return result, skipped


def tokenize_grounded_gloss_examples(examples: list[dict], tokenizer, max_length: int):
    from translator.semantic_analysis import (
        UNCERTAIN_GLOSS,
        AnalysisError,
        gloss_prompt,
        partition_gloss_candidates,
    )

    result = []
    skipped = 0
    chunked = 0
    for example in examples:
        try:
            chunks = partition_gloss_candidates(
                example["sentence"],
                example["occurrence"],
                example["candidates"],
                tokenizer,
                max_length,
            )
            gold = example["target"]["gloss"]
            if gold == UNCERTAIN_GLOSS:
                # A global abstention label cannot be assigned to an arbitrary chunk.
                if len(chunks) != 1:
                    skipped += 1
                    continue
                matching = chunks
            else:
                matching = [
                    chunk
                    for chunk in chunks
                    if any(candidate.gloss == gold for candidate in chunk)
                ]
            if len(matching) != 1:
                raise ValueError(
                    "Gold gloss does not identify exactly one candidate chunk"
                )
            result.append(
                tokenize_completion(
                    gloss_prompt(
                        example["sentence"], example["occurrence"], matching[0]
                    ),
                    example["target"],
                    tokenizer,
                    max_length,
                )
            )
            chunked += len(chunks) > 1
        except AnalysisError:
            skipped += 1
        except ValueError as exc:
            if "exceeds max length" not in str(exc):
                raise
            skipped += 1
    return result, skipped, chunked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=("structure", "gloss", "both"),
        default="both",
    )
    parser.add_argument("--model", default="EleutherAI/pythia-1.4b-deduped")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_DATA / "train.jsonl")
    parser.add_argument(
        "--validation-file", type=Path, default=DEFAULT_DATA / "validation.jsonl"
    )
    parser.add_argument("--test-file", type=Path, default=DEFAULT_DATA / "test.jsonl")
    parser.add_argument("--gloss-dir", type=Path, default=DEFAULT_GLOSS_DATA)
    parser.add_argument(
        "--dictionary", type=Path, default=ROOT / "data" / "dictionary.db"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=1,
        help="Stop after this many validation evaluations without improvement (0 disables early stopping; default: 1)",
    )
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.early_stopping_patience < 0:
        parser.error("--early-stopping-patience must be 0 or greater")
    if args.output_dir is None:
        suffix = {
            "structure": "structure",
            "gloss": "gloss",
            "both": "structure-gloss",
        }[args.task]
        args.output_dir = ROOT / "models" / f"pythia-{suffix}-lora"

    try:
        with preparation_step("Import training libraries"):
            import torch
            from peft import LoraConfig, TaskType, get_peft_model
            from transformers import (
                AutoConfig,
                AutoModelForCausalLM,
                AutoTokenizer,
                DataCollatorForSeq2Seq,
                EarlyStoppingCallback,
                Trainer,
                TrainingArguments,
                set_seed,
            )
    except ImportError as exc:
        parser.error(
            f"Missing training dependency: {exc}. Install peft with uv add peft."
        )
    if not torch.cuda.is_available():
        parser.error(
            "CUDA is unavailable; check the PyTorch installation and GPU drivers."
        )

    structure_splits = {}
    if args.task in ("structure", "both"):
        for split, path in (
            ("train", args.train_file),
            ("validation", args.validation_file),
            ("test", args.test_file),
        ):
            with preparation_step(f"Load and validate {split} structure examples"):
                structure_splits[split] = load_examples(path)
            print(f"  {split}: {len(structure_splits[split])} examples", flush=True)
    gloss_splits = {}
    if args.task in ("gloss", "both"):
        if not args.dictionary.is_file():
            parser.error(f"Dictionary not found: {args.dictionary}")
        with sqlite3.connect(
            args.dictionary.resolve().as_uri() + "?mode=ro", uri=True
        ) as connection:
            for split in ("train", "validation", "test"):
                with preparation_step(f"Load and validate {split} gloss examples"):
                    gloss_splits[split], skipped = load_gloss_examples(
                        args.gloss_dir / f"{split}.jsonl", connection
                    )
                print(
                    f"{split} gloss labels: {len(gloss_splits[split])} usable before tokenization; skipped {skipped}"
                )
    set_seed(args.seed)
    with preparation_step(f"Load tokenizer and model configuration for {args.model}"):
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model_config = AutoConfig.from_pretrained(args.model)
    if tokenizer.eos_token_id is None:
        raise ValueError("Model tokenizer must define an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    context_limit = getattr(model_config, "max_position_embeddings", args.max_length)
    max_length = min(args.max_length, context_limit)
    if max_length != args.max_length:
        print(f"Limiting sequence length to model context: {max_length}")
    structure_tokens = {}
    for split, rows in structure_splits.items():
        with preparation_step(f"Tokenize {split} structure examples ({len(rows)})"):
            structure_tokens[split] = [
                tokenize_example(row, tokenizer, max_length) for row in rows
            ]
    gloss_tokens = {}
    for split, rows in gloss_splits.items():
        with preparation_step(f"Tokenize {split} gloss examples ({len(rows)})"):
            gloss_tokens[split], skipped_long, chunked = (
                tokenize_grounded_gloss_examples(rows, tokenizer, max_length)
            )
        print(
            f"{split} gloss tokenized: {len(gloss_tokens[split])}; {chunked} chunked; skipped {skipped_long} overlong"
        )
        if not gloss_tokens[split]:
            raise ValueError(f"No usable {split} gloss examples after tokenization")
    train_data = structure_tokens.get("train", []) + gloss_tokens.get("train", [])
    validation_data = structure_tokens.get("validation", []) + gloss_tokens.get(
        "validation", []
    )
    with preparation_step(f"Load base model {args.model}"):
        model = AutoModelForCausalLM.from_pretrained(args.model)
    if model.config.model_type != "gpt_neox":
        raise ValueError(
            "This script's query_key_value LoRA target requires a Pythia/GPT-NeoX model"
        )
    model.config.use_cache = False
    config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["query_key_value"],
    )
    with preparation_step("Attach LoRA adapter"):
        model = get_peft_model(model, config)
    model.print_trainable_parameters()
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=torch.cuda.is_bf16_supported(),
        logging_strategy="steps",
        logging_steps=10,
        disable_tqdm=False,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
    )
    with preparation_step("Initialize trainer"):
        callbacks = []
        if args.early_stopping_patience:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=args.early_stopping_patience
                )
            )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_data,
            eval_dataset=validation_data,
            processing_class=tokenizer,
            data_collator=DataCollatorForSeq2Seq(tokenizer, label_pad_token_id=-100),
            callbacks=callbacks,
        )
    print(
        f"[training] Early stopping patience: {args.early_stopping_patience} validation evaluations"
        if args.early_stopping_patience
        else "[training] Early stopping disabled",
        flush=True,
    )
    print(
        "[training] Starting training; the progress bar will appear shortly.",
        flush=True,
    )
    train_result = trainer.train()
    trainer.log_metrics("train", train_result.metrics)
    trainer.save_metrics("train", train_result.metrics)
    print(f"Best validation loss: {trainer.state.best_metric}")
    print(f"Best validation checkpoint: {trainer.state.best_model_checkpoint}")
    trainer.save_metrics("validation_best", {"loss": trainer.state.best_metric})
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))
    for name, datasets in (
        ("test_structure", structure_tokens),
        ("test_gloss", gloss_tokens),
    ):
        if "test" in datasets:
            metrics = trainer.evaluate(
                eval_dataset=datasets["test"], metric_key_prefix=name
            )
            trainer.log_metrics(name, metrics)
            trainer.save_metrics(name, metrics)
    print(f"Saved LoRA adapter and tokenizer to {args.output_dir}")


if __name__ == "__main__":
    main()
