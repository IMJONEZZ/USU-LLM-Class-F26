# Testing and evaluation

Distinguish **structural correctness**, **English sense selection**, **Spanish word choice**, and **whole-sentence realization**. A correct-looking Spanish output can hide an incorrect sense, while a valid translation can fail an incomplete reference list. Report failures and uncertainty as well as successes; do not present syntactically valid JSON or low token loss as translation accuracy.

## Automated tests

```bash
uv run pytest --no-cov tests
uv run ruff check src/translator src/training.py
```

The default pytest configuration reports coverage for all of `src` and requires at least 80%. `--no-cov` above is an explicit standalone suite run. HTTP tests bind a loopback socket; dictionary/GF integration tests require their local artifacts and skip when they are unavailable. These tests cover implementation behavior and selected regressions, not translation quality over natural English. Hardware/model-dependent behavior should be checked separately.

## Development/demo set

`data/heldout_evaluation/sentences.jsonl` contains ten assistant-authored examples, intended senses, reference translations and feature notes. The first three were selected after live results were inspected, and the remaining set has been used during development. This is a **demo/development set**, not an untouched test. References and labels have not been independently reviewed; alternatives are not exhaustive. See its [README](../data/heldout_evaluation/README.md).

```bash
uv run python src/evaluate_translations.py
uv run python src/evaluate_translations.py --run --limit 1 \
  --model models/pythia-structure-english-aspect-lora \
  --gloss-model models/pythia-gloss-grounded-lora \
  --predictions-out models/heldout-predictions.jsonl \
  --output models/heldout-report.json
```

Remove `--limit 1` for the full CLI evaluation; it starts a separate process per example and can be slow. Review the generated report and errors, and verify each candidate with a Spanish speaker. String matching normalizes case, punctuation and whitespace, but not accents or word order. It is a diagnostic rather than a complete correctness criterion.

Stored per-adapter validation/test completion losses are reproduced in the generated reference with their source filenames. They cannot be translated into a percentage of correct translations. The ten-example development set has been inspected during development and must not be presented as an independent accuracy estimate.

## Stronger final evaluation

Before claiming final model quality, create a new, independently authored and reviewed test set that has not guided development. Include natural sentences within the supported grammar, ambiguous words in contrasting contexts, modifier and tense cases, explicit refusals, and cases known to be outside scope. Freeze data and acceptance criteria before running; independently review Spanish references and valid variants. Track at least: structural exact match and source coverage; per-occurrence sense accuracy and abstention; default translation quality and acceptable alternatives; complete-success, refusal, unsupported and error rates; latency for cold/warm runs. Report the denominator, each error, model/dictionary versions, and limitations. Small sets are demonstrations, not reliable population estimates.
