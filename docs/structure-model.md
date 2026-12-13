# English structural analysis model

The default web worker loads `models/pythia-structure-english-aspect-lora`, a LoRA adapter whose configuration identifies `EleutherAI/pythia-1.4b-deduped` as its base. It performs English syntactic/semantic structuring, not English-to-Spanish generation. See the [generated adapter configuration and metrics](reference/generated.md) and the checkpoint's local artifacts for details; configuration alone does not establish the exact historical training command or dataset revision.

## Input, prompt, and output

The actual prompt is built by `structural_prompt()` in `src/translator/semantic_analysis.py`: it requests English lemmas, tense, polarity, past aspect and referent type for a JSON-encoded input sentence. Training's `prompt_for_sentence()` calls the same prompt function. `generation_schema()` applies sentence-dependent constraints, including candidate English lemmas. Pydantic validation and source-coverage checks follow generation. See [generation and sampling](generation.md#structure-model) for the decoding, retry, and validation details.

The root `StructuralSentence` includes exact source text, statement type, tense (`present`, `past`, `future`), polarity, and past aspect (`completed`, `habitual_or_ongoing`, `unknown`, or `not_applicable`). Each noun phrase contains exactly one common noun head, proper name, or pronoun; it also records number, determiner, referent type and adjectives. The predicate has one verb head, optional object and adverbs. Occurrence IDs are assigned by Python, not left to the model. See [generated fields](reference/generated.md#structural-schema-fields) and `src/translator/structural_schema.py` for validators and exact types.

`unknown` indicates the context did not settle a feature; `not_applicable` means past aspect is inapplicable to a non-past sentence. The GF adapter has stricter requirements than the parser: in particular, it requires an object. When past aspect is unknown, the enclosing pipeline uses preterite as a provisional default, records uncertainty and considers imperfect alternatives, unless an explicit override is provided. A structurally legal parse can still misidentify a word, meaning, or referent.

## Run

```bash
PYTHONPATH=src uv run python -m translator.analyze \
  'The girl reads the letter.' \
  --model models/pythia-structure-english-aspect-lora \
  --gloss-model models/pythia-gloss-grounded-lora \
  --max-new-tokens 1024
```

This command performs both structure and gloss analysis. See [training](training.md) for retraining, [generation](generation.md) for constraints, and [evaluation](evaluation.md) for observed limitations.
