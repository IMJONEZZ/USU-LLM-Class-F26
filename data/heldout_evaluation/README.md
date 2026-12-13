# Held-out translation evaluation

`sentences.jsonl` contains ten assistant-authored English sentences, proposed
Spanish reference translations, annotated content-word surfaces and lemmas,
exact dictionary glosses for selected sense targets, and notes about ambiguity.
The translations and interpretations have **not**
been independently reviewed by a Spanish speaker. Review them before using the
results in a presentation. References are illustrative, not an exhaustive list
of correct translations. Each example also records the intended meaning of
selected ambiguous English words. A matching Spanish string alone does not
prove that the model chose the intended English sense.

The first three are simple demonstration sentences using `rinse`, including
the proper name `Sofia`, chosen after
the default models produced the intended English senses and matching Spanish
translations in one live run. They deliberately reuse the verb so the demo can
start with reliable examples; this selection makes them unsuitable as an
unbiased performance estimate. Later examples contrast *duck* as a bird and
an action and include other ambiguous words. They include adjectives, adverbs,
pronouns, negation, plural agreement, and future tense. Only the
violinist example intentionally leaves a person's gender unspecified. Some
other interpretations remain possible even when one meaning is strongly
suggested by context.

All ten have the subject–verb–object structure represented by the current
schema. “He ducks the jab” expresses avoiding a blow without an explicit
prepositional phrase; “ducks under something” is not yet represented. A supported
shape does not guarantee that the parser, dictionary, Spanish verb valency,
morphology, or GF realization will handle every case correctly.

This revised development set has been inspected while developing fixes, and
the first three cases were selected using model results. It is a **development
and demonstration set**, not an untouched final test. It has not been
independently reviewed. New cases have new IDs so old predictions cannot be
mistaken for their results. The previous set and structural labels are kept in
`archive/` for interpreting older reports.

`dev_structure.jsonl` contains assistant-authored expected structural analyses
for these same ten sentences. It is used for development comparisons only and
is not included in model training. A fresh, independently composed and reviewed
test set is needed for a final performance claim.

The annotated content words, including the proper name, and their lemmas were checked against the project's
existing structural, gloss, lexical, and placement train, validation, and test
JSONL files, plus local structural and gloss experiment splits. The audit also reconstructs candidate prompts for English gloss
selection. The audit does not prove that
inflectional relatives, synonyms, or words in the Pythia base pretraining corpus
were unseen. Shared function words are intentional. The 32 redirect gloss rows
excluded by training are reported; their original JSONL contents are still
included in the token audit. The Spanish-facing selector examples are historical
and not used by the current system, but their files are included in the audit.

Check the vocabulary and set:

```bash
uv run python src/evaluate_translations.py
```

Run the ten examples through the current CLI and compare its output:

```bash
uv run python src/evaluate_translations.py --run \
  --model models/pythia-structure-english-aspect-lora \
  --gloss-model models/pythia-gloss-grounded-lora \
  --predictions-out models/heldout-predictions.jsonl \
  --output models/heldout-report.json
```

This runs each case in a separate process, loading the models again for each
sentence, so it can take a long time. The predictions file is saved after each
case and contains CLI output to help diagnose the structure and chosen senses.
Failures and timeouts are recorded and do not stop the remaining cases. Use
`--timeout` to change the per-sentence timeout (300 seconds by default). The local web app and API use a persistent inference worker, which avoids repeated model loading while it remains active.
Use `--limit 1` with `--run` to smoke-test the first case before running all ten.

To compare previously collected predictions without running the models, write
one JSON object per line, for example:

```json
{"id":"heldout-v2-05","translations":["Ella pela la naranja."],"status":"ok"}
{"id":"heldout-v2-02","translations":[],"status":"error","error":"Example failure"}
```

Then run:

```bash
uv run python src/evaluate_translations.py \
  --predictions models/heldout-predictions.jsonl \
  --output models/heldout-report.json
```

Comparison ignores case, punctuation, and spacing while preserving accents and
word order. A match against any listed reference is reported; an unlisted
translation is **not automatically wrong**. Manually review each unmatched
output and each refusal or partial translation, record alternative valid answers,
and assess both the default and alternatives. Do not tune the model or edit the
set against these results and then present the same set as independent final
performance. There are only ten cases and several share vocabulary, so results
are diagnostic examples, not a reliable population accuracy estimate.

When predictions contain the CLI's captured analysis (`stdout`), the report
also compares observed model-selected English glosses against the listed exact
glosses. Missing targets are recorded as unobserved; an unmatched gloss is not
automatically wrong, and an exact match does not resolve every underlying
dictionary-sense ambiguity. The reference labels need independent review.
