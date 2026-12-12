# Structural analysis seed dataset

The JSONL files contain 651 synthetic, assistant-created examples: 463 training,
94 validation, and 94 test. Six examples contain definite common nouns labeled
as person objects, and six contain person names as objects with
`referent_type` labels; those labels have not been independently reviewed.
Existing common-noun phrases were also labeled `person` or `nonperson` using
a manually curated mapping checked against these sentence groups; animals and
other uncertain cases were left unknown. The mapping and annotations are
assistant-created, not independently reviewed, and do not generalize to every
sense of an English word.
Eighty-three examples include an adjective on the object;
the object-adjective examples and their glosses are synthetic and need review.
`phase_smoke.jsonl` is a small, diverse subset of the existing validation split,
not an additional independent test set. It can be used for a quick structural
prediction check with `src/evaluate_structure.py`.
The 48 past-aspect examples add synthetic habitual
and completed-event cues. Most earlier past examples were bulk-labeled unknown;
this conservative placeholder is not a reviewed judgment and needs a sentence-by-sentence
audit. "The traveler visited the museum." has been corrected to completed as
the most natural standalone reading. Non-past examples use `not_applicable`.
These labels have not been independently reviewed. The word "yesterday" is labeled as an adverb;
the GF adapter can realize supported dictionary-grounded adverbs.
The 60 future-tense examples are controlled
positive and negative variants of existing sentence groups. Each row has `sentence`, `analysis` (the model's
structural generation target), and `group` (metadata, not model output).

Most examples come from 48 manually specified noun/verb/object combinations,
with eight controlled variants each. Sixteen additional hand-composed sentences include proper names and intransitive verbs; 48 further examples contain pronouns. Entire controlled groups were assigned
to one split, but constructions and vocabulary may overlap between splits. The
test set therefore measures generalization to held-out combinations, not to an
independent natural-text distribution. These examples have not been independently
human reviewed, and some controlled sentences may sound unnatural. Review and
correct them before relying on them as ground truth; add independently sourced,
manually annotated test sentences for meaningful evaluation.

Each target was validated against the current generation JSON Schema and the
Pydantic structural model after restoring sentence text and assigning occurrence
IDs. These checks do not establish semantic correctness. The dataset covers only
the current bounded schema; it does not annotate paragraphs, questions,
coordination, prepositional phrases, or dictionary glosses. For fine-tuning,
use `sentence` to build the same inference prompt used by `SemanticAnalyzer`,
and use `analysis` as the JSON completion. Do not include `group` in the output.

## Training

See the current [training guide](../../docs/training.md) for task-specific LoRA commands, defaults, evaluation, and model-output paths.

The `number` field records verb-agreement form (including plural agreement for
`they` and `you`); `pronoun.referent_number` may be unknown. Pronoun examples
are not yet included in the separate gloss-label dataset.

The examples for explicitly plural `you` use “you all”; examples for singular
`they` use “they themself.” Their noun-phrase `text` preserves those cues, but
the current schema does not separately annotate `all` or `themself`. The model
may leave referent number unknown when context is insufficient.
