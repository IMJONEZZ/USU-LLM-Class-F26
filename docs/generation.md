# Generation, constraints, and sampling

Both models use `TransformersConstrainedDecoder` in `src/translator/constrained_generation.py`. The runtime loads a Hugging Face model ID or local adapter using Transformers, applies the adapter, moves the model to CUDA if available (otherwise CPU), and uses evaluation/inference mode. On CUDA it selects bfloat16 if supported, otherwise float16. Local cache or network access may be needed to retrieve the adapter's base model.

Generation is **greedy** (`do_sample=False`): at each step the model chooses the highest-scoring token among those permitted by LM Format Enforcer's prefix function. The code does not set stochastic temperature, top-p or top-k sampling. This is appropriate for a repeatable demo but does not guarantee bit-for-bit reproducibility across devices, numerical precision, versions, or tied logits. Different model artifacts, dictionary snapshots, prompts and cache/configuration can change output.

## How token constraints work

The constraints are applied **during generation**, not just requested in the prompt. For each request, the decoder builds an LM Format Enforcer character-level parser and a Transformers `prefix_allowed_tokens_fn`. At each generation step the function restricts the model to tokens that can continue a permitted output. Transformers chooses the highest-scoring permitted token under the current greedy settings. A schema cannot express every cross-field or linguistic requirement, and parser support for individual schema features has limits, so the completed output is parsed and independently validated afterward.

The two models have different constraints: structure is generated against a sentence-specific JSON schema; gloss selection is generated against a finite list of exact serialized JSON answers. The constraints limit the available output, but the models still choose among permitted alternatives. A permitted result can be contextually wrong.

## Structure model

`SemanticAnalyzer.analyze()` creates the English prompt with `structural_prompt()` and builds source-specific choices before decoding:

1. `source_candidates()` examines source tokens and short n-grams against English dictionary entries, recorded form-of links and supported inflections. For unknown tokens it retains bounded surface and simple morphological fallback candidates. Consequently the constraints do **not** require every generated lemma to have a dictionary entry.
2. `generation_schema()` starts with the Pydantic `StructuralSentence` schema. It restricts lexical lemma fields by part of speech to the available sentence-wide candidates; those lists are not a proof that a lemma belongs in a particular position. It also defines distinct noun-phrase alternatives for a common noun, proper name or supported pronoun, and constrains pronoun person, agreement, and source surfaces. It removes model-generated occurrence IDs and the top-level source text from the generated schema.
3. LM Format Enforcer constrains generation with that schema. Python parses the response, restores the exact input as `text`, assigns occurrence IDs from structural positions, and validates the completed structure with Pydantic. Cross-field checks include noun-phrase heads, tense/aspect consistency, unique IDs, and consistency with phrase text.
4. `check_source_coverage()` uses dictionary and morphological evidence to detect some added or omitted source words and inconsistent polarity. If coverage fails, the analyzer retries once with the error in the prompt. In the specific case of a single omitted source word that has an unambiguous adverb analysis and no existing predicate adverb, the retry additionally requires that adverb. A second coverage failure is reported rather than silently repaired.

For example, a sentence containing `reads` can offer the verb lemma `read`, while the model's output uses that lemma rather than inventing an unrestricted verb. The source list is still heuristic: a valid unfamiliar word, unusual inflection, or multiword expression may be missed, and fallback candidates can be wrong. Constraints and coverage cannot guarantee correct word sense, grammatical role, completeness, or supported downstream translation.

## Gloss-selection model

For each content-word occurrence in the validated structure, Python looks up English dictionary senses for that exact lemma and part of speech. It excludes senses tagged `obsolete` or `archaic`, retains dictionary entry and sense identities, and sends the sentence, occurrence and candidate glosses with usage tags in the prompt. Other uncommon senses can remain eligible.

The permitted answer is a one-field object such as:

```json
{"gloss":"A female child."}
```

The value must be one of the eligible candidate glosses for that occurrence, or `__uncertain__`. The decoder constructs a union of complete serialized JSON strings for these options, so the model cannot select a definition belonging only to another word or produce free-form explanatory text in this field. After decoding, Python checks the JSON object and exact membership again. If no suitable entry or eligible gloss exists, the resolver reports an appropriate status rather than asking the model to invent one.

A chosen gloss can still be wrong for the sentence. A gloss can also belong to multiple dictionary senses: the resolver prefers a matching terminal gloss where appropriate and, when a shared parent gloss corresponds to distinct child glosses, can ask the model to choose among those children. If a unique sense remains unresolved, it reports ambiguity; an explicit `__uncertain__` response is an abstention, not a calibrated confidence score. The current GF adapter requires resolved senses.

When the candidates cannot fit in the model context, the selector groups equal glosses, partitions the candidates, asks the model to choose within each group, and compares the winners. An uncertain response in a group propagates as uncertainty; an overly long group or a failure to reduce candidates produces an error. Partitioning can discard the best candidate in an early round, so it is a practical context-limit workaround, not an accuracy guarantee.

## Completion limits and lifecycle

`max_new_tokens` limits completion length, additionally capped by remaining model context. The decoder checks the schema before generation, parses the completed JSON, and validates it against the schema afterward. Incomplete output or schema validation failure is an error; increasing the cap cannot fix a prompt that already fills the context. The web worker defaults to 1024 generated tokens; CLI defaults and all flags are in the [generated reference](reference/generated.md#command-arguments).

The local web server starts one worker process on demand. The worker loads the structure and gloss decoders and retains them between requests; requests are serialized. The two distinct adapter paths are loaded as separate model objects rather than explicitly sharing one in-memory base. After the idle timeout the server stops the worker and releases its GPU memory. The implementation uses Hugging Face Transformers and LM Format Enforcer directly, not vLLM. See [deployment](deployment.md) and [inference pipeline](inference-pipeline.md).
