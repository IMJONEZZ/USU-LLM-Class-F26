# Presentation draft: English analysis, Spanish realization

Working slide outline and speaker notes. The live demonstration follows the slides. Timing and final design can be adjusted to the presentation requirements.

## Intro: History of Machine Translation

talk about relevant history of machine translation, including original methods for creating semantic trees for translation, then introduction of LLMs changing things

Maybe another slide to talk about the difference between static and dynamic translation

Polysemy and Homonomy cause problems - define both, and then later talk about how we solve them (sorta)

## 1. The idea

**Can an English-only language model participate in Spanish translation without generating the Spanish itself?**

English sentence → English meaning and structure → bilingual dictionary → Spanish grammar → translation

Speaker notes: This is a neuro-symbolic prototype. The neural models analyze English; dictionary evidence supplies Spanish words, and grammatical rules assemble Spanish sentences. The goal is to make intermediate decisions inspectable.

## 2. Why Pythia?

- EleutherAI's model card identifies the model's language as English.
- It says the Pythia suite is not suitable for translation or generating text in other languages.
- The project uses Pythia for English analysis, rather than asking it to produce Spanish.

**Visual:** Place the two supplied model-card screenshots here. The screenshots show the **Pythia-1B** card; label them as evidence about the Pythia suite, not as a screenshot of this project's exact 1.4B model.

Sources: [Pythia-1B model card](https://huggingface.co/EleutherAI/pythia-1b), [Pythia-1.4B deduplicated model card](https://huggingface.co/EleutherAI/pythia-1.4b-deduped).

Speaker notes: “English-language model” describes the model card's stated scope, not proof that the training data contained no other languages. The model card also warns that the base suite is research-oriented and is not a product ready for human-facing deployment.

## 3. The pipeline

**Input:** “The girl reads the letter.”

1. Structure model identifies subject, predicate, object, tense and modifiers.
2. Dictionary retrieves English definitions for each content word.
3. Sense model selects definitions appropriate to the sentence.
4. Dictionary resolution finds Spanish candidates for those meanings.
5. Grammatical Framework builds and realizes Spanish grammar trees.
6. The interface displays the result, alternatives and intermediate decisions.

**Visual:** A left-to-right flow diagram, with English analysis, dictionary selection and Spanish realization clearly separated.  Should have actual examples from the dictionary database/model output

Speaker notes: A plausible desired output is “La niña lee la carta.” Treat this as an illustration, not a promised live result. The actual pipeline may produce alternatives, abstain, or fail.

## 4. Two specialized English models

| Model | Input | Output |
| --- | --- | --- |
| Structure adapter | English sentence | Bounded JSON representation of the sentence |
| Sense adapter | Sentence, word occurrence and dictionary glosses | A listed gloss or an uncertainty marker |

- Two LoRA adapters specialize Pythia for separate tasks.
- Training examples pair English inputs with structural labels or dictionary meanings.
- Hugging Face Transformers and PEFT handle model loading and fine-tuning.

Speaker notes: LoRA trains a relatively small set of adapter parameters instead of updating all model weights. The two tasks remain distinct at inference time. Validation loss is not translation accuracy.

## 5. Constrained generation

- Structure output is constrained by a JSON schema and sentence-derived lexical candidates.
- Sense selection is constrained to supplied dictionary glosses or an uncertainty marker.
- Greedy decoding selects the highest-scoring permitted next token; no temperature sampling.
- Python validates the result and checks source-word coverage.

Speaker notes: Constraints make certain invalid outputs impossible or detectable; they do not guarantee a correct parse or meaning. Greedy generation helps make demos repeatable but doesn't ensure identical results across all devices or software versions.

## 6. Dictionary and Grammatical Framework

- The dictionary supplies English senses and Spanish translation candidates.
- Candidate selection uses available lexical evidence and usage information; weak evidence can lead to uncertainty or refusal.
- GF combines selected words with grammatical features to produce Spanish forms and word order.
- GF handles linguistic realization; it does not independently understand the English sentence or guarantee the chosen word sense.

**Visual:** Show an illustrative path: `read` → selected English definition → `leer` → `lee`.

Speaker notes: GF applies grammar and morphological rules to a tree constructed by the application. It needs the application's lexical and grammatical choices, including relevant gender and tense information.

## 7. Where this fits in translation

- Many translation systems use multilingual neural models to generate the target sentence directly.
- This project separates English analysis from dictionary-based lexical choice and rule-based Spanish realization.
- Its goal is closer to **formal equivalence**: retain expressed structure and meaning where possible.
- Transcreation prioritizes the effect on an audience, such as adapting an advertising slogan.

Speaker notes: Formal equivalence is a design goal, not proof that this prototype preserves every meaning. Naturalness and fidelity both depend on the text and audience. We have not established that this system outperforms a conventional translation model.

## 8. Evaluation and limits

- A ten-sentence development/demo set includes reference translations and tricky examples.
- It was used during development and is **not an untouched, independent test**.
- Automated tests check implementation behavior; passing tests do not establish translation quality.
- Grammar coverage is bounded; incorrect senses, missing dictionary evidence and unsupported constructions can still cause wrong output or refusal.
- Next: independently reviewed examples, human evaluation and comparison with a translation baseline.

Speaker notes: Discuss structural analysis, sense choice and final Spanish separately. Multiple valid Spanish translations can make exact reference matching incomplete.

## 9. Application and deployment

**Browser → local CPU server → on-demand inference worker → GPU when available**

- The CPU server stays available while the inference worker loads models when needed.
- The worker remains warm for an idle period, then exits to release resources.
- The API and frontend expose translations and intermediate stage information.
- Tailscale can provide remote access; access policy and deployment configuration matter.

Speaker notes: The application uses Hugging Face Transformers for inference, not vLLM. Local deployment is a working prototype, not a claim of production readiness or unlimited request capacity.

## 10. Live demo

1. Open the translation page and show a simple supported sentence.
2. Expand the structure and sense-selection stages; point out the chosen dictionary meanings.
3. Show the Spanish output and any alternatives or uncertainty.
4. Open the demo set and run a contrasting or ambiguous example.
5. If an example fails, show the reported stage and explain the limitation.

Speaker notes: Start the server and warm the models before presenting. Rehearse with the current model artifacts and have a screenshot or saved result available in case of a slow load or network problem. Do not present the ten examples as a blind benchmark.
