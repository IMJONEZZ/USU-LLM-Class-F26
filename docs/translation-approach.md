# Translation approach and position in the field

## Formal, dynamic, and creative translation

The term **static translation** is sometimes used informally for a translation that stays close to a source text's wording or structure. In translation studies, the more useful comparison is **formal equivalence** versus **dynamic or functional equivalence**. These are tendencies along a spectrum, not mutually exclusive categories.

- **Formal equivalence** gives relatively more weight to preserving source-language forms and relationships. The result may preserve unfamiliar constructions, but formal equivalence does not require deliberately awkward language or guarantee that every aspect of meaning survives.
- **Dynamic or functional equivalence** gives more weight to communicating the intended meaning and effect naturally to the target audience, even when the wording or structure must change.
- **Transcreation** is a related creative adaptation practice, often used for marketing. It can recreate wording, imagery, and other campaign elements for a particular audience and brief. A slogan such as McDonald's “I'm lovin' it” illustrates why a campaign might require attention to tone and cultural effect; the phrase alone does not establish the process or cost behind any particular local version.

Bible translation provides examples of these tradeoffs, but Bible translations differ: some lean more formal and others more functional, and individual translations mix approaches. The King James Version is not a general example of modernizing language: it was published in 1611 and its English can sound archaic to modern readers. See [Strauss on form and function in Bible translation](https://translation.bible/wp-content/uploads/2024/06/strauss-2005-form-function-and-the-literal-meaning-fallacy-in-english-bible-translation.pdf), [Nida on formal correspondence](https://philippkeller.com/pages/nida-the_bible_translator.html), and the [American Translators Association on transcreation](https://www.atanet.org/translation/translation-or-transcreation/).

## Where this translator fits

This project is **closer to a source-oriented, dictionary-grounded approach** than to transcreation. It analyzes an English clause, chooses dictionary senses and Spanish lexical candidates, and asks GF to realize the corresponding Spanish grammar. This keeps intermediate choices visible and tends to preserve the modeled subject, predicate, object, tense and polarity. GF can still change word order and morphology to produce Spanish, so the system is not strictly word-for-word and does not intentionally preserve awkward wording.

This is a description of the architecture and its intended behavior, not a demonstrated guarantee of formal equivalence or complete meaning preservation. Incorrect English senses, restricted grammar, missing dictionary entries and imperfect word matching can change the meaning or cause a refusal. The system has no dedicated mechanism for recreating a slogan's persuasive effect, brand voice, or cultural associations, and it should not be evaluated as a transcreation service. Neither formal equivalence nor dynamic equivalence is automatically more faithful: fidelity depends on the text, audience, purpose, and evaluation criteria.

## Relationship to current machine translation

Machine translation includes specialized neural translation models as well as general multilingual large language models. Research evaluates these systems on multiple language pairs and increasingly uses human assessment alongside automatic metrics; performance depends on language, task and evaluation design. See the [WMT 2024 conference proceedings](https://aclanthology.org/volumes/2024.wmt-1/) and [WMT 2026 proceedings](https://aclanthology.org/volumes/2026.wmt-main/). This prototype makes a different design choice: the two models perform English-centered analysis, while an external dictionary and GF provide Spanish lexical evidence and realization. The Pythia base model's pretraining is not proven to be English-only. No direct quality or performance advantage over neural translation systems has been established.

The potential research value is **inspectability and control**: an observer can examine the parse, chosen dictionary glosses, lexical alternatives, GF tree, and reported failures. These do not guarantee that a choice is correct, that the reasoning reflects the model's internal process, or that a generated surface alignment is exact. In return for this visibility, the current system has narrow clause coverage and accumulates errors across stages.

To improve the system while retaining its English-model-plus-dictionary goal:

1. Build independently authored, human-reviewed evaluation sets that separately measure structure, English sense selection, lexical selection, complete translation, refusals, and uncertainty. Compare with appropriate translation baselines on the same examples without claiming superiority in advance.
2. Improve word-sense selection with contrastive English examples and calibrated abstention; retain dictionary entry provenance and evaluate ambiguous, previously unseen words.
3. Expand the schema and GF mappings to cover additional clauses, verb valencies, prepositional phrases and document context, with source-coverage and end-to-end tests at each step.
4. Improve bilingual dictionary evidence, morphology and region/register handling, and expose unresolved choices for human review. Validate that alternatives preserve the intended meaning rather than merely producing grammatical Spanish.
5. If audience-sensitive translation becomes a goal, specify and evaluate audience, tone, cultural context and human review separately. That would be an additional capability; the present pipeline does not perform transcreation.

See [inference pipeline](inference-pipeline.md), [dictionary and GF](dictionary-and-gf.md), and [evaluation](evaluation.md) for implementation and measurement details.
