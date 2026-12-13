# Dictionary and Grammatical Framework

## Dictionary

`data/dictionary.db` is a local SQLite database of English and Spanish Wiktionary-derived entries. It is a required runtime artifact, not a hosted translation API. `sense_candidates.py` reads English entries, creates canonical content hashes for entry identity, and exposes each gloss with its sense index. That identity matters because one lemma can have multiple entries and the same gloss can be inherited by multiple senses.

`dictionary.py` finds Spanish candidates, examines gloss and sense evidence, and filters unusable or regionally marked candidates according to the implementation. When direct evidence is missing, the pipeline can examine reciprocal English synonym links. These are heuristics, not a semantic equivalence guarantee. With no positive lexical-overlap evidence, the resolver can refuse instead of presenting an unsupported choice. A wrong upstream English sense can therefore explain a Spanish lookup error, but zero overlap can also reflect differing wording. Inspect the English selected gloss and stage artifacts.

Noun entries may contain grammatical gender, inflected forms or person-specific variants. If evidence is insufficient, GF spelling-based gender is a provisional fallback; the pipeline can record uncertainty and offer alternatives. English gender uncertainty and Spanish grammatical gender are distinct. See `SpanishLexeme`, `SpanishCandidate`, and the decision records in `src/translator/dictionary.py` and `cli.py`.

## Grammar

`tree_builder.py` maps the adapted clause and lexical names to GF abstract syntax. GF's Spanish resource grammar supplies inflection and realization: agreement, articles, verb tense, polarity, and supported modifiers. The implementation includes pronoun defaults and bounded handling for Spanish personal `a`; it does not automatically support every GF construction. Some proper-name/person cases require a clear referent type. Default pronouns and grammatical choices are project conventions, not universal translations.

Supported pronouns include `I`, `you`, `he`, `she`, `we`, `they`, and `it`. The adapter defaults unknown-number `you` to informal singular `tú`, plural `you` to `ustedes`, singular `they` to `él`, unknown-number `they` to `ellos`, and `we` to `nosotros`; the RGL neuter pronoun realizes subject `it` as `eso`. These are defaults rather than inferred facts and can be inappropriate for a given context. Past aspect maps completed to preterite and habitual or ongoing to imperfect as bounded heuristics; when unknown, the pipeline considers both with preterite as the provisional default. Realization considers at most 16 combinations and reports truncation.

`lexicon.py` generates dynamic abstract and Spanish concrete grammar modules. It reuses GF irregular verbs and checks bundled Spanish RGL source for certain explicit adjective-before-noun entries; otherwise the implementation uses its fallback. `gf_cache.py` keys compiled grammars by generated sources and a fingerprint of the compiler/RGL installation. The disk cache is `gf/generated-cache`; the server worker can also reuse loaded grammars. The compiler must be on `PATH`, compiled resources must exist in `gf/rgl-install`, and Python must be able to import `pgf`. A cache hit is not a promise of translation correctness.

The checked-in/workspace assets and their provenance should be verified before redistribution. The repository does not currently provide a fully documented, verified from-scratch dictionary and GF-resource build procedure; retain or separately provision those artifacts and document their licenses and exact versions for a reproducible deployment.
