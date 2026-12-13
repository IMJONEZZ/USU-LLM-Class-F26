import argparse
import gc
import json
import re
import sqlite3
import sys
from dataclasses import asdict, replace
from itertools import islice, product
from pathlib import Path
from time import perf_counter

from .constrained_generation import TransformersConstrainedDecoder
from .dictionary import (
    DictionaryError,
    SpanishLexeme,
    WiktionaryDictionary,
    eligible_candidates,
    noun_gender_fallback,
)
from .gf_cache import load_or_compile
from .lexicon import (
    LexicalRequest,
    LexiconError,
    linearization,
    rgl_preposed_adjectives,
)
from .schema import SemanticSentence
from .semantic_analysis import SemanticAnalyzer, selected_sense_metadata
from .timing import PhaseTimes
from .tree_builder import build_tree

ROOT = Path(__file__).resolve().parents[2]


def to_legacy_sentence(analysis, past_aspect=None):
    """Adapt only constructions and senses the existing tree builder can handle."""
    structure = analysis.structure
    predicate = structure.predicate
    obj = predicate.object
    # Map the English aspect analysis to a Spanish tense using a bounded rule.
    selected_aspect = (
        past_aspect
        or {
            "completed": "preterite",
            "habitual_or_ongoing": "imperfect",
            "unknown": "unknown",
            "not_applicable": "not_applicable",
        }[structure.past_aspect]
    )
    supported_pronouns = {
        "I": (1, "singular"),
        "you": (2, "plural"),
        "he": (3, "singular"),
        "she": (3, "singular"),
        "we": (1, "plural"),
        "they": (3, "plural"),
        "it": (3, "singular"),
    }

    def unsupported_phrase(phrase, *, subject=False):
        if phrase.proper_name is not None:
            return (
                (not subject and phrase.referent_type != "person")
                or bool(phrase.adjectives)
                or phrase.number != "singular"
                or phrase.determiner != "none"
            )
        pronoun = phrase.pronoun
        if phrase.head is not None:
            return False
        if pronoun is None or pronoun.lemma not in supported_pronouns:
            return True
        return (pronoun.person, phrase.number) != supported_pronouns[pronoun.lemma]

    if (
        obj is not None
        and obj.proper_name is not None
        and obj.referent_type != "person"
    ):
        raise ValueError(
            f"Proper-name object referent type is {obj.referent_type}; "
            "Spanish personal-a handling is unresolved"
        )
    if (
        obj is not None
        and obj.head is not None
        and obj.referent_type == "person"
        and obj.determiner != "definite"
    ):
        raise ValueError(
            "Personal-a handling for non-definite person objects is unresolved"
        )
    if obj is None:
        raise ValueError(
            "Structural analysis has no direct object; the current GF adapter "
            "requires one. The model may have missed a word or the construction "
            "may be unsupported."
        )
    if unsupported_phrase(structure.subject, subject=True) or unsupported_phrase(obj):
        raise ValueError(
            "The analyzed subject or object is not supported by the GF adapter."
        )
    if (structure.subject.pronoun is not None and structure.subject.adjectives) or (
        obj.pronoun is not None and obj.adjectives
    ):
        raise ValueError("Adjectives on pronouns are not supported by the GF adapter.")
    if structure.tense == "past" and selected_aspect == "unknown":
        raise ValueError(
            "Unknown past aspect requires an explicit --past-aspect choice."
        )
    resolutions = {sense.occurrence_id: sense for sense in analysis.senses}

    def word(head):
        sense = resolutions.get(head.occurrence_id)
        if sense is None or sense.status != "resolved":
            status = sense.status if sense else "missing"
            raise ValueError(
                f"Cannot translate {head.occurrence_id}: sense is {status}"
            )
        return {
            "lemma": head.lemma,
            "pos": head.pos,
            "sense_id": sense.candidates[0].sense_index,
            "entry_id": sense.candidates[0].entry_id,
        }

    def noun_phrase(phrase):
        if phrase.proper_name is not None:
            return {
                "text": phrase.text,
                "proper_name": phrase.proper_name,
                "referent_type": phrase.referent_type,
                "determiner": phrase.determiner,
                "number": phrase.number,
            }
        if phrase.pronoun is not None:
            return {
                "text": phrase.text,
                "pronoun": phrase.pronoun.lemma,
                "referent_number": phrase.pronoun.referent_number,
                "determiner": phrase.determiner,
                "number": phrase.number,
            }
        return {
            "text": phrase.text,
            "head": word(phrase.head),
            "referent_type": phrase.referent_type,
            "determiner": phrase.determiner,
            "number": phrase.number,
            "adjectives": [word(adjective) for adjective in phrase.adjectives],
        }

    return SemanticSentence.model_validate(
        {
            "text": structure.text,
            "sentence_type": "statement",
            "subject": noun_phrase(structure.subject),
            "verb": {
                "text": predicate.head.lemma,
                "head": word(predicate.head),
                "tense": structure.tense,
                "past_aspect": selected_aspect if structure.tense == "past" else None,
                "polarity": structure.polarity,
                "adverbs": [word(adverb) for adverb in predicate.adverbs],
            },
            "object": noun_phrase(obj),
        }
    )


def translate(
    sentence: str,
    model_name: str,
    semantic_json: Path | None = None,
    max_new_tokens: int = 512,
    gloss_model: str | None = None,
    past_aspect: str | None = None,
):
    timings = PhaseTimes()
    started = perf_counter()
    try:
        return _translate(
            sentence,
            model_name,
            semantic_json,
            max_new_tokens,
            gloss_model,
            timings,
            past_aspect,
        )
    finally:
        timings.print_summary(perf_counter() - started)


def _translate(
    sentence,
    model_name,
    semantic_json,
    max_new_tokens,
    gloss_model,
    timings,
    past_aspect,
    loaded_decoders=None,
    gf_session=None,
):
    aspect_uncertain = False
    selected_glosses = {}
    if semantic_json:
        with timings.measure("Load semantic JSON"):
            semantic = SemanticSentence.model_validate(
                json.loads(semantic_json.read_text(encoding="utf-8"))
            )
            if past_aspect is not None and semantic.verb.tense == "past":
                semantic.verb.past_aspect = past_aspect
            elif semantic.verb.tense == "past" and semantic.verb.past_aspect is None:
                aspect_uncertain = True
                semantic.verb.past_aspect = "preterite"
    else:
        with timings.measure("Load structure model"):
            decoder = (
                loaded_decoders[0]
                if loaded_decoders is not None
                else TransformersConstrainedDecoder.from_pretrained(
                    model_name, max_new_tokens=max_new_tokens
                )
            )
        print(f"Structure model device: {decoder.model.device}")
        gloss_decoder = None
        if loaded_decoders is not None:
            gloss_decoder = loaded_decoders[1]
        elif gloss_model and gloss_model != model_name:
            with timings.measure("Load gloss model"):
                gloss_decoder = TransformersConstrainedDecoder.from_pretrained(
                    gloss_model, max_new_tokens=max_new_tokens
                )
            print(f"Gloss model device: {gloss_decoder.model.device}")
        database = (ROOT / "data" / "dictionary.db").resolve()
        with sqlite3.connect(database.as_uri() + "?mode=ro", uri=True) as connection:
            analysis = SemanticAnalyzer(
                connection, decoder, gloss_decoder, timings
            ).analyze(sentence)
        print("Grounded semantic analysis:")
        print(analysis.structure.model_dump_json(indent=2))
        for sense in analysis.senses:
            print(f"{sense.occurrence_id}: {sense.status}: {sense.gloss}")
            for candidate in sense.candidates:
                selected_glosses[(candidate.entry_id, candidate.sense_index)] = (
                    sense.gloss
                )
        metadata = selected_sense_metadata(analysis.senses)
        if metadata:
            print("Sense usage metadata:")
            print(json.dumps(metadata, ensure_ascii=False))
        with timings.measure("GF adapter"):
            aspect_uncertain = (
                analysis.structure.tense == "past"
                and analysis.structure.past_aspect == "unknown"
                and past_aspect is None
            )
            semantic = to_legacy_sentence(
                analysis, past_aspect="preterite" if aspect_uncertain else past_aspect
            )
            timings.publish(
                "GF adapter",
                {
                    "semantic": semantic.model_dump(mode="json"),
                    "past_aspect_uncertain": aspect_uncertain,
                },
            )
        # Structure and gloss models are no longer needed once analysis is adapted.
        del decoder, gloss_decoder
        gc.collect()

    print("Semantic JSON:")
    print(semantic.model_dump_json(indent=2))

    if (
        semantic.object.head is not None
        and semantic.object.referent_type == "person"
        and semantic.object.determiner != "definite"
    ):
        raise ValueError(
            "Personal-a handling for non-definite person objects is unresolved"
        )

    dictionary = WiktionaryDictionary(ROOT / "data" / "dictionary.db")
    words = {
        "subject": semantic.subject.head,
        "verb": semantic.verb.head,
        "object": semantic.object.head,
    }
    words.update({f"adverb.{i}": word for i, word in enumerate(semantic.verb.adverbs)})
    for role, phrase in (("subject", semantic.subject), ("object", semantic.object)):
        words.update(
            {f"{role}.adjective.{i}": word for i, word in enumerate(phrase.adjectives)}
        )

    requests = {}
    choices = {}
    uncertainties = []
    skipped = []

    def record_gender_choices(role, options, reason):
        explanations = {
            "common_gender": "The dictionary records masculine and feminine person forms; the English analysis does not choose between them.",
            "dictionary_person_forms": "The dictionary records a feminine person form, and the English analysis does not specify a gender.",
            "gender_sense_conflict": "Dictionary senses have different genders and could not be distinguished; these alternatives may reflect different meanings.",
            "gf_spelling_fallback": "The dictionary did not specify a gender. The default follows GF's spelling rule; both alternatives are provisional.",
        }
        uncertainties.append(
            {
                "role": role,
                "type": "noun_gender",
                "reason": reason,
                "explanation": explanations[reason],
                "word": options[0].lemma,
                "default": options[0].gender,
                "choices": [option.gender for option in options],
                "forms": [
                    {"word": option.lemma, "gender": option.gender}
                    for option in options
                ],
            }
        )

    if semantic.subject.proper_name is not None:
        requests["subject"] = LexicalRequest(
            semantic.subject.proper_name,
            "proper_name",
            0,
            SpanishLexeme(semantic.subject.proper_name, "PN"),
        )
    if semantic.object.proper_name is not None:
        requests["object"] = LexicalRequest(
            semantic.object.proper_name,
            "proper_name",
            0,
            SpanishLexeme(semantic.object.proper_name, "PN"),
        )

    with timings.measure("Spanish word selection"):
        for role, word in words.items():
            if word is None:
                continue
            with timings.measure("Spanish lexical resolution"):
                source_glosses = ()
                if word.pos == "noun":
                    source_gloss = selected_glosses.get((word.entry_id, word.sense_id))
                    if source_gloss:
                        source_glosses = (source_gloss,)
                    else:
                        try:
                            _, source_sense = dictionary.lookup(
                                word.lemma,
                                word.pos,
                                word.sense_id,
                                entry_id=word.entry_id,
                            )
                            source_glosses = tuple(
                                g
                                for g in source_sense.get("glosses", [])
                                if isinstance(g, str)
                            )
                        except AttributeError, DictionaryError:
                            pass
                try:
                    candidates = [
                        dictionary.resolve_spanish(
                            word.lemma, word.pos, word.sense_id, entry_id=word.entry_id
                        )
                    ]
                except DictionaryError as exc:
                    if (
                        exc.reason in {"common_gender", "gender_sense_conflict"}
                        and exc.alternatives
                    ):
                        candidates = list(exc.alternatives)
                        record_gender_choices(role, candidates, exc.reason)
                    else:
                        reason = exc.reason
                        alternatives = exc.alternatives
                        synonym_evidence = []
                        if (
                            reason == "no_plausible_candidate"
                            and alternatives
                            and not any(
                                candidate.score > 0 for candidate in alternatives
                            )
                        ):
                            # A zero overlap may mean the selected sense is wrong,
                            # or simply that dictionary glosses use different words.
                            # Show the chosen sense without claiming which is true.
                            sense_note = ""
                            gloss = selected_glosses.get((word.entry_id, word.sense_id))
                            try:
                                if gloss is None:
                                    _, selected_sense = dictionary.lookup(
                                        word.lemma,
                                        word.pos,
                                        word.sense_id,
                                        entry_id=word.entry_id,
                                    )
                                    glosses = selected_sense.get("glosses", [])
                                    gloss = glosses[-1] if glosses else None
                            except AttributeError, DictionaryError:
                                pass
                            if gloss:
                                sense_note = f" Selected English sense: {gloss}"
                            raise DictionaryError(
                                f"No Spanish candidate has a positive lexical-overlap score "
                                f"for the selected sense of {word.lemma!r}; refusing to "
                                f"choose an arbitrary translation.{sense_note}",
                                reason="no_plausible_candidate",
                                alternatives=alternatives,
                            ) from exc
                        if reason == "missing_spanish_translation":
                            synonym_evidence = (
                                dictionary.reciprocal_synonym_translations(
                                    word.lemma,
                                    word.pos,
                                    word.sense_id,
                                    entry_id=word.entry_id,
                                )
                            )
                            all_candidates = []
                            for evidence in synonym_evidence:
                                terms = (word.lemma, evidence.english_synonym)
                                for candidate in evidence.candidates:
                                    supported = any(
                                        re.search(
                                            rf"(?<!\w){re.escape(term)}(?!\w)",
                                            gloss,
                                            flags=re.IGNORECASE,
                                        )
                                        for term in terms
                                        for gloss in candidate.glosses
                                    )
                                    if supported:
                                        all_candidates.append(candidate)
                                    else:
                                        skipped.append(
                                            {
                                                "role": role,
                                                "choice": candidate.lemma,
                                                "reason": "No Spanish reverse gloss explicitly links to the English word or synonym",
                                            }
                                        )
                            # Preserve reciprocal sense provenance and rank with the
                            # same dictionary-only evidence as a direct lookup.
                            alternatives = (
                                eligible_candidates(all_candidates) or all_candidates
                            )
                            reason = "english_synonym_fallback"
                        if (
                            reason
                            not in {
                                "ambiguous_candidates",
                                "no_plausible_candidate",
                                "english_synonym_fallback",
                            }
                            or not alternatives
                        ):
                            raise
                        alternatives = list({c.lemma: c for c in alternatives}.values())
                        ranked = sorted(
                            alternatives,
                            key=lambda c: (
                                -c.score,
                                not c.regionless,
                                -c.label_support,
                                c.lemma,
                            ),
                        )
                        candidates = []
                        for candidate in ranked:
                            try:
                                if source_glosses:
                                    context = {
                                        "english_lemma": word.lemma,
                                        "english_glosses": source_glosses,
                                    }
                                    if candidate.gender_hint is not None:
                                        context["translation_gender"] = (
                                            candidate.gender_hint
                                        )
                                    lexeme = dictionary.spanish_lexeme(
                                        candidate.lemma, word.pos, **context
                                    )
                                else:
                                    lexeme = dictionary.spanish_lexeme(
                                        candidate.lemma, word.pos
                                    )
                                candidates.append(lexeme)
                            except DictionaryError as candidate_error:
                                if (
                                    candidate_error.reason
                                    in {"common_gender", "gender_sense_conflict"}
                                    and candidate_error.alternatives
                                ):
                                    candidates.extend(candidate_error.alternatives)
                                    record_gender_choices(
                                        role,
                                        candidate_error.alternatives,
                                        candidate_error.reason,
                                    )
                                    continue
                                skipped.append(
                                    {
                                        "role": role,
                                        "choice": candidate.lemma,
                                        "reason": str(candidate_error),
                                    }
                                )
                        if not candidates:
                            raise
                        uncertainties.append(
                            {
                                "role": role,
                                "type": "spanish_word",
                                "reason": reason,
                                "synonym_evidence": [
                                    {
                                        "synonym": evidence.english_synonym,
                                        "gloss": evidence.gloss,
                                        "entry_id": evidence.entry_id,
                                        "sense_id": evidence.sense_id,
                                    }
                                    for evidence in synonym_evidence
                                ],
                                "default": candidates[0].lemma,
                                "choices": [
                                    {
                                        "word": c.lemma,
                                        "score": c.score,
                                        "regionless": c.regionless,
                                        "label_support": c.label_support,
                                    }
                                    for c in ranked
                                ],
                            }
                        )
                expanded = []
                for candidate in candidates:
                    if candidate.category == "N" and candidate.gender not in {
                        "masculine",
                        "feminine",
                    }:
                        options = noun_gender_fallback(
                            candidate.lemma, candidate.plural
                        )
                        if not options:
                            skipped.append(
                                {
                                    "role": role,
                                    "choice": candidate.lemma,
                                    "reason": "Missing gender for a multiword noun",
                                }
                            )
                            continue
                        record_gender_choices(role, options, "gf_spelling_fallback")
                        expanded.extend(options)
                    else:
                        expanded.append(candidate)
                if not expanded:
                    raise DictionaryError(
                        f"No usable Spanish noun gender for {word.lemma}"
                    )
                phrase = (
                    semantic.subject
                    if role == "subject"
                    else semantic.object
                    if role == "object"
                    else None
                )
                if (
                    phrase is not None
                    and phrase.referent_type == "person"
                    and source_glosses
                    and not re.search(
                        r"\b(?:male|female|man|men|woman|women|boy|girl|father|mother|son|daughter|husband|wife)\b",
                        " ".join((word.lemma, *source_glosses)),
                        flags=re.IGNORECASE,
                    )
                    and hasattr(dictionary, "spanish_feminine_person_forms")
                ):
                    person_forms = []
                    for candidate in expanded:
                        person_forms.append(candidate)
                        if (
                            candidate.category == "N"
                            and candidate.gender == "masculine"
                        ):
                            feminine = dictionary.spanish_feminine_person_forms(
                                candidate.lemma,
                                english_lemma=word.lemma,
                                english_glosses=source_glosses,
                            )
                            additional = [
                                option
                                for option in feminine
                                if option not in expanded and option not in person_forms
                            ]
                            if additional:
                                record_gender_choices(
                                    role,
                                    [candidate, *additional],
                                    "dictionary_person_forms",
                                )
                                person_forms.extend(additional)
                    expanded = person_forms
                # An explicitly gendered English noun or modifier can rule out
                # the other person form. Do not infer gender from grammatical
                # gender, or from the mere fact that the referent is a person.
                if phrase is not None and phrase.referent_type == "person":
                    markers = {
                        word.lemma.casefold(),
                        *(a.lemma.casefold() for a in phrase.adjectives),
                    }
                    for gloss in source_glosses:
                        match = re.match(
                            r"^\s*(?:a|an|the)\s+(male|female|man|woman|boy|girl|father|mother)\b",
                            gloss,
                            flags=re.IGNORECASE,
                        )
                        if match:
                            markers.add(match.group(1).casefold())
                    male = bool(
                        markers & {"male", "man", "boy", "father", "son", "husband"}
                    )
                    female = bool(
                        markers
                        & {"female", "woman", "girl", "mother", "daughter", "wife"}
                    )
                    if male != female:
                        wanted = "masculine" if male else "feminine"
                        resolved = []
                        for decision in uncertainties:
                            if (
                                decision["role"] != role
                                or decision["type"] != "noun_gender"
                                or decision["reason"]
                                not in {"common_gender", "dictionary_person_forms"}
                            ):
                                continue
                            forms = {
                                (item["word"], item["gender"])
                                for item in decision["forms"]
                            }
                            if any(gender == wanted for _, gender in forms):
                                expanded = [
                                    item
                                    for item in expanded
                                    if (item.lemma, item.gender) not in forms
                                    or item.gender == wanted
                                ]
                                resolved.append(decision)
                        for decision in resolved:
                            uncertainties.remove(decision)
                candidates = expanded
                variants = []
                for spanish in candidates:
                    if (
                        role == "verb"
                        and semantic.object.referent_type == "person"
                        and (
                            semantic.object.proper_name is not None
                            or (
                                semantic.object.head is not None
                                and semantic.object.determiner == "definite"
                            )
                        )
                    ):
                        spanish = replace(spanish, personal_a=True)
                    gf_preposed = (
                        (word.lemma, spanish.lemma) in rgl_preposed_adjectives()
                        if word.pos == "adjective" and word.adjective_placement is None
                        else False
                    )
                    positions = (
                        [word.adjective_placement]
                        if word.adjective_placement
                        else (
                            ["before", "after"] if gf_preposed else ["after", "before"]
                        )
                    )
                    if word.pos == "adjective" and word.adjective_placement is None:
                        uncertainties.append(
                            {
                                "role": role,
                                "type": "adjective_placement",
                                "word": spanish.lemma,
                                "default": positions[0],
                                "default_source": "GF LexiconSpa"
                                if gf_preposed
                                else "post-noun fallback",
                                "choices": positions,
                            }
                        )
                    for position in positions if word.pos == "adjective" else [None]:
                        variant = (
                            replace(spanish, adjective_position=position)
                            if position
                            else spanish
                        )
                        request = LexicalRequest(
                            word.lemma, word.pos, word.sense_id, variant
                        )
                        try:
                            linearization(request)
                        except LexiconError as exc:
                            skipped.append(
                                {
                                    "role": role,
                                    "choice": variant.lemma,
                                    "reason": str(exc),
                                }
                            )
                            continue
                        variants.append(request)
                if not variants:
                    raise DictionaryError(
                        f"No realizable Spanish candidate for {word.lemma}"
                    )
                for decision in uncertainties:
                    if decision["role"] == role and decision["type"] == "spanish_word":
                        decision["default"] = variants[0].spanish.lemma
                choices[role] = variants
                requests[role] = variants[0]
                timings.publish(
                    "Spanish word selection",
                    {
                        "requests": {
                            key: asdict(value) for key, value in requests.items()
                        },
                        "choices": {
                            key: [asdict(value) for value in values]
                            for key, values in choices.items()
                        },
                        "decisions": list(uncertainties),
                        "skipped": list(skipped),
                        "complete": False,
                    },
                )

    # Bound the Cartesian product, but report the full number and truncation.
    roles = list(choices)
    dimensions = [choices[role] for role in roles]
    aspects = [semantic.verb.past_aspect]
    if aspect_uncertain:
        aspects = ["preterite", "imperfect"]
        uncertainties.append(
            {
                "role": "verb",
                "type": "past_aspect",
                "default": "preterite",
                "choices": aspects,
            }
        )
    max_variants = 16
    total_combinations = len(aspects)
    for dimension in dimensions:
        total_combinations *= len(dimension)
    combinations = list(islice(product(*dimensions, aspects), max_variants))
    all_requests = list(
        dict.fromkeys(
            [
                *requests.values(),
                *(item for combo in combinations for item in combo[:-1]),
            ]
        )
    )
    timings.publish(
        "Spanish word selection",
        {
            "requests": {role: asdict(request) for role, request in requests.items()},
            "choices": {
                role: [asdict(request) for request in values]
                for role, values in choices.items()
            },
            "decisions": uncertainties,
            "skipped": skipped,
            "total_combinations": total_combinations,
            "complete": True,
        },
    )
    with timings.measure("GF cache lookup/build and loading"):
        cache_args = (
            all_requests,
            ROOT / "gf" / "generated-cache",
            ROOT / "gf" / "rgl-install",
        )
        grammar, names, cache_hit = (
            load_or_compile(*cache_args, session=gf_session)
            if gf_session is not None
            else load_or_compile(*cache_args)
        )
        from .lexicon import render_grammar

        _, abstract_source, concrete_source = render_grammar(all_requests)
        timings.publish(
            "GF cache lookup/build and loading",
            {
                "cache": "hit" if cache_hit else "miss",
                "lexicon": [
                    {"request": asdict(request), "expression": names[request]}
                    for request in all_requests
                ],
                "abstract_grammar": abstract_source,
                "spanish_grammar": concrete_source,
            },
        )
    print(f"GF lexicon cache: {'hit' if cache_hit else 'miss'}")
    results = []
    seen = set()
    realized_variants = []
    trees = []
    default_chosen = None
    with timings.measure("GF realization"):
        for combo in combinations:
            chosen = dict(requests)
            chosen.update(zip(roles, combo[:-1], strict=True))
            if default_chosen is None:
                default_chosen = chosen
            variant_semantic = semantic.model_copy(deep=True)
            variant_semantic.verb.past_aspect = combo[-1]
            with timings.measure("GF tree construction"):
                tree = build_tree(
                    variant_semantic,
                    names[chosen["subject"]] if "subject" in chosen else None,
                    names[chosen["verb"]],
                    names[chosen["object"]] if "object" in chosen else None,
                    [
                        names[chosen[f"adverb.{i}"]]
                        for i in range(len(semantic.verb.adverbs))
                    ],
                    [
                        names[chosen[f"subject.adjective.{i}"]]
                        for i in range(len(semantic.subject.adjectives))
                    ],
                    [
                        names[chosen[f"object.adjective.{i}"]]
                        for i in range(len(semantic.object.adjectives))
                    ],
                )
                trees.append(str(tree))
            with timings.measure("Spanish linearization"):
                result = grammar.languages["DynamicTranslatorSpa"].linearize(tree)
            realized_variants.append(
                {
                    "translation": result,
                    "choices": {
                        role: {
                            "word": chosen[role].spanish.lemma,
                            "gender": chosen[role].spanish.gender,
                            "placement": chosen[role].spanish.adjective_position
                            if chosen[role].english_pos == "adjective"
                            else None,
                        }
                        for role in roles
                    },
                    "past_aspect": combo[-1],
                }
            )
            if result not in seen:
                seen.add(result)
                results.append(result)
        timings.publish(
            "GF realization",
            {
                "translations": results,
                "variants": realized_variants,
                "trees": trees,
                "truncated": len(combinations) < total_combinations,
            },
        )
    if not semantic_json and default_chosen is not None:
        from .word_trace import build_word_trace

        try:
            with sqlite3.connect(
                database.as_uri() + "?mode=ro", uri=True
            ) as connection:
                trace = build_word_trace(
                    sentence,
                    analysis.structure,
                    analysis.senses,
                    default_chosen,
                    results[0],
                    connection,
                )
            timings.publish(
                "Word trace",
                {"source": sentence, "translation": results[0], "words": trace},
            )
        except (sqlite3.Error, ValueError, TypeError, KeyError) as exc:
            timings.publish(
                "Word trace",
                {
                    "source": sentence,
                    "translation": results[0],
                    "words": [],
                    "error": str(exc),
                },
            )
    print("\nSpanish:", results[0])
    if uncertainties or skipped:
        print("\nAlternatives and uncertainty:")
        print(
            json.dumps(
                {
                    "translations": results,
                    "variants": realized_variants,
                    "decisions": uncertainties,
                    "skipped": skipped,
                    "combinations_considered": len(combinations),
                    "total_combinations": total_combinations,
                    "truncated": len(combinations) < total_combinations,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    return results[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sentence")
    parser.add_argument(
        "--model",
        default="EleutherAI/pythia-1.4b-deduped",
    )
    parser.add_argument(
        "--semantic-json",
        type=Path,
        help="Use existing semantic JSON instead of running Pythia",
    )
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    parser.add_argument(
        "--past-aspect",
        choices=("preterite", "imperfect"),
        help="Spanish past form to use when the analyzed sentence is past tense",
    )
    parser.add_argument(
        "--gloss-model", help="Separate checkpoint for dictionary sense selection"
    )

    args = parser.parse_args()

    try:
        translate(
            sentence=args.sentence,
            model_name=args.model,
            semantic_json=args.semantic_json,
            max_new_tokens=args.max_new_tokens,
            gloss_model=args.gloss_model,
            past_aspect=args.past_aspect,
        )
    except DictionaryError as exc:
        sys.stdout.flush()
        print(f"Translation could not be completed: {exc}", file=sys.stderr)
        if exc.reason == "ambiguous_candidates":
            print(
                "The dictionary evidence does not identify a single candidate.",
                file=sys.stderr,
            )
        elif exc.reason == "no_plausible_candidate":
            print(
                "No candidate met the current lexical matching threshold.",
                file=sys.stderr,
            )
        for candidate in exc.alternatives:
            tags = ", ".join(getattr(candidate, "usage_tags", ())) or "none listed"
            print(f"  {candidate.lemma} (usage tags: {tags})", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
