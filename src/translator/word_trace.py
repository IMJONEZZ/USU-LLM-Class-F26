"""Conservative source-word traces and dictionary-form surface alignment."""

import json
import re

from .source_grounding import _form_of_source, _forms

_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)


def _tokens(text):
    return [(m.group(), m.start(), m.end()) for m in _WORD.finditer(text)]


def _matches(tokens, forms):
    normalized = [value.casefold() for value, _, _ in tokens]
    matches = set()
    for form in forms:
        parts = [value.casefold() for value, _, _ in _tokens(form)]
        if not parts:
            continue
        for index in range(len(tokens) - len(parts) + 1):
            if normalized[index : index + len(parts)] == parts:
                matches.add((index, index + len(parts)))
    if not matches:
        return []
    return sorted(
        match
        for match in matches
        if not any(
            other != match and other[0] <= match[0] and other[1] >= match[1]
            for other in matches
        )
    )


def _span(tokens, match):
    start, end = match
    return {"start": tokens[start][1], "end": tokens[end - 1][2]}


def _span_text(text, span):
    return text[span["start"] : span["end"]]


def _span_in_phrase(sentence, phrase):
    matches = list(re.finditer(re.escape(phrase), sentence, re.IGNORECASE))
    matches = [
        m
        for m in matches
        if (m.start() == 0 or not sentence[m.start() - 1].isalnum())
        and (m.end() == len(sentence) or not sentence[m.end()].isalnum())
    ]
    return (matches[0].start(), matches[0].end()) if len(matches) == 1 else None


def _spanish_forms(request, connection):
    lexeme = request.spanish
    forms = {lexeme.lemma}
    forms.update(
        value
        for value in (lexeme.plural, lexeme.feminine, lexeme.feminine_plural)
        if value
    )
    pos = {"N": "noun", "V2": "verb", "A": "adj", "Adv": "adv"}.get(lexeme.category)
    if pos:
        for (raw,) in connection.execute(
            "SELECT data FROM entries WHERE word=? AND lang_code='es' AND pos=?",
            (lexeme.lemma, pos),
        ):
            for form in json.loads(raw).get("forms", []):
                value, tags = form.get("form"), set(form.get("tags", []))
                if isinstance(value, str) and not tags.intersection(
                    {
                        "table-tags",
                        "inflection-template",
                        "class",
                        "alternative",
                        "archaic",
                        "obsolete",
                    }
                ):
                    forms.add(value)
    return forms


def build_word_trace(sentence, structure, senses, chosen, translation, connection):
    """Return evidence for each source token; align only unique surface matches.

    This is a dictionary/form-based heuristic, not a GF word-alignment proof.
    Repeated or otherwise ambiguous spans are deliberately left unaligned.
    """
    source_tokens, target_tokens = _tokens(sentence), _tokens(translation)
    senses_by_id = {sense.occurrence_id: sense for sense in senses}
    result = [
        {
            "text": text,
            "source": {"start": start, "end": end},
            "role": "unmapped",
            "lemma": None,
            "pos": None,
            "features": {},
            "sense": None,
            "spanish_lemma": None,
            "target": None,
            "alignment": "unavailable",
            "note": "No individual word alignment was recorded for this token.",
        }
        for text, start, end in source_tokens
    ]
    specs = []

    def phrase_specs(role, phrase):
        if phrase is None:
            return
        scope = _span_in_phrase(sentence, phrase.text)
        if phrase.head:
            specs.append(
                (
                    role,
                    phrase.head,
                    scope,
                    {
                        "number": phrase.number,
                        "determiner": phrase.determiner,
                        "referent_type": phrase.referent_type,
                    },
                )
            )
        elif phrase.pronoun:
            specs.append(
                (
                    role,
                    phrase.pronoun,
                    scope,
                    {
                        "person": phrase.pronoun.person,
                        "referent_number": phrase.pronoun.referent_number,
                        "number": phrase.number,
                    },
                )
            )
        elif phrase.proper_name:
            specs.append(
                (
                    role,
                    phrase.proper_name,
                    scope,
                    {"number": phrase.number, "referent_type": phrase.referent_type},
                )
            )
        for index, adjective in enumerate(phrase.adjectives):
            specs.append((f"{role}.adjective.{index}", adjective, scope, {}))
        if scope:
            for index, (text, start, end) in enumerate(source_tokens):
                if (
                    start >= scope[0]
                    and end <= scope[1]
                    and text.casefold() in {"the", "a", "an"}
                ):
                    result[index].update(
                        role=f"{role}.determiner",
                        pos="determiner",
                        features={
                            "determiner": phrase.determiner,
                            "number": phrase.number,
                        },
                        note="Represented by the noun phrase's determiner; no exact word alignment was recorded.",
                    )

    phrase_specs("subject", structure.subject)
    phrase_specs("object", structure.predicate.object)
    specs.append(
        (
            "verb",
            structure.predicate.head,
            (0, len(sentence)),
            {
                "tense": structure.tense,
                "past_aspect": structure.past_aspect,
                "polarity": structure.polarity,
            },
        )
    )
    for index, adverb in enumerate(structure.predicate.adverbs):
        specs.append((f"adverb.{index}", adverb, (0, len(sentence)), {}))

    planned = []
    pronouns = {
        "I": ["yo"],
        "you": ["tú", "ustedes"],
        "he": ["él"],
        "she": ["ella"],
        "we": ["nosotros"],
        "they": ["ellos", "él"],
        "it": ["eso"],
    }
    for role, item, scope, features in specs:
        if scope is None:
            continue
        available = [
            token
            for token in source_tokens
            if token[1] >= scope[0] and token[2] <= scope[1]
        ]
        if isinstance(item, str):
            lemma, pos, source_forms, sense = item, "proper_name", {item}, None
        elif hasattr(item, "occurrence_id"):
            lemma, pos = item.lemma, item.pos
            source_forms = _forms(lemma, pos, connection)
            source_forms.update(
                " ".join(parts)
                for parts in _form_of_source(
                    [token[0].casefold() for token in available], lemma, pos, connection
                )
            )
            selected = senses_by_id.get(item.occurrence_id)
            sense = (
                {"status": selected.status, "gloss": selected.gloss}
                if selected
                else None
            )
        else:
            lemma, pos, source_forms, sense = (
                item.lemma,
                "pronoun",
                {phrase_text for phrase_text in (sentence[scope[0] : scope[1]],)},
                None,
            )
        source_matches = _matches(available, source_forms)
        if len(source_matches) != 1:
            continue
        source_span = _span(available, source_matches[0])
        source_indexes = [
            index
            for index, (_, start, end) in enumerate(source_tokens)
            if start >= source_span["start"] and end <= source_span["end"]
        ]
        request = chosen.get(role)
        spanish_lemma = request.spanish.lemma if request else None
        if request:
            forms = _spanish_forms(request, connection)
            features = {
                **features,
                "spanish_gender": request.spanish.gender,
                "spanish_plural": request.spanish.plural,
                "adjective_placement": request.spanish.adjective_position
                if pos == "adjective"
                else None,
            }
        elif pos == "pronoun":
            forms = pronouns.get(lemma, [])
        else:
            forms = []
        target_matches = _matches(target_tokens, forms)
        target_span = (
            _span(target_tokens, target_matches[0])
            if len(target_matches) == 1
            else None
        )
        planned.append(
            {
                "indexes": source_indexes,
                "role": role,
                "lemma": lemma,
                "pos": pos,
                "features": features,
                "sense": sense,
                "spanish_lemma": spanish_lemma,
                "target": target_span,
                "target_ambiguous": len(target_matches) > 1,
            }
        )

    for item in planned:
        if any(
            sum(index in other["indexes"] for other in planned) > 1
            for index in item["indexes"]
        ):
            continue
        target = item["target"]
        overlaps = target and any(
            other is not item
            and other["target"]
            and other["target"]["start"] < target["end"]
            and target["start"] < other["target"]["end"]
            for other in planned
        )
        if overlaps:
            target = None
        for index in item["indexes"]:
            result[index].update(
                role=item["role"],
                lemma=item["lemma"],
                pos=item["pos"],
                features=item["features"],
                sense=item["sense"],
                spanish_lemma=item["spanish_lemma"],
                target=target,
                alignment="inferred"
                if target
                else "ambiguous"
                if item["target_ambiguous"] or overlaps
                else "unavailable",
                note="Spanish surface inferred from a matching dictionary form; it is not a proven word alignment."
                if target
                else "No unique Spanish surface match was found.",
            )
            if target:
                result[index]["target_text"] = _span_text(translation, target)

    for item in result:
        token = item["text"].casefold()
        if item["role"] == "unmapped" and token in {
            "do",
            "does",
            "did",
            "will",
            "shall",
        }:
            item.update(
                role="auxiliary",
                pos="auxiliary",
                features={"tense": structure.tense, "polarity": structure.polarity},
                note="Contributes to tense or polarity; it may not have a separate Spanish word.",
            )
        elif item["role"] == "unmapped" and token == "not":
            item.update(
                role="negation",
                pos="particle",
                features={"polarity": structure.polarity},
                note="Contributes negation; no exact word alignment was recorded.",
            )
    return result
