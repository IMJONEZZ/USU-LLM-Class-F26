"""Conservative source-coverage checks for bounded English analyses."""

import json
import re
import sqlite3
from collections import Counter

from .sense_candidates import dictionary_pos
from .structural_schema import StructuralSentence


class SourceCoverageError(ValueError):
    """An analysis invented or omitted material from the English sentence."""

    def __init__(self, message: str, *, unrepresented: tuple[str, ...] = ()):
        super().__init__(message)
        self.unrepresented = unrepresented


def _tokens(text):
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)?", text.casefold(), re.UNICODE)


def _forms(lemma: str, pos: str, connection: sqlite3.Connection) -> set[str]:
    """Use the lemma, simple regular inflections, and available dictionary forms.

    A missing dictionary entry is allowed. This check does not require words to be
    in the dictionary and it does not claim to be a complete English lemmatizer.
    """
    root = lemma.casefold()
    forms = {root}
    if pos in {"noun", "verb"} and root.isalpha():
        if root.endswith("y") and len(root) > 1 and root[-2] not in "aeiou":
            forms.update({root[:-1] + "ies", root[:-1] + "ied"})
        else:
            forms.add(root + "s")
        if root.endswith(("s", "x", "z", "ch", "sh", "o")):
            forms.add(root + "es")
        if root.endswith("e") and len(root) > 1:
            forms.update({root + "d", root[:-1] + "ing"})
        else:
            forms.update({root + "ed", root + "ing"})
        if len(root) > 2 and root[-1] not in "aeiouwxy" and root[-2] in "aeiou":
            forms.update({root + root[-1] + "ed", root + root[-1] + "ing"})
    rows = connection.execute(
        "SELECT data FROM entries WHERE word = ? AND lang_code = 'en' AND pos = ?",
        (lemma, dictionary_pos(pos)),
    )
    for (raw,) in rows:
        for entry in json.loads(raw).get("forms", []):
            form = entry.get("form")
            if isinstance(form, str) and _tokens(form):
                forms.add(form.casefold())
    return forms


def _form_of_source(
    source_tokens: list[str], lemma: str, pos: str, connection: sqlite3.Connection
) -> list[list[str]]:
    """Find source spellings whose dictionary entry explicitly links to a lemma."""
    matches = []
    for start in range(len(source_tokens)):
        for end in range(start + 1, min(len(source_tokens), start + 3) + 1):
            surface = " ".join(source_tokens[start:end])
            rows = connection.execute(
                "SELECT data FROM entries WHERE word = ? AND lang_code = 'en' AND pos = ?",
                (surface, dictionary_pos(pos)),
            )
            for (raw,) in rows:
                senses = json.loads(raw).get("senses", [])
                if any(
                    isinstance(link, dict)
                    and isinstance(link.get("word"), str)
                    and link["word"].casefold() == lemma.casefold()
                    for sense in senses
                    for link in (sense.get("form_of") or [])
                ):
                    matches.append(source_tokens[start:end])
    return matches


def check_source_coverage(
    structure: StructuralSentence, connection: sqlite3.Connection
):
    """Reject obvious added or omitted words, without guessing replacements.

    The grammar supports bounded SVO statements; unexplained English words may
    indicate an unsupported construction. The check deliberately does not infer
    POS, word senses, or guarantee correct translation.
    """
    sentence_tokens = _tokens(structure.text)
    represented = Counter()

    def word(occurrence, source, role):
        forms = _forms(occurrence.lemma, occurrence.pos, connection)
        source_tokens = _tokens(source)
        matches = []
        for form in forms:
            form_tokens = _tokens(form)
            if form_tokens and any(
                source_tokens[i : i + len(form_tokens)] == form_tokens
                for i in range(len(source_tokens) - len(form_tokens) + 1)
            ):
                matches.append(form_tokens)
        matches.extend(
            _form_of_source(source_tokens, occurrence.lemma, occurrence.pos, connection)
        )
        if not matches:
            raise SourceCoverageError(
                f"Structural analysis added or misplaced {role} {occurrence.lemma!r}: "
                f"no matching English form was found in {source!r}."
            )
        # One lexical occurrence accounts for one matching source occurrence.
        # Prefer a longer dictionary expression when forms overlap.
        represented.update(max(matches, key=lambda item: (len(item), item)))

    for label, phrase in (
        ("subject", structure.subject),
        ("object", structure.predicate.object),
    ):
        if phrase is None:
            continue
        if phrase.head is not None:
            word(phrase.head, phrase.text, f"{label} head")
        else:
            represented.update(_tokens(phrase.text))
        for adjective in phrase.adjectives:
            word(adjective, phrase.text, f"{label} adjective")
    word(structure.predicate.head, structure.text, "verb")
    for adverb in structure.predicate.adverbs:
        word(adverb, structure.text, "adverb")

    function_words = {"the", "a", "an"}
    if structure.tense == "future":
        function_words.update({"will", "shall"})
    if structure.tense == "present":
        function_words.update({"do", "does"})
    if structure.tense == "past":
        function_words.add("did")
        if structure.past_aspect == "habitual_or_ongoing" and re.search(
            r"\bused\s+to\b", structure.text, re.IGNORECASE
        ):
            function_words.update({"used", "to"})
    if structure.polarity == "negative":
        if not set(sentence_tokens).intersection(
            {"not", "never", "no", "none", "neither", "nobody", "nothing", "nowhere"}
        ) and not any(token.endswith(("n't", "n’t")) for token in sentence_tokens):
            raise SourceCoverageError(
                "Structural analysis marked the sentence negative, but no explicit "
                "English negation was found."
            )
        function_words.add("not")
        if structure.tense == "present":
            function_words.update({"don't", "doesn't", "don’t", "doesn’t"})
        elif structure.tense == "past":
            function_words.update({"didn't", "didn’t"})
        elif structure.tense == "future":
            function_words.update({"won't", "won’t"})
    remaining = []
    for token in sentence_tokens:
        if represented[token]:
            represented[token] -= 1
        elif token not in function_words:
            remaining.append(token)
    remaining = list(dict.fromkeys(remaining))
    if remaining:
        raise SourceCoverageError(
            "Structural analysis left English words unrepresented: "
            + ", ".join(remaining)
            + ". The sentence may use an unsupported construction or the model may have omitted words.",
            unrepresented=tuple(remaining),
        )
