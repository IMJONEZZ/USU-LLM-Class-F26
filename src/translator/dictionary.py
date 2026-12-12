import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from .sense_candidates import dictionary_pos, entry_fingerprint, get_sense_candidates
from .sense_resolution import allowed_candidates


@dataclass(frozen=True)
class SpanishLexeme:
    lemma: str
    category: str
    gender: str | None = None
    plural: str | None = None
    feminine: str | None = None
    feminine_plural: str | None = None
    personal_a: bool = False
    adjective_position: str = "after"


@dataclass(frozen=True)
class SpanishCandidate:
    lemma: str
    score: float
    regionless: bool
    usage_tags: tuple[str, ...]
    labels: tuple[str, ...]
    glosses: tuple[str, ...]
    label_support: int = 0
    gender_hint: str | None = None


@dataclass(frozen=True)
class SynonymTranslationEvidence:
    english_synonym: str
    gloss: str
    entry_id: str
    sense_id: int
    candidates: tuple[SpanishCandidate, ...]


class DictionaryError(Exception):
    def __init__(self, message: str, *, reason: str | None = None, alternatives=()):
        super().__init__(message)
        self.reason = reason
        self.alternatives = tuple(alternatives)


_STOP_WORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "of",
        "on",
        "or",
        "the",
        "to",
        "with",
    ]
)


def _normalize_region_tag(value: str) -> str:
    return re.sub(r"[^\w]+", " ", value.casefold()).strip()


_REGION_TAGS = frozenset(
    _normalize_region_tag(name)
    for name in (
        "Argentina",
        "Bolivia",
        "Chile",
        "Colombia",
        "Costa Rica",
        "Cuba",
        "Dominican Republic",
        "Ecuador",
        "El Salvador",
        "Equatorial Guinea",
        "Guatemala",
        "Honduras",
        "Mexico",
        "Nicaragua",
        "Panama",
        "Paraguay",
        "Peru",
        "Puerto Rico",
        "Spain",
        "Uruguay",
        "Venezuela",
        "Latin America",
        "Central America",
        "South America",
        "Caribbean",
        "Canary Islands",
        "US",
        "USA",
        "United States",
        "UK",
        "United Kingdom",
    )
)


def _gloss_words(gloss: str) -> set[str]:
    return {
        word
        for word in re.findall(r"[^\W_]+", gloss.casefold())
        if word not in _STOP_WORDS
    }


def gloss_similarity(english_gloss: str, spanish_gloss: str) -> float:
    """Lexical overlap of English-language glosses, not semantic equivalence."""
    left, right = _gloss_words(english_gloss), _gloss_words(spanish_gloss)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _label_occurrences(label: str, glosses: tuple[str, ...] | list[str]) -> int:
    """Prefer a label in the definition's head over incidental mentions."""
    label = re.sub(r"\bcolour\b", "color", label.casefold()).strip()
    if not label or not _gloss_words(label) or not re.fullmatch(r"[\w -]+", label):
        return 0
    pattern = rf"(?<!\w){re.escape(label)}(?!\w)"
    score = 0
    for gloss in glosses:
        normalized = re.sub(r"\bcolour\b", "color", gloss.casefold())
        count = len(re.findall(pattern, normalized))
        if not count:
            continue
        # The opening noun phrase often names what the entry is ("a citrus
        # fruit", "the colour of ..."); later words can describe attributes.
        head = re.split(
            r"[,;:.]|\b(?:of|with|by|for|in|from|that|which|like)\b",
            normalized,
            maxsplit=1,
        )[0]
        score += count + (100 if re.search(pattern, head) else 0)
    return score


def _sense_evidence(
    english_lemma: str, english_glosses: tuple[str, ...], sense: dict
) -> int:
    """Conservative evidence that a Spanish sense matches the English sense."""
    score = 0
    pattern = rf"(?<!\w){re.escape(english_lemma)}(?!\w)"
    qualifier = rf"^{re.escape(english_lemma)}\s*\(([^()]{{1,60}})\)$"
    for gloss in sense.get("glosses", []):
        if not isinstance(gloss, str):
            continue
        text = gloss.strip()
        if re.search(pattern, text, re.IGNORECASE):
            score = max(score, 10)
            match = re.fullmatch(qualifier, text, re.IGNORECASE)
            if match:
                score = max(
                    score, 10 + _label_occurrences(match.group(1), english_glosses)
                )
        if any(
            _gloss_words(source) and _gloss_words(source) == _gloss_words(text)
            for source in english_glosses
        ):
            score = max(score, 1000)
        elif _gloss_words(text) and any(
            _gloss_words(text) <= _gloss_words(source) for source in english_glosses
        ):
            # A reverse gloss that actually appears in the selected definition
            # is stronger evidence than the ambiguous English headword alone.
            score = max(score, 100 + _label_occurrences(text, english_glosses))
    return score


def noun_gender_fallback(
    lemma: str, plural: str | None = None
) -> tuple[SpanishLexeme, ...]:
    """Return provisional gender options using the bundled GF spelling default.

    GF's regular Spanish noun paradigm predicts gender from endings. The
    prediction has exceptions, so expose both genders and mark the choice as
    uncertain at the call site. Multiword expressions need head analysis first.
    """
    if not re.fullmatch(r"[^\W\d_]+", lemma):
        return ()
    word = lemma.casefold()
    feminine = word.endswith(("a", "z", "ión", "tud", "dad")) and not word.endswith(
        ("á", "é")
    )
    genders = ("feminine", "masculine") if feminine else ("masculine", "feminine")
    return tuple(SpanishLexeme(lemma, "N", gender, plural) for gender in genders)


def eligible_candidates(candidates: list[SpanishCandidate]) -> list[SpanishCandidate]:
    plausible = [candidate for candidate in candidates if candidate.score >= 0.3]
    unrestricted = [candidate for candidate in plausible if candidate.regionless]
    pool = unrestricted or plausible
    best = max((candidate.score for candidate in pool), default=0.0)
    tied = [candidate for candidate in pool if candidate.score == best]
    if any(candidate.label_support >= 100 for candidate in tied):
        # A label matching the definition's head has stronger evidence than
        # one matching only an incidental attribute. Keep unlabeled options:
        # absence of a label is not evidence that an option is wrong.
        tied = [
            candidate
            for candidate in tied
            if candidate.label_support == 0 or candidate.label_support >= 100
        ]
    return tied


class WiktionaryDictionary:
    def __init__(self, path: str | Path):
        self.connection = sqlite3.connect(str(path))
        self.connection.row_factory = sqlite3.Row

    def lookup(
        self, lemma: str, pos: str, sense_id: int, *, entry_id: str | None = None
    ):
        rows = self.connection.execute(
            """
            SELECT data
            FROM entries
            WHERE word = ? AND lang_code = 'en'
            """,
            (lemma,),
        ).fetchall()

        matches = []

        for row in rows:
            entry = json.loads(row["data"])

            if entry.get("pos") != dictionary_pos(pos):
                continue
            if entry_id is not None and entry_fingerprint(entry) != entry_id:
                continue

            senses = entry.get("senses", [])

            if 0 <= sense_id < len(senses):
                matches.append((entry, senses[sense_id]))

        if len(matches) != 1:
            raise DictionaryError(
                f"Expected one dictionary sense for "
                f"{lemma}/{pos}/{sense_id}; found {len(matches)}"
            )

        return matches[0]

    def _recorded_feminine_plural(self, lemma: str) -> str | None:
        """Use a feminine form's own entry when it has an unambiguous plural."""
        plurals = set()
        for row in self.connection.execute(
            "SELECT data FROM entries WHERE word = ? AND lang_code = 'es' AND pos = 'noun'",
            (lemma,),
        ):
            for form in json.loads(row["data"]).get("forms", []):
                tags = set(form.get("tags", []))
                if (
                    "plural" in tags
                    and "masculine" not in tags
                    and not {"obsolete", "archaic", "alternative"}.intersection(tags)
                    and isinstance(form.get("form"), str)
                ):
                    plurals.add(form["form"])
        return next(iter(plurals)) if len(plurals) == 1 else None

    def spanish_noun_morphology(
        self,
        lemma: str,
        *,
        english_lemma: str | None = None,
        english_glosses: tuple[str, ...] = (),
        translation_gender: str | None = None,
    ) -> tuple[str | None, str | None]:
        """Use only consistent, explicitly tagged gender and plural forms."""
        rows = self.connection.execute(
            "SELECT data FROM entries WHERE word = ? AND lang_code = 'es' AND pos = 'noun'",
            (lemma,),
        ).fetchall()
        entries = [json.loads(row["data"]) for row in rows]
        # Exclude deprecated senses from agreement just as we do from selection.
        current_entries = []
        for entry in entries:
            senses = [
                sense
                for sense in entry.get("senses", [])
                if not {"obsolete", "archaic", "alt-of", "form-of"}.intersection(
                    sense.get("tags", [])
                )
            ]
            if senses or not entry.get("senses"):
                current_entries.append({**entry, "senses": senses})
        if current_entries:
            entries = current_entries
        if english_lemma and english_glosses:
            scored = []
            for entry in entries:
                for sense in entry.get("senses", []):
                    score = _sense_evidence(english_lemma, english_glosses, sense)
                    if score:
                        scoped = dict(entry)
                        scoped["senses"] = [sense]
                        scored.append((score, scoped))
            if scored:
                best = max(score for score, _ in scored)
                matching = [entry for score, entry in scored if score == best]
                entries = matching
        genders = set()
        gender_records = []
        for entry in entries:
            for item in [entry, *entry.get("senses", [])]:
                tags = set(item.get("tags", []))
                gender_tags = tags & {"masculine", "feminine"}
                genders.update(gender_tags)
                if gender_tags:
                    gender_records.append(tags)
            for form in entry.get("forms", []):
                tags = set(form.get("tags", []))
                if (
                    "canonical" in tags
                    and isinstance(form.get("form"), str)
                    and form["form"].casefold() == lemma.casefold()
                    and tags.intersection({"masculine", "feminine"})
                ):
                    genders.update(tags & {"masculine", "feminine"})
        # A gender tag attached to a translation for this exact English
        # sense is useful when Spanish records are missing or ambiguous.
        # Preserve genuine by-personal-gender alternatives.
        person_gender = any(
            {"masculine", "feminine", "by-personal-gender"}.issubset(tags)
            for tags in gender_records
        )
        if translation_gender in {"masculine", "feminine"} and not person_gender:
            if not genders or translation_gender in genders:
                if len(genders) > 1:
                    matching_entries = []
                    for entry in entries:
                        entry_genders = {
                            tag
                            for item in [
                                entry,
                                *entry.get("senses", []),
                                *entry.get("forms", []),
                            ]
                            for tag in item.get("tags", [])
                            if tag in {"masculine", "feminine"}
                        }
                        if not entry_genders or translation_gender in entry_genders:
                            matching_entries.append(entry)
                    if matching_entries:
                        entries = matching_entries
                genders = {translation_gender}
            else:
                # Contradictory dictionary evidence is not safe to suppress.
                genders.add(translation_gender)
        if len(genders) > 1:
            # Some nouns (e.g. violinista) use the same word for either person;
            # rely on explicit per-sense tags rather than guessing from spelling.
            common_gender = gender_records and all(
                {"masculine", "feminine", "by-personal-gender"}.issubset(tags)
                for tags in gender_records
            )
            if common_gender:
                forms = [form for entry in entries for form in entry.get("forms", [])]
                feminine_forms = {
                    form["form"]
                    for form in forms
                    if isinstance(form.get("form"), str)
                    and "feminine" in form.get("tags", [])
                    and "plural" not in form.get("tags", [])
                    and not {"alternative", "obsolete", "archaic"}.intersection(
                        form.get("tags", [])
                    )
                }
                if not feminine_forms:
                    feminine_forms = {lemma}
                masculine_plurals = {
                    form["form"]
                    for form in forms
                    if isinstance(form.get("form"), str)
                    and "plural" in form.get("tags", [])
                    and "feminine" not in form.get("tags", [])
                }
                feminine_plurals = {
                    form["form"]
                    for form in forms
                    if isinstance(form.get("form"), str)
                    and {"feminine", "plural"}.issubset(form.get("tags", []))
                    and "masculine" not in form.get("tags", [])
                }
                masculine_plural = (
                    next(iter(masculine_plurals))
                    if len(masculine_plurals) == 1
                    else None
                )
                feminine_plural = (
                    next(iter(feminine_plurals)) if len(feminine_plurals) == 1 else None
                )
                alternatives = [
                    SpanishLexeme(lemma, "N", "masculine", masculine_plural)
                ]
                for feminine in sorted(feminine_forms, key=lambda f: (f != lemma, f)):
                    plural = (
                        self._recorded_feminine_plural(feminine)
                        if feminine != lemma
                        else None
                    )
                    if plural is None and len(feminine_forms) == 1:
                        plural = feminine_plural
                    if plural is None and feminine == lemma:
                        plural = masculine_plural
                    alternatives.append(
                        SpanishLexeme(feminine, "N", "feminine", plural)
                    )
                raise DictionaryError(
                    f"Spanish noun {lemma} has masculine and feminine person forms",
                    reason="common_gender",
                    alternatives=alternatives,
                )
            alternatives = []
            for option in noun_gender_fallback(lemma):
                if option.gender not in genders:
                    continue
                plurals = set()
                for entry in entries:
                    entry_genders = {
                        tag
                        for item in [
                            entry,
                            *entry.get("senses", []),
                            *entry.get("forms", []),
                        ]
                        for tag in item.get("tags", [])
                        if tag in {"masculine", "feminine"}
                    }
                    if option.gender not in entry_genders:
                        continue
                    for form in entry.get("forms", []):
                        tags = set(form.get("tags", []))
                        marked = tags & {"masculine", "feminine"}
                        if (
                            "plural" in tags
                            and isinstance(form.get("form"), str)
                            and (not marked or option.gender in marked)
                        ):
                            plurals.add(form["form"])
                plural = next(iter(plurals)) if len(plurals) == 1 else None
                alternatives.append(SpanishLexeme(lemma, "N", option.gender, plural))
            raise DictionaryError(
                f"Conflicting Spanish noun gender for {lemma}: {sorted(genders)}",
                reason="gender_sense_conflict",
                alternatives=alternatives,
            )
        gender = next(iter(genders), None)
        plurals = set()
        for entry in entries:
            for form in entry.get("forms", []):
                tags = set(form.get("tags", []))
                form_gender = tags & {"masculine", "feminine"}
                if (
                    "plural" in tags
                    and isinstance(form.get("form"), str)
                    and (
                        not form_gender
                        or (gender is not None and form_gender == {gender})
                    )
                ):
                    plurals.add(form["form"])
        return gender, next(iter(plurals)) if len(plurals) == 1 else None

    def spanish_adjective_morphology(
        self, lemma: str
    ) -> tuple[str | None, str | None, str | None]:
        rows = self.connection.execute(
            "SELECT data FROM entries WHERE word = ? AND lang_code = 'es' AND pos = 'adj'",
            (lemma,),
        ).fetchall()
        forms = {"feminine": set(), "masculine_plural": set(), "feminine_plural": set()}
        for row in rows:
            for form in json.loads(row["data"]).get("forms", []):
                value, tags = form.get("form"), set(form.get("tags", []))
                if not isinstance(value, str) or not re.fullmatch(r"[^\W\d_]+", value):
                    continue
                if tags.intersection(
                    {
                        "comparative",
                        "superlative",
                        "diminutive",
                        "augmentative",
                        "alternative",
                        "apocopic",
                    }
                ):
                    continue
                if (
                    "feminine" in tags
                    and "plural" not in tags
                    and "masculine" not in tags
                ):
                    forms["feminine"].add(value)
                if "plural" in tags and "masculine" in tags:
                    forms["masculine_plural"].add(value)
                if "plural" in tags and "feminine" in tags:
                    forms["feminine_plural"].add(value)

        def unique(values):
            return next(iter(values)) if len(values) == 1 else None

        return tuple(
            unique(forms[key])
            for key in ("feminine", "masculine_plural", "feminine_plural")
        )

    def spanish_feminine_person_forms(
        self, lemma: str, *, english_lemma: str, english_glosses: tuple[str, ...]
    ) -> tuple[SpanishLexeme, ...]:
        """Find explicitly recorded feminine person forms for a matched sense."""
        rows = self.connection.execute(
            "SELECT data FROM entries WHERE word = ? AND lang_code = 'es' AND pos = 'noun'",
            (lemma,),
        ).fetchall()
        matched = []
        for row in rows:
            entry = json.loads(row["data"])
            for sense in entry.get("senses", []):
                if {"obsolete", "archaic", "form-of", "alt-of"}.intersection(
                    sense.get("tags", [])
                ):
                    continue
                score = _sense_evidence(english_lemma, english_glosses, sense)
                if score:
                    matched.append((score, entry, sense))
        if not matched:
            return ()
        best = max(score for score, _, _ in matched)
        relevant = [(entry, sense) for score, entry, sense in matched if score == best]
        if not all("masculine" in sense.get("tags", []) for _, sense in relevant):
            return ()
        results = set()
        for entry, _ in relevant:
            forms = entry.get("forms", [])
            feminine_singulars = {
                form["form"]
                for form in forms
                if isinstance(form.get("form"), str)
                and "feminine" in form.get("tags", [])
                and "plural" not in form.get("tags", [])
                and not {"alternative", "obsolete", "archaic"}.intersection(
                    form.get("tags", [])
                )
            }
            feminine_plurals = {
                form["form"]
                for form in forms
                if isinstance(form.get("form"), str)
                and {"feminine", "plural"}.issubset(form.get("tags", []))
                and not {"alternative", "obsolete", "archaic"}.intersection(
                    form.get("tags", [])
                )
            }
            for form in forms:
                tags = set(form.get("tags", []))
                value = form.get("form")
                if (
                    isinstance(value, str)
                    and value != lemma
                    and "feminine" in tags
                    and "plural" not in tags
                    and not {"alternative", "obsolete", "archaic"}.intersection(tags)
                ):
                    plural = self._recorded_feminine_plural(value)
                    if (
                        plural is None
                        and len(feminine_singulars) == 1
                        and len(feminine_plurals) == 1
                    ):
                        plural = next(iter(feminine_plurals))
                    results.add(SpanishLexeme(value, "N", "feminine", plural))
        return tuple(sorted(results, key=lambda word: word.lemma))

    def spanish_candidates(
        self, lemma: str, pos: str, sense_id: int, *, entry_id: str | None = None
    ) -> list[SpanishCandidate]:
        entry, sense = self.lookup(lemma, pos, sense_id, entry_id=entry_id)

        translations = list(sense.get("translations", [])) + list(
            entry.get("translations", [])
        )

        candidates = [
            t
            for t in translations
            if t.get("lang_code") == "es"
            and isinstance(t.get("word"), str)
            and not {"obsolete", "archaic"}.intersection(t.get("tags", []))
        ]

        if not candidates:
            raise DictionaryError(
                f"No Spanish translation for {lemma}/{pos}/{sense_id}",
                reason="missing_spanish_translation",
            )

        unique = sorted({t["word"] for t in candidates})
        english_glosses = [g for g in sense.get("glosses", []) if isinstance(g, str)]
        scores = {}
        regionless = {}
        details = {}
        support = {}
        gender_hints = {}
        for word in unique:
            spanish_rows = self.connection.execute(
                "SELECT data FROM entries WHERE word = ? AND lang_code = 'es' AND pos = ?",
                (word, dictionary_pos(pos)),
            ).fetchall()
            spanish_senses = [
                spanish_sense
                for row in spanish_rows
                for spanish_sense in json.loads(row["data"]).get("senses", [])
            ]
            usable_senses = [
                spanish_sense
                for spanish_sense in spanish_senses
                if not {"obsolete", "archaic"}.intersection(
                    spanish_sense.get("tags", [])
                )
            ]
            if spanish_senses and not usable_senses:
                continue
            spanish_glosses = [
                gloss
                for spanish_sense in usable_senses
                for gloss in spanish_sense.get("glosses", [])
                if isinstance(gloss, str)
            ]
            gloss_score = max(
                (
                    gloss_similarity(en, es)
                    for en in english_glosses
                    for es in spanish_glosses
                ),
                default=0.0,
            )
            label_scores = []
            translations_for_word = [t for t in candidates if t["word"] == word]
            support[word] = max(
                (
                    _label_occurrences(t.get("sense", ""), english_glosses)
                    for t in translations_for_word
                    if isinstance(t.get("sense"), str)
                ),
                default=0,
            )
            linked = [
                t
                for t in sense.get("translations", [])
                if t.get("lang_code") == "es"
                and t.get("word") == word
                and not {"obsolete", "archaic"}.intersection(t.get("tags", []))
            ]
            if not linked:
                linked = [
                    t
                    for t in translations_for_word
                    if isinstance(t.get("sense"), str)
                    and _label_occurrences(t["sense"], english_glosses) >= 100
                ]
            if not linked and len(entry.get("senses", [])) == 1:
                linked = [t for t in translations_for_word if not t.get("sense")]
            tagged_genders = {
                tag
                for translation in linked
                for tag in translation.get("tags", [])
                if tag in {"masculine", "feminine"}
            }
            gender_hints[word] = (
                next(iter(tagged_genders)) if len(tagged_genders) == 1 else None
            )
            details[word] = (
                tuple(
                    sorted(
                        {
                            str(tag)
                            for t in translations_for_word
                            for tag in t.get("tags", [])
                        }.union(
                            str(tag)
                            for spanish_sense in usable_senses
                            for tag in spanish_sense.get("tags", [])
                        )
                    )
                ),
                tuple(
                    sorted(
                        {
                            t["sense"]
                            for t in translations_for_word
                            if isinstance(t.get("sense"), str)
                        }
                    )
                ),
                tuple(sorted(set(spanish_glosses))),
            )
            translation_regionless = any(
                not any(
                    _normalize_region_tag(str(tag)) in _REGION_TAGS
                    for tag in t.get("tags", [])
                )
                for t in translations_for_word
            )
            spanish_regionless = not usable_senses or any(
                not any(
                    _normalize_region_tag(str(tag)) in _REGION_TAGS
                    for tag in spanish_sense.get("tags", [])
                )
                for spanish_sense in usable_senses
            )
            regionless[word] = translation_regionless and spanish_regionless
            lemma_match = any(
                re.fullmatch(
                    re.escape(lemma.casefold()) + r"(?:\s*\([^()]*\))?",
                    g.casefold().strip(),
                )
                for g in spanish_glosses
            )
            for translation in candidates:
                if translation["word"] != word:
                    continue
                sense_label = translation.get("sense")
                qualifier = translation.get("english")
                if isinstance(sense_label, str):
                    label_scores.extend(
                        gloss_similarity(english_gloss, sense_label)
                        for english_gloss in english_glosses
                    )
                if lemma_match and isinstance(sense_label, str):
                    for english_gloss in english_glosses:
                        if gloss_similarity(english_gloss, sense_label) >= 0.05:
                            label_scores.append(0.5)
                if isinstance(sense_label, str) and isinstance(qualifier, str):
                    for english_gloss in english_glosses:
                        broad = gloss_similarity(english_gloss, sense_label)
                        specific = gloss_similarity(english_gloss, qualifier)
                        if broad > 0 and specific > 0:
                            label_scores.append((broad + specific) / 2)
            scores[word] = (
                max(gloss_score, *label_scores) if label_scores else gloss_score
            )

        return [
            SpanishCandidate(
                word,
                scores[word],
                regionless[word],
                *details[word],
                support[word],
                gender_hints[word],
            )
            for word in unique
            if word in scores
        ]

    def reciprocal_synonym_translations(
        self, lemma: str, pos: str, sense_id: int, *, entry_id: str | None = None
    ) -> list[SynonymTranslationEvidence]:
        """Find alternatives supported by reciprocal, sense-specific English links.

        An entry-wide source synonym is safe to consider only for a source entry
        with one sense. This is evidence for a fallback, not proof that the words
        are interchangeable in the current sentence.
        """
        entry, sense = self.lookup(lemma, pos, sense_id, entry_id=entry_id)
        synonyms = list(sense.get("synonyms", []))
        if len(entry.get("senses", [])) == 1:
            synonyms.extend(entry.get("synonyms", []))
        words = sorted(
            {
                item["word"].strip()
                for item in synonyms
                if isinstance(item, dict)
                and isinstance(item.get("word"), str)
                and item["word"].strip()
                and item["word"].casefold() != lemma.casefold()
                and not {"obsolete", "archaic"}.intersection(item.get("tags", []))
            }
        )
        results = []
        seen = set()
        for word in words:
            for candidate in allowed_candidates(
                get_sense_candidates(self.connection, word, pos)
            ):
                identity = (word, candidate.entry_id, candidate.sense_index)
                if identity in seen:
                    continue
                target_sense = json.loads(candidate.sense_json)
                if not any(
                    isinstance(item, dict)
                    and isinstance(item.get("word"), str)
                    and item["word"].casefold() == lemma.casefold()
                    and not {"obsolete", "archaic"}.intersection(item.get("tags", []))
                    for item in target_sense.get("synonyms", [])
                ):
                    continue
                seen.add(identity)
                try:
                    translations = self.spanish_candidates(
                        word, pos, candidate.sense_index, entry_id=candidate.entry_id
                    )
                except DictionaryError as exc:
                    if exc.reason == "missing_spanish_translation":
                        continue
                    raise
                results.append(
                    SynonymTranslationEvidence(
                        word,
                        candidate.gloss,
                        candidate.entry_id,
                        candidate.sense_index,
                        tuple(translations),
                    )
                )
        return results

    def eligible_spanish_candidates(
        self, lemma: str, pos: str, sense_id: int, *, entry_id: str | None = None
    ) -> list[SpanishCandidate]:
        candidates = self.spanish_candidates(lemma, pos, sense_id, entry_id=entry_id)
        return eligible_candidates(candidates)

    def resolve_spanish(
        self,
        lemma: str,
        pos: str,
        sense_id: int,
        *,
        entry_id: str | None = None,
    ) -> SpanishLexeme:
        candidates = self.spanish_candidates(lemma, pos, sense_id, entry_id=entry_id)
        scores = {candidate.lemma: candidate.score for candidate in candidates}
        winners = eligible_candidates(candidates)
        selected = winners[0] if len(winners) == 1 else None
        if selected is None:
            reason = "ambiguous_candidates" if winners else "no_plausible_candidate"
            raise DictionaryError(
                f"No clear Spanish gloss match for {lemma}/{pos}/{sense_id}; "
                f"candidates and lexical-overlap scores: {scores}; reason: {reason}",
                reason=reason,
                alternatives=winners if winners else candidates,
            )
        _, sense = self.lookup(lemma, pos, sense_id, entry_id=entry_id)
        return self.spanish_lexeme(
            selected.lemma,
            pos,
            english_lemma=lemma,
            english_glosses=tuple(
                g for g in sense.get("glosses", []) if isinstance(g, str)
            ),
            translation_gender=selected.gender_hint,
        )

    def spanish_lexeme(
        self,
        spanish: str,
        pos: str,
        *,
        english_lemma: str | None = None,
        english_glosses: tuple[str, ...] = (),
        translation_gender: str | None = None,
    ) -> SpanishLexeme:
        # Gender, inflection, and valency must come from Spanish
        # dictionary entries or a verified morphology component.
        # These defaults are intentionally NOT guessed.
        if pos == "noun":
            gender, plural = self.spanish_noun_morphology(
                spanish,
                english_lemma=english_lemma,
                english_glosses=english_glosses,
                translation_gender=translation_gender,
            )
            return SpanishLexeme(spanish, "N", gender, plural)
        if pos == "verb":
            return SpanishLexeme(spanish, "V2")
        if pos == "adverb":
            return SpanishLexeme(spanish, "Adv")
        if pos == "adjective":
            feminine, plural, feminine_plural = self.spanish_adjective_morphology(
                spanish
            )
            return SpanishLexeme(
                spanish,
                "A",
                plural=plural,
                feminine=feminine,
                feminine_plural=feminine_plural,
            )

        raise DictionaryError(f"Unsupported POS: {pos}")
