"""Bounded, English-centered structural analysis, version 1."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PRONOUN_SURFACES = {
    "I": {"i", "me"},
    "you": {"you"},
    "he": {"he", "him"},
    "she": {"she", "her"},
    "it": {"it"},
    "we": {"we", "us"},
    "they": {"they", "them"},
}


def _contains_surface(text: str, surface: str) -> bool:
    """Match the source span without accepting a substring inside a word."""
    prefix = r"(?<!\w)" if surface[0].isalnum() or surface[0] == "_" else ""
    suffix = r"(?!\w)" if surface[-1].isalnum() or surface[-1] == "_" else ""
    return (
        re.search(prefix + re.escape(surface) + suffix, text, flags=re.IGNORECASE)
        is not None
    )


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LexicalOccurrence(StrictModel):
    occurrence_id: str = Field(min_length=1)
    lemma: str = Field(min_length=1)
    pos: Literal["noun", "verb", "adjective", "adverb"]

    @field_validator("lemma", mode="before")
    @classmethod
    def strip_lemma_whitespace(cls, value):
        return value.strip() if isinstance(value, str) else value


class NounOccurrence(LexicalOccurrence):
    pos: Literal["noun"]


class VerbOccurrence(LexicalOccurrence):
    pos: Literal["verb"]


class AdjectiveOccurrence(LexicalOccurrence):
    pos: Literal["adjective"]


class AdverbOccurrence(LexicalOccurrence):
    pos: Literal["adverb"]


class Pronoun(StrictModel):
    lemma: Literal["I", "you", "he", "she", "it", "we", "they"]
    person: Literal[1, 2, 3]
    referent_number: Literal["singular", "plural", "unknown"] = "unknown"

    @model_validator(mode="after")
    def validate_person(self):
        expected = {"I": 1, "we": 1, "you": 2, "he": 3, "she": 3, "it": 3, "they": 3}
        if self.person != expected[self.lemma]:
            raise ValueError("pronoun person does not match its lemma")
        if self.lemma in {"I", "he", "she", "it"} and self.referent_number == "plural":
            raise ValueError("pronoun referent number does not match its lemma")
        if self.lemma == "we" and self.referent_number == "singular":
            raise ValueError("pronoun referent number does not match its lemma")
        return self


class NounPhrase(StrictModel):
    type: Literal["noun_phrase"] = "noun_phrase"
    text: str = Field(min_length=1)
    head: NounOccurrence | None = None
    proper_name: str | None = None
    referent_type: Literal["person", "nonperson", "unknown"] = "unknown"
    pronoun: Pronoun | None = None
    determiner: Literal["definite", "indefinite", "none"]
    number: Literal["singular", "plural"]
    adjectives: list[AdjectiveOccurrence] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def validate_head(self):
        if (
            sum(
                value is not None
                for value in (self.head, self.proper_name, self.pronoun)
            )
            != 1
        ):
            raise ValueError("provide exactly one noun head, proper name, or pronoun")
        if self.head and self.head.pos != "noun":
            raise ValueError("noun phrase head must be a noun")
        if any(word.pos != "adjective" for word in self.adjectives):
            raise ValueError("noun modifiers must be adjectives")
        if self.pronoun is not None:
            agreement = (
                "plural" if self.pronoun.lemma in {"you", "we", "they"} else "singular"
            )
            if self.number != agreement:
                raise ValueError(
                    "noun phrase agreement number does not match its pronoun"
                )
        return self


class Predicate(StrictModel):
    head: VerbOccurrence
    object: NounPhrase | None = None
    adverbs: list[AdverbOccurrence] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def validate_parts(self):
        if self.head.pos != "verb" or any(w.pos != "adverb" for w in self.adverbs):
            raise ValueError("predicate requires a verb and adverb modifiers")
        return self


class StructuralSentence(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    text: str = Field(min_length=1)
    sentence_type: Literal["statement"] = "statement"
    tense: Literal["present", "past", "future"]
    past_aspect: Literal[
        "completed", "habitual_or_ongoing", "unknown", "not_applicable"
    ] = "not_applicable"
    polarity: Literal["positive", "negative"]
    subject: NounPhrase
    predicate: Predicate

    def occurrences(self) -> list[LexicalOccurrence]:
        phrases = [self.subject]
        if self.predicate.object is not None:
            phrases.append(self.predicate.object)
        words = [self.predicate.head, *self.predicate.adverbs]
        for phrase in phrases:
            if phrase.head:
                words.append(phrase.head)
            words.extend(phrase.adjectives)
        return words

    @model_validator(mode="after")
    def unique_occurrences(self):
        if self.tense != "past" and self.past_aspect != "not_applicable":
            raise ValueError("non-past tense requires past aspect not_applicable")
        if self.tense == "past" and self.past_aspect == "not_applicable":
            raise ValueError("past tense requires a past aspect or unknown")
        for phrase in (self.subject, self.predicate.object):
            if phrase is None:
                continue
            if not _contains_surface(self.text, phrase.text):
                raise ValueError("noun phrase text is not present in the input")
            if phrase.pronoun is not None:
                words = re.findall(r"[A-Za-z]+", phrase.text)
                if (
                    not words
                    or words[0].casefold() not in PRONOUN_SURFACES[phrase.pronoun.lemma]
                ):
                    raise ValueError("pronoun lemma does not match noun phrase text")
            if phrase.proper_name is not None and (
                not phrase.proper_name.strip()
                or not _contains_surface(phrase.text, phrase.proper_name)
            ):
                raise ValueError("proper name does not match noun phrase text")
        ids = [word.occurrence_id for word in self.occurrences()]
        if len(ids) != len(set(ids)):
            raise ValueError("lexical occurrence IDs must be unique")
        return self
