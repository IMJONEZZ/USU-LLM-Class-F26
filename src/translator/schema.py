from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Word(StrictModel):
    lemma: str
    pos: Literal["noun", "verb", "adjective", "adverb"]
    sense_id: int = Field(ge=0)
    entry_id: str | None = None
    adjective_placement: Literal["before", "after"] | None = None

    @model_validator(mode="after")
    def validate_adjective_placement(self):
        if self.adjective_placement is not None and self.pos != "adjective":
            raise ValueError("adjective placement applies only to adjectives")
        return self


class NounPhrase(StrictModel):
    text: str
    head: Word | None = None
    pronoun: Literal["I", "you", "he", "she", "we", "they", "it"] | None = None
    proper_name: str | None = Field(default=None, min_length=1)
    referent_type: Literal["person", "nonperson", "unknown"] = "unknown"
    referent_number: Literal["singular", "plural", "unknown"] = "unknown"
    determiner: Literal["definite", "indefinite", "none"]
    number: Literal["singular", "plural"] = "singular"
    adjectives: list[Word] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_head(self):
        if (
            sum(
                value is not None
                for value in (self.head, self.pronoun, self.proper_name)
            )
            != 1
        ):
            raise ValueError(
                "provide exactly one noun head, proper name, or supported pronoun"
            )
        if any(word.pos != "adjective" for word in self.adjectives):
            raise ValueError("noun modifiers must be adjectives")
        if (
            self.pronoun is not None or self.proper_name is not None
        ) and self.adjectives:
            raise ValueError(
                "adjectives on pronouns and proper names are not supported"
            )
        if self.proper_name is not None and (
            self.determiner != "none" or self.number != "singular"
        ):
            raise ValueError("proper names require a singular bare noun phrase")
        return self


class VerbPhrase(StrictModel):
    text: str
    head: Word
    tense: Literal["present", "past", "future"] = "present"
    past_aspect: Literal["preterite", "imperfect"] | None = None
    polarity: Literal["positive", "negative"] = "positive"
    adverbs: list[Word] = Field(default_factory=list)


class SemanticSentence(StrictModel):
    text: str
    sentence_type: Literal["statement"] = "statement"
    subject: NounPhrase
    verb: VerbPhrase
    object: NounPhrase
