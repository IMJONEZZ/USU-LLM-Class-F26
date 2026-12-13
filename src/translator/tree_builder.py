import pgf

from .schema import NounPhrase, SemanticSentence


class UnsupportedConstruction(Exception):
    pass


def noun_phrase(
    np: NounPhrase, lexical_name: str | None, adjective_names: list[str] | None = None
) -> str:
    adjective_names = adjective_names or []
    if len(adjective_names) != len(np.adjectives):
        raise UnsupportedConstruction("Every adjective requires a lexical entry")
    pronouns = {
        "I": "i_Pron",
        "you": "youSg_Pron",
        "he": "he_Pron",
        "she": "she_Pron",
        "we": "we_Pron",
        "they": "they_Pron",
        "it": "it_Pron",
    }
    if np.pronoun is not None:
        constructor = pronouns[np.pronoun]
        if np.pronoun == "you" and np.referent_number == "plural":
            constructor = "youPolPl_Pron"
        if np.pronoun == "they" and np.referent_number == "singular":
            constructor = "he_Pron"
        return f"(UsePron {constructor})"
    if np.proper_name is not None:
        if lexical_name is None:
            raise UnsupportedConstruction("A proper name requires a lexical entry")
        return f"(UsePN {lexical_name})"
    if lexical_name is None:
        raise UnsupportedConstruction("A common noun requires a lexical entry")
    if np.determiner == "none":
        raise UnsupportedConstruction("Bare noun phrases are not implemented yet")

    article = {
        "definite": "DefArt",
        "indefinite": "IndefArt",
    }[np.determiner]

    number = {
        "singular": "NumSg",
        "plural": "NumPl",
    }[np.number]

    common_noun = f"(UseN {lexical_name})"
    for adjective_name in reversed(adjective_names):
        common_noun = f"(AdjCN (PositA {adjective_name}) {common_noun})"
    return f"(DetCN (DetQuant {article} {number}) {common_noun})"


def build_tree(
    semantic: SemanticSentence,
    subject_name: str | None,
    verb_name: str,
    object_name: str | None,
    adverb_names: list[str] | None = None,
    subject_adjective_names: list[str] | None = None,
    object_adjective_names: list[str] | None = None,
):
    adverb_names = adverb_names or []
    if len(adverb_names) != len(semantic.verb.adverbs):
        raise UnsupportedConstruction("Every adverb requires a lexical entry")
    if semantic.verb.tense == "past" and semantic.verb.past_aspect is None:
        raise UnsupportedConstruction(
            "Past tense requires an aspect choice; it is not implemented yet"
        )

    tense = {
        "present": "TPres",
        "future": "TFut",
        "past": {"preterite": "TPastSimple", "imperfect": "TPast"}.get(
            semantic.verb.past_aspect
        ),
    }[semantic.verb.tense]

    polarity = {
        "positive": "PPos",
        "negative": "PNeg",
    }[semantic.verb.polarity]

    subject = noun_phrase(semantic.subject, subject_name, subject_adjective_names)
    if (
        semantic.object.proper_name is not None
        and semantic.object.referent_type != "person"
    ):
        raise UnsupportedConstruction(
            "Proper-name objects require a known person referent"
        )
    if (
        semantic.object.head is not None
        and semantic.object.referent_type == "person"
        and semantic.object.determiner != "definite"
    ):
        raise UnsupportedConstruction(
            "Personal-a handling for non-definite person objects is unresolved"
        )
    obj = noun_phrase(semantic.object, object_name, object_adjective_names)

    vp = f"(ComplSlash (SlashV2a {verb_name}) {obj})"
    for adverb_name in adverb_names:
        vp = f"(AdvVP {vp} {adverb_name})"
    expression = f"UseCl (TTAnt {tense} ASimul) {polarity} (PredVP {subject} {vp})"

    return pgf.readExpr(expression)
