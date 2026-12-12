"""Decoder-specific structural schema and deterministic occurrence identities."""

import re
from copy import deepcopy
from typing import Any

from .structural_schema import PRONOUN_SURFACES, StructuralSentence


def generation_schema(
    sentence: str | None = None,
    lexical_options: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    schema = StructuralSentence.model_json_schema()
    schema["properties"].pop("text")
    schema["required"].remove("text")
    schema["required"].append("past_aspect")
    definitions = schema["$defs"]
    noun_phrase = definitions["NounPhrase"]
    common = deepcopy(noun_phrase)
    proper = deepcopy(noun_phrase)
    pronoun = deepcopy(noun_phrase)
    common["properties"]["head"] = {"$ref": "#/$defs/NounOccurrence"}
    common["properties"]["proper_name"] = {"type": "null"}
    common["properties"]["pronoun"] = {"type": "null"}
    common["required"].append("head")
    proper["properties"]["head"] = {"type": "null"}
    proper["properties"]["pronoun"] = {"type": "null"}
    proper["properties"]["proper_name"] = {"type": "string", "minLength": 1}
    proper["required"].append("proper_name")
    pronoun["properties"]["head"] = {"type": "null"}
    pronoun["properties"]["proper_name"] = {"type": "null"}
    pronoun["properties"]["pronoun"] = {"$ref": "#/$defs/Pronoun"}
    pronoun["required"].append("pronoun")
    pronoun_schema = definitions["Pronoun"]
    alternatives = []
    pronoun_phrases = []
    for lemma, person in (
        ("I", 1),
        ("we", 1),
        ("you", 2),
        ("he", 3),
        ("she", 3),
        ("it", 3),
        ("they", 3),
    ):
        variant = deepcopy(pronoun_schema)
        variant["properties"]["lemma"] = {"const": lemma}
        # LM Format Enforcer handles numeric enums; numeric `const` raises inside
        # its string parser, so use a one-element enum for this constraint.
        variant["properties"]["person"] = {"type": "integer", "enum": [person]}
        if lemma in {"I", "he", "she", "it"}:
            variant["properties"]["referent_number"] = {"enum": ["singular", "unknown"]}
        elif lemma == "we":
            variant["properties"]["referent_number"] = {"enum": ["plural", "unknown"]}
        alternatives.append(variant)
        definition_name = f"Pronoun_{lemma}"
        definitions[definition_name] = variant
        phrase = deepcopy(pronoun)
        if sentence is not None:
            expressions = set()
            for surface in PRONOUN_SURFACES[lemma]:
                pattern = rf"(?<!\w){re.escape(surface)}(?!\w)"
                for match in re.finditer(pattern, sentence, flags=re.IGNORECASE):
                    expressions.add(match.group())
                    suffix = {"you": "all", "they": "themself"}.get(lemma)
                    if suffix:
                        expanded = re.match(
                            rf"\s+{suffix}\b",
                            sentence[match.end() :],
                            flags=re.IGNORECASE,
                        )
                        if expanded:
                            expressions.add(
                                sentence[match.start() : match.end() + expanded.end()]
                            )
            if not expressions:
                continue
            phrase["properties"]["text"] = {
                "type": "string",
                "enum": sorted(expressions),
            }
        phrase["properties"]["pronoun"] = {"$ref": f"#/$defs/{definition_name}"}
        phrase["properties"]["number"] = {
            "const": "plural" if lemma in {"you", "we", "they"} else "singular"
        }
        pronoun_phrases.append(phrase)
    definitions["Pronoun"] = {"anyOf": alternatives}
    definitions["NounPhrase"] = {"anyOf": [common, proper, *pronoun_phrases]}
    for key in (
        "NounOccurrence",
        "VerbOccurrence",
        "AdjectiveOccurrence",
        "AdverbOccurrence",
    ):
        node = definitions[key]
        node["properties"].pop("occurrence_id")
        node["required"].remove("occurrence_id")
    if lexical_options is not None:
        for part, name in (
            ("noun", "NounOccurrence"),
            ("verb", "VerbOccurrence"),
            ("adjective", "AdjectiveOccurrence"),
            ("adverb", "AdverbOccurrence"),
        ):
            options = lexical_options[part]
            if options:
                definitions[name]["properties"]["lemma"] = {
                    "type": "string",
                    "enum": list(options),
                }
        if not lexical_options["noun"]:
            definitions["NounPhrase"]["anyOf"].remove(common)
        if not lexical_options["adjective"]:
            for phrase in definitions["NounPhrase"]["anyOf"]:
                # LM Format Enforcer may allow elements despite maxItems=0.
                # Omit this optional property entirely so no adjective can be
                # generated; Pydantic supplies the empty default afterward.
                phrase["properties"].pop("adjectives", None)
        if not lexical_options["adverb"]:
            definitions["Predicate"]["properties"].pop("adverbs", None)
    return schema


def require_single_adverb(schema: dict[str, Any], lemma: str) -> dict[str, Any]:
    """Require a source-grounded adverb on a retry of the bounded predicate."""
    result = deepcopy(schema)
    definition = deepcopy(result["$defs"]["AdverbOccurrence"])
    definition["properties"]["lemma"] = {"type": "string", "enum": [lemma]}
    result["$defs"]["RequiredSourceAdverb"] = definition
    predicate = result["$defs"]["Predicate"]
    predicate["properties"]["adverbs"] = {
        "type": "array",
        "items": {"$ref": "#/$defs/RequiredSourceAdverb"},
        "minItems": 1,
        "maxItems": 1,
    }
    if "adverbs" not in predicate["required"]:
        predicate["required"].append("adverbs")
    return result


def assign_occurrence_ids(data: dict[str, Any]) -> None:
    """Assign unique IDs by structural position after generation, before validation."""

    def mark(node: Any, path: str) -> None:
        if not isinstance(node, dict):
            return
        if "lemma" in node and "pos" in node:
            node["occurrence_id"] = path
            return
        for key, value in node.items():
            if isinstance(value, dict):
                mark(value, f"{path}.{key}")
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    mark(item, f"{path}.{key}.{index}")

    mark(data, "sentence")
