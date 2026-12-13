"""Build bounded lexical choices from source words and dictionary form-of entries."""

import json
import re
import sqlite3
from dataclasses import dataclass

from .sense_candidates import dictionary_pos
from .source_grounding import _forms

PARTS = ("noun", "verb", "adjective", "adverb")
_TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_FUNCTION_WORDS = {
    "the",
    "a",
    "an",
    "i",
    "me",
    "you",
    "he",
    "him",
    "she",
    "her",
    "it",
    "we",
    "us",
    "they",
    "them",
    "not",
    "will",
    "shall",
    "to",
}


@dataclass(frozen=True)
class SourceCandidates:
    by_pos: dict[str, tuple[str, ...]]
    unknown_words: tuple[str, ...]


def _possible_roots(surface: str) -> set[str]:
    """Conservative fallback roots for tokens absent from the dictionary."""
    roots = {surface}
    if surface.endswith("ies") and len(surface) > 3:
        roots.add(surface[:-3] + "y")
    if surface.endswith("s") and len(surface) > 2:
        roots.add(surface[:-1])
    if surface.endswith("es") and len(surface) > 3:
        roots.add(surface[:-2])
    for suffix in ("ed", "ing"):
        if surface.endswith(suffix) and len(surface) > len(suffix) + 1:
            stem = surface[: -len(suffix)]
            roots.update((stem, stem + "e"))
            if len(stem) > 1 and stem[-1] == stem[-2]:
                roots.add(stem[:-1])
    return roots


def source_candidates(
    sentence: str, connection: sqlite3.Connection
) -> SourceCandidates:
    """Use form-of links to recover source lemmas, preserving an unknown path.

    Dictionary entries constrain known words by part of speech. Unknown source
    tokens have bounded surface/morphological choices for each part of speech;
    they remain unresolved during dictionary sense selection. N-gram lookups
    allow listed multiword expressions without scanning the dictionary.
    """
    tokens = [m.group().casefold() for m in _TOKEN.finditer(sentence)]
    choices = {part: set() for part in PARTS}
    known = set()
    for start in range(len(tokens)):
        for end in range(start + 1, min(len(tokens), start + 3) + 1):
            surface = " ".join(tokens[start:end])
            rows = connection.execute(
                "SELECT pos, data FROM entries WHERE word = ? AND lang_code = 'en' AND pos IN ('noun','verb','adj','adv')",
                (surface,),
            ).fetchall()
            for raw_pos, raw_data in rows:
                part = next(p for p in PARTS if dictionary_pos(p) == raw_pos)
                entry = json.loads(raw_data)
                senses = entry.get("senses", [])
                has_lexical_sense = not senses
                for sense in senses:
                    links = sense.get("form_of") or []
                    if not links and "form-of" not in sense.get("tags", []):
                        has_lexical_sense = True
                    for link in links:
                        lemma = link.get("word") if isinstance(link, dict) else None
                        if isinstance(lemma, str) and lemma.strip():
                            choices[part].add(lemma.strip().casefold())
                if has_lexical_sense:
                    choices[part].add(surface)
                known.update(range(start, end))
    # Some inflected forms lack a form-of entry for every part of speech.
    # Check candidate roots against the lemma's recorded or regular forms.
    for surface in set(tokens):
        if surface in _FUNCTION_WORDS:
            continue
        for root in _possible_roots(surface) - {surface}:
            for (raw_pos,) in connection.execute(
                "SELECT DISTINCT pos FROM entries WHERE word = ? AND lang_code = 'en' AND pos IN ('noun','verb','adj','adv')",
                (root,),
            ):
                part = next(p for p in PARTS if dictionary_pos(p) == raw_pos)
                if surface in _forms(root, part, connection):
                    choices[part].add(root)
    unknown = []
    for index, surface in enumerate(tokens):
        if index in known or surface in _FUNCTION_WORDS:
            continue
        unknown.append(surface)
        for part in PARTS:
            choices[part].update(_possible_roots(surface))
    return SourceCandidates(
        {part: tuple(sorted(values)) for part, values in choices.items()},
        tuple(unknown),
    )
