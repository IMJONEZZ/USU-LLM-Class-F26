"""Occurrence-scoped sense selection without arbitrary ambiguity resolution."""

import json
from dataclasses import dataclass
from typing import Literal, Protocol

from .sense_candidates import SenseCandidate
from .structural_schema import LexicalOccurrence


class GlossSelector(Protocol):
    def select(
        self,
        sentence: str,
        occurrence: LexicalOccurrence,
        glosses: list[str],
        candidates: list[SenseCandidate],
    ) -> str | None: ...


@dataclass(frozen=True)
class SenseResolution:
    occurrence_id: str
    status: Literal[
        "resolved",
        "ambiguous",
        "missing_entry",
        "no_usable_gloss",
        "only_excluded_senses",
        "uncertain",
    ]
    gloss: str | None
    candidates: tuple[SenseCandidate, ...]


def allowed_candidates(candidates: list[SenseCandidate]) -> list[SenseCandidate]:
    return [
        candidate
        for candidate in candidates
        if not {"obsolete", "archaic"}.intersection(
            json.loads(candidate.sense_json).get("tags", [])
        )
    ]


def resolve_occurrence(
    sentence: str,
    occurrence: LexicalOccurrence,
    candidates: list[SenseCandidate],
    selector: GlossSelector,
    *,
    entry_exists: bool = False,
) -> SenseResolution:
    if any(c.lemma != occurrence.lemma or c.pos != occurrence.pos for c in candidates):
        raise ValueError("candidates do not match lexical occurrence")
    if not candidates:
        return SenseResolution(
            occurrence.occurrence_id,
            "no_usable_gloss" if entry_exists else "missing_entry",
            None,
            (),
        )
    candidates = allowed_candidates(candidates)
    if not candidates:
        return SenseResolution(
            occurrence.occurrence_id, "only_excluded_senses", None, ()
        )
    glosses = sorted({c.gloss for c in candidates})
    selected = selector.select(sentence, occurrence, glosses, candidates)
    if selected is None:
        return SenseResolution(
            occurrence.occurrence_id, "uncertain", None, tuple(candidates)
        )
    if selected not in glosses:
        raise ValueError("selected gloss is not an exact dictionary candidate")
    matching = tuple(c for c in candidates if c.gloss == selected)
    # Kaikki senses may inherit broader glosses from parent senses. Prefer the
    # sense whose own final gloss was selected, without breaking real ties.
    terminal = tuple(
        c
        for c in matching
        if (sense_glosses := json.loads(c.sense_json).get("glosses", []))
        and sense_glosses[-1] == selected
    )
    if terminal:
        matching = terminal
    identities = {(c.entry_id, c.sense_index) for c in matching}
    if len(identities) > 1 and not terminal:
        # A parent gloss can be inherited by several distinct child senses.
        # Ask the same model to choose among their terminal glosses, keeping
        # every offered candidate tied to one of the selected parent's senses.
        children = tuple(
            c
            for c in candidates
            if (c.entry_id, c.sense_index) in identities
            and (sense_glosses := json.loads(c.sense_json).get("glosses", []))
            and sense_glosses[-1] == c.gloss
            and c.gloss != selected
            and selected in sense_glosses[:-1]
        )
        if {(c.entry_id, c.sense_index) for c in children} == identities:
            child_glosses = sorted({c.gloss for c in children})
            choice = selector.select(
                sentence, occurrence, child_glosses, list(children)
            )
            if choice is None:
                return SenseResolution(
                    occurrence.occurrence_id, "uncertain", None, children
                )
            if choice not in child_glosses:
                raise ValueError("selected gloss is not an exact dictionary candidate")
            selected = choice
            matching = tuple(c for c in children if c.gloss == selected)
            identities = {(c.entry_id, c.sense_index) for c in matching}
    return SenseResolution(
        occurrence.occurrence_id,
        "resolved" if len(identities) == 1 else "ambiguous",
        selected,
        matching,
    )
