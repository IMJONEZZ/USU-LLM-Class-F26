"""Retrieve exact glosses while preserving their dictionary provenance."""

import hashlib
import json
import sqlite3
from dataclasses import dataclass


def dictionary_pos(pos: str) -> str:
    """Map the semantic schema's POS names to Kaikki's database labels."""
    return {"adjective": "adj", "adverb": "adv"}.get(pos, pos)


def entry_fingerprint(entry: dict) -> str:
    canonical = json.dumps(
        entry, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SenseCandidate:
    entry_id: str
    sense_index: int
    lemma: str
    pos: str
    gloss: str
    sense_json: str


def get_sense_candidates(
    connection: sqlite3.Connection, lemma: str, pos: str
) -> list[SenseCandidate]:
    rows = connection.execute(
        "SELECT data FROM entries WHERE word = ? AND lang_code = 'en' AND pos = ?",
        (lemma, dictionary_pos(pos)),
    ).fetchall()
    candidates = []
    for (data,) in rows:
        entry = json.loads(data)
        # Canonical content hashes identify identical records identically; updates change IDs.
        entry_id = entry_fingerprint(entry)
        for index, sense in enumerate(entry.get("senses", [])):
            for gloss in sense.get("glosses", []):
                if isinstance(gloss, str) and gloss:
                    candidates.append(
                        SenseCandidate(
                            entry_id,
                            index,
                            lemma,
                            pos,
                            gloss,
                            json.dumps(sense, ensure_ascii=False, sort_keys=True),
                        )
                    )
    return sorted(set(candidates), key=lambda c: (c.gloss, c.entry_id, c.sense_index))
