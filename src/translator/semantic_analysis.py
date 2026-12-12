"""Two-stage English analysis with occurrence-scoped dictionary grounding."""

import json
import sqlite3
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from pydantic import ValidationError

from .sense_candidates import SenseCandidate, dictionary_pos, get_sense_candidates
from .sense_resolution import SenseResolution, allowed_candidates, resolve_occurrence
from .source_candidates import source_candidates
from .source_grounding import SourceCoverageError, check_source_coverage
from .structural_constraints import (
    assign_occurrence_ids,
    generation_schema,
    require_single_adverb,
)
from .structural_schema import LexicalOccurrence, StructuralSentence
from .timing import PhaseTimes


class AnalysisError(Exception):
    """Input or backend failed to produce a valid analysis."""


UNCERTAIN_GLOSS = "__uncertain__"


class ConstrainedDecoder(Protocol):
    def generate(self, prompt: str, schema: dict[str, Any]) -> str:
        """Generate JSON under the supplied schema, or raise on failure."""
        ...


@dataclass(frozen=True)
class AnalysisResult:
    structure: StructuralSentence
    senses: tuple[SenseResolution, ...]


def selected_sense_metadata(senses: tuple[SenseResolution, ...]) -> list[dict]:
    """Expose dictionary usage labels without treating them as confidence scores."""
    output = []
    for sense in senses:
        if sense.gloss is None:
            continue
        tags, topics = set(), set()
        for candidate in sense.candidates:
            data = json.loads(candidate.sense_json)
            tags.update(
                value for value in data.get("tags", []) if isinstance(value, str)
            )
            topics.update(
                value for value in data.get("topics", []) if isinstance(value, str)
            )
        if tags or topics:
            output.append(
                {
                    "occurrence_id": sense.occurrence_id,
                    "tags": sorted(tags),
                    "topics": sorted(topics),
                }
            )
    return output


def structural_prompt(sentence: str) -> str:
    return (
        "Analyze the English sentence using the requested JSON schema. "
        "Use English lemmas for each content word. "
        "For past aspect choose completed for a completed event, habitual_or_ongoing for "
        "a habitual or ongoing past, or unknown when context does not decide. "
        "For noun phrases identify whether the referent is a person, nonperson, "
        "or unknown from context. "
        "Use not_applicable for non-past sentences. Return JSON only.\nSentence: "
        + json.dumps(sentence, ensure_ascii=False)
        + "\nJSON:"
    )


def gloss_prompt(
    sentence: str, occurrence: LexicalOccurrence, candidates: list[SenseCandidate]
) -> str:
    return (
        "Select the dictionary gloss that best matches the target in context. "
        "Consider the usage tags and return the exact gloss as JSON. "
        "Use __uncertain__ if the context does not distinguish the meanings.\n"
        + json.dumps(
            {
                "sentence": sentence,
                "target": occurrence.model_dump(),
                "candidates": [
                    {
                        "gloss": candidate.gloss,
                        "usage_tags": json.loads(candidate.sense_json).get("tags", []),
                    }
                    for candidate in candidates
                ],
            },
            ensure_ascii=False,
        )
    )


def partition_gloss_candidates(
    sentence: str,
    occurrence: LexicalOccurrence,
    candidates: list[SenseCandidate],
    tokenizer,
    context_limit: int,
) -> list[list[SenseCandidate]]:
    """Keep equal glosses together and fit each prompt plus an answer in context."""
    groups: dict[str, list[SenseCandidate]] = {}
    for candidate in candidates:
        groups.setdefault(candidate.gloss, []).append(candidate)
    if not groups:
        raise AnalysisError("No gloss candidates to partition")
    answer_tokens = max(
        len(
            tokenizer.encode(
                json.dumps({"gloss": gloss}, ensure_ascii=True, separators=(",", ":")),
                add_special_tokens=False,
            )
        )
        for gloss in groups
    )
    prompt_limit = context_limit - answer_tokens - 16
    if prompt_limit <= 0:
        raise AnalysisError("A dictionary gloss is too long for the model context")

    def fits(chunk):
        return (
            len(
                tokenizer.encode(
                    gloss_prompt(sentence, occurrence, chunk), add_special_tokens=False
                )
            )
            <= prompt_limit
        )

    if fits(candidates):
        return [list(candidates)]
    chunks = []
    current = []
    for group in groups.values():
        if fits(current + group):
            current.extend(group)
            continue
        if current:
            chunks.append(current)
        if not fits(group):
            raise AnalysisError(
                "A dictionary gloss group is too long for the model context"
            )
        current = list(group)
    if current:
        chunks.append(current)
    return chunks


class _Selector:
    def __init__(self, decoder: ConstrainedDecoder):
        self.decoder = decoder

    def select(
        self,
        sentence: str,
        occurrence: LexicalOccurrence,
        glosses: list[str],
        candidates: list[SenseCandidate],
    ) -> str | None:
        remaining = candidates
        tokenizer = getattr(self.decoder, "tokenizer", None)
        config = getattr(getattr(self.decoder, "model", None), "config", None)
        context_limit = getattr(config, "max_position_embeddings", None)
        if tokenizer is not None and isinstance(context_limit, int):
            while True:
                chunks = partition_gloss_candidates(
                    sentence, occurrence, remaining, tokenizer, context_limit
                )
                if len(chunks) == 1:
                    remaining = chunks[0]
                    break
                winners = []
                for chunk in chunks:
                    winner = self._select_chunk(sentence, occurrence, chunk)
                    if winner is None:
                        return None
                    winners.append(winner)
                if len(set(winners)) >= len(
                    {candidate.gloss for candidate in remaining}
                ):
                    raise AnalysisError(
                        "Cannot reduce dictionary candidates within the model context"
                    )
                remaining = [
                    candidate for candidate in remaining if candidate.gloss in winners
                ]
        selected = self._select_chunk(sentence, occurrence, remaining)
        if selected is None:
            return None
        if selected not in glosses:
            raise AnalysisError(
                "gloss selection is outside the occurrence candidate set"
            )
        return selected

    def _select_chunk(
        self,
        sentence: str,
        occurrence: LexicalOccurrence,
        candidates: list[SenseCandidate],
    ) -> str | None:
        glosses = sorted({candidate.gloss for candidate in candidates})
        if UNCERTAIN_GLOSS in glosses:
            raise AnalysisError(
                "Dictionary gloss conflicts with the reserved uncertainty marker"
            )
        schema = {
            "type": "object",
            "properties": {
                "gloss": {"type": "string", "enum": [*glosses, UNCERTAIN_GLOSS]}
            },
            "required": ["gloss"],
            "additionalProperties": False,
        }
        prompt = gloss_prompt(sentence, occurrence, candidates)
        try:
            value = json.loads(self.decoder.generate(prompt, schema))
        except (ValueError, TypeError) as exc:
            raise AnalysisError("invalid gloss-selection JSON") from exc
        if (
            not isinstance(value, dict)
            or set(value) != {"gloss"}
            or value["gloss"] not in [*glosses, UNCERTAIN_GLOSS]
        ):
            raise AnalysisError(
                "gloss selection is outside the occurrence candidate set"
            )
        return None if value["gloss"] == UNCERTAIN_GLOSS else value["gloss"]


class SemanticAnalyzer:
    def __init__(
        self,
        connection: sqlite3.Connection,
        decoder: ConstrainedDecoder,
        gloss_decoder: ConstrainedDecoder | None = None,
        timings: PhaseTimes | None = None,
    ):
        self.connection = connection
        self.timings = timings
        self.decoder = decoder
        self.gloss_decoder = gloss_decoder if gloss_decoder is not None else decoder

    def analyze(self, sentence: str) -> AnalysisResult:
        try:
            prompt = structural_prompt(sentence)
            lexical = source_candidates(sentence, self.connection)
            if not lexical.by_pos["verb"]:
                raise AnalysisError(
                    "No source word has a supported verb analysis; the sentence may be unsupported."
                )
            schema = generation_schema(sentence, lexical.by_pos)
            with (
                self.timings.measure("Structural analysis")
                if self.timings
                else nullcontext()
            ):
                for attempt in range(2):
                    raw = self.decoder.generate(prompt, schema)
                    data = json.loads(raw)
                    if not isinstance(data, dict):
                        raise TypeError("structural output must be an object")
                    data["text"] = sentence
                    assign_occurrence_ids(data)
                    structure = StructuralSentence.model_validate(data)
                    try:
                        check_source_coverage(structure, self.connection)
                    except SourceCoverageError as exc:
                        if self.timings:
                            self.timings.publish(
                                "Structural analysis",
                                {
                                    "structure": structure.model_dump(mode="json"),
                                    "coverage": "failed",
                                    "error": str(exc),
                                    "attempt": attempt + 1,
                                },
                            )
                        if attempt:
                            raise
                        if (
                            len(exc.unrepresented) == 1
                            and not structure.predicate.adverbs
                        ):
                            missing = source_candidates(
                                exc.unrepresented[0], self.connection
                            ).by_pos
                            adverbs = missing["adverb"]
                            if len(adverbs) == 1 and not any(
                                missing[pos] for pos in ("noun", "verb", "adjective")
                            ):
                                schema = require_single_adverb(schema, adverbs[0])
                        prompt = (
                            "The previous structural analysis did not cover the input: "
                            + str(exc)
                            + " Correct the analysis. Account for every source word and "
                            "do not add words.\n" + structural_prompt(sentence)
                        )
                    else:
                        if self.timings:
                            self.timings.publish(
                                "Structural analysis",
                                {
                                    "structure": structure.model_dump(mode="json"),
                                    "coverage": "passed",
                                    "attempt": attempt + 1,
                                },
                            )
                        break
        except (ValidationError, ValueError, TypeError) as exc:
            if isinstance(exc, SourceCoverageError):
                raise
            raise AnalysisError("invalid structural analysis") from exc
        selector = _Selector(self.gloss_decoder)
        results = []
        candidate_sets = []
        with (
            self.timings.measure("Meaning disambiguation")
            if self.timings
            else nullcontext()
        ):
            for word in structure.occurrences():
                with (
                    self.timings.measure("Dictionary sense retrieval")
                    if self.timings
                    else nullcontext()
                ):
                    candidates = get_sense_candidates(
                        self.connection, word.lemma, word.pos
                    )
                    exists = (
                        self.connection.execute(
                            "SELECT 1 FROM entries WHERE word = ? AND lang_code = 'en' AND pos = ? LIMIT 1",
                            (word.lemma, dictionary_pos(word.pos)),
                        ).fetchone()
                        is not None
                    )
                    candidate_sets.append(
                        {
                            "occurrence": word.model_dump(mode="json"),
                            "candidates": [
                                {
                                    "gloss": candidate.gloss,
                                    "usage_tags": json.loads(candidate.sense_json).get(
                                        "tags", []
                                    ),
                                }
                                for candidate in allowed_candidates(candidates)
                            ],
                        }
                    )
                    if self.timings:
                        self.timings.publish(
                            "Meaning disambiguation",
                            {
                                "senses": [asdict(result) for result in results],
                                "candidate_sets": candidate_sets,
                                "completed": len(results),
                                "total": len(structure.occurrences()),
                            },
                        )
                with (
                    self.timings.measure("Sense selection")
                    if self.timings
                    else nullcontext()
                ):
                    results.append(
                        resolve_occurrence(
                            sentence, word, candidates, selector, entry_exists=exists
                        )
                    )
                    if self.timings:
                        self.timings.publish(
                            "Meaning disambiguation",
                            {
                                "senses": [asdict(result) for result in results],
                                "candidate_sets": candidate_sets,
                                "completed": len(results),
                                "total": len(structure.occurrences()),
                            },
                        )
        return AnalysisResult(structure, tuple(results))


class FixtureDecoder:
    """Replay supplied JSON; post-validation is still required. Not a model decoder."""

    def __init__(self, outputs: list[str]):
        self.outputs = iter(outputs)

    def generate(self, prompt: str, schema: dict[str, Any]) -> str:
        try:
            return next(self.outputs)
        except StopIteration as exc:
            raise AnalysisError("fixture decoder ran out of outputs") from exc
