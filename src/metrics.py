"""Pure metrics and exact greedy speculative-decoding replay utilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class AcceptanceStats:
    """Exact greedy speculative decoding verification statistics for a fixed ``k``."""

    k: int
    total_target_tokens: int
    verification_steps: int
    total_drafted: int
    total_accepted: int
    acceptance_rate: float
    mean_accepted_per_step: float
    mean_tokens_per_step: float
    position_match_rate: float


@dataclass(frozen=True)
class GenerationMetrics:
    """User-facing and token-level throughput metrics for a single generation."""

    generated_tokens: int
    output_chars: int
    elapsed_seconds: float
    tokens_per_char: float
    tokens_per_sec: float
    chars_per_sec: float


def is_arabic_script_char(ch: str) -> bool:
    """Return True if ``ch`` belongs to the Arabic/Urdu Unicode script blocks."""
    code = ord(ch)
    return (
        0x0600 <= code <= 0x06FF
        or 0x0750 <= code <= 0x077F
        or 0x08A0 <= code <= 0x08FF
        or 0xFB50 <= code <= 0xFDFF
        or 0xFE70 <= code <= 0xFEFF
    )


def arabic_script_ratio(text: str) -> float:
    """Fraction of alphabetic characters in ``text`` that use Arabic/Urdu script."""
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if not alpha_chars:
        return 0.0
    arabic_count = sum(1 for ch in alpha_chars if is_arabic_script_char(ch))
    return arabic_count / len(alpha_chars)


def detect_script_language(text: str, *, urdu_threshold: float = 0.25) -> str:
    """Classify input text as ``'ur'`` or ``'en'`` using Arabic-script character ratio."""
    ratio = arabic_script_ratio(text)
    if ratio >= urdu_threshold:
        return "ur"
    return "en"


def compute_generation_metrics(
    text: str,
    generated_tokens: int,
    elapsed_seconds: float,
) -> GenerationMetrics:
    """Compute token fertility and throughput metrics from a single generation."""
    if generated_tokens < 0:
        raise ValueError("generated_tokens must be non-negative")
    if elapsed_seconds <= 0:
        raise ValueError("elapsed_seconds must be positive")

    output_chars = len(text)
    tokens_per_char = generated_tokens / output_chars if output_chars > 0 else 0.0
    tokens_per_sec = generated_tokens / elapsed_seconds
    chars_per_sec = output_chars / elapsed_seconds
    return GenerationMetrics(
        generated_tokens=generated_tokens,
        output_chars=output_chars,
        elapsed_seconds=elapsed_seconds,
        tokens_per_char=tokens_per_char,
        tokens_per_sec=tokens_per_sec,
        chars_per_sec=chars_per_sec,
    )


def replay_greedy_speculation(
    target_tokens: Sequence[int],
    draft_argmax_tokens: Sequence[int],
    k: int,
) -> AcceptanceStats:
    """Replay greedy speculative decoding over target output tokens for fixed draft length ``k``.

    ``draft_argmax_tokens[i]`` must be the draft model's greedy next-token prediction
    conditioned on ``prompt + target_tokens[:i]`` (computed via a single teacher-forced
    forward pass of the draft model).

    Under deterministic greedy decoding, while draft tokens match ``target_tokens``
    the draft context equals the true target prefix; on the first mismatch at offset ``m < k``
    all subsequent draft tokens are discarded and the target emits ``target_tokens[pos + m]``.
    When all ``k`` drafted tokens match, the target additionally emits 1 bonus token
    (advancing ``pos`` by ``k + 1`` when another token remains).
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if len(target_tokens) != len(draft_argmax_tokens):
        raise ValueError("target_tokens and draft_argmax_tokens must have equal length")

    total_tokens = len(target_tokens)
    if total_tokens == 0:
        return AcceptanceStats(
            k=k,
            total_target_tokens=0,
            verification_steps=0,
            total_drafted=0,
            total_accepted=0,
            acceptance_rate=0.0,
            mean_accepted_per_step=0.0,
            mean_tokens_per_step=0.0,
            position_match_rate=0.0,
        )

    pos = 0
    verification_steps = 0
    total_drafted = 0
    total_accepted = 0

    while pos < total_tokens:
        verification_steps += 1
        drafted = min(k, total_tokens - pos)
        total_drafted += drafted

        accepted = 0
        while accepted < drafted and (
            draft_argmax_tokens[pos + accepted] == target_tokens[pos + accepted]
        ):
            accepted += 1

        total_accepted += accepted
        # Advance past accepted draft tokens plus 1 target correction/bonus token.
        pos = min(total_tokens, pos + accepted + 1)

    position_matches = sum(
        1
        for tgt, drf in zip(target_tokens, draft_argmax_tokens, strict=True)
        if tgt == drf
    )

    return AcceptanceStats(
        k=k,
        total_target_tokens=total_tokens,
        verification_steps=verification_steps,
        total_drafted=total_drafted,
        total_accepted=total_accepted,
        acceptance_rate=total_accepted / total_drafted,
        mean_accepted_per_step=total_accepted / verification_steps,
        mean_tokens_per_step=total_tokens / verification_steps,
        position_match_rate=position_matches / total_tokens,
    )
