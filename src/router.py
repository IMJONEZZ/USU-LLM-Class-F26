"""Language-aware speculative decoding router calibrated from P1 benchmark results."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.metrics import arabic_script_ratio, detect_script_language
from src.schemas import DecodingMode, RouterDecisionInfo


@dataclass(frozen=True)
class LanguageRouteRule:
    """Routing decision for a detected language in ``auto`` mode."""

    use_speculative: bool
    k: int | None
    measured_speedup: float
    measured_acceptance_rate: float | None
    rationale: str


@dataclass(frozen=True)
class RouterPolicy:
    """Full routing policy across supported languages."""

    urdu_script_threshold: float
    default_speculative_k: int
    rules: dict[str, LanguageRouteRule]

    def to_dict(self) -> dict[str, Any]:
        """Serialize policy for /health inspection and documentation."""
        return {
            "urdu_script_threshold": self.urdu_script_threshold,
            "default_speculative_k": self.default_speculative_k,
            "rules": {
                lang: {
                    "use_speculative": rule.use_speculative,
                    "k": rule.k,
                    "measured_speedup": rule.measured_speedup,
                    "measured_acceptance_rate": rule.measured_acceptance_rate,
                    "rationale": rule.rationale,
                }
                for lang, rule in self.rules.items()
            },
        }


# Calibrated directly from the 12-pair P1 Modal L4 benchmark
# (Qwen/Qwen3-0.6B -> Qwen/Qwen3-8B, enable_thinking=False, bf16, eager HF).
# Neither language cleared 1.0x median speedup in eager HF assisted generation, so
# auto mode honestly disables speculation for both languages while preserving
# k=1 as the least-overhead default when callers explicitly force mode="speculative".
DEFAULT_ROUTER_POLICY = RouterPolicy(
    urdu_script_threshold=0.25,
    default_speculative_k=1,
    rules={
        "en": LanguageRouteRule(
            use_speculative=False,
            k=None,
            measured_speedup=0.941,
            measured_acceptance_rate=0.6668,
            rationale=(
                "P1 L4 benchmark (n=12): best median speedup was 0.941x at k=1 "
                "(66.7% acceptance, 2/12 prompts > 1.0x); eager HF draft overhead "
                "exceeds gains, so target-only baseline is faster."
            ),
        ),
        "ur": LanguageRouteRule(
            use_speculative=False,
            k=None,
            measured_speedup=0.9237,
            measured_acceptance_rate=0.6037,
            rationale=(
                "P1 L4 benchmark (n=12): best median speedup was 0.924x at k=1 "
                "(60.4% acceptance, 0/12 prompts > 1.0x) atop a 3.71x tokens/char "
                "fertility tax; baseline avoids 7.6%-34.2% extra slowdown."
            ),
        ),
    },
)


class LanguageAwareRouter:
    """Selects baseline vs. speculative decoding (and draft length ``k``) per prompt."""

    def __init__(self, policy: RouterPolicy = DEFAULT_ROUTER_POLICY) -> None:
        self.policy = policy

    def decide(
        self,
        prompt: str,
        *,
        mode: DecodingMode = "auto",
        k: int | None = None,
    ) -> RouterDecisionInfo:
        """Determine decoding path, draft length ``k``, and human-readable rationale."""
        ratio = round(arabic_script_ratio(prompt), 4)
        lang = detect_script_language(
            prompt, urdu_threshold=self.policy.urdu_script_threshold
        )

        if mode == "baseline":
            return RouterDecisionInfo(
                requested_mode=mode,
                resolved_path="baseline",
                k=None,
                detected_language=lang,
                arabic_script_ratio=ratio,
                reason="Explicitly requested target-only baseline decoding.",
            )

        rule = self.policy.rules.get(lang)
        if mode == "speculative":
            chosen_k = (
                k
                if k is not None
                else (
                    rule.k
                    if rule is not None and rule.k is not None
                    else self.policy.default_speculative_k
                )
            )
            return RouterDecisionInfo(
                requested_mode=mode,
                resolved_path="speculative",
                k=chosen_k,
                detected_language=lang,
                arabic_script_ratio=ratio,
                reason=(
                    f"Explicitly requested speculative decoding with fixed k={chosen_k} "
                    f"(detected {lang}, Arabic-script ratio={ratio:.2f})."
                ),
            )

        # mode == "auto"
        if rule is not None and rule.use_speculative:
            chosen_k = (
                k
                if k is not None
                else (
                    rule.k if rule.k is not None else self.policy.default_speculative_k
                )
            )
            return RouterDecisionInfo(
                requested_mode=mode,
                resolved_path="speculative",
                k=chosen_k,
                detected_language=lang,
                arabic_script_ratio=ratio,
                reason=(
                    f"Auto-routed {lang} prompt (Arabic-script ratio={ratio:.2f}) to "
                    f"speculative decoding (k={chosen_k}): {rule.rationale}"
                ),
            )

        rationale = (
            rule.rationale
            if rule is not None
            else "No speculative rule configured; falling back to target-only baseline."
        )
        return RouterDecisionInfo(
            requested_mode=mode,
            resolved_path="baseline",
            k=None,
            detected_language=lang,
            arabic_script_ratio=ratio,
            reason=(
                f"Auto-routed {lang} prompt (Arabic-script ratio={ratio:.2f}) to "
                f"baseline decoding: {rationale}"
            ),
        )
