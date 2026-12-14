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


# Calibrated directly from the P5 SGLang EAGLE-3 A100-40GB benchmark
# (Qwen/Qwen3-8B + AngelSlim/Qwen3-8B_eagle3, enable_thinking=False, bf16, tree 5:4:8).
# English achieves 1.60x speedup (accept_len=2.46, 98.1% t2d vocab coverage), whereas
# Urdu slows down to 0.70x (accept_len=1.06) because only 18.5% of Urdu output tokens
# appear in EAGLE-3's 32,000-token t2d draft vocabulary.
DEFAULT_ROUTER_POLICY = RouterPolicy(
    urdu_script_threshold=0.25,
    default_speculative_k=5,
    rules={
        "en": LanguageRouteRule(
            use_speculative=True,
            k=5,
            measured_speedup=1.603,
            measured_acceptance_rate=0.9808,
            rationale=(
                "SGLang EAGLE-3 (steps=5, topk=4, draft=8) on A100-40GB: 1.60x "
                "speedup (120.4 vs 75.2 tok/s; 646.6 vs 404.2 chars/s), "
                "accept_len=2.46, 98.1% t2d draft-vocab coverage."
            ),
        ),
        "ur": LanguageRouteRule(
            use_speculative=False,
            k=None,
            measured_speedup=0.699,
            measured_acceptance_rate=0.1853,
            rationale=(
                "SGLang EAGLE-3 slows Urdu down (0.70x speedup, accept_len=1.06) "
                "because only 18.5% of Urdu output tokens appear in the 32k t2d "
                "draft vocab; vanilla SGLang avoids this 30% slowdown (108.9 vs 75.5 chars/s)."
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
