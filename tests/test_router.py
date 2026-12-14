"""Tests for the language-aware speculative decoding router and schemas."""

from src.router import (
    DEFAULT_ROUTER_POLICY,
    LanguageAwareRouter,
    LanguageRouteRule,
    RouterPolicy,
)
from src.schemas import GenerateRequest


def test_router_modes_and_policy_serialization():
    router = LanguageAwareRouter(DEFAULT_ROUTER_POLICY)
    policy_dict = DEFAULT_ROUTER_POLICY.to_dict()
    assert policy_dict["urdu_script_threshold"] == 0.25
    assert policy_dict["default_speculative_k"] == 5
    assert "en" in policy_dict["rules"]
    assert "ur" in policy_dict["rules"]

    # Under the P5 SGLang EAGLE-3 policy: auto enables EAGLE-3 for EN, disables for UR.
    en_auto = router.decide("Explain how solar panels work.", mode="auto")
    assert en_auto.detected_language == "en"
    assert en_auto.resolved_path == "speculative"
    assert en_auto.k == 5

    en_auto_override = router.decide("Explain how solar panels work.", mode="auto", k=3)
    assert en_auto_override.resolved_path == "speculative"
    assert en_auto_override.k == 3

    ur_auto = router.decide("سولر پینل کیسے کام کرتے ہیں؟", mode="auto")
    assert ur_auto.detected_language == "ur"
    assert ur_auto.resolved_path == "baseline"
    assert ur_auto.k is None

    # Explicit baseline overrides auto
    en_base = router.decide("Explain solar panels.", mode="baseline")
    assert en_base.resolved_path == "baseline"
    assert en_base.k is None

    # Explicit speculative uses rule k, default k, or caller override
    en_spec = router.decide("Explain solar panels.", mode="speculative")
    assert en_spec.resolved_path == "speculative"
    assert en_spec.k == 5

    ur_spec = router.decide("سولر پینل کیسے کام کرتے ہیں؟", mode="speculative")
    assert ur_spec.resolved_path == "speculative"
    assert ur_spec.k == DEFAULT_ROUTER_POLICY.default_speculative_k

    ur_spec_k2 = router.decide("سولر پینل کیسے کام کرتے ہیں؟", mode="speculative", k=2)
    assert ur_spec_k2.k == 2


def test_router_custom_enabled_and_missing_rule_fallback():
    custom_policy = RouterPolicy(
        urdu_script_threshold=0.25,
        default_speculative_k=2,
        rules={
            "en": LanguageRouteRule(
                use_speculative=True,
                k=4,
                measured_speedup=1.35,
                measured_acceptance_rate=0.72,
                rationale="Low-overhead backend accelerates English.",
            ),
            "ur": LanguageRouteRule(
                use_speculative=True,
                k=None,
                measured_speedup=1.1,
                measured_acceptance_rate=0.5,
                rationale="Enabled with default k",
            ),
        },
    )
    router = LanguageAwareRouter(custom_policy)
    en_dec = router.decide("Hello world", mode="auto")
    assert en_dec.resolved_path == "speculative"
    assert en_dec.k == 4

    en_override = router.decide("Hello world", mode="auto", k=3)
    assert en_override.k == 3

    en_forced = router.decide("Hello world", mode="speculative")
    assert en_forced.k == 4

    ur_dec = router.decide("سلام دنیا", mode="auto")
    assert ur_dec.resolved_path == "speculative"
    assert ur_dec.k == 2

    empty_router = LanguageAwareRouter(
        RouterPolicy(urdu_script_threshold=0.25, default_speculative_k=2, rules={})
    )
    fallback = empty_router.decide("Hello world", mode="auto")
    assert fallback.resolved_path == "baseline"
    assert "No speculative rule configured" in fallback.reason


def test_generate_request_defaults():
    req = GenerateRequest(prompt="  Hello  ")
    assert req.prompt == "Hello"
    assert req.mode == "auto"
    assert req.do_sample is False
    assert req.k is None
