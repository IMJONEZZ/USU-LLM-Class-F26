"""Unit tests for the Gradio side-by-side demo using mocked Modal API clients."""

from dataclasses import dataclass

from src.api_client import SpeculativeApiError
from src.frontend import (
    DEMO_PAIR,
    PROMPT_CHOICES,
    build_demo,
    check_health,
    format_pair_comparison,
    format_stats_markdown,
    parse_k_choice,
    run_demo_presets,
    run_mode_comparison,
    run_side_by_side,
    run_single_preset,
    select_prompt_pair,
)
from src.schemas import (
    GenerateResponse,
    GenerationStats,
    HealthResponse,
    RouterDecisionInfo,
)


def _make_response(
    *,
    text: str,
    lang: str,
    mode: str,
    path: str,
    k: int | None,
    tokens: int,
    chars: int,
    latency: float,
) -> GenerateResponse:
    return GenerateResponse(
        text=text,
        stats=GenerationStats(
            prompt_tokens=20,
            generated_tokens=tokens,
            output_chars=chars,
            latency_seconds=latency,
            tokens_per_sec=round(tokens / latency, 2),
            chars_per_sec=round(chars / latency, 2),
            tokens_per_char=round(tokens / chars, 4),
            sampling_method="greedy",
            accept_length=2.46 if path == "speculative" else None,
        ),
        routing=RouterDecisionInfo(
            requested_mode=mode,  # type: ignore[arg-type]
            resolved_path=path,  # type: ignore[arg-type]
            k=k,
            detected_language=lang,
            arabic_script_ratio=0.95 if lang == "ur" else 0.0,
            reason=f"Routed {lang} to {path}",
        ),
        models={
            "target": "Qwen/Qwen2.5-3B-Instruct",
            "draft": "Qwen/Qwen2.5-0.5B-Instruct",
        },
    )


@dataclass
class FakeApiClient:
    """Fake client returning deterministic English and Urdu responses."""

    url: str
    fail: bool = False

    def health(self) -> HealthResponse:
        if self.fail:
            raise SpeculativeApiError("service unavailable")
        return HealthResponse(
            status="ok",
            gpu="NVIDIA L4 (24 GB)",
            dtype="bfloat16",
            target_model="Qwen/Qwen2.5-3B-Instruct",
            draft_model="Qwen/Qwen2.5-0.5B-Instruct",
            router_policy={},
        )

    def generate(self, prompt: str, *, mode: str = "auto", k=None, **_kwargs):
        if self.fail:
            raise SpeculativeApiError("timeout")
        is_ur = any("\u0600" <= c <= "\u06ff" for c in prompt)
        lang = "ur" if is_ur else "en"
        if mode == "baseline":
            path, chosen_k, lat = "baseline", None, 2.0
        elif mode == "speculative":
            path, chosen_k, lat = "speculative", k or 4, 1.5 if not is_ur else 2.2
        else:
            path = "baseline" if is_ur else "speculative"
            chosen_k = None if is_ur else (k or 4)
            lat = 2.0 if is_ur else 1.5
        return _make_response(
            text="جواب اردو میں ہے" if is_ur else "English answer text here.",
            lang=lang,
            mode=mode,
            path=path,
            k=chosen_k,
            tokens=100,
            chars=200 if is_ur else 500,
            latency=lat,
        )


def test_helper_functions():
    assert parse_k_choice("Auto") is None
    assert parse_k_choice("  ") is None
    assert parse_k_choice("4") == 4

    en, ur = select_prompt_pair(PROMPT_CHOICES[0])
    assert "sleep" in en.lower()
    assert "نیند" in ur

    assert "MODAL_API_URL" in check_health("")
    ok = check_health("https://demo.modal.run", client_factory=FakeApiClient)
    assert "NVIDIA L4" in ok
    bad = check_health(
        "https://demo.modal.run",
        client_factory=lambda u: FakeApiClient(u, fail=True),
    )
    assert "Health check failed" in bad


def test_side_by_side_and_mode_comparison():
    # Empty URL / prompt guards
    assert (
        "Set the Modal API URL"
        in run_side_by_side("", "hi", "سلام", "auto", "Auto", 64, False, 0.7, 0.9)[1]
    )
    assert (
        "must be non-empty"
        in run_side_by_side(
            "https://x", "  ", "سلام", "auto", "Auto", 64, False, 0.7, 0.9
        )[1]
    )
    assert (
        "Set the Modal API URL"
        in run_mode_comparison("", "hi", "Auto", 64, False, 0.7, 0.9)[1]
    )
    assert (
        "Enter a prompt"
        in run_mode_comparison("https://x", "  ", "Auto", 64, False, 0.7, 0.9)[1]
    )

    # Happy path side-by-side
    en_out, en_stats, ur_out, ur_stats, summary = run_side_by_side(
        "https://demo.modal.run",
        "Explain sleep.",
        "نیند کی اہمیت بتائیں۔",
        "auto",
        "Auto",
        64,
        False,
        0.7,
        0.9,
        client_factory=FakeApiClient,
    )
    assert "English answer" in en_out
    assert "speculative" in en_stats
    assert "اردو" in ur_out
    assert "baseline" in ur_stats
    assert "Tokenizer fertility" in summary

    # Happy path mode comparison
    b_out, b_stats, s_out, s_stats, a_out, a_stats = run_mode_comparison(
        "https://demo.modal.run",
        "Explain sleep.",
        "4",
        64,
        False,
        0.7,
        0.9,
        client_factory=FakeApiClient,
    )
    assert b_out and s_out and a_out
    assert "baseline" in b_stats
    assert "Speedup vs. baseline" in s_stats
    assert "Speedup vs. baseline" in a_stats

    # Failure paths
    fail_factory = lambda u: FakeApiClient(u, fail=True)
    assert (
        "Request failed"
        in run_side_by_side(
            "https://x",
            "a",
            "ب",
            "auto",
            "Auto",
            64,
            False,
            0.7,
            0.9,
            client_factory=fail_factory,
        )[1]
    )
    assert (
        "Request failed"
        in run_mode_comparison(
            "https://x", "a", "Auto", 64, False, 0.7, 0.9, client_factory=fail_factory
        )[1]
    )


def test_formatting_and_build_demo():
    en_r = _make_response(
        text="hello",
        lang="en",
        mode="auto",
        path="speculative",
        k=4,
        tokens=10,
        chars=50,
        latency=0.5,
    )
    ur_r = _make_response(
        text="سلام",
        lang="ur",
        mode="auto",
        path="baseline",
        k=None,
        tokens=10,
        chars=20,
        latency=0.5,
    )
    assert "Speedup vs. baseline" in format_stats_markdown(
        en_r, baseline_chars_per_sec=50.0
    )
    assert "2.50x" in format_pair_comparison(en_r, ur_r)

    demo = build_demo("https://demo.modal.run", client_factory=FakeApiClient)
    assert demo is not None
    # Invoke wired Gradio callback lambdas directly for 100% coverage without launching
    fns = [dep.fn for dep in demo.fns.values() if dep.fn is not None]
    assert len(fns) >= 8
    # Call health, preset, side-by-side, mode comparison, and 3-way demo preset handlers
    assert "NVIDIA L4" in fns[0]("https://demo.modal.run")
    assert len(fns[1](PROMPT_CHOICES[0])) == 2
    assert (
        len(
            fns[2](
                "https://demo.modal.run",
                "Hello",
                "سلام",
                "auto",
                "Auto",
                64,
                False,
                0.7,
                0.9,
            )
        )
        == 5
    )
    assert (
        len(fns[3]("https://demo.modal.run", "Hello", "Auto", 64, False, 0.7, 0.9)) == 6
    )
    assert (
        len(
            fns[4](
                "https://demo.modal.run",
                DEMO_PAIR.en,
                DEMO_PAIR.ur,
                DEMO_PAIR.ur,
                "Auto",
                64,
                False,
                0.7,
                0.9,
            )
        )
        == 6
    )
    assert (
        len(fns[5]("https://demo.modal.run", DEMO_PAIR.en, "Auto", 64, False, 0.7, 0.9))
        == 2
    )
    assert (
        len(fns[6]("https://demo.modal.run", DEMO_PAIR.ur, "Auto", 64, False, 0.7, 0.9))
        == 2
    )
    assert (
        len(fns[7]("https://demo.modal.run", DEMO_PAIR.ur, "Auto", 64, False, 0.7, 0.9))
        == 2
    )


def test_demo_preset_runners():
    fail_factory = lambda u: FakeApiClient(u, fail=True)

    # Single preset guards and errors
    assert (
        "Set the Modal API URL"
        in run_single_preset("", "hi", "auto", "Auto", 64, False, 0.7, 0.9)[1]
    )
    assert (
        "Enter a prompt"
        in run_single_preset("https://x", "  ", "auto", "Auto", 64, False, 0.7, 0.9)[1]
    )
    assert (
        "Request failed"
        in run_single_preset(
            "https://x",
            "hi",
            "auto",
            "Auto",
            64,
            False,
            0.7,
            0.9,
            client_factory=fail_factory,
        )[1]
    )

    # Single preset happy path
    out, stats = run_single_preset(
        "https://demo.modal.run",
        DEMO_PAIR.en,
        "auto",
        "Auto",
        64,
        False,
        0.7,
        0.9,
        client_factory=FakeApiClient,
    )
    assert "English answer" in out
    assert "speculative" in stats

    # 3-preset runner guards and errors
    assert (
        "Set the Modal API URL"
        in run_demo_presets("", "a", "ب", "ب", "Auto", 64, False, 0.7, 0.9)[1]
    )
    assert (
        "must be non-empty"
        in run_demo_presets("https://x", "a", "  ", "ب", "Auto", 64, False, 0.7, 0.9)[1]
    )
    assert (
        "Request failed"
        in run_demo_presets(
            "https://x",
            "a",
            "ب",
            "ب",
            "Auto",
            64,
            False,
            0.7,
            0.9,
            client_factory=fail_factory,
        )[1]
    )

    # 3-preset runner happy path
    en_o, en_s, ua_o, ua_s, uf_o, uf_s = run_demo_presets(
        "https://demo.modal.run",
        DEMO_PAIR.en,
        DEMO_PAIR.ur,
        DEMO_PAIR.ur,
        "Auto",
        64,
        False,
        0.7,
        0.9,
        client_factory=FakeApiClient,
    )
    assert "English answer" in en_o and "speculative" in en_s
    assert "اردو" in ua_o and "baseline" in ua_s
    assert "اردو" in uf_o and "Speedup vs. baseline" in uf_s
