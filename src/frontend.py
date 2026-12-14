"""Gradio side-by-side demo calling the deployed Modal speculative-decoding API.

Reuses the clean theme, stats formatting, and environment conventions from Assignment 11,
adapted to compare English vs. Urdu and Baseline vs. Speculative vs. Auto routing live.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import gradio as gr

from src.api_client import SpeculativeApiClient, SpeculativeApiError
from src.prompts import BENCHMARK_PROMPTS, PromptPair
from src.schemas import DecodingMode, GenerateResponse, HealthResponse

DEFAULT_SERVER_NAME = "0.0.0.0"
DEFAULT_SERVER_PORT = 7860
DEFAULT_API_URL = (
    "https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1."
    "us-east.modal.run"
)

PROMPT_LOOKUP: dict[str, PromptPair] = {
    f"{pair.pair_id} ({pair.category})": pair for pair in BENCHMARK_PROMPTS
}
PROMPT_CHOICES = list(PROMPT_LOOKUP.keys())
DEMO_PAIR: PromptPair = BENCHMARK_PROMPTS[1]  # p02_solar (matched EN/UR)

CSS = """
#app { max-width: 1280px; margin: 0 auto; }
.urdu-output textarea, .urdu-box { direction: rtl; text-align: right; font-size: 1.05rem; line-height: 1.8; }
.stats-card { border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 12px 14px; }
"""


def format_health_banner(health: HealthResponse) -> str:
    """Format live Modal service status for the header."""
    return (
        f"**Modal API Connected** · GPU: `{health.gpu}` · Precision: `{health.dtype}`  \n"
        f"Target: `{health.target_model}` · Draft: `{health.draft_model}`"
    )


def format_stats_markdown(
    response: GenerateResponse,
    *,
    baseline_chars_per_sec: float | None = None,
) -> str:
    """Render generation speed metrics and router decision as concise Markdown."""
    s = response.stats
    r = response.routing
    path_label = (
        f"speculative (k={r.k})" if r.resolved_path == "speculative" else "baseline"
    )
    speedup_line = ""
    if baseline_chars_per_sec is not None and baseline_chars_per_sec > 0:
        ratio = s.chars_per_sec / baseline_chars_per_sec
        speedup_line = f" · **Speedup vs. baseline:** `{ratio:.2f}x`"

    accept_part = (
        f" · `accept_len={s.accept_length:.2f}`" if s.accept_length is not None else ""
    )

    return (
        f"**Router:** `{r.requested_mode}` → **`{path_label}`** "
        f"(lang=`{r.detected_language}`, Arabic-script=`{r.arabic_script_ratio:.0%}`)  \n"
        f"*{r.reason}*  \n"
        f"**Speed:** `{s.tokens_per_sec:.1f} tok/s` · **`{s.chars_per_sec:.1f} chars/s`**"
        f"{speedup_line}{accept_part}  \n"
        f"**Output:** `{s.generated_tokens} tokens` · `{s.output_chars} chars` · "
        f"`{s.tokens_per_char:.3f} tok/char` · `{s.latency_seconds:.2f} s` · "
        f"sampling=`{s.sampling_method}`"
    )


def format_pair_comparison(en_resp: GenerateResponse, ur_resp: GenerateResponse) -> str:
    """Summarize the English vs. Urdu user-facing throughput and fertility gap."""
    en_s, ur_s = en_resp.stats, ur_resp.stats
    fertility_ratio = (
        ur_s.tokens_per_char / en_s.tokens_per_char if en_s.tokens_per_char > 0 else 0.0
    )
    chars_ratio = (
        en_s.chars_per_sec / ur_s.chars_per_sec if ur_s.chars_per_sec > 0 else 0.0
    )
    return (
        "### Live English vs. Urdu Gap\n"
        f"- **Tokenizer fertility:** Urdu used `{ur_s.tokens_per_char:.3f} tok/char` vs. "
        f"English `{en_s.tokens_per_char:.3f} tok/char` (**{fertility_ratio:.2f}x** tokens per character)\n"
        f"- **User-facing speed:** English delivered **`{en_s.chars_per_sec:.1f} chars/s`** vs. "
        f"Urdu **`{ur_s.chars_per_sec:.1f} chars/s`** (**{chars_ratio:.2f}x** faster in English)\n"
        f"- **Router paths:** EN → `{en_resp.routing.resolved_path}` "
        f"(k={en_resp.routing.k}), UR → `{ur_resp.routing.resolved_path}` "
        f"(k={ur_resp.routing.k})"
    )


def parse_k_choice(k_choice: str) -> int | None:
    """Convert UI dropdown value ('Auto', '2', '4', '8') to optional int."""
    cleaned = k_choice.strip().lower()
    if not cleaned or cleaned == "auto":
        return None
    return int(cleaned)


def select_prompt_pair(choice: str) -> tuple[str, str]:
    """Return ``(en_prompt, ur_prompt)`` for the selected preset label."""
    pair = PROMPT_LOOKUP.get(choice, BENCHMARK_PROMPTS[0])
    return pair.en, pair.ur


def check_health(
    api_url: str,
    *,
    client_factory: Callable[[str], SpeculativeApiClient] = SpeculativeApiClient,
) -> str:
    """Query ``GET /health`` and return a human-readable status string."""
    cleaned = api_url.strip()
    if not cleaned:
        return "⚠️ Enter your deployed Modal API URL (`MODAL_API_URL`) above."
    try:
        health = client_factory(cleaned).health()
        return format_health_banner(health)
    except (SpeculativeApiError, ValueError) as exc:
        return f"⚠️ Health check failed: {exc}"


def run_side_by_side(
    api_url: str,
    en_prompt: str,
    ur_prompt: str,
    mode: DecodingMode,
    k_choice: str,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    *,
    client_factory: Callable[[str], SpeculativeApiClient] = SpeculativeApiClient,
) -> tuple[str, str, str, str, str]:
    """Run matched English and Urdu prompts against the Modal API and compare results."""
    if not api_url.strip():
        msg = "⚠️ Set the Modal API URL first."
        return "", msg, "", msg, msg
    if not en_prompt.strip() or not ur_prompt.strip():
        msg = "⚠️ Both English and Urdu prompts must be non-empty."
        return "", msg, "", msg, msg

    k_val = parse_k_choice(k_choice)
    try:
        client = client_factory(api_url)
        en_resp = client.generate(
            en_prompt,
            mode=mode,
            k=k_val,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
        )
        ur_resp = client.generate(
            ur_prompt,
            mode=mode,
            k=k_val,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
        )
    except (SpeculativeApiError, ValueError) as exc:
        err = f"⚠️ Request failed: {exc}"
        return "", err, "", err, err

    return (
        en_resp.text,
        format_stats_markdown(en_resp),
        ur_resp.text,
        format_stats_markdown(ur_resp),
        format_pair_comparison(en_resp, ur_resp),
    )


def run_mode_comparison(
    api_url: str,
    prompt: str,
    k_choice: str,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    *,
    client_factory: Callable[[str], SpeculativeApiClient] = SpeculativeApiClient,
) -> tuple[str, str, str, str, str, str]:
    """Run Baseline, Speculative, and Auto modes on a single prompt side-by-side."""
    if not api_url.strip():
        msg = "⚠️ Set the Modal API URL first."
        return "", msg, "", msg, "", msg
    if not prompt.strip():
        msg = "⚠️ Enter a prompt first."
        return "", msg, "", msg, "", msg

    k_val = parse_k_choice(k_choice)
    try:
        client = client_factory(api_url)
        base_resp = client.generate(
            prompt,
            mode="baseline",
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
        )
        spec_resp = client.generate(
            prompt,
            mode="speculative",
            k=k_val,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
        )
        auto_resp = client.generate(
            prompt,
            mode="auto",
            k=k_val,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
        )
    except (SpeculativeApiError, ValueError) as exc:
        err = f"⚠️ Request failed: {exc}"
        return "", err, "", err, "", err

    base_cps = base_resp.stats.chars_per_sec
    return (
        base_resp.text,
        format_stats_markdown(base_resp),
        spec_resp.text,
        format_stats_markdown(spec_resp, baseline_chars_per_sec=base_cps),
        auto_resp.text,
        format_stats_markdown(auto_resp, baseline_chars_per_sec=base_cps),
    )


def run_single_preset(
    api_url: str,
    prompt: str,
    mode: DecodingMode,
    k_choice: str,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    *,
    client_factory: Callable[[str], SpeculativeApiClient] = SpeculativeApiClient,
) -> tuple[str, str]:
    """Run one pre-filled demo preset against the Modal API."""
    if not api_url.strip():
        return "", "⚠️ Set the Modal API URL first."
    if not prompt.strip():
        return "", "⚠️ Enter a prompt first."

    k_val = parse_k_choice(k_choice)
    try:
        resp = client_factory(api_url).generate(
            prompt,
            mode=mode,
            k=k_val,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
        )
    except (SpeculativeApiError, ValueError) as exc:
        return "", f"⚠️ Request failed: {exc}"
    return resp.text, format_stats_markdown(resp)


def run_demo_presets(
    api_url: str,
    en_prompt: str,
    ur_auto_prompt: str,
    ur_forced_prompt: str,
    k_choice: str,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float,
    top_p: float,
    *,
    client_factory: Callable[[str], SpeculativeApiClient] = SpeculativeApiClient,
) -> tuple[str, str, str, str, str, str]:
    """Run the 3 presentation presets: EN auto, UR auto, and UR forced EAGLE-3."""
    if not api_url.strip():
        msg = "⚠️ Set the Modal API URL first."
        return "", msg, "", msg, "", msg
    if (
        not en_prompt.strip()
        or not ur_auto_prompt.strip()
        or not ur_forced_prompt.strip()
    ):
        msg = "⚠️ All three demo prompts must be non-empty."
        return "", msg, "", msg, "", msg

    k_val = parse_k_choice(k_choice)
    try:
        client = client_factory(api_url)
        en_resp = client.generate(
            en_prompt,
            mode="auto",
            k=k_val,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
        )
        ur_auto_resp = client.generate(
            ur_auto_prompt,
            mode="auto",
            k=k_val,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
        )
        ur_forced_resp = client.generate(
            ur_forced_prompt,
            mode="speculative",
            k=k_val,
            max_new_tokens=int(max_new_tokens),
            do_sample=bool(do_sample),
            temperature=float(temperature),
            top_p=float(top_p),
        )
    except (SpeculativeApiError, ValueError) as exc:
        err = f"⚠️ Request failed: {exc}"
        return "", err, "", err, "", err

    return (
        en_resp.text,
        format_stats_markdown(en_resp),
        ur_auto_resp.text,
        format_stats_markdown(ur_auto_resp),
        ur_forced_resp.text,
        format_stats_markdown(
            ur_forced_resp, baseline_chars_per_sec=ur_auto_resp.stats.chars_per_sec
        ),
    )


def build_demo(
    default_api_url: str = "",
    *,
    client_factory: Callable[[str], SpeculativeApiClient] = SpeculativeApiClient,
) -> gr.Blocks:
    """Build the Gradio Blocks application for live English vs. Urdu demonstrations."""
    first_pair = BENCHMARK_PROMPTS[0]
    with gr.Blocks(title="English vs. Urdu Speculative Decoding Demo") as demo:
        with gr.Column(elem_id="app"):
            gr.Markdown(
                "# English vs. Urdu Speculative Decoding\n"
                "Live comparison of vanilla SGLang vs. **SGLang EAGLE-3** "
                "(`Qwen3-8B` + `AngelSlim/Qwen3-8B_eagle3`, `steps=5, topk=4, draft=8`, "
                "`bf16` on Modal `A100-40GB`) with a language-aware router."
            )
            with gr.Row():
                api_url = gr.Textbox(
                    value=default_api_url,
                    label="Deployed Modal API URL",
                    placeholder="https://<workspace>--urdu-speculative-api-speculativeservice-web-app.modal.run",
                    scale=4,
                )
                health_btn = gr.Button("Check /health", scale=1)
            health_md = gr.Markdown(
                "Click **Check /health** to verify the Modal SGLang A100 container."
            )

            with gr.Row():
                k_choice = gr.Dropdown(
                    choices=["Auto", "5"],
                    value="Auto",
                    label="EAGLE-3 depth (k)",
                )
                max_tokens = gr.Slider(
                    minimum=32,
                    maximum=256,
                    value=160,
                    step=16,
                    label="Max new tokens",
                )
                do_sample = gr.Checkbox(
                    value=False,
                    label="Enable sampling (unchecked = greedy)",
                )
                temperature = gr.Slider(
                    minimum=0.1,
                    maximum=1.5,
                    value=0.7,
                    step=0.1,
                    label="Temperature",
                )
                top_p = gr.Slider(
                    minimum=0.1,
                    maximum=1.0,
                    value=0.9,
                    step=0.05,
                    label="Top-p",
                )

            with gr.Tab("Live Demo (3 Presets)"):
                run_all_presets_btn = gr.Button(
                    "Run All 3 Demo Presets (EN Auto · UR Auto · UR Forced EAGLE-3)",
                    variant="primary",
                )
                with gr.Row():
                    with gr.Column():
                        preset_en_prompt = gr.Textbox(
                            value=DEMO_PAIR.en,
                            label="1. English — Auto (routes to EAGLE-3)",
                            lines=3,
                        )
                        run_preset_en_btn = gr.Button("Run EN Auto")
                        preset_en_out = gr.Textbox(
                            label="English Auto output", lines=7, interactive=False
                        )
                        preset_en_stats = gr.Markdown(elem_classes=["stats-card"])
                    with gr.Column():
                        preset_ur_auto_prompt = gr.Textbox(
                            value=DEMO_PAIR.ur,
                            label="2. Urdu — Auto (router selects Vanilla)",
                            lines=3,
                            elem_classes=["urdu-output"],
                        )
                        run_preset_ur_auto_btn = gr.Button("Run UR Auto")
                        preset_ur_auto_out = gr.Textbox(
                            label="Urdu Auto output (اردو)",
                            lines=7,
                            interactive=False,
                            elem_classes=["urdu-output"],
                        )
                        preset_ur_auto_stats = gr.Markdown(elem_classes=["stats-card"])
                    with gr.Column():
                        preset_ur_forced_prompt = gr.Textbox(
                            value=DEMO_PAIR.ur,
                            label="3. Urdu — Forced EAGLE-3 (mode=speculative)",
                            lines=3,
                            elem_classes=["urdu-output"],
                        )
                        run_preset_ur_forced_btn = gr.Button("Run UR Forced EAGLE-3")
                        preset_ur_forced_out = gr.Textbox(
                            label="Urdu Forced EAGLE-3 output (اردو)",
                            lines=7,
                            interactive=False,
                            elem_classes=["urdu-output"],
                        )
                        preset_ur_forced_stats = gr.Markdown(
                            elem_classes=["stats-card"]
                        )

            with gr.Tab("English vs. Urdu (Side-by-Side)"):
                with gr.Row():
                    preset = gr.Dropdown(
                        choices=PROMPT_CHOICES,
                        value=PROMPT_CHOICES[0],
                        label="Matched benchmark prompt pair",
                        scale=3,
                    )
                    mode = gr.Radio(
                        choices=["auto", "baseline", "speculative"],
                        value="auto",
                        label="Decoding mode",
                        scale=2,
                    )
                with gr.Row():
                    en_prompt = gr.Textbox(
                        value=first_pair.en,
                        label="English prompt",
                        lines=3,
                    )
                    ur_prompt = gr.Textbox(
                        value=first_pair.ur,
                        label="Urdu prompt (اردو)",
                        lines=3,
                        elem_classes=["urdu-output"],
                    )
                run_pair_btn = gr.Button("Run English & Urdu", variant="primary")
                with gr.Row():
                    with gr.Column():
                        en_out = gr.Textbox(
                            label="English output", lines=7, interactive=False
                        )
                        en_stats = gr.Markdown(elem_classes=["stats-card"])
                    with gr.Column():
                        ur_out = gr.Textbox(
                            label="Urdu output (اردو)",
                            lines=7,
                            interactive=False,
                            elem_classes=["urdu-output"],
                        )
                        ur_stats = gr.Markdown(elem_classes=["stats-card"])
                pair_summary = gr.Markdown()

            with gr.Tab("Baseline vs. Speculative vs. Auto"):
                single_prompt = gr.Textbox(
                    value=first_pair.ur,
                    label="Single prompt (try English or Urdu)",
                    lines=3,
                )
                run_modes_btn = gr.Button(
                    "Compare Baseline / Speculative / Auto", variant="primary"
                )
                with gr.Row():
                    with gr.Column():
                        base_out = gr.Textbox(
                            label="Baseline (target-only)", lines=7, interactive=False
                        )
                        base_stats = gr.Markdown(elem_classes=["stats-card"])
                    with gr.Column():
                        spec_out = gr.Textbox(
                            label="Speculative (forced)", lines=7, interactive=False
                        )
                        spec_stats = gr.Markdown(elem_classes=["stats-card"])
                    with gr.Column():
                        auto_out = gr.Textbox(
                            label="Auto (Language-Aware Router)",
                            lines=7,
                            interactive=False,
                        )
                        auto_stats = gr.Markdown(elem_classes=["stats-card"])

        health_btn.click(
            lambda url: check_health(url, client_factory=client_factory),
            inputs=[api_url],
            outputs=[health_md],
        )
        preset.change(
            select_prompt_pair, inputs=[preset], outputs=[en_prompt, ur_prompt]
        )
        run_pair_btn.click(
            lambda u, ep, up, m, kc, mt, ds, t, tp: run_side_by_side(
                u,
                ep,
                up,
                m,
                kc,
                mt,
                ds,
                t,
                tp,
                client_factory=client_factory,
            ),
            inputs=[
                api_url,
                en_prompt,
                ur_prompt,
                mode,
                k_choice,
                max_tokens,
                do_sample,
                temperature,
                top_p,
            ],
            outputs=[en_out, en_stats, ur_out, ur_stats, pair_summary],
        )
        run_modes_btn.click(
            lambda u, p, kc, mt, ds, t, tp: run_mode_comparison(
                u,
                p,
                kc,
                mt,
                ds,
                t,
                tp,
                client_factory=client_factory,
            ),
            inputs=[
                api_url,
                single_prompt,
                k_choice,
                max_tokens,
                do_sample,
                temperature,
                top_p,
            ],
            outputs=[
                base_out,
                base_stats,
                spec_out,
                spec_stats,
                auto_out,
                auto_stats,
            ],
        )
        run_all_presets_btn.click(
            lambda u, ep, uap, ufp, kc, mt, ds, t, tp: run_demo_presets(
                u,
                ep,
                uap,
                ufp,
                kc,
                mt,
                ds,
                t,
                tp,
                client_factory=client_factory,
            ),
            inputs=[
                api_url,
                preset_en_prompt,
                preset_ur_auto_prompt,
                preset_ur_forced_prompt,
                k_choice,
                max_tokens,
                do_sample,
                temperature,
                top_p,
            ],
            outputs=[
                preset_en_out,
                preset_en_stats,
                preset_ur_auto_out,
                preset_ur_auto_stats,
                preset_ur_forced_out,
                preset_ur_forced_stats,
            ],
        )
        run_preset_en_btn.click(
            lambda u, p, kc, mt, ds, t, tp: run_single_preset(
                u,
                p,
                "auto",
                kc,
                mt,
                ds,
                t,
                tp,
                client_factory=client_factory,
            ),
            inputs=[
                api_url,
                preset_en_prompt,
                k_choice,
                max_tokens,
                do_sample,
                temperature,
                top_p,
            ],
            outputs=[preset_en_out, preset_en_stats],
        )
        run_preset_ur_auto_btn.click(
            lambda u, p, kc, mt, ds, t, tp: run_single_preset(
                u,
                p,
                "auto",
                kc,
                mt,
                ds,
                t,
                tp,
                client_factory=client_factory,
            ),
            inputs=[
                api_url,
                preset_ur_auto_prompt,
                k_choice,
                max_tokens,
                do_sample,
                temperature,
                top_p,
            ],
            outputs=[preset_ur_auto_out, preset_ur_auto_stats],
        )
        run_preset_ur_forced_btn.click(
            lambda u, p, kc, mt, ds, t, tp: run_single_preset(
                u,
                p,
                "speculative",
                kc,
                mt,
                ds,
                t,
                tp,
                client_factory=client_factory,
            ),
            inputs=[
                api_url,
                preset_ur_forced_prompt,
                k_choice,
                max_tokens,
                do_sample,
                temperature,
                top_p,
            ],
            outputs=[preset_ur_forced_out, preset_ur_forced_stats],
        )
    return demo


def main() -> None:  # pragma: no cover
    """Launch the Gradio UI pointing at ``MODAL_API_URL``."""
    default_url = os.environ.get("MODAL_API_URL", DEFAULT_API_URL)
    build_demo(default_url).launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", DEFAULT_SERVER_NAME),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", DEFAULT_SERVER_PORT)),
        css=CSS,
        strict_cors=False,
        ssr_mode=False,
    )


if __name__ == "__main__":  # pragma: no cover
    main()
