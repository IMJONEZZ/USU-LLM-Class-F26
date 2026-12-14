"""FastAPI application factory for language-aware speculative decoding.

The GPU runtime is injected via ``SpeculativeRuntime`` so ``src/server.py`` can be
unit-tested deterministically without CUDA or model weights, while ``scripts/modal_api.py``
supplies the live Hugging Face L4 runtime on Modal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from fastapi import FastAPI, HTTPException

from src.metrics import compute_generation_metrics
from src.prompts import SYSTEM_PROMPTS
from src.router import DEFAULT_ROUTER_POLICY, LanguageAwareRouter
from src.schemas import (
    GenerateRequest,
    GenerateResponse,
    GenerationStats,
    HealthResponse,
)


@dataclass(frozen=True)
class RawGenerationOutput:
    """Low-level output produced by a concrete model runtime."""

    text: str
    prompt_tokens: int
    generated_tokens: int
    latency_seconds: float
    accept_length: float | None = None


class SpeculativeRuntime(Protocol):
    """Runtime interface implemented by the Modal GPU backend and test fakes."""

    gpu: str
    dtype: str
    target_model_id: str
    draft_model_id: str

    def generate(
        self,
        *,
        prompt: str,
        system_prompt: str,
        use_speculative: bool,
        k: int | None,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> RawGenerationOutput:
        """Generate a completion using either target-only or assisted decoding."""


def format_sampling_method(*, do_sample: bool, temperature: float, top_p: float) -> str:
    """Return a concise human-readable label for the active sampling strategy."""
    if not do_sample:
        return "greedy"
    return f"nucleus (T={temperature:g}, top_p={top_p:g})"


def create_app(
    runtime: SpeculativeRuntime,
    router: LanguageAwareRouter | None = None,
) -> FastAPI:
    """Build the FastAPI app exposing ``/health`` and ``/generate``."""
    active_router = router or LanguageAwareRouter(DEFAULT_ROUTER_POLICY)

    app = FastAPI(
        title="English vs. Urdu Speculative Decoding API",
        description=(
            "Language-aware speculative decoding service backed by SGLang + "
            "Qwen3-8B and AngelSlim EAGLE-3 (steps=5, topk=4, draft=8)."
        ),
        version="1.0.0",
    )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            gpu=runtime.gpu,
            dtype=runtime.dtype,
            target_model=runtime.target_model_id,
            draft_model=runtime.draft_model_id,
            router_policy=active_router.policy.to_dict(),
        )

    @app.post("/generate", response_model=GenerateResponse)
    def generate(request: GenerateRequest) -> GenerateResponse:
        decision = active_router.decide(
            request.prompt,
            mode=request.mode,
            k=request.k,
        )
        system_prompt = (
            request.system_prompt
            if request.system_prompt is not None
            else SYSTEM_PROMPTS.get(decision.detected_language, SYSTEM_PROMPTS["en"])
        )

        try:
            raw = runtime.generate(
                prompt=request.prompt,
                system_prompt=system_prompt,
                use_speculative=decision.resolved_path == "speculative",
                k=decision.k,
                max_new_tokens=request.max_new_tokens,
                do_sample=request.do_sample,
                temperature=request.temperature,
                top_p=request.top_p,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        metrics = compute_generation_metrics(
            raw.text,
            raw.generated_tokens,
            raw.latency_seconds,
        )
        return GenerateResponse(
            text=raw.text,
            stats=GenerationStats(
                prompt_tokens=raw.prompt_tokens,
                generated_tokens=metrics.generated_tokens,
                output_chars=metrics.output_chars,
                latency_seconds=round(metrics.elapsed_seconds, 4),
                tokens_per_sec=round(metrics.tokens_per_sec, 2),
                chars_per_sec=round(metrics.chars_per_sec, 2),
                tokens_per_char=round(metrics.tokens_per_char, 4),
                sampling_method=format_sampling_method(
                    do_sample=request.do_sample,
                    temperature=request.temperature,
                    top_p=request.top_p,
                ),
                accept_length=(
                    round(raw.accept_length, 3)
                    if raw.accept_length is not None
                    else None
                ),
            ),
            routing=decision,
            models={
                "target": runtime.target_model_id,
                "draft": runtime.draft_model_id,
            },
        )

    return app
