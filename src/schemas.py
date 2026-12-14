"""Pydantic schemas for the speculative decoding FastAPI service and client."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DecodingMode = Literal["auto", "baseline", "speculative"]
ResolvedPath = Literal["baseline", "speculative"]


class GenerateRequest(BaseModel):
    """POST /generate request body."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    prompt: str = Field(min_length=1, max_length=8000)
    mode: DecodingMode = "auto"
    k: int | None = Field(default=None, ge=1, le=16)
    max_new_tokens: int = Field(default=180, ge=1, le=512)
    do_sample: bool = False
    temperature: float = Field(default=0.7, gt=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    system_prompt: str | None = Field(default=None, max_length=1000)


class RouterDecisionInfo(BaseModel):
    """Explanation of which decoding path the language-aware router selected."""

    requested_mode: DecodingMode
    resolved_path: ResolvedPath
    k: int | None
    detected_language: str
    arabic_script_ratio: float
    reason: str


class GenerationStats(BaseModel):
    """Throughput, fertility, and latency stats returned with each generation."""

    prompt_tokens: int
    generated_tokens: int
    output_chars: int
    latency_seconds: float
    tokens_per_sec: float
    chars_per_sec: float
    tokens_per_char: float
    sampling_method: str
    accept_length: float | None = None


class GenerateResponse(BaseModel):
    """POST /generate response body."""

    text: str
    stats: GenerationStats
    routing: RouterDecisionInfo
    models: dict[str, str]


class HealthResponse(BaseModel):
    """GET /health response body."""

    status: Literal["ok"]
    gpu: str
    dtype: str
    target_model: str
    draft_model: str
    router_policy: dict[str, Any]
