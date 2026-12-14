"""Deployed Modal FastAPI service for English vs. Urdu speculative decoding.

Uses the same Modal Volume (`qwen25-hf-cache`) populated by `scripts/modal_benchmark.py`
so container startup loads weights directly from the volume without re-downloading.

Deploy:
  modal deploy scripts/modal_api.py

Keep 1 container warm before the live demo (zero cold start):
  MODAL_MIN_CONTAINERS=1 modal deploy scripts/modal_api.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_NAME = "urdu-speculative-api"
VOLUME_NAME = "qwen25-hf-cache"
CACHE_DIR = "/cache/huggingface"

DEFAULT_DRAFT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_TARGET_MODEL = "Qwen/Qwen3-8B"
MAX_INPUT_TOKENS = 2048

MIN_CONTAINERS = int(os.environ.get("MODAL_MIN_CONTAINERS", "0"))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "transformers==4.51.3",
        "accelerate==1.6.0",
        "huggingface_hub[hf_transfer]==0.30.2",
    )
    .pip_install(
        "fastapi>=0.115.0",
        "pydantic>=2.10.0",
    )
    .env(
        {
            "HF_HOME": CACHE_DIR,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_python_source("src")
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME)


def _reset_generation_config(model: Any, tokenizer: Any) -> Any:
    """Create a clean GenerationConfig without Qwen's hidden sampling defaults."""
    from transformers import GenerationConfig

    raw = model.generation_config
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    cfg = GenerationConfig(
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
        eos_token_id=raw.eos_token_id,
        pad_token_id=pad_id,
        bos_token_id=getattr(raw, "bos_token_id", None),
    )
    model.generation_config = cfg
    return cfg


@app.cls(
    image=image,
    gpu="L4",
    volumes={CACHE_DIR: volume},
    min_containers=MIN_CONTAINERS,
    scaledown_window=300,
    timeout=600,
)
class SpeculativeService:
    """Stateful GPU container holding both Qwen2.5 target and draft models."""

    target_model_id: str = DEFAULT_TARGET_MODEL
    draft_model_id: str = DEFAULT_DRAFT_MODEL
    dtype: str = "bfloat16"

    @modal.enter()
    def load_models(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._lock = Lock()
        self._device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        self.gpu = f"{gpu_name} ({vram_gb} GB)"

        self._tokenizer = AutoTokenizer.from_pretrained(self.target_model_id)
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        self._target_model = AutoModelForCausalLM.from_pretrained(
            self.target_model_id,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        ).eval()
        self._draft_model = AutoModelForCausalLM.from_pretrained(
            self.draft_model_id,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        ).eval()
        volume.commit()

        self._base_gen_cfg = _reset_generation_config(
            self._target_model, self._tokenizer
        )
        _reset_generation_config(self._draft_model, self._tokenizer)

        # Warm up both decoding paths before serving HTTP traffic.
        self.generate(
            prompt="Say hello in one sentence.",
            system_prompt="You are a helpful assistant.",
            use_speculative=False,
            k=None,
            max_new_tokens=16,
            do_sample=False,
            temperature=0.7,
            top_p=0.9,
        )
        self.generate(
            prompt="Say hello in one sentence.",
            system_prompt="You are a helpful assistant.",
            use_speculative=True,
            k=1,
            max_new_tokens=16,
            do_sample=False,
            temperature=0.7,
            top_p=0.9,
        )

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
    ) -> Any:
        from copy import deepcopy

        import torch

        from src.server import RawGenerationOutput

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if "qwen3" in self.target_model_id.lower():
            template_kwargs["enable_thinking"] = False
        rendered = self._tokenizer.apply_chat_template(messages, **template_kwargs)
        inputs = self._tokenizer(
            rendered, add_special_tokens=False, return_tensors="pt"
        ).to(self._device)
        prompt_tokens = int(inputs["input_ids"].shape[-1])
        if prompt_tokens > MAX_INPUT_TOKENS:
            raise ValueError(
                f"Prompt exceeds {MAX_INPUT_TOKENS} tokens after chat formatting."
            )

        gen_cfg = deepcopy(self._base_gen_cfg)
        gen_cfg.do_sample = do_sample
        gen_cfg.repetition_penalty = 1.0
        if do_sample:
            gen_cfg.temperature = temperature
            gen_cfg.top_p = top_p
            gen_cfg.top_k = None
        else:
            gen_cfg.temperature = None
            gen_cfg.top_p = None
            gen_cfg.top_k = None

        with self._lock, torch.inference_mode():
            kwargs: dict[str, Any] = {
                "generation_config": gen_cfg,
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
            }
            if use_speculative:
                draft_k = int(k if k is not None else 1)
                dgc = self._draft_model.generation_config
                dgc.do_sample = do_sample
                dgc.temperature = temperature if do_sample else None
                dgc.top_p = top_p if do_sample else None
                dgc.top_k = None
                dgc.repetition_penalty = 1.0
                dgc.num_assistant_tokens = draft_k
                dgc.num_assistant_tokens_schedule = "constant"
                dgc.assistant_confidence_threshold = 0.0
                kwargs["assistant_model"] = self._draft_model

            torch.cuda.synchronize()
            started = perf_counter()
            out = self._target_model.generate(**inputs, **kwargs)
            torch.cuda.synchronize()
            elapsed = perf_counter() - started

        gen_ids = out[0, prompt_tokens:]
        text = self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        return RawGenerationOutput(
            text=text,
            prompt_tokens=prompt_tokens,
            generated_tokens=int(gen_ids.shape[-1]),
            latency_seconds=elapsed,
        )

    @modal.asgi_app()
    def web_app(self) -> Any:
        from src.server import create_app

        return create_app(self)
