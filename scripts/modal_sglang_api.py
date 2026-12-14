"""Deployed Modal FastAPI service powered by SGLang + Qwen3-8B + AngelSlim EAGLE-3.

Co-hosts two lightweight SGLang backends inside a single Modal A100-40GB container:
  - Port 30001: Vanilla Qwen/Qwen3-8B (used for Urdu in `auto` mode & `baseline` requests)
  - Port 30002: SGLang EAGLE-3 (Qwen/Qwen3-8B + AngelSlim/Qwen3-8B_eagle3,
    steps=5, topk=4, draft_tokens=8 — used for English in `auto` mode & `speculative` requests)

Deploy (scale-to-zero, $0 idle):
  modal deploy scripts/modal_sglang_api.py

Keep 1 container warm right before the live demo (zero cold start):
  MODAL_MIN_CONTAINERS=1 modal deploy scripts/modal_sglang_api.py
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_NAME = "urdu-speculative-api"
VOLUME_NAME = "qwen25-hf-cache"
CACHE_DIR = "/cache/huggingface"

SGLANG_IMAGE_TAG = "lmsysorg/sglang:v0.5.2-cu126"
TARGET_MODEL = "Qwen/Qwen3-8B"
DRAFT_MODEL = "AngelSlim/Qwen3-8B_eagle3"
MAX_INPUT_TOKENS = 2048

MIN_CONTAINERS = int(os.environ.get("MODAL_MIN_CONTAINERS", "0"))

image = (
    modal.Image.from_registry(SGLANG_IMAGE_TAG)
    .entrypoint([])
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


def _launch_backend(
    *,
    port: int,
    mem_fraction: float,
    use_eagle3: bool,
    log_path: Path,
) -> subprocess.Popen[str]:
    cmd = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        TARGET_MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--mem-fraction-static",
        f"{mem_fraction:.2f}",
        "--max-total-tokens",
        "4096",
        "--context-length",
        "4096",
        "--cuda-graph-max-bs",
        "4",
    ]
    if use_eagle3:
        cmd.extend(
            [
                "--speculative-algorithm",
                "EAGLE3",
                "--speculative-draft-model-path",
                DRAFT_MODEL,
                "--speculative-num-steps",
                "5",
                "--speculative-eagle-topk",
                "4",
                "--speculative-num-draft-tokens",
                "8",
            ]
        )
    print(f"[api] Launching SGLang on :{port} (eagle3={use_eagle3})", flush=True)
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    proc._log_fh = log_fh  # type: ignore[attr-defined]
    return proc


def _wait_ready(
    proc: subprocess.Popen[str], port: int, log_path: Path, timeout_s: int = 360
) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(
                f"SGLang :{port} exited with rc={proc.returncode}.\n{tail}"
            )
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    print(f"[api] SGLang :{port} ready", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.1)
        time.sleep(1.5)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
    raise TimeoutError(
        f"SGLang :{port} failed to become ready in {timeout_s}s.\n{tail}"
    )


def _terminate_backend(proc: subprocess.Popen[str] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=20)
        except Exception as exc:  # noqa: BLE001
            print(f"[api] shutdown warning: {exc}", flush=True)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=5)
            except Exception as kill_exc:  # noqa: BLE001
                print(f"[api] kill warning: {kill_exc}", flush=True)
    log_fh = getattr(proc, "_log_fh", None)
    if log_fh is not None:
        log_fh.close()


def _post_json(
    url: str, payload: dict[str, Any], timeout_s: int = 180
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


@app.cls(
    image=image,
    gpu="A100-40GB",
    volumes={CACHE_DIR: volume},
    min_containers=MIN_CONTAINERS,
    scaledown_window=120,
    timeout=600,
)
class SpeculativeService:
    """Dual-backend SGLang container serving vanilla + EAGLE-3 behind one FastAPI app."""

    target_model_id: str = TARGET_MODEL
    draft_model_id: str = f"{DRAFT_MODEL} (SGLang EAGLE-3 5:4:8)"
    dtype: str = "bfloat16"

    @modal.enter()
    def start_servers(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer

        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
        self.gpu = f"{gpu_name} ({vram_gb} GB)"

        snapshot_download(TARGET_MODEL)
        snapshot_download(DRAFT_MODEL)
        volume.commit()

        self._tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL)
        self._base_port = 30001
        self._eagle_port = 30002

        base_log = Path("/tmp/sglang_api_baseline.log")
        eagle_log = Path("/tmp/sglang_api_eagle3.log")

        # Launch sequentially so both servers cleanly reserve their static VRAM slices.
        # SGLang computes KV pool as avail_mem - total_vram * (1 - mem_fraction_static),
        # so the second server needs a high mem_fraction_static while --max-total-tokens
        # caps its KV pool cleanly (~0.6 GiB) and preserves >4 GiB for CUDA graphs.
        self._base_proc = _launch_backend(
            port=self._base_port,
            mem_fraction=0.43,
            use_eagle3=False,
            log_path=base_log,
        )
        _wait_ready(self._base_proc, self._base_port, base_log)

        self._eagle_proc = _launch_backend(
            port=self._eagle_port,
            mem_fraction=0.92,
            use_eagle3=True,
            log_path=eagle_log,
        )
        _wait_ready(self._eagle_proc, self._eagle_port, eagle_log)

        # Warm both servers so the first HTTP request hits hot CUDA graphs.
        for use_spec in (False, True):
            self.generate(
                prompt="Say hello in one short sentence.",
                system_prompt="You are a helpful assistant.",
                use_speculative=use_spec,
                k=5 if use_spec else None,
                max_new_tokens=16,
                do_sample=False,
                temperature=0.7,
                top_p=0.9,
            )

    @modal.exit()
    def stop_servers(self) -> None:
        _terminate_backend(getattr(self, "_eagle_proc", None))
        _terminate_backend(getattr(self, "_base_proc", None))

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
        from src.server import RawGenerationOutput

        _ = k  # EAGLE-3 tree config (5:4:8) is fixed at SGLang engine startup.
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        rendered = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt_token_count = len(
            self._tokenizer.encode(rendered, add_special_tokens=False)
        )
        if prompt_token_count > MAX_INPUT_TOKENS:
            raise ValueError(
                f"Prompt exceeds {MAX_INPUT_TOKENS} tokens after chat formatting."
            )

        sampling_params: dict[str, Any] = {"max_new_tokens": max_new_tokens}
        if do_sample:
            sampling_params["temperature"] = temperature
            sampling_params["top_p"] = top_p
        else:
            sampling_params["temperature"] = 0.0

        port = self._eagle_port if use_speculative else self._base_port
        t0 = time.perf_counter()
        resp = _post_json(
            f"http://127.0.0.1:{port}/generate",
            {"text": rendered, "sampling_params": sampling_params},
        )
        wall_s = time.perf_counter() - t0

        meta = resp.get("meta_info", {})
        comp_tokens = int(meta.get("completion_tokens", 0))
        prompt_tokens = int(meta.get("prompt_tokens", prompt_token_count))
        e2e_s = float(meta.get("e2e_latency", wall_s))
        verify_ct = meta.get("spec_verify_ct")
        accept_len = (
            comp_tokens / verify_ct
            if (use_speculative and verify_ct is not None and verify_ct > 0)
            else None
        )

        return RawGenerationOutput(
            text=str(resp.get("text", "")).strip(),
            prompt_tokens=prompt_tokens,
            generated_tokens=comp_tokens,
            latency_seconds=e2e_s,
            accept_length=accept_len,
        )

    @modal.asgi_app()
    def web_app(self) -> Any:
        from src.server import create_app

        return create_app(self)
