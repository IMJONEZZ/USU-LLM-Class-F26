"""Modal A100-40GB SGLang benchmark for Qwen3-8B + AngelSlim EAGLE-3.

Supports:
  1. Step 1 reproduction: MT-bench (80 questions, temp=0, batch=1, enable_thinking=False),
     comparing vanilla SGLang vs. SGLang + AngelSlim/Qwen3-8B_eagle3 on the same A100-40GB.
  2. Step 2 EN vs. UR comparison: our 12 matched EN/UR prompt pairs (max_tokens=180,
     temp=0, 3 repeats), reporting tok/s, chars/s, speedup, acceptance length, and
     EAGLE-3 draft-vocab (t2d) token coverage per language.

Usage:
  # Quick 5-question sanity test on A100-40GB
  modal run --detach scripts/modal_sglang_eagle3.py --task mtbench --num-questions 5 --out-prefix eagle3_mtbench_sanity

  # Step 1 full MT-bench reproduction (80 questions)
  modal run --detach scripts/modal_sglang_eagle3.py --task mtbench --num-questions 80 --out-prefix eagle3_mtbench

  # Step 2 English vs. Urdu benchmark (12 matched pairs, 3 repeats, 180 tokens)
  modal run --detach scripts/modal_sglang_eagle3.py --task en_ur --out-prefix eagle3_en_ur
"""

from __future__ import annotations

import csv
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_NAME = "urdu-eagle3-sglang-benchmark"
VOLUME_NAME = "qwen25-hf-cache"
CACHE_DIR = "/cache/huggingface"

SGLANG_IMAGE_TAG = "lmsysorg/sglang:v0.5.2-cu126"
TARGET_MODEL = "Qwen/Qwen3-8B"
DRAFT_MODEL = "AngelSlim/Qwen3-8B_eagle3"
MT_BENCH_LOCAL = REPO_ROOT / "data" / "mt_bench_questions.jsonl"
MT_BENCH_REMOTE = "/root/data/mt_bench_questions.jsonl"

image = (
    modal.Image.from_registry(SGLANG_IMAGE_TAG)
    .entrypoint([])
    .env(
        {
            "HF_HOME": CACHE_DIR,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN": "1",
        }
    )
    .add_local_python_source("src")
    .add_local_file(str(MT_BENCH_LOCAL), remote_path=MT_BENCH_REMOTE)
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(APP_NAME)


def _start_sglang_server(
    *,
    port: int,
    target_model: str,
    draft_model: str | None,
    spec_steps: int,
    spec_topk: int,
    spec_draft_tokens: int,
    log_path: Path,
) -> subprocess.Popen[str]:
    cmd = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        target_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--mem-fraction-static",
        "0.82",
        "--context-length",
        "8192",
        "--enable-metrics",
    ]
    if draft_model is not None:
        cmd.extend(
            [
                "--speculative-algorithm",
                "EAGLE3",
                "--speculative-draft-model-path",
                draft_model,
                "--speculative-num-steps",
                str(spec_steps),
                "--speculative-eagle-topk",
                str(spec_topk),
                "--speculative-num-draft-tokens",
                str(spec_draft_tokens),
            ]
        )
    print(f"[sglang] Launching: {' '.join(cmd)}", flush=True)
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


def _wait_for_server(
    proc: subprocess.Popen[str], port: int, log_path: Path, timeout_s: int = 420
) -> None:
    import urllib.error
    import urllib.request

    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            raise RuntimeError(
                f"SGLang exited early with rc={proc.returncode}.\n--- LOG TAIL ---\n{tail}"
            )
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    print(f"[sglang] Ready on port {port}", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.1)
        time.sleep(2)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
    raise TimeoutError(f"SGLang did not become healthy in {timeout_s}s.\n{tail}")


def _stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=30)
        except Exception as exc:  # noqa: BLE001
            print(f"[sglang] SIGTERM cleanup warning: {exc}", flush=True)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                proc.wait(timeout=10)
            except Exception as kill_exc:  # noqa: BLE001
                print(f"[sglang] SIGKILL cleanup warning: {kill_exc}", flush=True)
    log_fh = getattr(proc, "_log_fh", None)
    if log_fh is not None:
        log_fh.close()
    time.sleep(3)


def _http_json(
    url: str, payload: dict[str, Any] | None = None, timeout_s: int = 300
) -> dict[str, Any]:
    import urllib.request

    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_text(url: str, timeout_s: int = 30) -> str:
    import urllib.request

    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _flush_cache(port: int) -> None:
    import urllib.request

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/flush_cache", data=b"", method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=15):
            return
    except Exception as exc:  # noqa: BLE001
        print(f"[sglang] flush_cache skipped: {exc}", flush=True)


def _parse_prometheus_spec_metrics(text: str) -> dict[str, Any]:
    """Extract speculative decoding metrics exposed by SGLang's /metrics endpoint."""
    parsed: dict[str, Any] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        if any(
            kw in line.lower()
            for kw in ("spec", "accept", "draft", "verify", "gen_throughput")
        ):
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                try:
                    parsed[parts[0]] = float(parts[1])
                except ValueError:
                    parsed[parts[0]] = parts[1]
    return parsed


def _parse_log_accept_lines(log_text: str) -> list[dict[str, float]]:
    """Parse SGLang decode batch log lines for accept len / accept rate."""
    rows: list[dict[str, float]] = []
    pattern = re.compile(r"accept len:\s*([0-9.]+)(?:,\s*accept rate:\s*([0-9.]+))?")
    for match in pattern.finditer(log_text):
        entry: dict[str, float] = {"accept_len": float(match.group(1))}
        if match.group(2) is not None:
            entry["accept_rate"] = float(match.group(2))
        rows.append(entry)
    return rows


def _load_t2d_mask(draft_model_id: str) -> list[bool] | None:
    """Load EAGLE-3's target-to-draft vocab mask (t2d) from safetensors or .bin."""
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    local_dir = Path(snapshot_download(draft_model_id))
    for st_file in sorted(local_dir.glob("*.safetensors")):
        with safe_open(str(st_file), framework="pt", device="cpu") as sf:
            if "t2d" in list(sf.keys()):
                t2d = sf.get_tensor("t2d")
                return [bool(v) for v in t2d.tolist()]
    for bin_file in sorted(local_dir.glob("*.bin")):
        state = torch.load(str(bin_file), map_location="cpu", weights_only=True)
        if isinstance(state, dict):
            if "t2d" in state:
                return [bool(v) for v in state["t2d"].tolist()]
            for key, tensor in state.items():
                if key.endswith(".t2d"):
                    return [bool(v) for v in tensor.tolist()]
    return None


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={CACHE_DIR: volume},
    timeout=3600,
)
def run_sglang_benchmark(
    *,
    task: str = "mtbench",
    num_questions: int = 80,
    max_new_tokens: int = 1024,
    repeats: int = 1,
    eagle_configs: list[tuple[str, int, int, int]] | None = None,
    target_model: str = TARGET_MODEL,
    draft_model: str = DRAFT_MODEL,
    run_name: str = "eagle3_mtbench",
) -> str:
    """Run vanilla SGLang baseline followed by one or more EAGLE-3 configs on A100-40GB."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from src.metrics import compute_generation_metrics
    from src.prompts import SYSTEM_PROMPTS, get_prompts

    configs = eagle_configs or [
        ("eagle3_s3_k1_d4", 3, 1, 4),
        ("eagle3_s5_k4_d8", 5, 4, 8),
    ]

    configs = eagle_configs or [
        ("eagle3_s3_k1_d4", 3, 1, 4),
        ("eagle3_s5_k4_d8", 5, 4, 8),
    ]

    gpu_name = torch.cuda.get_device_name(0)
    gpu_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
    print(f"[p5] GPU={gpu_name} ({gpu_vram_gb} GB) | task={task}", flush=True)

    # Ensure both models are cached in the Modal Volume before launching SGLang.
    print(f"[p5] Ensuring weights cached: {target_model} + {draft_model}", flush=True)
    snapshot_download(target_model)
    snapshot_download(draft_model)
    volume.commit()

    tokenizer = AutoTokenizer.from_pretrained(target_model)
    t2d_mask = _load_t2d_mask(draft_model)
    t2d_true_count = sum(t2d_mask) if t2d_mask is not None else None
    print(
        f"[p5] Loaded EAGLE-3 t2d vocab mask: "
        f"{t2d_true_count}/{len(t2d_mask) if t2d_mask else 0} tokens in draft vocab",
        flush=True,
    )

    def render_chat(messages: list[dict[str, str]]) -> str:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    # Build workload items
    work_items: list[dict[str, Any]] = []
    if task == "mtbench":
        with Path(MT_BENCH_REMOTE).open(encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if idx >= num_questions:
                    break
                row = json.loads(line)
                prompt = row["turns"][0]
                work_items.append(
                    {
                        "item_id": f"mt_{row['question_id']}",
                        "category": row["category"],
                        "language": "en",
                        "prompt": prompt,
                        "rendered": render_chat([{"role": "user", "content": prompt}]),
                    }
                )
    elif task == "en_ur":
        for pair in get_prompts(smoke=False):
            for lang in ("en", "ur"):
                user_prompt = pair.text_for(lang)
                work_items.append(
                    {
                        "item_id": pair.pair_id,
                        "category": pair.category,
                        "language": lang,
                        "prompt": user_prompt,
                        "rendered": render_chat(
                            [
                                {"role": "system", "content": SYSTEM_PROMPTS[lang]},
                                {"role": "user", "content": user_prompt},
                            ]
                        ),
                    }
                )
    else:
        raise ValueError(f"Unsupported task: {task}")

    print(
        f"[p5] Prepared {len(work_items)} prompts | max_new_tokens={max_new_tokens} | "
        f"repeats={repeats} | thinking_tag_present={'</think>' in work_items[0]['rendered']}",
        flush=True,
    )

    port = 30000

    def eval_condition(
        cond_name: str,
        *,
        use_eagle3: bool,
        cfg_steps: int = 3,
        cfg_topk: int = 1,
        cfg_draft_tokens: int = 4,
    ) -> dict[str, Any]:
        log_path = Path(f"/tmp/sglang_{cond_name}.log")
        proc = _start_sglang_server(
            port=port,
            target_model=target_model,
            draft_model=draft_model if use_eagle3 else None,
            spec_steps=cfg_steps,
            spec_topk=cfg_topk,
            spec_draft_tokens=cfg_draft_tokens,
            log_path=log_path,
        )
        try:
            _wait_for_server(proc, port, log_path)
            server_info = _http_json(f"http://127.0.0.1:{port}/get_server_info")

            # Warmup (3 short greedy generations so CUDA graphs + kernels are hot)
            warm_text = render_chat(
                [{"role": "user", "content": "Count from one to twenty."}]
            )
            for _ in range(3):
                _http_json(
                    f"http://127.0.0.1:{port}/generate",
                    {
                        "text": warm_text,
                        "sampling_params": {
                            "temperature": 0.0,
                            "max_new_tokens": 32,
                        },
                    },
                )
            _flush_cache(port)
            metrics_before = _parse_prometheus_spec_metrics(
                _http_text(f"http://127.0.0.1:{port}/metrics")
            )

            raw_rows: list[dict[str, Any]] = []
            sample_meta_keys: list[str] = []

            for item in work_items:
                for rep in range(1, repeats + 1):
                    if repeats > 1:
                        _flush_cache(port)
                    t0 = time.perf_counter()
                    resp = _http_json(
                        f"http://127.0.0.1:{port}/generate",
                        {
                            "text": item["rendered"],
                            "sampling_params": {
                                "temperature": 0.0,
                                "max_new_tokens": max_new_tokens,
                            },
                        },
                    )
                    wall_s = time.perf_counter() - t0
                    meta_info = resp.get("meta_info", {})
                    if not sample_meta_keys:
                        sample_meta_keys = sorted(meta_info.keys())
                        print(
                            f"[p5] {cond_name} sample meta_info: {meta_info}",
                            flush=True,
                        )

                    text = str(resp.get("text", "")).strip()
                    comp_tokens = int(meta_info.get("completion_tokens", 0))
                    prompt_tokens = int(meta_info.get("prompt_tokens", 0))
                    e2e_s = float(meta_info.get("e2e_latency", wall_s))
                    verify_ct = meta_info.get("spec_verify_ct")
                    accept_len = (
                        comp_tokens / verify_ct
                        if (verify_ct is not None and verify_ct > 0)
                        else None
                    )

                    # Compute exact EAGLE-3 t2d draft-vocabulary coverage on output tokens
                    t2d_cov = None
                    if t2d_mask is not None and text:
                        out_ids = tokenizer.encode(text, add_special_tokens=False)
                        if out_ids:
                            in_vocab = sum(
                                1
                                for tid in out_ids
                                if 0 <= tid < len(t2d_mask) and t2d_mask[tid]
                            )
                            t2d_cov = in_vocab / len(out_ids)

                    m = compute_generation_metrics(text, comp_tokens, e2e_s)
                    raw_rows.append(
                        {
                            "item_id": item["item_id"],
                            "category": item["category"],
                            "language": item["language"],
                            "condition": cond_name,
                            "repeat": rep,
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": comp_tokens,
                            "output_chars": m.output_chars,
                            "wall_seconds": round(wall_s, 6),
                            "e2e_seconds": round(e2e_s, 6),
                            "tokens_per_char": round(m.tokens_per_char, 6),
                            "tokens_per_sec": round(m.tokens_per_sec, 4),
                            "chars_per_sec": round(m.chars_per_sec, 4),
                            "spec_verify_ct": verify_ct,
                            "accept_length": round(accept_len, 4)
                            if accept_len is not None
                            else None,
                            "t2d_vocab_coverage": round(t2d_cov, 4)
                            if t2d_cov is not None
                            else None,
                            "text": text if rep == 1 else "",
                        }
                    )

            metrics_after = _parse_prometheus_spec_metrics(
                _http_text(f"http://127.0.0.1:{port}/metrics")
            )
            log_text = log_path.read_text(encoding="utf-8", errors="replace")
            log_accepts = _parse_log_accept_lines(log_text)
            cuda_graph_lines = [
                line for line in log_text.splitlines() if "cuda graph" in line.lower()
            ][-5:]
            print(
                f"[p5] {cond_name} finished {len(raw_rows)} runs | "
                f"metrics keys={len(metrics_after)} | log_accept_samples={len(log_accepts)}",
                flush=True,
            )
            return {
                "condition": cond_name,
                "raw": raw_rows,
                "sample_meta_keys": sample_meta_keys,
                "metrics_before": metrics_before,
                "metrics_after": metrics_after,
                "log_accepts": log_accepts,
                "cuda_graph_lines": cuda_graph_lines,
                "server_info_summary": {
                    k: server_info.get(k)
                    for k in (
                        "model_path",
                        "speculative_algorithm",
                        "speculative_draft_model_path",
                        "speculative_num_steps",
                        "speculative_eagle_topk",
                        "speculative_num_draft_tokens",
                        "disable_cuda_graph",
                        "attention_backend",
                    )
                    if k in server_info
                },
            }
        finally:
            _stop_server(proc)

    base_res = eval_condition("baseline", use_eagle3=False)
    eagle_results = [
        eval_condition(
            cond_name,
            use_eagle3=True,
            cfg_steps=s,
            cfg_topk=tk,
            cfg_draft_tokens=dt,
        )
        for cond_name, s, tk, dt in configs
    ]

    # Aggregate per-item (median across repeats) & per-language summary
    cond_names = ["baseline", *[c[0] for c in configs]]
    all_raw = list(base_res["raw"])
    for eres in eagle_results:
        all_raw.extend(eres["raw"])
    per_item_rows: list[dict[str, Any]] = []

    base_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for cond_name in cond_names:
        for item in work_items:
            key = (item["item_id"], item["language"])
            sub = [
                r
                for r in all_raw
                if r["condition"] == cond_name
                and r["item_id"] == item["item_id"]
                and r["language"] == item["language"]
            ]
            med_e2e = statistics.median(r["e2e_seconds"] for r in sub)
            med_wall = statistics.median(r["wall_seconds"] for r in sub)
            rep1 = sub[0]
            comp_toks = rep1["completion_tokens"]
            out_chars = rep1["output_chars"]
            tok_s = comp_toks / med_e2e if med_e2e > 0 else 0.0
            ch_s = out_chars / med_e2e if med_e2e > 0 else 0.0
            verifies = [
                r["spec_verify_ct"] for r in sub if r["spec_verify_ct"] is not None
            ]
            acc_lens = [
                r["accept_length"] for r in sub if r["accept_length"] is not None
            ]

            speedup = 1.0
            if cond_name != "baseline" and key in base_by_key:
                b_tok_s = base_by_key[key]["tokens_per_sec"]
                speedup = tok_s / b_tok_s if b_tok_s > 0 else 0.0

            row = {
                "item_id": item["item_id"],
                "category": item["category"],
                "language": item["language"],
                "condition": cond_name,
                "prompt_tokens": rep1["prompt_tokens"],
                "completion_tokens": comp_toks,
                "output_chars": out_chars,
                "median_e2e_s": round(med_e2e, 6),
                "median_wall_s": round(med_wall, 6),
                "tokens_per_char": rep1["tokens_per_char"],
                "tokens_per_sec": round(tok_s, 4),
                "chars_per_sec": round(ch_s, 4),
                "speedup": round(speedup, 4),
                "median_spec_verify_ct": round(statistics.median(verifies), 2)
                if verifies
                else None,
                "accept_length": round(statistics.median(acc_lens), 4)
                if acc_lens
                else None,
                "t2d_vocab_coverage": rep1["t2d_vocab_coverage"],
            }
            if cond_name == "baseline":
                base_by_key[key] = row
            per_item_rows.append(row)

    summary_rows: list[dict[str, Any]] = []
    languages = sorted({item["language"] for item in work_items})
    for lang in languages:
        base_sub = [
            r
            for r in per_item_rows
            if r["language"] == lang and r["condition"] == "baseline"
        ]
        base_agg_tok_s = sum(r["completion_tokens"] for r in base_sub) / max(
            sum(r["median_e2e_s"] for r in base_sub), 1e-9
        )
        base_agg_ch_s = sum(r["output_chars"] for r in base_sub) / max(
            sum(r["median_e2e_s"] for r in base_sub), 1e-9
        )
        for cond_name in cond_names:
            sub = [
                r
                for r in per_item_rows
                if r["language"] == lang and r["condition"] == cond_name
            ]
            tot_tok = sum(r["completion_tokens"] for r in sub)
            tot_ch = sum(r["output_chars"] for r in sub)
            tot_e2e = sum(r["median_e2e_s"] for r in sub)
            agg_tok_s = tot_tok / max(tot_e2e, 1e-9)
            agg_ch_s = tot_ch / max(tot_e2e, 1e-9)
            verifies = [
                r["median_spec_verify_ct"]
                for r in sub
                if r["median_spec_verify_ct"] is not None
            ]
            agg_accept_len = (
                tot_tok / sum(verifies) if verifies and sum(verifies) > 0 else 1.0
            )
            mean_accept_len = (
                statistics.mean(
                    r["accept_length"] for r in sub if r["accept_length"] is not None
                )
                if verifies
                else 1.0
            )
            t2d_vals = [
                r["t2d_vocab_coverage"]
                for r in sub
                if r["t2d_vocab_coverage"] is not None
            ]
            summary_rows.append(
                {
                    "language": lang,
                    "condition": cond_name,
                    "n_items": len(sub),
                    "total_completion_tokens": tot_tok,
                    "mean_tokens_per_char": round(
                        statistics.mean(r["tokens_per_char"] for r in sub), 4
                    ),
                    "agg_tokens_per_sec": round(agg_tok_s, 2),
                    "median_tokens_per_sec": round(
                        statistics.median(r["tokens_per_sec"] for r in sub), 2
                    ),
                    "agg_chars_per_sec": round(agg_ch_s, 2),
                    "median_chars_per_sec": round(
                        statistics.median(r["chars_per_sec"] for r in sub), 2
                    ),
                    "agg_speedup": round(agg_tok_s / base_agg_tok_s, 4),
                    "agg_chars_speedup": round(agg_ch_s / base_agg_ch_s, 4),
                    "median_speedup": round(
                        statistics.median(r["speedup"] for r in sub), 4
                    ),
                    "agg_accept_length": round(agg_accept_len, 4),
                    "mean_accept_length": round(mean_accept_len, 4),
                    "mean_t2d_vocab_coverage": round(statistics.mean(t2d_vals), 4)
                    if t2d_vals
                    else None,
                }
            )

    samples = [
        {
            "item_id": r["item_id"],
            "category": r["category"],
            "language": r["language"],
            "condition": r["condition"],
            "completion_tokens": r["completion_tokens"],
            "tokens_per_sec": r["tokens_per_sec"],
            "accept_length": r["accept_length"],
            "t2d_vocab_coverage": r["t2d_vocab_coverage"],
            "text": r["text"],
        }
        for r in all_raw
        if r["repeat"] == 1
    ]

    # Strip full text from raw CSV rows to keep CSVs compact
    raw_csv_rows = [{k: v for k, v in r.items() if k != "text"} for r in all_raw]

    payload = {
        "meta": {
            "task": task,
            "gpu_name": str(gpu_name),
            "gpu_vram_gb": float(gpu_vram_gb),
            "sglang_image": SGLANG_IMAGE_TAG,
            "target_model": target_model,
            "draft_model": draft_model,
            "enable_thinking": False,
            "temperature": 0.0,
            "batch_size": 1,
            "max_new_tokens": max_new_tokens,
            "repeats": repeats,
            "eagle_configs": [
                {
                    "name": c[0],
                    "spec_steps": c[1],
                    "spec_topk": c[2],
                    "spec_draft_tokens": c[3],
                }
                for c in configs
            ],
            "t2d_vocab_size": t2d_true_count,
            "baseline_server_info": base_res["server_info_summary"],
            "eagle3_runs": {
                er["condition"]: {
                    "server_info": er["server_info_summary"],
                    "meta_keys": er["sample_meta_keys"],
                    "metrics_before": er["metrics_before"],
                    "metrics_after": er["metrics_after"],
                    "log_accepts_tail": er["log_accepts"][-10:],
                    "cuda_graph_lines": er["cuda_graph_lines"],
                }
                for er in eagle_results
            },
        },
        "summary": summary_rows,
        "per_item": per_item_rows,
        "raw": raw_csv_rows,
        "samples": samples,
    }

    encoded = json.dumps(payload, ensure_ascii=False)
    runs_dir = Path(CACHE_DIR) / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    (runs_dir / f"{run_name}.json").write_text(encoded, encoding="utf-8")
    volume.commit()
    return encoded


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _parse_configs(spec: str) -> list[tuple[str, int, int, int]]:
    parsed: list[tuple[str, int, int, int]] = []
    for item in spec.split(","):
        cleaned = item.strip()
        if not cleaned:
            continue
        s, tk, dt = (int(x) for x in cleaned.split(":"))
        parsed.append((f"eagle3_s{s}_k{tk}_d{dt}", s, tk, dt))
    return parsed


@app.local_entrypoint()
def main(
    task: str = "mtbench",
    num_questions: int = 80,
    max_new_tokens: int = 1024,
    repeats: int = 1,
    configs: str = "3:1:4,5:4:8",
    out_prefix: str = "",
) -> None:
    """Run SGLang EAGLE-3 benchmark on Modal A100-40GB and save results locally."""
    prefix = out_prefix or f"eagle3_{task}"
    eagle_configs = _parse_configs(configs)
    encoded = run_sglang_benchmark.remote(
        task=task,
        num_questions=num_questions,
        max_new_tokens=max_new_tokens,
        repeats=repeats,
        eagle_configs=eagle_configs,
        run_name=prefix,
    )
    result = json.loads(encoded)
    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(out_dir / f"{prefix}_summary.csv", result["summary"])
    _write_csv(out_dir / f"{prefix}_per_item.csv", result["per_item"])
    _write_csv(out_dir / f"{prefix}_raw.csv", result["raw"])
    (out_dir / f"{prefix}_meta.json").write_text(
        json.dumps(result["meta"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / f"{prefix}_samples.json").write_text(
        json.dumps(result["samples"], ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\n=== SGLANG EAGLE-3 SUMMARY ===")
    for r in result["summary"]:
        print(
            f"{r['language']:>2} | {r['condition']:<8} | n={r['n_items']:2d} | "
            f"agg_tok/s={r['agg_tokens_per_sec']:6.2f} | med_tok/s={r['median_tokens_per_sec']:6.2f} | "
            f"agg_ch/s={r['agg_chars_per_sec']:6.1f} | speedup={r['agg_speedup']:.3f}x "
            f"(med={r['median_speedup']:.3f}x) | accept_len={r['agg_accept_length']:.3f} | "
            f"t2d_cov={r['mean_t2d_vocab_coverage']}"
        )
    print(f"\nSaved outputs to {out_dir}/{prefix}_*")
