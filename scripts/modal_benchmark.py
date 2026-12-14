"""Modal GPU benchmark for English vs. Urdu speculative decoding.

Compares target-only greedy decoding vs. Hugging Face assisted generation
(Qwen2.5-0.5B-Instruct draft -> Qwen2.5-3B-Instruct target, bf16 on L4).

Usage:
  # P0 smoke test (2 prompt pairs, short outputs)
  modal run scripts/modal_benchmark.py --smoke

  # P1 full benchmark (12 prompt pairs, 180 max tokens, 3 repeats)
  modal run scripts/modal_benchmark.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

APP_NAME = "urdu-speculative-benchmark"
VOLUME_NAME = "qwen25-hf-cache"
CACHE_DIR = "/cache/huggingface"

DEFAULT_DRAFT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_TARGET_MODEL = "Qwen/Qwen3-8B"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.6.0",
        "transformers==4.51.3",
        "accelerate==1.6.0",
        "huggingface_hub[hf_transfer]==0.30.2",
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


def _configure_pure_greedy(model: Any, tokenizer: Any) -> Any:
    """Return a clean pure-greedy GenerationConfig and pin the model's config."""
    from transformers import GenerationConfig

    raw_cfg = model.generation_config
    eos_token_id = raw_cfg.eos_token_id
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    bos_token_id = getattr(raw_cfg, "bos_token_id", None)

    greedy_cfg = GenerationConfig(
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        repetition_penalty=1.0,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        bos_token_id=bos_token_id,
    )
    model.generation_config = greedy_cfg
    return greedy_cfg


def _pin_draft_k(draft_model: Any, k: int) -> None:
    """Pin fixed draft length k on the assistant model's GenerationConfig."""
    gc = draft_model.generation_config
    gc.do_sample = False
    gc.temperature = None
    gc.top_p = None
    gc.top_k = None
    gc.repetition_penalty = 1.0
    gc.num_assistant_tokens = int(k)
    gc.num_assistant_tokens_schedule = "constant"
    gc.assistant_confidence_threshold = 0.0


def _longest_common_prefix(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


@app.function(
    image=image,
    gpu="L4",
    volumes={CACHE_DIR: volume},
    timeout=5400,
)
def run_benchmark_on_gpu(
    *,
    smoke: bool = True,
    k_values: list[int] | None = None,
    max_new_tokens: int | None = None,
    repeats: int | None = None,
    draft_model_id: str = DEFAULT_DRAFT_MODEL,
    target_model_id: str = DEFAULT_TARGET_MODEL,
    run_name: str = "smoke",
) -> str:
    """Run baseline + speculative decoding benchmark + exact teacher-forced acceptance."""
    from time import perf_counter

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from src.metrics import compute_generation_metrics, replay_greedy_speculation
    from src.prompts import SYSTEM_PROMPTS, get_prompts

    k_list = list(k_values) if k_values else [2, 4, 8]
    max_tokens = (
        max_new_tokens if max_new_tokens is not None else (64 if smoke else 180)
    )
    num_repeats = repeats if repeats is not None else (2 if smoke else 3)

    assert torch.cuda.is_available(), "CUDA GPU is required on Modal"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)

    print(
        f"[bench] GPU={gpu_name} ({gpu_vram_gb} GB) | torch={torch.__version__} | "
        f"transformers={transformers.__version__}"
    )
    print(
        f"[bench] Loading tokenizer & models: draft={draft_model_id}, target={target_model_id}"
    )

    tokenizer = AutoTokenizer.from_pretrained(target_model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    target_model = AutoModelForCausalLM.from_pretrained(
        target_model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    draft_model = AutoModelForCausalLM.from_pretrained(
        draft_model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()

    # Persist downloaded Hugging Face weights in the Modal Volume immediately.
    volume.commit()

    orig_target_cfg = target_model.generation_config.to_dict()
    orig_draft_cfg = draft_model.generation_config.to_dict()
    print(
        "[bench] Original generation_config sampling defaults: "
        f"target(do_sample={orig_target_cfg.get('do_sample')}, "
        f"temp={orig_target_cfg.get('temperature')}, "
        f"rep_pen={orig_target_cfg.get('repetition_penalty')}), "
        f"draft(do_sample={orig_draft_cfg.get('do_sample')}, "
        f"temp={orig_draft_cfg.get('temperature')}, "
        f"rep_pen={orig_draft_cfg.get('repetition_penalty')})"
    )

    target_vocab = int(target_model.config.vocab_size)
    draft_vocab = int(draft_model.config.vocab_size)
    print(f"[bench] Vocab sizes: target={target_vocab}, draft={draft_vocab}")
    if target_vocab != draft_vocab:
        raise ValueError(
            f"Vocab size mismatch: target={target_vocab} != draft={draft_vocab}"
        )

    target_greedy_cfg = _configure_pure_greedy(target_model, tokenizer)
    _configure_pure_greedy(draft_model, tokenizer)

    def format_inputs(language: str, user_prompt: str) -> dict[str, torch.Tensor]:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPTS[language]},
            {"role": "user", "content": user_prompt},
        ]
        template_kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if "qwen3" in target_model_id.lower():
            template_kwargs["enable_thinking"] = False
        rendered = tokenizer.apply_chat_template(messages, **template_kwargs)
        return tokenizer(rendered, add_special_tokens=False, return_tensors="pt").to(
            device
        )

    def run_single(
        inputs: dict[str, torch.Tensor],
        *,
        k: int | None,
        token_budget: int,
    ) -> tuple[list[int], float]:
        prompt_len = int(inputs["input_ids"].shape[-1])
        kwargs: dict[str, Any] = {
            "generation_config": target_greedy_cfg,
            "max_new_tokens": token_budget,
            "do_sample": False,
        }
        if k is not None:
            _pin_draft_k(draft_model, k)
            kwargs["assistant_model"] = draft_model

        with torch.inference_mode():
            torch.cuda.synchronize()
            t0 = perf_counter()
            out = target_model.generate(**inputs, **kwargs)
            torch.cuda.synchronize()
            elapsed = perf_counter() - t0

        gen_ids = out[0, prompt_len:].tolist()
        return gen_ids, elapsed

    def teacher_forced_draft_argmax(
        prompt_ids: torch.Tensor, target_gen_ids: list[int]
    ) -> list[int]:
        if not target_gen_ids:
            return []
        gen_tensor = torch.tensor(
            [target_gen_ids], dtype=prompt_ids.dtype, device=device
        )
        full_ids = torch.cat([prompt_ids, gen_tensor], dim=1)
        prompt_len = int(prompt_ids.shape[-1])
        gen_len = len(target_gen_ids)
        with torch.inference_mode():
            logits = draft_model(input_ids=full_ids, use_cache=False).logits
        # Position (prompt_len - 1 + i) predicts target_gen_ids[i].
        pred_slice = logits[0, prompt_len - 1 : prompt_len - 1 + gen_len]
        argmax_ids = pred_slice.argmax(dim=-1).tolist()
        del logits, pred_slice, full_ids, gen_tensor
        return argmax_ids

    # Warmup both baseline and speculative paths so CUDA kernels & caches are hot.
    print("[bench] Warming up CUDA kernels (baseline + speculative)...")
    warm_inputs = format_inputs("en", "Count from one to ten.")
    run_single(warm_inputs, k=None, token_budget=24)
    run_single(warm_inputs, k=k_list[0], token_budget=24)

    # Empirical verification check: count actual target forward passes vs replay on 1 prompt.
    sanity_k = 4 if 4 in k_list else k_list[0]
    sanity_prompt = get_prompts(smoke=True)[0]
    sanity_inputs = format_inputs("en", sanity_prompt.en)
    sanity_base_ids, _ = run_single(sanity_inputs, k=None, token_budget=32)
    sanity_draft_argmax = teacher_forced_draft_argmax(
        sanity_inputs["input_ids"], sanity_base_ids
    )
    sanity_replay = replay_greedy_speculation(
        sanity_base_ids, sanity_draft_argmax, k=sanity_k
    )

    target_forward_calls = 0

    def _count_forward(_module: Any, _args: Any) -> None:
        nonlocal target_forward_calls
        target_forward_calls += 1

    hook = target_model.register_forward_pre_hook(_count_forward)
    try:
        sanity_spec_ids, _ = run_single(sanity_inputs, k=sanity_k, token_budget=32)
    finally:
        hook.remove()

    print(
        f"[bench] Sanity hook (k={sanity_k}, tokens={len(sanity_base_ids)}): "
        f"actual_target_forwards={target_forward_calls}, "
        f"replay_verification_steps={sanity_replay.verification_steps}, "
        f"exact_token_match={sanity_spec_ids == sanity_base_ids}, "
        f"draft_cfg=(k={draft_model.generation_config.num_assistant_tokens}, "
        f"sched={draft_model.generation_config.num_assistant_tokens_schedule}, "
        f"conf={draft_model.generation_config.assistant_confidence_threshold})"
    )

    prompts = get_prompts(smoke=smoke)
    raw_rows: list[dict[str, Any]] = []
    per_prompt_rows: list[dict[str, Any]] = []
    samples: list[dict[str, Any]] = []

    for pair in prompts:
        for language in ("en", "ur"):
            user_prompt = pair.text_for(language)
            inputs = format_inputs(language, user_prompt)
            prompt_tokens = int(inputs["input_ids"].shape[-1])

            # 1) Baseline (target-only) repeats
            base_latencies: list[float] = []
            base_gen_ids: list[int] = []
            for rep in range(1, num_repeats + 1):
                gen_ids, elapsed = run_single(inputs, k=None, token_budget=max_tokens)
                if rep == 1:
                    base_gen_ids = gen_ids
                base_latencies.append(elapsed)
                base_text_rep = tokenizer.decode(
                    gen_ids, skip_special_tokens=True
                ).strip()
                m_rep = compute_generation_metrics(base_text_rep, len(gen_ids), elapsed)
                raw_rows.append(
                    {
                        "pair_id": pair.pair_id,
                        "category": pair.category,
                        "language": language,
                        "condition": "baseline",
                        "k": 0,
                        "repeat": rep,
                        "prompt_tokens": prompt_tokens,
                        "generated_tokens": m_rep.generated_tokens,
                        "output_chars": m_rep.output_chars,
                        "elapsed_seconds": round(elapsed, 6),
                        "tokens_per_char": round(m_rep.tokens_per_char, 6),
                        "tokens_per_sec": round(m_rep.tokens_per_sec, 4),
                        "chars_per_sec": round(m_rep.chars_per_sec, 4),
                    }
                )

            base_median = statistics.median(base_latencies)
            base_text = tokenizer.decode(base_gen_ids, skip_special_tokens=True).strip()
            base_metrics = compute_generation_metrics(
                base_text, len(base_gen_ids), base_median
            )

            # One teacher-forced draft pass on target's own output tokens -> exact greedy acceptance for all k.
            draft_argmax = teacher_forced_draft_argmax(
                inputs["input_ids"], base_gen_ids
            )

            per_prompt_rows.append(
                {
                    "pair_id": pair.pair_id,
                    "category": pair.category,
                    "language": language,
                    "condition": "baseline",
                    "k": 0,
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": base_metrics.generated_tokens,
                    "output_chars": base_metrics.output_chars,
                    "median_latency_s": round(base_median, 6),
                    "tokens_per_char": round(base_metrics.tokens_per_char, 6),
                    "tokens_per_sec": round(base_metrics.tokens_per_sec, 4),
                    "chars_per_sec": round(base_metrics.chars_per_sec, 4),
                    "speedup": 1.0,
                    "acceptance_rate": None,
                    "mean_accepted_per_step": None,
                    "mean_tokens_per_step": 1.0,
                    "position_match_rate": None,
                    "verification_steps": base_metrics.generated_tokens,
                    "exact_greedy_match": True,
                    "prefix_match_frac": 1.0,
                }
            )

            sample_entry: dict[str, Any] = {
                "pair_id": pair.pair_id,
                "category": pair.category,
                "language": language,
                "prompt": user_prompt,
                "prompt_tokens": prompt_tokens,
                "baseline_tokens": base_metrics.generated_tokens,
                "baseline_chars": base_metrics.output_chars,
                "baseline_text": base_text,
                "speculative": {},
            }

            # 2) Speculative decoding for each k
            for k in k_list:
                acc = replay_greedy_speculation(base_gen_ids, draft_argmax, k=k)
                spec_latencies: list[float] = []
                spec_gen_ids: list[int] = []
                for rep in range(1, num_repeats + 1):
                    gen_ids, elapsed = run_single(inputs, k=k, token_budget=max_tokens)
                    if rep == 1:
                        spec_gen_ids = gen_ids
                    spec_latencies.append(elapsed)
                    spec_text_rep = tokenizer.decode(
                        gen_ids, skip_special_tokens=True
                    ).strip()
                    m_rep = compute_generation_metrics(
                        spec_text_rep, len(gen_ids), elapsed
                    )
                    raw_rows.append(
                        {
                            "pair_id": pair.pair_id,
                            "category": pair.category,
                            "language": language,
                            "condition": f"spec_k{k}",
                            "k": k,
                            "repeat": rep,
                            "prompt_tokens": prompt_tokens,
                            "generated_tokens": m_rep.generated_tokens,
                            "output_chars": m_rep.output_chars,
                            "elapsed_seconds": round(elapsed, 6),
                            "tokens_per_char": round(m_rep.tokens_per_char, 6),
                            "tokens_per_sec": round(m_rep.tokens_per_sec, 4),
                            "chars_per_sec": round(m_rep.chars_per_sec, 4),
                        }
                    )

                spec_median = statistics.median(spec_latencies)
                spec_text = tokenizer.decode(
                    spec_gen_ids, skip_special_tokens=True
                ).strip()
                spec_metrics = compute_generation_metrics(
                    spec_text, len(spec_gen_ids), spec_median
                )
                # Speedup on throughput (tokens/sec ratio = baseline_time/spec_time when token counts match).
                speedup = spec_metrics.tokens_per_sec / base_metrics.tokens_per_sec
                lcp = _longest_common_prefix(base_gen_ids, spec_gen_ids)
                denom = max(len(base_gen_ids), len(spec_gen_ids), 1)
                exact_match = spec_gen_ids == base_gen_ids

                per_prompt_rows.append(
                    {
                        "pair_id": pair.pair_id,
                        "category": pair.category,
                        "language": language,
                        "condition": f"spec_k{k}",
                        "k": k,
                        "prompt_tokens": prompt_tokens,
                        "generated_tokens": spec_metrics.generated_tokens,
                        "output_chars": spec_metrics.output_chars,
                        "median_latency_s": round(spec_median, 6),
                        "tokens_per_char": round(spec_metrics.tokens_per_char, 6),
                        "tokens_per_sec": round(spec_metrics.tokens_per_sec, 4),
                        "chars_per_sec": round(spec_metrics.chars_per_sec, 4),
                        "speedup": round(speedup, 4),
                        "acceptance_rate": round(acc.acceptance_rate, 4),
                        "mean_accepted_per_step": round(acc.mean_accepted_per_step, 4),
                        "mean_tokens_per_step": round(acc.mean_tokens_per_step, 4),
                        "position_match_rate": round(acc.position_match_rate, 4),
                        "verification_steps": acc.verification_steps,
                        "exact_greedy_match": exact_match,
                        "prefix_match_frac": round(lcp / denom, 4),
                    }
                )
                sample_entry["speculative"][f"k{k}"] = {
                    "tokens": spec_metrics.generated_tokens,
                    "chars": spec_metrics.output_chars,
                    "speedup": round(speedup, 4),
                    "acceptance_rate": round(acc.acceptance_rate, 4),
                    "exact_greedy_match": exact_match,
                    "text": spec_text,
                }

            samples.append(sample_entry)
            print(
                f"[bench] Done {pair.pair_id} ({language}): "
                f"base={base_metrics.tokens_per_sec:.1f} tok/s "
                f"({base_metrics.chars_per_sec:.1f} ch/s, "
                f"{base_metrics.tokens_per_char:.3f} tok/ch)",
                flush=True,
            )

    # Aggregate summary per (language, condition)
    summary_rows: list[dict[str, Any]] = []
    conditions = ["baseline", *[f"spec_k{k}" for k in k_list]]
    for language in ("en", "ur"):
        for cond in conditions:
            subset = [
                r
                for r in per_prompt_rows
                if r["language"] == language and r["condition"] == cond
            ]
            k_val = subset[0]["k"]
            acc_vals = [
                r["acceptance_rate"] for r in subset if r["acceptance_rate"] is not None
            ]
            mean_acc_step = [
                r["mean_accepted_per_step"]
                for r in subset
                if r["mean_accepted_per_step"] is not None
            ]
            mean_tok_step = [r["mean_tokens_per_step"] for r in subset]
            pos_match = [
                r["position_match_rate"]
                for r in subset
                if r["position_match_rate"] is not None
            ]
            summary_rows.append(
                {
                    "language": language,
                    "condition": cond,
                    "k": k_val,
                    "n_prompts": len(subset),
                    "mean_generated_tokens": round(
                        statistics.mean(r["generated_tokens"] for r in subset), 2
                    ),
                    "mean_output_chars": round(
                        statistics.mean(r["output_chars"] for r in subset), 2
                    ),
                    "mean_tokens_per_char": round(
                        statistics.mean(r["tokens_per_char"] for r in subset), 4
                    ),
                    "median_tokens_per_sec": round(
                        statistics.median(r["tokens_per_sec"] for r in subset), 2
                    ),
                    "mean_tokens_per_sec": round(
                        statistics.mean(r["tokens_per_sec"] for r in subset), 2
                    ),
                    "median_chars_per_sec": round(
                        statistics.median(r["chars_per_sec"] for r in subset), 2
                    ),
                    "mean_chars_per_sec": round(
                        statistics.mean(r["chars_per_sec"] for r in subset), 2
                    ),
                    "median_speedup": round(
                        statistics.median(r["speedup"] for r in subset), 4
                    ),
                    "mean_speedup": round(
                        statistics.mean(r["speedup"] for r in subset), 4
                    ),
                    "mean_acceptance_rate": round(statistics.mean(acc_vals), 4)
                    if acc_vals
                    else None,
                    "mean_accepted_per_step": round(statistics.mean(mean_acc_step), 4)
                    if mean_acc_step
                    else None,
                    "mean_tokens_per_step": round(statistics.mean(mean_tok_step), 4),
                    "mean_position_match_rate": round(statistics.mean(pos_match), 4)
                    if pos_match
                    else None,
                    "exact_match_fraction": round(
                        statistics.mean(
                            1.0 if r["exact_greedy_match"] else 0.0 for r in subset
                        ),
                        4,
                    ),
                }
            )

    meta = {
        "smoke": smoke,
        "gpu_name": str(gpu_name),
        "gpu_vram_gb": float(gpu_vram_gb),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "draft_model": draft_model_id,
        "target_model": target_model_id,
        "dtype": "bfloat16",
        "enable_thinking": False if "qwen3" in target_model_id.lower() else None,
        "max_new_tokens": max_tokens,
        "repeats": num_repeats,
        "k_values": k_list,
        "sanity_hook": {
            "k": sanity_k,
            "baseline_tokens": len(sanity_base_ids),
            "actual_target_forwards": target_forward_calls,
            "replay_verification_steps": sanity_replay.verification_steps,
            "exact_token_match": sanity_spec_ids == sanity_base_ids,
        },
    }

    payload = {
        "meta": meta,
        "summary": summary_rows,
        "per_prompt": per_prompt_rows,
        "raw": raw_rows,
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


@app.local_entrypoint()
def main(
    smoke: bool = False,
    k: str = "1,2,3,4",
    max_new_tokens: int = 0,
    repeats: int = 0,
    out_prefix: str = "",
    draft_model: str = DEFAULT_DRAFT_MODEL,
    target_model: str = DEFAULT_TARGET_MODEL,
) -> None:
    """Run benchmark on Modal L4 and save CSV/JSON outputs locally in results/."""
    k_values = [int(item.strip()) for item in k.split(",") if item.strip()]
    token_override = max_new_tokens if max_new_tokens > 0 else None
    repeats_override = repeats if repeats > 0 else None

    prefix = out_prefix or ("smoke" if smoke else "benchmark")
    encoded = run_benchmark_on_gpu.remote(
        smoke=smoke,
        k_values=k_values,
        max_new_tokens=token_override,
        repeats=repeats_override,
        draft_model_id=draft_model,
        target_model_id=target_model,
        run_name=prefix,
    )
    result = json.loads(encoded)

    out_dir = REPO_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(out_dir / f"{prefix}_raw.csv", result["raw"])
    _write_csv(out_dir / f"{prefix}_per_prompt.csv", result["per_prompt"])
    _write_csv(out_dir / f"{prefix}_summary.csv", result["summary"])
    (out_dir / f"{prefix}_samples.json").write_text(
        json.dumps(
            {"meta": result["meta"], "samples": result["samples"]},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== SUMMARY ===")
    for row in result["summary"]:
        print(
            f"{row['language']:>2} | {row['condition']:<8} | "
            f"tok/ch={row['mean_tokens_per_char']:.3f} | "
            f"tok/s={row['median_tokens_per_sec']:6.1f} | "
            f"ch/s={row['median_chars_per_sec']:6.1f} | "
            f"speedup={row['median_speedup']:.3f}x | "
            f"acc={row['mean_acceptance_rate']} | "
            f"acc/step={row['mean_accepted_per_step']} | "
            f"exact={row['exact_match_fraction']}"
        )

    print(f"\nSaved outputs to {out_dir}/{prefix}_*")
