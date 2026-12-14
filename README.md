# Does Speculative Decoding Help Urdu as Much as English?

**DSAI-6810 "LLMs in Production" — Final Project (Utah State University)**

An empirical benchmark, production FastAPI serving pipeline on Modal, language-aware speculative router, and live Gradio demo measuring whether Hugging Face assisted generation (speculative decoding) delivers comparable speedups for **Urdu** versus **English**.

---

## Research Question & Hypotheses

Speculative decoding uses a small **draft** model to propose $k$ tokens that a larger **target** model verifies in one batched forward pass. For non-Latin, lower-resource scripts like Urdu (Nastaliq / Arabic script), three effects can compound against user-perceived latency:

1. **Tokenizer fertility tax:** Subword tokenizers split Urdu into far more tokens per character than English, so equal `tokens/sec` produces far fewer user-facing `chars/sec`.
2. **Lower draft acceptance:** Small draft models are disproportionately weaker on low-resource languages, causing more rejections per verification step.
3. **Lower end-to-end speedup (or slowdown):** Lower acceptance combined with eager draft-model dispatch overhead pushes wall-clock speedup lower — or below `1.0×` break-even.

---

## System Architecture

```text
Browser ──▶ Gradio UI (local 127.0.0.1:7860, src/frontend.py)
               │  HTTPS (src/api_client.py)
               ▼
Modal FastAPI Service (scripts/modal_api.py + src/server.py)
  ├── GET  /health    -> GPU metadata, loaded models, active router policy
  └── POST /generate  -> LanguageAwareRouter (src/router.py)
                            ├── Arabic/Urdu script ratio detection (src/metrics.py)
                            └── Qwen/Qwen3-0.6B (draft) -> Qwen/Qwen3-8B (target)
                                NVIDIA L4 (24 GB VRAM), bf16, Modal Volume cache
```

| Module | Responsibility |
|---|---|
| `src/prompts.py` | 12 semantically matched English/Urdu open-ended prompt pairs + matched system prompts |
| `src/metrics.py` | Arabic/Urdu script ratio detector, throughput/fertility calculators, exact greedy acceptance replay |
| `src/router.py` | P1-calibrated `LanguageAwareRouter` (`auto` / `baseline` / `speculative`) |
| `src/schemas.py` | Pydantic v2 request/response contracts for `/health` and `/generate` |
| `src/server.py` | FastAPI app factory decoupled from GPU runtime for deterministic CI tests |
| `src/api_client.py` | `httpx` client wrapping the deployed Modal endpoints |
| `src/frontend.py` | Gradio side-by-side EN vs. UR and Baseline vs. Speculative vs. Auto demo |
| `scripts/modal_benchmark.py` | Modal L4 benchmark runner (warmup, CUDA sync, exact teacher-forced acceptance) |
| `scripts/modal_api.py` | Deployed Modal FastAPI app sharing the `qwen25-hf-cache` Modal Volume |
| `scripts/plot_results.py` | Generates the 4 report figures in `results/figures/` |
| `scripts/smoke_api.py` | End-to-end live verification client against the deployed Modal URL |

---

## Hardware & Model Selection

* **Compute & Serving:** Modal **NVIDIA L4 (23.71 GB VRAM, Ada Lovelace, native `bf16`)**, `torch 2.6.0+cu124`, `transformers 4.51.3`, `accelerate 1.6.0`. Weights are cached in Modal Volume `qwen25-hf-cache` (`/cache/huggingface`) so benchmark runs and API cold starts load from volume rather than re-downloading.
* **Finalized Model Pair:** `Qwen/Qwen3-0.6B` (draft, 28 layers, ~1.2 GB `bf16`) → `Qwen/Qwen3-8B` (target, 36 layers, ~16.4 GB `bf16`), with `enable_thinking=False` in `apply_chat_template`.
  * **Exact vocabulary match:** Both share `vocab_size = 151,936` (unlike `Qwen2.5-0.5B` vs. `Qwen2.5-7B`, which mismatch at `151,936` vs. `152,064`).
  * **Peak VRAM on L4:** `17.89 GB / 23.71 GB`, leaving comfortable KV-cache headroom.
* **Why we upgraded from the initial `Qwen2.5-0.5B-Instruct → Qwen2.5-3B-Instruct` pilot:**
  1. On our P0 smoke test (`results/smoke_summary.csv`), `Qwen2.5-3B` produced broken/garbled Urdu, and `0.5B` (24 layers) vs. `3B` (36 layers) had a draft-to-target eager step latency ratio of $c \approx 0.50$, causing severe slowdowns on *both* languages (`0.863×` EN / `0.793×` UR at `k=2`, down to `0.491×` / `0.447×` at `k=8`).
  2. Upgrading to `Qwen3-0.6B → Qwen3-8B` (13.3× parameter ratio) produced fluent, grammatical Urdu and lifted English `k=1` near break-even while fitting on the same L4 GPU.

---

## Experimental Methodology & Controls

To prevent silent measurement artifacts:

1. **Pure greedy decoding forced on both models:** Qwen's default `generation_config.json` enables sampling (`Qwen3`: `do_sample=True, temperature=0.6`; `Qwen2.5`: `do_sample=True, temperature=0.7, repetition_penalty=1.05/1.1`). Both target and draft configs are reset to `do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0`.
2. **Fixed draft length pinned:** Set `num_assistant_tokens=k`, `num_assistant_tokens_schedule="constant"`, and `assistant_confidence_threshold=0.0` directly on `draft_model.generation_config`. Verified before timing via a PyTorch `register_forward_pre_hook` on `target_model` confirming actual target forward passes match the replayed verification step count.
3. **Exact greedy acceptance via teacher-forced replay:** Rather than estimating acceptance from timings, we run one teacher-forced forward pass of `draft_model` on `[prompt_ids, target_gen_ids]`, take `argmax` at positions `[P-1 .. P+T-2]`, and replay the exact accept/reject walk for each `k ∈ {1, 2, 3, 4}` (`src/metrics.py::replay_greedy_speculation`). We report both per-token acceptance rate and Spec-Bench's **mean accepted tokens per verification step** ($\tau$).
4. **CUDA warmup & median timing:** Warm up both baseline and speculative paths before timing; wrap every timed `generate()` call with `torch.cuda.synchronize()` before and after; run **3 repeats** per `(prompt, language, condition)` and report the **median** latency.
5. **Known `bf16` limitation documented:** Under greedy `bf16` speculative decoding, `exact_match_fraction` is `< 1.0` (`0.17–0.42` across 180-token sequences). This is a well-known numerical non-determinism effect: verifying $k+1$ tokens in one cuBLAS matmul uses a different floating-point reduction order than single-token decoding, occasionally flipping near-tie top-1/top-2 logits.

---

## Key Results (P1 Full Benchmark: 12 Matched EN/UR Pairs, `max_new_tokens=180`, 3 Repeats)

Source CSVs: [`results/benchmark_summary.csv`](results/benchmark_summary.csv), [`results/benchmark_per_prompt.csv`](results/benchmark_per_prompt.csv), [`results/benchmark_raw.csv`](results/benchmark_raw.csv), and generated texts in [`results/benchmark_samples.json`](results/benchmark_samples.json).

### Summary Table — `Qwen/Qwen3-0.6B` → `Qwen/Qwen3-8B` (NVIDIA L4, `bf16`, `enable_thinking=False`)

| Lang | Condition | Mean tok/char | Median tok/s | Median chars/s | Median Speedup | Prompts > 1.0× | Mean Acceptance Rate | Mean Accepted / Step ($\tau$) | Mean Tokens / Step | Exact Match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **EN** | `baseline` | `0.188` | `14.86` | **`81.20`** | `1.000×` | — | — | — | `1.00` | `1.00` |
| **EN** | `spec_k1` | `0.187` | `14.00` | `77.21` | **`0.941×`** | `2 / 12` | **`66.7%`** | `0.67` | `1.66` | `0.25` |
| **EN** | `spec_k2` | `0.186` | `13.26` | `73.41` | `0.892×` | `1 / 12` | `56.9%` | `1.13` | `2.13` | `0.33` |
| **EN** | `spec_k3` | `0.188` | `11.67` | `65.60` | `0.785×` | `0 / 12` | `48.1%` | `1.44` | `2.43` | `0.17` |
| **EN** | `spec_k4` | `0.187` | `10.61` | `60.11` | `0.715×` | `0 / 12` | `41.0%` | `1.63` | `2.62` | `0.25` |
| **UR** | `baseline` | `0.697` | `14.78` | **`21.51`** | `1.000×` | — | — | — | `1.00` | `1.00` |
| **UR** | `spec_k1` | `0.688` | `13.64` | `19.94` | **`0.924×`** | `0 / 12` | **`60.4%`** | `0.60` | `1.60` | `0.00` |
| **UR** | `spec_k2` | `0.691` | `12.51` | `18.41` | `0.848×` | `0 / 12` | `49.0%` | `0.98` | `1.97` | `0.25` |
| **UR** | `spec_k3` | `0.693` | `11.05` | `16.04` | `0.750×` | `0 / 12` | `40.4%` | `1.20` | `2.20` | `0.42` |
| **UR** | `spec_k4` | `0.691` | `9.74` | `14.29` | `0.658×` | `0 / 12` | `33.9%` | `1.35` | `2.34` | `0.42` |

### Key Findings

1. **Massive tokenizer fertility tax (`3.71×` on outputs, `2.42×` on prompts):**
   * Matched prompts averaged `150.1` tokens in Urdu vs. `61.9` in English (**`2.42×`** — closely aligned with the public `~2.72×` Qwen2.5 parallel-sentence benchmark).
   * Generated outputs averaged `0.697 tok/char` in Urdu vs. `0.188 tok/char` in English (**`3.71×`**). Even at identical token throughput (`~14.8 tok/s`), Urdu users receive **`21.5 chars/s` vs. `81.2 chars/s`** (**`3.78×` slower**) before speculative decoding is even enabled.
2. **Consistent draft acceptance drop in Urdu (`-6.3` to `-7.8` percentage points):**
   * Across all four draft lengths, `Qwen3-0.6B` agrees less often with `Qwen3-8B` in Urdu (`60.4%` vs. `66.7%` at `k=1`; `33.9%` vs. `41.0%` at `k=4`), lowering mean accepted tokens per verification step from `1.63` (EN) to `1.35` (UR) at `k=4`.
3. **Honest negative wall-clock speedup under eager HF `transformers` — and why it happens:**
   * Neither language breaks even at the median (`EN k=1: 0.941×`, `UR k=1: 0.924×`), and Urdu degrades faster as $k$ grows (`0.658×` vs. `0.715×` at `k=4`, pushing Urdu down to **`14.3 chars/s`**).
   * **Root cause (draft-to-target latency ratio $c$):** Under Leviathan et al.'s speedup model $\text{Speedup}(k) \approx \frac{1 + \tau(k)}{1 + k \cdot c}$, `Qwen3-0.6B` still executes **28 transformer layers** per draft token vs. `Qwen3-8B`'s **36 layers**. In eager PyTorch HF assisted generation, Python dispatch and kernel-launch overhead keep each draft step at ~28 ms vs. ~67 ms for target verification ($c \approx 0.43$), preventing `~60–67%` acceptance from overcoming draft + bookkeeping overhead.

### When Speculation Backfires Even Harder (`Qwen2.5-0.5B → 3B` Pilot)

From our P0 smoke test (`results/smoke_summary.csv`, 2 prompt pairs, `max_new_tokens=64`, L4 `bf16`), a smaller target makes $c \approx 0.50$ worse:

| Lang | Baseline tok/s (chars/s) | `spec_k2` Speedup (Acc) | `spec_k4` Speedup (Acc) | `spec_k8` Speedup (Acc) |
|---|---:|---:|---:|---:|
| **EN** | `22.0` (`125.0`) | `0.863×` (`57.2%`) | `0.763×` (`44.4%`) | `0.491×` (`25.7%`) |
| **UR** | `22.3` (`35.0`) | `0.793×` (`46.8%`) | `0.621×` (`32.4%`) | `0.447×` (`21.9%`) |

### Benchmark Figures

| Speedup vs. Draft Length `k` | Exact Greedy Acceptance & $\tau$ vs. `k` |
|---|---|
| ![Speedup vs k](results/figures/benchmark_speedup_vs_k.png) | ![Acceptance vs k](results/figures/benchmark_acceptance_vs_k.png) |

| User-Facing Output Speed (`chars/sec`) | Tokenizer Fertility Tax (`tokens/char`) |
|---|---|
| ![Chars per sec](results/figures/benchmark_chars_per_sec.png) | ![Tokens per char](results/figures/benchmark_tokens_per_char.png) |

---

## Language-Aware Speculative Router & Sampling Strategy

### Router Policy (`src/router.py`)

* Computes `arabic_script_ratio(prompt)` across Unicode Arabic/Urdu blocks (`U+0600–U+06FF`, `U+0750–U+077F`, `U+08A0–U+08FF`, `U+FB50–U+FDFF`, `U+FE70–U+FEFF`), classifying prompts with ratio `≥ 0.25` as Urdu (`ur`) and others as English (`en`).
* **P1-calibrated `auto` mode:** Because neither English (`0.941×` median best) nor Urdu (`0.924×` median best, `0/12` prompts `> 1.0×`) achieved net speedup on eager HF on L4, the production router honestly routes both languages to `baseline` in `auto` mode — preventing a `7.6%–34.2%` latency regression on Urdu and a `5.9%–28.5%` regression on English — while reporting the exact measured rationale on every call.
* **Explicit override & pluggable policy:** Callers can pass `mode="speculative"` with any `k ∈ [1, 16]` (default `k=1`, the least-overhead setting measured in P1) to inspect speculative behavior live. Updating `RouterPolicy` enables speculative decoding selectively (e.g., EN-only) whenever deployed on a lower-$c$ CUDA-graphed or vLLM backend.

### Sampling Method

* **Benchmark & API default — Greedy (`do_sample=False`):** Chosen for the benchmark because deterministic target sequences allow exact, variance-free single-pass teacher-forced acceptance replay (`replay_greedy_speculation`) and apples-to-apples timing comparisons across matched EN/UR prompts.
* **Production stochastic sampling (`do_sample=True`):** Supported on `POST /generate` via `temperature ∈ (0, 2]` (default `0.7`) and `top_p ∈ (0, 1]` (default `0.9`) nucleus sampling, forwarded identically to both target and draft models so HF assisted generation applies Leviathan et al.'s distribution-preserving rejection sampling.

---

## Deployed Production API (Modal FastAPI)

**Live Base URL:**
`https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1.us-east.modal.run`

### Endpoints

* `GET /health` — Returns GPU info, precision, loaded target/draft model IDs, and the active `router_policy`.
* `POST /generate` — Request body (`src/schemas.py::GenerateRequest`):

```json
{
  "prompt": "دو جملوں میں بتائیں کہ سولر پینل بجلی کیسے بناتے ہیں۔",
  "mode": "auto",
  "k": null,
  "max_new_tokens": 180,
  "do_sample": false,
  "temperature": 0.7,
  "top_p": 0.9
}
```

Example `curl` calls:

```bash
export MODAL_API_URL="https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1.us-east.modal.run"

# 1. Health & router policy
curl -s "$MODAL_API_URL/health" | jq .

# 2. Auto-routed Urdu prompt (greedy)
curl -s -X POST "$MODAL_API_URL/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"دو جملوں میں بتائیں کہ سولر پینل بجلی کیسے بناتے ہیں۔","mode":"auto","max_new_tokens":128}' | jq .

# 3. Forced speculative English prompt with nucleus sampling
curl -s -X POST "$MODAL_API_URL/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explain solar panels briefly.","mode":"speculative","k":2,"do_sample":true,"temperature":0.7,"top_p":0.9}' | jq .
```

Example response shape:

```json
{
  "text": "سولر پینل میں سورج کی روشنی کو برقی طاقت میں تبدیل کیا جاتا ہے۔...",
  "stats": {
    "prompt_tokens": 71,
    "generated_tokens": 64,
    "output_chars": 98,
    "latency_seconds": 4.321,
    "tokens_per_sec": 14.81,
    "chars_per_sec": 22.68,
    "tokens_per_char": 0.6531,
    "sampling_method": "greedy"
  },
  "routing": {
    "requested_mode": "auto",
    "resolved_path": "baseline",
    "k": null,
    "detected_language": "ur",
    "arabic_script_ratio": 1.0,
    "reason": "Auto-routed ur prompt (Arabic-script ratio=1.00) to baseline decoding: P1 L4 benchmark (n=12): best median speedup was 0.924x at k=1 (60.4% acceptance, 0/12 prompts > 1.0x) atop a 3.71x tokens/char fertility tax; baseline avoids 7.6%-34.2% extra slowdown."
  },
  "models": {
    "target": "Qwen/Qwen3-8B",
    "draft": "Qwen/Qwen3-0.6B"
  }
}
```

---

## How to Run, Deploy & Demo

### Local Setup & CI Checks (No GPU Required)

```bash
uv sync --group dev
make lint        # uv run ruff check . && uv run ruff format --check .
make test        # uv run pytest (100% coverage on src/ using mocked runtimes)
```

### Modal Benchmark & Plotting

```bash
# Authenticate Modal once
uv tool install "modal[api-proxy-support]"
modal setup

# P0 smoke test (2 pairs) & P1 full benchmark (12 pairs, run inside tmux)
make smoke
make benchmark
make plot
```

### Modal Deployment & Pre-Demo Warm Container

```bash
# Standard scale-to-zero deployment (saves credits when idle)
make deploy

# Keep 1 L4 container warm right before the live demo (zero cold start)
make deploy-warm

# Verify live endpoints end-to-end
MODAL_API_URL="https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1.us-east.modal.run" make smoke-api

# After the demo, return to scale-to-zero:
make deploy
```

### Live Gradio Demo (`src/frontend.py`)

Reuses the clean Gradio Blocks UI conventions from Assignment 11 with two live tabs:
1. **English vs. Urdu (Side-by-Side):** Runs any matched EN/UR prompt pair (with RTL Urdu rendering), showing per-language `tok/s`, `chars/s`, `tok/char`, router decision, and the live EN/UR gap summary.
2. **Baseline vs. Speculative vs. Auto:** Runs all three modes on one prompt side-by-side and reports live speedup vs. baseline.

```bash
# Run in tmux on the lab server (pre-configured with the deployed Modal URL)
tmux new -s demo "make demo"

# Forward port 7860 over SSH to view locally at http://127.0.0.1:7860
ssh -L 7860:127.0.0.1:7860 <user>@<lab-server-address>
```

---

## Related Work & Positioning

* **Yi et al. (2024), *"Towards Fast Multilingual LLM Inference"*** ([Multilingual-SpecBench](https://github.com/Kthyeon/Multilingual-SpecBench)): Evaluates speculative decoding across multiple languages using wall-clock speedup and mean accepted tokens per step ($\tau$). We adopt those core metrics without inheriting EAGLE/Medusa-specific harness overhead.
* **Paudel et al. (2026), *"Speculative Decoding Across Languages"*** (`arXiv:2605.30580`): Benchmarks `Qwen 3.5` (9B/0.8B) across 11 languages (excluding Urdu; code unreleased), reporting modest baseline translation speedups (`~1.02×`), recovery to `~1.28×` with a distilled draft model, and noting that ultra-fast n-gram drafters can beat neural drafts despite lower acceptance. Our `Qwen3-0.6B → 8B` findings (`0.941×` EN / `0.924×` UR under eager HF) align closely with their small baseline gains and highlight the dominance of draft latency ratio $c$.
* **Adaptive / Multilingual Speculative Methods:** **AdaSpec** (AAAI) and **UniSpec** (ACL 2026) improve multilingual draft alignment and adaptive draft selection.
* **Our Gap & Contribution:** First controlled **Urdu vs. English** speculative decoding evaluation combining tokenizer fertility (`tokens/char`), user-facing speed (`chars/sec`), and exact teacher-forced acceptance replay, paired with a **deployed Modal FastAPI service**, a **benchmark-calibrated language-aware router**, and an interactive **Gradio demo**.

### Future Work (P5 Stretch Directions)

1. **Lower-$c$ serving backend (vLLM / CUDA graphs):** Eliminate the ~25 ms eager Python dispatch penalty on the 28-layer draft model so English crosses cleanly into positive speedup while evaluating whether Urdu still trails enough to warrant language-selective routing.
2. **Distilled Urdu Draft LoRA:** Fine-tune a lightweight LoRA on `Qwen3-0.6B` using `Qwen3-8B` Urdu completions to close the `6–8 pp` Urdu acceptance gap.
3. **Count-based Urdu n-gram drafter:** Following Paudel et al., test a sub-millisecond bigram/prompt-lookup drafter for Urdu where $c \approx 0$ can deliver net speedup even at low acceptance.
