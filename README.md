# Does Speculative Decoding Help Urdu as Much as English?

**DSAI-6810 "LLMs in Production" — Final Project (Utah State University)**

An empirical benchmark, mechanistic root-cause study, production Modal FastAPI service, language-aware speculative router, and live Gradio demo evaluating speculative decoding for **Urdu** versus **English** across two serving regimes:

1. **Eager Hugging Face `transformers` assisted generation** (`Qwen3-0.6B → Qwen3-8B` and `Qwen2.5-0.5B → 3B` on Modal `NVIDIA L4`).
2. **Production SGLang + EAGLE-3 tree decoding** (`Qwen3-8B` + `AngelSlim/Qwen3-8B_eagle3` on Modal `NVIDIA A100-40GB`), first reproducing AngelSlim's published English MT-bench benchmark and then running the exact same server on matched English/Urdu prompts.

---

## Executive Summary of Findings

| Finding | Measured Evidence |
|---|---|
| **1. Tokenizer Fertility Tax** | Urdu uses **`3.71×`** more tokens/character on outputs (`0.697` vs. `0.188 tok/char`) and **`2.42×`** more tokens on matched prompts (`150.1` vs. `61.9`, consistent with the published `~2.72×` Qwen2.5 parallel-sentence reference). Even without speculation on A100-40GB, Urdu users get **`108.9 chars/s`** vs. English **`404.2 chars/s`** (`3.71×` slower). |
| **2. Published EAGLE-3 Reproduced (English)** | On all 80 MT-bench questions (`Qwen/Qwen3-8B` + `AngelSlim/Qwen3-8B_eagle3`, `enable_thinking=False`, `temp=0`, `batch=1`, SGLang A100-40GB): linear `3:1:4` matches AngelSlim's published acceptance length (`1.959` vs. `1.97`, **-0.6%**), and SGLang's EAGLE-3 tree (`5:4:8`) reaches **`1.59×` agg / `1.61×` med speedup** (`119.1` vs. `74.8 tok/s`, **`accept_len = 2.402`**). Our 12 English prompts behave identically (**`1.603×`**, **`accept_len = 2.462`**). |
| **3. EAGLE-3 Collapses on Urdu (`0.70×` Slowdown!)** | On the exact same SGLang EAGLE-3 (`5:4:8`) server, Urdu collapses from **`108.9 → 75.5 chars/s`** (**`0.699×`**, a **30.1% slowdown**) with **`accept_len = 1.058`** (per-position acceptance: `4.1% → 0.0% → 0.0%` vs. English `56.6% → 27.5% → 14.5%`), widening the user-facing gap to **`8.56×`** (`646.6` vs. `75.5 chars/s`). |
| **4. Mechanistic Root Cause (`t2d` Draft-Vocab Truncation)** | EAGLE-3 prunes its 1-layer draft LM head from `151,936` target tokens down to the **`32,000` most frequent training tokens** (`t2d` mask). We measured `t2d` coverage directly: **`98.1%`** of English output tokens fall inside EAGLE-3's draft vocab, versus **only `18.5%`** of Urdu output tokens — making **81.5% of Urdu tokens mathematically impossible to draft**. |
| **5. Language-Aware Production Fix** | Our deployed Modal FastAPI service co-hosts SGLang Vanilla (`:30001`) and SGLang EAGLE-3 `5:4:8` (`:30002`) on one A100-40GB behind a zero-latency Arabic-script router (`src/router.py`): English gets **`1.60×`** EAGLE-3 (`647 chars/s`) while Urdu routes to Vanilla SGLang (`109 chars/s`, **`+44%` faster** than blind EAGLE-3). |
| **6. Eager HF Assisted Generation Lesson** | Under eager PyTorch HF (`Qwen3-0.6B → 8B` on L4, 28 draft layers vs. 36 target layers), Python dispatch overhead keeps draft/target cost ratio at $c \approx 0.43$, so **neither** language beats `1.0×` at the median (`EN 0.941×`, `UR 0.924×` at `k=1`), and `Qwen2.5-0.5B → 3B` (`c ≈ 0.50`) drops to `0.86×` EN / `0.79×` UR (`k=2`). Serving-engine draft cost $c$ and draft-vocab coverage both gate real-world multilingual speedups. |

---

## System Architecture

```text
Browser ──▶ Gradio UI (local 127.0.0.1:7860, src/frontend.py)
               │  HTTPS (src/api_client.py)
               ▼
Modal FastAPI Service (scripts/modal_sglang_api.py + src/server.py, 1× NVIDIA A100-40GB)
  ├── GET  /health    -> GPU metadata, models, active P5 router policy
  └── POST /generate  -> LanguageAwareRouter (src/router.py)
                            ├── Arabic/Urdu script ratio detection (src/metrics.py)
                            ├── English / speculative -> SGLang EAGLE-3 :30002 (5:4:8, 1.60×)
                            └── Urdu / baseline       -> SGLang Vanilla :30001 (avoids -30% slowdown)
                                (Weights cached in Modal Volume `qwen25-hf-cache`)
```

| File | Purpose |
|---|---|
| `src/prompts.py` | 12 semantically matched English/Urdu open-ended prompt pairs + language-matched system prompts |
| `src/metrics.py` | Arabic/Urdu Unicode script ratio detector, throughput/fertility metrics, exact greedy acceptance replay |
| `src/router.py` | Benchmark-calibrated `LanguageAwareRouter` (`auto` / `baseline` / `speculative`) |
| `src/schemas.py` | Pydantic v2 request/response schemas for `/health` and `/generate` (including live `accept_length`) |
| `src/server.py` | FastAPI app factory decoupled from GPU runtime for deterministic 100%-coverage CI tests |
| `src/api_client.py` | `httpx` client wrapping the deployed Modal API |
| `src/frontend.py` | Gradio side-by-side EN vs. UR and Baseline vs. Speculative vs. Auto demo |
| `scripts/modal_sglang_eagle3.py` | Modal A100-40GB SGLang EAGLE-3 benchmark (MT-bench 80q + EN/UR 12 pairs + `t2d` coverage) |
| `scripts/modal_sglang_api.py` | Production Modal FastAPI deployment co-hosting SGLang Vanilla + EAGLE-3 (`5:4:8`) on one A100-40GB |
| `scripts/modal_benchmark.py` | P0/P1 Modal L4 Hugging Face eager assisted-generation benchmark (with teacher-forced replay) |
| `scripts/modal_api.py` | Legacy P2 Modal L4 HF FastAPI deployment (preserved) |
| `scripts/plot_eagle3.py` | Generates the 4 P5 EAGLE-3 figures (`results/figures/eagle3_*.png`) |
| `scripts/plot_results.py` | Generates the 4 P1 HF figures (`results/figures/benchmark_*.png`) |
| `scripts/smoke_api.py` | Live end-to-end verification client against the deployed Modal URL |
| `data/mt_bench_questions.jsonl` | Official FastChat 80-question MT-bench dataset |

---

## Part 1 — Production SGLang + EAGLE-3 Benchmark (Modal `A100-40GB`, `bf16`)

* **Hardware & Stack:** Modal `NVIDIA A100-SXM4-40GB (42.43 GB)`, `lmsysorg/sglang:v0.5.2-cu126`, CUDA graphs enabled (`cuda graph: True`), `bfloat16`, `enable_thinking=False`, `temperature=0.0`, `batch_size=1`, `/flush_cache` between repeats.
* **Models:** `Qwen/Qwen3-8B` (36 layers, `vocab_size=151,936`) + `AngelSlim/Qwen3-8B_eagle3` (1 transformer layer, `draft_vocab_size=32,000` via `t2d`).

### Step 1: MT-Bench Reproduction vs. Published Benchmarks (80 Questions, `max_new_tokens=1024`)

Source: [`results/eagle3_mtbench_summary.csv`](results/eagle3_mtbench_summary.csv), [`results/eagle3_mtbench_per_item.csv`](results/eagle3_mtbench_per_item.csv).

| Setup | Engine / GPU | Baseline tok/s | EAGLE-3 tok/s | Speedup | Accept Length | `t2d` Vocab Coverage |
|---|---|---:|---:|---:|---:|---:|
| **Published: AngelSlim** (`num_spec=2`, linear) | vLLM (H20/H100) | `153.81` | `258.20` | **`1.68×`** | **`1.97`** | — |
| **Published: RedHat** (`eagle3`, `num_spec=3`) | vLLM (A100) | — | — | — | `2.2–2.8` | — |
| **Ours: SGLang Linear** (`steps=3, topk=1, draft=4`) | SGLang (`A100-40GB`) | `74.80` | `108.19` | `1.45×` (med `1.44×`) | **`1.959`** (*-0.6%*) | `96.1%` |
| **Ours: SGLang Tree** (`steps=5, topk=4, draft=8`) | SGLang (`A100-40GB`) | `74.80` | **`119.12`** | **`1.59×`** (med **`1.61×`**) | **`2.402`** | `96.0%` |

*(Note: A100-40GB has `1.55 TB/s` memory bandwidth vs. H100's `3.35 TB/s`, so `74.8 tok/s` baseline represents ~79% of A100-40GB's `~95 tok/s` hardware ceiling for 16.4 GB `bf16` weights. Category speedups on `5:4:8` ranged from `1.29×` on `roleplay` up to `1.73×` `coding`, `1.80×` `math`, and `1.83×` `extraction`.)*

### Step 2: Matched English vs. Urdu Benchmark (12 Pairs, `max_new_tokens=180`, 3 Repeats)

Source: [`results/eagle3_en_ur_summary.csv`](results/eagle3_en_ur_summary.csv), [`results/eagle3_en_ur_per_item.csv`](results/eagle3_en_ur_per_item.csv), [`results/eagle3_en_ur_raw.csv`](results/eagle3_en_ur_raw.csv).

| Lang | Condition | Mean tok/char | Agg tok/s | Agg chars/s | Speedup | Accept Length | `t2d` 32k Vocab Coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| **EN** | `baseline` (Vanilla SGLang) | `0.188` | `75.16` | `404.2` | `1.000×` | `1.000` | `98.2%` |
| **EN** | `eagle3_s1_k1_d2` (linear `s=1`) | `0.187` | `90.64` | `488.8` | `1.206×` | `1.566` | `98.1%` |
| **EN** | `eagle3_s2_k1_d3` (linear `s=2`) | `0.187` | `104.64` | `564.3` | `1.392×` | `1.841` | `98.1%` |
| **EN** | `eagle3_s3_k1_d4` (linear `s=3`) | `0.187` | `108.59` | `585.6` | `1.445×` | `1.986` | `98.1%` |
| **EN** | **`eagle3_s5_k4_d8` (tree `5:4:8`)** | `0.188` | **`120.44`** | **`646.6`** | **`1.603×`** | **`2.462`** | **`98.1%`** |
| **UR** | **`baseline` (Vanilla SGLang)** | `0.688` | **`74.91`** | **`108.9`** | **`1.000×`** | `1.000` | `18.6%` |
| **UR** | `eagle3_s1_k1_d2` (linear `s=1`) | `0.689` | `60.47` | `87.8` | `0.807×` | `1.041` | `17.8%` |
| **UR** | `eagle3_s2_k1_d3` (linear `s=2`) | `0.689` | `59.56` | `86.5` | `0.795×` | `1.041` | `17.8%` |
| **UR** | `eagle3_s3_k1_d4` (linear `s=3`) | `0.689` | `57.35` | `83.3` | `0.765×` | `1.041` | `17.8%` |
| **UR** | `eagle3_s5_k4_d8` (tree `5:4:8`) | `0.694` | `52.34` | `75.5` | **`0.699×`** | **`1.058`** | **`18.5%`** |

* **Per-position unconditional acceptance (from telescoping linear depths `s = 1, 2, 3`):**
  * **English:** Position 1 = **`56.6%`**, Position 2 = **`27.5%`**, Position 3 = **`14.5%`**.
  * **Urdu:** Position 1 = **`4.1%`**, Position 2 = **`0.0%`**, Position 3 = **`0.0%`**.
* **Benchmark validity check:** Our 12 English prompts closely track MT-bench's 80 questions (`1.445×` vs. `1.446×` on `3:1:4`; `1.603×` vs. `1.592×` on `5:4:8`; `2.462` vs. `2.402` accept length).

### EAGLE-3 Figures

| Speedup Across EAGLE-3 Configs (MT-bench vs. EN vs. UR) | Per-Position Acceptance & `t2d` 32k Vocab Root Cause |
|---|---|
| ![EAGLE-3 Speedup](results/figures/eagle3_en_ur_speedup.png) | ![Acceptance and t2d](results/figures/eagle3_accept_and_t2d.png) |

| User-Facing `chars/sec` & Router Impact | Eager HF (L4) vs. SGLang EAGLE-3 (A100) |
|---|---|
| ![Chars per sec router](results/figures/eagle3_chars_per_sec_router.png) | ![HF vs SGLang](results/figures/eagle3_hf_vs_sglang.png) |

---

## Part 2 — Eager Hugging Face Assisted Generation Benchmark (Preserved P0/P1 Results, Modal `L4`, `bf16`)

To isolate serving-engine overhead and neural full-vocab draft behavior, we also benchmarked **Hugging Face `transformers 4.51.3`** assisted generation (`torch 2.6.0`, `bf16`, `NVIDIA L4 23.71 GB`) with pure greedy decoding (`do_sample=False`, `repetition_penalty=1.0` explicitly overriding Qwen's sampling defaults), pinned fixed `k` (`num_assistant_tokens_schedule="constant"`, `assistant_confidence_threshold=0.0`, verified by a PyTorch forward-pre-hook counter), CUDA sync + warmup, 3 repeats median, and exact teacher-forced acceptance replay (`src/metrics.py::replay_greedy_speculation`).

### Full 12-Pair HF Benchmark (`Qwen/Qwen3-0.6B` → `Qwen/Qwen3-8B`, `max_new_tokens=180`, 3 Repeats)

Source: [`results/benchmark_summary.csv`](results/benchmark_summary.csv), [`results/benchmark_per_prompt.csv`](results/benchmark_per_prompt.csv).

| Lang | Condition | Mean tok/char | Median tok/s | Median chars/s | Median Speedup | Acceptance Rate | Mean Acc / Step ($\tau$) | Exact Match |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **EN** | `baseline` | `0.188` | `14.86` | `81.20` | `1.000×` | — | — | `1.00` |
| **EN** | `spec_k1` | `0.187` | `14.00` | `77.21` | `0.941×` | `66.7%` | `0.67` | `0.25` |
| **EN** | `spec_k2` | `0.186` | `13.26` | `73.41` | `0.892×` | `56.9%` | `1.13` | `0.33` |
| **EN** | `spec_k3` | `0.188` | `11.67` | `65.60` | `0.785×` | `48.1%` | `1.44` | `0.17` |
| **EN** | `spec_k4` | `0.187` | `10.61` | `60.11` | `0.715×` | `41.0%` | `1.63` | `0.25` |
| **UR** | `baseline` | `0.697` | `14.78` | `21.51` | `1.000×` | — | — | `1.00` |
| **UR** | `spec_k1` | `0.688` | `13.64` | `19.94` | `0.924×` | `60.4%` | `0.60` | `0.00` |
| **UR** | `spec_k2` | `0.691` | `12.51` | `18.41` | `0.848×` | `49.0%` | `0.98` | `0.25` |
| **UR** | `spec_k3` | `0.693` | `11.05` | `16.04` | `0.750×` | `40.4%` | `1.20` | `0.42` |
| **UR** | `spec_k4` | `0.691` | `9.74` | `14.29` | `0.658×` | `33.9%` | `1.35` | `0.42` |

* **Why full-vocab `Qwen3-0.6B` had `60.4%` Urdu acceptance (vs. EAGLE-3's `4.1%`) yet still lost on wall-clock speed:** `Qwen3-0.6B` retains the full `151,936`-token vocabulary so it *can* propose Urdu tokens (lagging English by only `6.3–7.8 pp`), **but** its 28 transformer layers under eager Python dispatch incur $c \approx 0.43$ draft-to-target latency, preventing break-even under $\frac{1 + \tau}{1 + k \cdot c}$.
* **When speculation backfires even harder (`Qwen2.5-0.5B → 3B` pilot, [`results/smoke_summary.csv`](results/smoke_summary.csv)):** With $c \approx 0.50$, speedups fell to `0.863×` EN / `0.793×` UR at `k=2` and `0.491×` EN / `0.447×` UR at `k=8`, alongside weak Urdu fluency in `Qwen2.5-3B`.
* **Limitation — `exact_match < 1.0` under `bf16`:** Batched verification (`k+1` tokens in one cuBLAS matmul vs. 1 token) alters floating-point reduction order and occasionally flips near-tie `bf16` argmax logits; this is a known numerical effect, not a sampling bug.

### HF Eager Benchmark Figures

| Speedup vs. `k` (HF Eager) | Exact Teacher-Forced Acceptance vs. `k` |
|---|---|
| ![HF Speedup vs k](results/figures/benchmark_speedup_vs_k.png) | ![HF Acceptance vs k](results/figures/benchmark_acceptance_vs_k.png) |

| User-Facing `chars/sec` (HF Eager) | Qwen3 Tokenizer Fertility Tax (`3.71×`) |
|---|---|
| ![HF Chars per sec](results/figures/benchmark_chars_per_sec.png) | ![Tokens per char](results/figures/benchmark_tokens_per_char.png) |

---

## Language-Aware Router, Sampling Strategy & Deployed API

### Router Policy (`src/router.py`)

* Detects Urdu via Unicode Arabic/Urdu script ratio (`>= 0.25`) in O(prompt length) with zero model calls.
* In **`auto` mode**:
  * **English (`en`)** → routes to **SGLang EAGLE-3 (`5:4:8`)** on `:30002` (`1.60×` speedup, `accept_len ≈ 2.46`).
  * **Urdu (`ur`)** → routes to **SGLang Vanilla** on `:30001` (`+44%` faster than blind EAGLE-3, eliminating the `-30.1%` regression caused by 18.5% `t2d` coverage).
* Supports explicit overrides `mode="baseline"` and `mode="speculative"` for live side-by-side comparison.

### Sampling Method

* **Default & benchmark mode — Greedy (`do_sample=False`, `temperature=0.0`):** Deterministic outputs ensure fair latency/acceptance comparisons across matched EN/UR pairs and exact reproducibility of MT-bench.
* **Stochastic sampling (`do_sample=True`):** Supported on `POST /generate` via `temperature ∈ (0, 2]` (default `0.7`) and `top_p ∈ (0, 1]` (default `0.9`) nucleus sampling; SGLang EAGLE-3 applies distribution-preserving rejection sampling so output distributions remain mathematically faithful to `Qwen3-8B`.

### Live Modal FastAPI Contract

**Deployed Base URL:**
`https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1.us-east.modal.run`

* `GET /health` — Returns GPU info, loaded models, and active `router_policy`.
* `POST /generate` — Accepts `{prompt, mode, k, max_new_tokens, do_sample, temperature, top_p, system_prompt}` and returns `{text, stats (including tokens_per_sec, chars_per_sec, tokens_per_char, accept_length, sampling_method), routing (resolved_path, detected_language, arabic_script_ratio, reason), models}`.

```bash
export MODAL_API_URL="https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1.us-east.modal.run"

# Health & active router policy
curl -s "$MODAL_API_URL/health" | jq .

# Auto-routed English prompt -> SGLang EAGLE-3 (5:4:8)
curl -s -X POST "$MODAL_API_URL/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explain in two sentences how solar panels generate electricity.","mode":"auto","max_new_tokens":120}' | jq .

# Auto-routed Urdu prompt -> SGLang Vanilla (rescues Urdu from -30% EAGLE-3 regression)
curl -s -X POST "$MODAL_API_URL/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"دو جملوں میں بتائیں کہ سولر پینل بجلی کیسے بناتے ہیں۔","mode":"auto","max_new_tokens":120}' | jq .
```

---

## How to Run, Deploy & Demo

### Local Setup & CI Checks (No GPU Needed)

```bash
uv sync --group dev
make lint        # uv run ruff check . && uv run ruff format --check .
make test        # uv run pytest (100% coverage on src/ with mocked runtimes)
```

### Modal Benchmarks & Plots

```bash
uv tool install "modal[api-proxy-support]"
modal setup

# P5 SGLang EAGLE-3 benchmarks on A100-40GB + plots
make eagle3-mtbench
make eagle3-en-ur
make plot-eagle3

# P0/P1 HF eager benchmarks on L4 + plots
make smoke
make benchmark
make plot
```

### Modal Deployment & Credit-Safe Live Demo Setup

```bash
# Scale-to-zero deployment ($0/hr idle; scaledown_window=120s)
make deploy

# Right before your live demo, keep 1 A100-40GB container warm (zero cold start):
make deploy-warm

# Verify all live paths (EN baseline, EN auto->EAGLE-3, UR auto->vanilla, UR forced EAGLE-3)
MODAL_API_URL="https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1.us-east.modal.run" make smoke-api

# Immediately after the demo, return to scale-to-zero to preserve Modal credits:
make deploy
```

### Gradio Live Demo (`src/frontend.py`)

```bash
tmux new -s demo "make demo"
# Forward port 7860 over SSH to open http://127.0.0.1:7860 locally:
ssh -L 7860:127.0.0.1:7860 <user>@<lab-server-address>
```

---

## Related Work & Positioning

* **Yi et al. (2024), *"Towards Fast Multilingual LLM Inference"*** ([Multilingual-SpecBench](https://github.com/Kthyeon/Multilingual-SpecBench)): Establishes multilingual speculative decoding evaluation using wall-clock speedup and mean accepted tokens per step.
* **AngelSlim (Tencent, 2025/2026)** ([`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3)): Trains and releases EAGLE-3 draft weights for Qwen3 with `draft_vocab_size=32,000`, reporting `153.81 → 258.20 tok/s` (`1.68×`) and `1.97` accept length on English MT-bench.
* **Paudel et al. (2026), *"Speculative Decoding Across Languages"*** (`arXiv:2605.30580`): Benchmarks `Qwen 3.5` (9B/0.8B) across 11 languages (excluding Urdu; code unreleased), finding modest baseline speedups (`~1.02×`), `1.28×` with distilled drafts, and competitive n-gram drafters.
* **AdaSpec** (AAAI) & **UniSpec** (ACL 2026): Adaptive and multilingual speculative decoding methods.
* **Our Gap & Contribution:** (1) Controlled **Urdu vs. English** evaluation across both eager HF and production SGLang EAGLE-3, (2) direct measurement of **EAGLE-3's `t2d` 32k draft-vocabulary bottleneck** (`98.1%` EN vs. `18.5%` UR coverage) explaining why off-the-shelf EAGLE-3 checkpoints help English (`1.60×`) while severely slowing down Urdu (`0.70×`), and (3) a **deployed Modal dual-backend FastAPI service + language-aware router + Gradio demo** that preserves English's `1.60×` speedup while rescuing Urdu by `+44%`.
