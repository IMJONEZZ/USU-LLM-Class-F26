# Does Speculative Decoding Help Urdu as Much as English?

**DSAI-6810 "LLMs in Production" — Final Project (Utah State University)**

An empirical benchmark, draft-vocabulary audit, Modal FastAPI serving pipeline, language-aware router, and Gradio demo comparing speculative decoding on **Urdu** versus **English** across two serving regimes:

1. **SGLang + EAGLE-3** (`Qwen/Qwen3-8B` + `AngelSlim/Qwen3-8B_eagle3`, `NVIDIA A100-40GB`), first reproducing published English MT-bench numbers and then evaluating matched English/Urdu prompts on the same server.
2. **Eager Hugging Face `transformers` assisted generation** (`Qwen/Qwen3-0.6B → Qwen/Qwen3-8B` and `Qwen/Qwen2.5-0.5B-Instruct → Qwen/Qwen2.5-3B-Instruct`, `NVIDIA L4`).

---

## Try It Yourself

* **Live Gradio Demo (temporary Cloudflare tunnel during the presentation):** https://terminology-chemicals-lion-cited.trycloudflare.com
  *(Temporary quick tunnel; after the presentation this will be replaced by a permanent CPU-only Gradio endpoint hosted on Modal.)*
* **Deployed Modal FastAPI URL (`A100-40GB`, dual SGLang Vanilla + EAGLE-3):** https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1.us-east.modal.run
  *(Kept warm during the live demo; scaled back to `min_containers=0` afterward to avoid idle GPU charges — the first request after idle takes ~2–3 minutes for cold start while both SGLang backends initialize.)*

```bash
curl -s -X POST https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1.us-east.modal.run/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explain in simple terms how solar panels turn sunlight into electricity.","mode":"auto","max_new_tokens":160,"do_sample":false}'
```

---

## Summary of Findings

| Finding | Measured Evidence |
|---|---|
| **1. Tokenizer fertility gap** | Urdu uses `3.71×` more tokens per output character (`0.697` vs. `0.188 tok/char`) and `2.42×` more tokens on matched prompts (`150.1` vs. `61.9`, comparable to the published `~2.72×` Qwen2.5 parallel-sentence figure). Without speculation on A100-40GB, Urdu throughput is `108.9 chars/s` vs. `404.2 chars/s` for English (`3.71×` lower). |
| **2. English EAGLE-3 reproduction** | On MT-bench (80 questions, `Qwen/Qwen3-8B` + `AngelSlim/Qwen3-8B_eagle3`, thinking disabled, `temp=0`, `batch=1`, SGLang on A100-40GB): linear `3:1:4` reproduces acceptance length within 1% (`1.959` vs. `1.97` published); wall-clock speedup is `1.45×` linear / `1.59×` tree (`5:4:8`, `accept_len = 2.402`) vs. `1.68×` published. Our 12 English prompts behave similarly (`1.45×` linear / `1.60×` tree, `accept_len = 2.462`). |
| **3. Urdu slows down under EAGLE-3 (`0.70×`)** | On the same SGLang EAGLE-3 (`5:4:8`) server, Urdu throughput drops from `108.9` to `75.5 chars/s` (`0.699×`, a 30.1% slowdown) with `accept_len = 1.058` and per-position acceptance `4.1% → 0.0% → 0.0%` (vs. English `56.6% → 27.5% → 14.5%`). Always-on EAGLE-3 widens the user-facing EN/UR `chars/s` ratio from `3.71×` to `8.56×`. |
| **4. Draft-vocabulary (`t2d`) coverage across public drafters** | EAGLE-3 prunes its 1-layer draft head from `151,936` target tokens to `32,000` frequent tokens (`t2d`). In `AngelSlim/Qwen3-8B_eagle3`, `98.1%` of our English output tokens are covered vs. `18.5%` of Urdu output tokens (`12.9%` of Arabic/Urdu-script tokens), so `81.5%` of Urdu tokens cannot be proposed by the draft head. Auditing 10 public Qwen3-8B EAGLE-3 checkpoints shows **no public pruned (32k) Qwen3-8B EAGLE-3 drafter covers Urdu** (`6.5%–62.0%` all-token coverage, `0.0%–59.4%` Arabic/Urdu-script coverage vs. `94.9%–99.8%` English). |
| **5. Language-aware production routing** | Our Modal FastAPI service co-hosts vanilla SGLang (`:30001`) and SGLang EAGLE-3 `5:4:8` (`:30002`) on one A100-40GB behind an Arabic-script router (`src/router.py`). In `auto` mode, English uses EAGLE-3 (`1.60×`, `646.6 chars/s`) while Urdu uses vanilla SGLang (`108.9 chars/s`), so the router avoids a 30% Urdu slowdown. |
| **6. Eager HF assisted generation** | Under eager PyTorch HF (`Qwen3-0.6B → 8B` on L4), `Qwen3-0.6B`'s full `151,936` vocab gives `60.4%` Urdu acceptance at `k=1` (vs. `66.7%` EN), but 28 draft layers keep eager draft/target latency near $c \approx 0.43$, so neither language clears `1.0×` at the median (`EN 0.941×`, `UR 0.924×` at `k=1`; `Qwen2.5-0.5B → 3B` drops to `0.863×` EN / `0.793×` UR at `k=2`). |

---

## System Architecture

```text
Browser ──▶ Gradio UI (local 127.0.0.1:7860, src/frontend.py)
               │  HTTPS (src/api_client.py)
               ▼
Modal FastAPI Service (scripts/modal_sglang_api.py + src/server.py, 1× NVIDIA A100-40GB)
  ├── GET  /health    -> GPU info, loaded models, active router policy
  └── POST /generate  -> LanguageAwareRouter (src/router.py)
                            ├── Arabic/Urdu script ratio detection (src/metrics.py)
                            ├── English / speculative -> SGLang EAGLE-3 :30002 (5:4:8)
                            └── Urdu / baseline       -> SGLang Vanilla :30001
                                (Weights cached in Modal Volume `qwen25-hf-cache`)
```

| File | Purpose |
|---|---|
| `src/prompts.py` | 12 matched English/Urdu open-ended prompt pairs and language-matched system prompts |
| `src/metrics.py` | Arabic/Urdu Unicode script ratio detector, throughput/fertility metrics, exact greedy acceptance replay |
| `src/router.py` | Benchmark-calibrated `LanguageAwareRouter` (`auto` / `baseline` / `speculative`) |
| `src/schemas.py` | Pydantic v2 request/response schemas for `/health` and `/generate` (including live `accept_length`) |
| `src/server.py` | FastAPI app factory decoupled from GPU runtime for mocked CI tests |
| `src/api_client.py` | `httpx` client wrapping `/health` and `/generate` (with `follow_redirects=True` for Modal cold starts) |
| `src/frontend.py` | Gradio side-by-side EN vs. UR and Baseline vs. Speculative vs. Auto demo |
| `scripts/modal_sglang_eagle3.py` | Modal A100-40GB SGLang EAGLE-3 benchmark (MT-bench 80q + EN/UR 12 pairs + `t2d` coverage) |
| `scripts/modal_sglang_api.py` | Deployed Modal FastAPI app co-hosting vanilla SGLang + EAGLE-3 (`5:4:8`) on one A100-40GB |
| `scripts/audit_eagle3_vocabs.py` | CPU-only HTTP-Range `t2d` draft-vocabulary audit across 10 public Qwen3-8B EAGLE-3 checkpoints |
| `scripts/modal_benchmark.py` | P0/P1 Modal L4 eager HF assisted-generation benchmark (with teacher-forced replay) |
| `scripts/modal_api.py` | Earlier P2 Modal L4 HF FastAPI deployment (retained for reference) |
| `scripts/plot_eagle3.py` | Generates the 4 P5 EAGLE-3 figures (`results/figures/eagle3_*.png`) |
| `scripts/plot_results.py` | Generates the 4 P1 HF figures (`results/figures/benchmark_*.png`) |
| `scripts/smoke_api.py` | End-to-end live verification client against the deployed Modal URL |
| `data/mt_bench_questions.jsonl` | Official FastChat 80-question MT-bench dataset |

---

## Part 1 — SGLang + EAGLE-3 Benchmark (Modal `A100-40GB`, `bf16`)

* **Hardware & Stack:** Modal `NVIDIA A100-SXM4-40GB (42.43 GB)`, `lmsysorg/sglang:v0.5.2-cu126`, CUDA graphs enabled (`cuda graph: True`), `bfloat16`, `enable_thinking=False`, `temperature=0.0`, `batch_size=1`, `/flush_cache` between repeats.
* **Models:** [`Qwen/Qwen3-8B`](https://huggingface.co/Qwen/Qwen3-8B) (36 layers, `vocab_size=151,936`) + [`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3) (1 transformer layer, `draft_vocab_size=32,000` via `t2d`).

### Step 1: MT-Bench Reproduction vs. Published Numbers (80 Questions, `max_new_tokens=1024`)

Source CSVs: [`results/eagle3_mtbench_summary.csv`](results/eagle3_mtbench_summary.csv), [`results/eagle3_mtbench_per_item.csv`](results/eagle3_mtbench_per_item.csv).

| Setup & Source | Engine / Hardware / Spec Config | Benchmark | Baseline tok/s | EAGLE-3 tok/s | Speedup | Accept Length | `t2d` Coverage |
|---|---|---|---:|---:|---:|---:|---:|
| **Published: [AngelSlim `benchmarks.md`](https://github.com/Tencent/AngelSlim/blob/main/docs/source/performance/speculative_decoding/benchmarks.md)** ([`eagle.md`](https://github.com/Tencent/AngelSlim/blob/main/docs/source/features/speculative_decoding/eagle/eagle.md)) | vLLM, single GPU (`eagle.md`); GPU model & spec config not stated on `benchmarks.md` | MT-bench | `153.81` | `258.20` | `1.68×` | `1.97` | — |
| **Published: [`RedHatAI/Qwen3-8B-speculator.eagle3`](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3)** | vLLM, `1×A100`, `k=3..7` (`T=0.6, top_p=0.95, top_k=20`) | HumanEval / GSM8K / CNN-DM (not MT-bench) | not stated | not stated | not stated | `2.13–2.81` (`k=3`: `2.13–2.48`) | — |
| **Ours: SGLang Linear (`3:1:4`)** | SGLang `v0.5.2`, `A100-40GB`, `steps=3, topk=1, draft=4`, `T=0`, `bs=1` | MT-bench (80q) | `74.80` | `108.19` | `1.45×` (med `1.44×`) | `1.959` | `96.1%` |
| **Ours: SGLang Tree (`5:4:8`)** | SGLang `v0.5.2`, `A100-40GB`, `steps=5, topk=4, draft=8`, `T=0`, `bs=1` | MT-bench (80q) | `74.80` | `119.12` | `1.59×` (med `1.61×`) | `2.402` | `96.0%` |

* **Comparison to published results:** Acceptance length reproduced within 1% (`1.959` linear vs. `1.97` published); wall-clock speedup was `1.45×` linear / `1.59×` tree vs. `1.68×` published, likely due to engine, version, and speculative-config differences. Lower A100-40GB memory bandwidth (`1.55 TB/s`, ~`95 tok/s` theoretical ceiling for 16.4 GB `bf16` weights) explains our lower absolute `tok/s` (`74.80` baseline), not the relative speedup gap. Across MT-bench categories on `5:4:8`, median speedup ranged from `1.29×` (`roleplay`) to `1.73×` (`coding`), `1.80×` (`math`), and `1.83×` (`extraction`).

### Step 2: Matched English vs. Urdu Benchmark (12 Pairs, `max_new_tokens=180`, 3 Repeats)

Source CSVs: [`results/eagle3_en_ur_summary.csv`](results/eagle3_en_ur_summary.csv), [`results/eagle3_en_ur_per_item.csv`](results/eagle3_en_ur_per_item.csv), [`results/eagle3_en_ur_raw.csv`](results/eagle3_en_ur_raw.csv).

| Lang | Condition | Mean tok/char | Agg tok/s | Agg chars/s | Speedup | Accept Length | `t2d` 32k Coverage |
|---|---|---:|---:|---:|---:|---:|---:|
| **EN** | `baseline` (Vanilla SGLang) | `0.188` | `75.16` | `404.2` | `1.000×` | `1.000` | `98.2%` |
| **EN** | `eagle3_s1_k1_d2` (linear `s=1`) | `0.187` | `90.64` | `488.8` | `1.206×` | `1.566` | `98.1%` |
| **EN** | `eagle3_s2_k1_d3` (linear `s=2`) | `0.187` | `104.64` | `564.3` | `1.392×` | `1.841` | `98.1%` |
| **EN** | `eagle3_s3_k1_d4` (linear `s=3`) | `0.187` | `108.59` | `585.6` | `1.445×` | `1.986` | `98.1%` |
| **EN** | `eagle3_s5_k4_d8` (tree `5:4:8`) | `0.188` | `120.44` | `646.6` | `1.603×` | `2.462` | `98.1%` |
| **UR** | `baseline` (Vanilla SGLang) | `0.688` | `74.91` | `108.9` | `1.000×` | `1.000` | `18.6%` |
| **UR** | `eagle3_s1_k1_d2` (linear `s=1`) | `0.689` | `60.47` | `87.8` | `0.807×` | `1.041` | `17.8%` |
| **UR** | `eagle3_s2_k1_d3` (linear `s=2`) | `0.689` | `59.56` | `86.5` | `0.795×` | `1.041` | `17.8%` |
| **UR** | `eagle3_s3_k1_d4` (linear `s=3`) | `0.689` | `57.35` | `83.3` | `0.765×` | `1.041` | `17.8%` |
| **UR** | `eagle3_s5_k4_d8` (tree `5:4:8`) | `0.694` | `52.34` | `75.5` | `0.699×` | `1.058` | `18.5%` |

* **Per-position unconditional acceptance (telescoping linear depths `s = 1, 2, 3`):**
  * **English:** Position 1 = `56.6%`, Position 2 = `27.5%`, Position 3 = `14.5%`.
  * **Urdu:** Position 1 = `4.1%`, Position 2 = `0.0%`, Position 3 = `0.0%`.
* **Prompt-set alignment with MT-bench:** Our 12 English prompts closely match MT-bench (80 questions) across both configs (`1.445×` vs. `1.446×` on `3:1:4`; `1.603×` vs. `1.592×` on `5:4:8`; `2.462` vs. `2.402` accept length).

### EAGLE-3 Figures

| Speedup Across EAGLE-3 Configs (MT-bench vs. EN vs. UR) | Per-Position Acceptance & `t2d` 32k Coverage |
|---|---|
| ![EAGLE-3 Speedup](results/figures/eagle3_en_ur_speedup.png) | ![Acceptance and t2d](results/figures/eagle3_accept_and_t2d.png) |

| User-Facing `chars/sec` & Language-Aware Router | Eager HF (L4) vs. SGLang EAGLE-3 (A100) |
|---|---|
| ![Chars per sec router](results/figures/eagle3_chars_per_sec_router.png) | ![HF vs SGLang](results/figures/eagle3_hf_vs_sglang.png) |

---

## Part 2 — Draft-Vocabulary (`t2d`) Audit Across Public Qwen3-8B EAGLE-3 Drafters (CPU-Only)

To check whether low Urdu coverage is specific to `AngelSlim/Qwen3-8B_eagle3` or systemic across public checkpoints, we audited the `t2d` draft-vocabulary masks of 10 public `Qwen3-8B` EAGLE-3 repositories on Hugging Face against our 12 English baseline outputs (`1,851` tokens), 80 MT-bench outputs (`34,447` tokens), and 12 Urdu baseline outputs (`2,159` total tokens; `2,018` containing Arabic/Urdu-script characters). Script: [`scripts/audit_eagle3_vocabs.py`](scripts/audit_eagle3_vocabs.py); data: [`results/eagle3_vocab_audit.csv`](results/eagle3_vocab_audit.csv).

| Hugging Face Repo | Draft Vocab Size | EN Outputs | MT-Bench | UR Outputs (All) | UR Arabic/Urdu-Script Only | Notes |
|---|---:|---:|---:|---:|---:|---|
| [`RedHatAI/Qwen3-8B-speculator.eagle3`](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3) | `32,000` | `97.8%` | `96.0%` | `40.5%` | `36.4%` | Top downloaded (`speculators`, ShareGPT + UltraChat) |
| [`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3) | `32,000` | `98.2%` | `96.4%` | `18.6%` | `12.9%` | Benchmarked in Part 1 (`LlamaForCausalLMEagle3`) |
| [`Tengyunw/qwen3_8b_eagle3`](https://huggingface.co/Tengyunw/qwen3_8b_eagle3) | `32,000` | `99.8%` | `97.8%` | `6.5%` | `0.0%` | Only ASCII spaces/punctuation overlap with Urdu |
| [`ernie-research/DCore-EAGLE3-Qwen3-8B`](https://huggingface.co/ernie-research/DCore-EAGLE3-Qwen3-8B) | `32,000` | `99.6%` | `98.5%` | `58.0%` | `55.1%` | DCore EAGLE-3 baseline (`arXiv:2610.24993`) |
| [`thoughtworks/Qwen3-8B-Eagle3`](https://huggingface.co/thoughtworks/Qwen3-8B-Eagle3) | `32,000` | `99.1%` | `96.3%` | `6.8%` | `0.2%` | Nearly zero Arabic/Urdu-script tokens |
| [`naver-ai/EAGLE3-Qwen3-8B`](https://huggingface.co/naver-ai/EAGLE3-Qwen3-8B) | `32,000` | `99.7%` | `98.5%` | `62.0%` | `59.4%` | Highest among 32k checkpoints, still misses 38% |
| [`SwitchXDDD/multilingual-eagle3-qwen3-8b`](https://huggingface.co/SwitchXDDD/multilingual-eagle3-qwen3-8b) | `32,000` | `96.5%` | `94.7%` | `33.6%` | `29.0%` | Research preview trained on `hi`, `gu`, `en` (not `ur`) |
| [`samal92/Qwen3-8B-eagle3-multilingual-redhat-vocab`](https://huggingface.co/samal92/Qwen3-8B-eagle3-multilingual-redhat-vocab) | `32,000` | `97.8%` | `96.0%` | `40.5%` | `36.4%` | 10-language data (`en,zh,ja,ko,hi,ta,th,ar,he,ru`), RedHat `t2d` |
| [`samal92/Qwen3-8B-eagle3-multilingual-language-vocab`](https://huggingface.co/samal92/Qwen3-8B-eagle3-multilingual-language-vocab) | `32,000` | `94.9%` | `91.5%` | `50.8%` | `47.4%` | Same 10-language data (incl. Arabic `ar`, not `ur`), balanced 32k |
| [`deepseek-ai/eagle3_qwen3_8b_ttt7`](https://huggingface.co/deepseek-ai/eagle3_qwen3_8b_ttt7) | `151,936` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | Unpruned full `lm_head` (`4.75×` larger head; custom `Qwen3Eagle3Model`) |

![Draft-vocabulary coverage across public Qwen3-8B EAGLE-3 drafters](results/figures/eagle3_vocab_audit.png)

* **Takeaway:** **No public pruned (32k) Qwen3-8B EAGLE-3 drafter covers Urdu.** All 9 pruned 32k checkpoints cover `94.9%–99.8%` of English tokens but leave `38.0%–93.5%` of Urdu output tokens (`40.6%–100.0%` of Arabic/Urdu-script tokens) outside `t2d`, where they cannot be proposed by the draft head — including multilingual heads trained on Indic (`SwitchXDDD`) or Arabic (`samal92`) without Urdu. Only one unpruned research checkpoint (`deepseek-ai/eagle3_qwen3_8b_ttt7`, using a custom `Qwen3Eagle3Model` architecture with a full `151,936`-token LM head) retains full vocabulary coverage.

---

## Part 3 — Eager Hugging Face Assisted Generation (Preserved P0/P1 Results, Modal `L4`, `bf16`)

To compare full-vocabulary neural drafting and isolate eager-mode overhead, we also benchmarked **Hugging Face `transformers 4.51.3`** assisted generation (`torch 2.6.0`, `bf16`, `NVIDIA L4 23.71 GB`) with pure greedy decoding (`do_sample=False`, `repetition_penalty=1.0`, overriding Qwen's default sampling config), pinned fixed `k` (`num_assistant_tokens_schedule="constant"`, `assistant_confidence_threshold=0.0`, verified by a PyTorch forward-pre-hook counter), CUDA warmup and synchronization, 3 repeats median, and exact teacher-forced acceptance replay (`src/metrics.py::replay_greedy_speculation`).

### Full 12-Pair HF Benchmark (`Qwen/Qwen3-0.6B` → `Qwen/Qwen3-8B`, `max_new_tokens=180`, 3 Repeats)

Source CSVs: [`results/benchmark_summary.csv`](results/benchmark_summary.csv), [`results/benchmark_per_prompt.csv`](results/benchmark_per_prompt.csv).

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

* **Full-vocab neural draft vs. eager dispatch overhead:** Because `Qwen3-0.6B` retains all `151,936` tokens, its Urdu acceptance (`60.4%` at `k=1`) trails English (`66.7%`) by only `6.3–7.8` percentage points. However, 28 draft layers under eager Python dispatch produce a draft-to-target latency ratio around $c \approx 0.43$, so neither language exceeds `1.0×` at the median under $\frac{1 + \tau}{1 + k \cdot c}$.
* **Initial `Qwen2.5-0.5B-Instruct → Qwen2.5-3B-Instruct` pilot ([`results/smoke_summary.csv`](results/smoke_summary.csv)):** With $c \approx 0.50$, speedups were `0.863×` EN / `0.793×` UR at `k=2` and `0.491×` EN / `0.447×` UR at `k=8`, and `Qwen2.5-3B` produced broken Urdu outputs.
* **Limitation — `exact_match < 1.0` under `bf16`:** Batched verification (`k+1` tokens per cuBLAS matmul vs. 1 token) changes floating-point reduction order and occasionally flips near-tie `bf16` argmax logits; this is a known numerical non-determinism effect, not a sampling bug.

### HF Eager Benchmark Figures

| Speedup vs. `k` (HF Eager) | Exact Teacher-Forced Acceptance vs. `k` |
|---|---|
| ![HF Speedup vs k](results/figures/benchmark_speedup_vs_k.png) | ![HF Acceptance vs k](results/figures/benchmark_acceptance_vs_k.png) |

| User-Facing `chars/sec` (HF Eager) | Qwen3 Tokenizer Fertility (`3.71×`) |
|---|---|
| ![HF Chars per sec](results/figures/benchmark_chars_per_sec.png) | ![Tokens per char](results/figures/benchmark_tokens_per_char.png) |

---

## Language-Aware Router, Sampling Strategy & Deployed API

### Router Policy (`src/router.py`)

* Detects Urdu via Unicode Arabic/Urdu script ratio (`>= 0.25`) in O(prompt length) with no model call.
* In **`auto` mode**:
  * **English (`en`)** routes to **SGLang EAGLE-3 (`5:4:8`)** on `:30002` (`1.60×` speedup, `accept_len = 2.46`).
  * **Urdu (`ur`)** routes to **vanilla SGLang** on `:30001`, so the router avoids a 30% Urdu slowdown (`108.9` vs. `75.5 chars/s`).
* Callers can explicitly pass `mode="baseline"` or `mode="speculative"` for side-by-side testing.

### Sampling Method

* **Default & benchmark mode — Greedy (`do_sample=False`, `temperature=0.0`):** Deterministic outputs enable exact acceptance measurement and repeatable timing comparisons across matched EN/UR prompts.
* **Stochastic sampling (`do_sample=True`):** Supported on `POST /generate` via `temperature ∈ (0, 2]` (default `0.7`) and `top_p ∈ (0, 1]` (default `0.9`) nucleus sampling; SGLang EAGLE-3 applies distribution-preserving rejection sampling so outputs match the target `Qwen3-8B` distribution.

### Deployed Modal FastAPI Contract

**Deployed Base URL:**
`https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1.us-east.modal.run`

* `GET /health` — Returns GPU info, loaded models, and active `router_policy`.
* `POST /generate` — Accepts `{prompt, mode, k, max_new_tokens, do_sample, temperature, top_p, system_prompt}` and returns `{text, stats (tokens_per_sec, chars_per_sec, tokens_per_char, accept_length, sampling_method), routing (resolved_path, detected_language, arabic_script_ratio, reason), models}`.

```bash
export MODAL_API_URL="https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1.us-east.modal.run"

# Health & active router policy
curl -s "$MODAL_API_URL/health" | jq .

# Auto-routed English prompt -> SGLang EAGLE-3 (5:4:8)
curl -s -X POST "$MODAL_API_URL/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"Explain in two sentences how solar panels generate electricity.","mode":"auto","max_new_tokens":120}' | jq .

# Auto-routed Urdu prompt -> vanilla SGLang (avoids 30% EAGLE-3 slowdown)
curl -s -X POST "$MODAL_API_URL/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt":"دو جملوں میں بتائیں کہ سولر پینل بجلی کیسے بناتے ہیں۔","mode":"auto","max_new_tokens":120}' | jq .
```

---

## How to Run, Deploy & Demo

### Local Setup & CI Checks (No GPU Required)

```bash
uv sync --group dev
make lint        # uv run ruff check . && uv run ruff format --check .
make test        # uv run pytest (100% coverage on src/ with mocked runtimes)
```

### Benchmarks, Audit & Plots

```bash
uv tool install "modal[api-proxy-support]"
modal setup

# Part 1: SGLang EAGLE-3 benchmarks on Modal A100-40GB + plots
make eagle3-mtbench
make eagle3-en-ur
make plot-eagle3

# Part 2: CPU-only draft-vocabulary audit across 10 public EAGLE-3 drafters
make audit-vocabs

# Part 3: Eager HF benchmarks on Modal L4 + plots
make smoke
make benchmark
make plot
```

### Modal Deployment & Pre-Demo Warm Container

```bash
# Scale-to-zero deployment ($0/hr idle; scaledown_window=120s)
make deploy

# Right before the live demo, keep 1 A100-40GB container warm (no cold start):
make deploy-warm

# Verify live endpoints end-to-end
MODAL_API_URL="https://shahzad-talha202--urdu-speculative-api-speculativeservic-f300e1.us-east.modal.run" make smoke-api

# After the demo, return to scale-to-zero:
make deploy
```

### Gradio Live Demo (`src/frontend.py`)

```bash
tmux new -s demo "make demo"
# Forward port 7860 over SSH to open http://127.0.0.1:7860 locally:
ssh -L 7860:127.0.0.1:7860 <user>@<lab-server-address>
```

---

## Related Work

* **Yi et al. (2024), *"Towards Fast Multilingual LLM Inference"*** ([Multilingual-SpecBench](https://github.com/Kthyeon/Multilingual-SpecBench)): Evaluates multilingual speculative decoding using wall-clock speedup and mean accepted tokens per verification step.
* **AngelSlim (Tencent, 2025/2026)** ([`AngelSlim/Qwen3-8B_eagle3`](https://huggingface.co/AngelSlim/Qwen3-8B_eagle3), [`benchmarks.md`](https://github.com/Tencent/AngelSlim/blob/main/docs/source/performance/speculative_decoding/benchmarks.md)): Releases EAGLE-3 checkpoints for Qwen3 (`draft_vocab_size=32,000`), reporting MT-bench throughput `153.81 → 258.20 tok/s` (`1.68×`) and acceptance length `1.97` on a single GPU with vLLM (`eagle.md`).
* **RedHatAI (2025)** ([`RedHatAI/Qwen3-8B-speculator.eagle3`](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3)): Releases an EAGLE-3 speculator for `Qwen3-8B` trained with `speculators` (`draft_vocab_size=32,000`), reporting `1×A100` acceptance lengths of `2.13–2.81` across HumanEval, GSM8K, and CNN/Daily Mail (`k=3..7`, `T=0.6`).
* **Paudel et al. (2026), *"Speculative Decoding Across Languages"*** (`arXiv:2605.30580`): Benchmarks Qwen 3.5 (9B/0.8B) across 11 languages (excluding Urdu; code unreleased), reporting `~1.02×` baseline translation speedup, `1.28×` with distilled drafts, and noting that lightweight n-gram drafters can outperform neural drafts despite lower acceptance.
* **Recent multilingual EAGLE-3 research previews:** [`SwitchXDDD/multilingual-eagle3-qwen3-8b`](https://huggingface.co/SwitchXDDD/multilingual-eagle3-qwen3-8b) (Hindi/Gujarati/English) and [`samal92/Qwen3-8B-eagle3-multilingual-language-vocab`](https://huggingface.co/samal92/Qwen3-8B-eagle3-multilingual-language-vocab) (10 languages, balanced `t2d` shares) independently identify EAGLE-3's 32k draft-vocabulary bottleneck for non-English scripts; neither includes Urdu.
* **AdaSpec** (AAAI) and **UniSpec** (ACL 2026): Adaptive and multilingual speculative decoding methods.

---

## Future Work

1. **Urdu-aware draft vocabulary (`t2d`/`d2t`):** Construct a multilingual EAGLE-3 draft vocabulary that explicitly allocates token slots to Urdu/Nastaliq subwords (alongside English) so Urdu token coverage rises from `18.5%` toward `>95%` without enlarging the draft LM head to all `151,936` tokens.
2. **Training an Urdu EAGLE-3 draft head with [SpecForge](https://github.com/sgl-project/SpecForge):** Generate target-model Urdu completions from `Qwen/Qwen3-8B` (with thinking disabled) and train a 1-layer EAGLE-3 head using SpecForge over the Urdu-aware draft vocabulary, then measure whether Urdu acceptance length and wall-clock speedup on SGLang match English (`~1.5–1.6×`).
3. **Online acceptance-aware routing:** Extend `LanguageAwareRouter` with a lightweight rolling acceptance monitor per script class so the serving layer can adapt automatically when new multilingual draft heads are deployed.
