import json
import os
import secrets
import statistics
from pathlib import Path

import modal

from src.config import (
    DATASET_PATH,
    FINAL_CONFIG,
    FINAL_SPACE,
    GPU,
    MODEL_DIR,
    MODEL_NAME,
    N_FOLDS,
    N_TRIALS,
    NO_TOKEN_ID,
    ROUTING_REGION,
    RUN_NAME,
    RUNS_DIR,
    SCALEDOWN_WINDOW,
    SEARCH_SPACE,
    SEEDS,
    SERVED_MODEL,
    STARTUP_TIMEOUT,
    SWEEP,
    TRAIN_DEFAULTS,
    UPDATES,
    VLLM_KEY_FILE,
    VLLM_PORT,
    YES_TOKEN_ID,
)
from src.schemas import Inputs

if modal.is_local() and not Path(VLLM_KEY_FILE).exists():
    Path(VLLM_KEY_FILE).write_text(f"VLLM_API_KEY={secrets.token_urlsafe(32)}\n")
vllm_secret = modal.Secret.from_dotenv(filename=VLLM_KEY_FILE)

models_volume = modal.Volume.from_name("base-model-store", create_if_missing=True)
runs_volume = modal.Volume.from_name("runs", create_if_missing=True)


download_image = (
    modal.Image.debian_slim()
    .uv_pip_install("huggingface_hub")
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})  # enable fast data transfer
    .add_local_dir("src", remote_path="/root/src")
)

inference_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .uv_pip_install(
        "vllm==0.10.2",
        "torch==2.8.0",
        "flashinfer-python==0.3.1",
        "huggingface_hub==0.35.0",
        "fastapi[standard]",
        "pydantic",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_dir("src", remote_path="/root/src")
)

training_image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install(
        "torch==2.12.1",
        "torchao==0.18.0",
        "unsloth==2026.9.14",
        "transformers==5.5.0",
        "datasets==4.3.0",
        "pydantic",
        "python-dotenv",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_dir("src", remote_path="/root/src")
)

mcp_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("fastmcp==4.2.8", "pydantic", "requests", "python-dotenv")
    .add_local_dir("src", remote_path="/root/src")
)

app = modal.App("optimized-learning")
RUNS_IN_PROCESS = 0  # counts train_on_gpu calls in this process


@app.function(
    volumes={MODEL_DIR: models_volume},
    image=download_image,
    secrets=[modal.Secret.from_dotenv()],
)  # .as_posix() converts a path object into a string
def download_original_model():
    from huggingface_hub import snapshot_download

    if (MODEL_DIR / MODEL_NAME / "model.safetensors").exists():
        print(f"Model already on the volume at {MODEL_DIR / MODEL_NAME}")
        return
    snapshot_download(
        repo_id=MODEL_NAME,
        local_dir=MODEL_DIR / MODEL_NAME,
        token=os.environ["HF_TOKEN"],
    )
    print(f"Model downloaded to {MODEL_DIR / MODEL_NAME}")
    models_volume.commit()
    print("Model commited!")


@app.server(
    image=inference_image,
    gpu=GPU,
    scaledown_window=SCALEDOWN_WINDOW,
    startup_timeout=STARTUP_TIMEOUT,
    volumes={MODEL_DIR: models_volume},
    port=VLLM_PORT,
    routing_region=ROUTING_REGION,
    target_concurrency=2,
    unauthenticated=True,
    secrets=[vllm_secret],
)
class Server:
    @modal.enter()
    def start(self):
        import subprocess

        cmd = [
            "vllm",
            "serve",
            f"{MODEL_DIR}/merged/{SERVED_MODEL}",
            "--dtype",
            "float32",  # finer logits than bf16 (0.125 steps)
            "--served-model-name",
            "llm",
            "--host",
            "0.0.0.0",
            "--port",
            str(VLLM_PORT),
            "--logprobs-mode",
            "processed_logprobs",
            "--async-scheduling",
            "--enforce-eager",  # help with the cold starts
        ]
        print(*cmd)
        self.process = subprocess.Popen(cmd)

    @modal.exit()
    def stop(self):
        self.process.terminate()


def select_hardest_question(inputs: Inputs) -> dict:
    """Pick the candidate question the user is least likely to answer correctly.

    Uses the user's answer history to predict, for each candidate question,
    the chance they answer it correctly. Returns the candidate with the
    lowest predicted chance.

    Args:
        inputs: The candidate questions to choose from, and the user's
            history of past questions, answers, and confidence ratings.

    Returns:
        A dict with "index" (position of the chosen candidate in
        candidate_questions), "selected_by" (always "lowest"), and
        "p_selected" (the predicted chance of a correct answer for that
        candidate).
    """
    from src.llm import extract_logprobs, send_request
    from src.prompts import prompt_to_user_message
    from src.stats import select_best

    prompts = prompt_to_user_message(inputs)
    all_probs = []
    for p in prompts:
        response = send_request(p)
        probs = extract_logprobs(response)
        all_probs.append(probs)

    best_question = select_best(response_probs=all_probs)
    return {
        "index": best_question[1],
        "selected_by": "lowest",
        "p_selected": best_question[0],
    }


def make_mcp_server():
    from fastmcp import FastMCP

    mcp = FastMCP("Optimized Learning Server")

    mcp.tool()(select_hardest_question)
    return mcp


@app.function(image=mcp_image, secrets=[vllm_secret])
@modal.asgi_app(requires_proxy_auth=True)
def web():
    mcp = make_mcp_server()
    return mcp.http_app(transport="streamable-http", stateless_http=True)


@app.function(
    gpu=GPU,
    image=training_image,
    secrets=[modal.Secret.from_name("hf-token")],
    volumes={MODEL_DIR: models_volume},
)
def get_test_predictions(path: str):
    from unsloth import FastLanguageModel

    from src.train import (
        compute_max_length,
        create_train_test_split,
        evaluate_dataset,
        score_predictions,
    )

    model, tokenizer = FastLanguageModel.from_pretrained(
        path,
        max_seq_length=compute_max_length(path, DATASET_PATH),
        load_in_4bit=True,
    )
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"  # this makes -1 the real last token

    datasets = create_train_test_split(DATASET_PATH)
    test_split = datasets["test"]
    test_results = evaluate_dataset(test_split, tokenizer, model)

    n_tp = (test_results.true_yes & test_results.pred_yes).sum()
    n_fp = (~test_results.true_yes & test_results.pred_yes).sum()
    print(test_results)
    print("TP:", n_tp, "FP:", n_fp, "predicted Yes:", test_results.pred_yes.sum())
    print("precision:", n_tp / (n_tp + n_fp) if n_tp + n_fp else 0.0)
    return score_predictions(test_results)


@app.function(
    gpu=GPU,
    image=training_image,
    secrets=[modal.Secret.from_name("hf-token")],
    volumes={MODEL_DIR: models_volume, RUNS_DIR: runs_volume},
    max_inputs=1,  # fresh container per run, so no model/optimizer/cache carries over
)
def train_on_gpu(cfg: dict | None = None):
    # cfg=None: full run that saves the adapter. cfg=dict: sweep run, saves nothing.
    # Neither merges; use merge_adapter for that.
    global RUNS_IN_PROCESS
    RUNS_IN_PROCESS += 1
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    from src.train import (
        StepTimer,
        compute_max_length,
        create_train_test_split,
        evaluate_dataset,
        score_predictions,
        time_folds,
    )

    c = {**TRAIN_DEFAULTS, **(cfg or {})}
    max_length = compute_max_length(str(MODEL_DIR / MODEL_NAME), DATASET_PATH)
    model, tokenizer = FastLanguageModel.from_pretrained(
        str(MODEL_DIR / MODEL_NAME),
        max_seq_length=max_length,
        load_in_4bit=c["load_in_4bit"],
    )

    if c.get("final"):  # final run: train on all non-test examples, score the test set
        from datasets import concatenate_datasets

        datasets = create_train_test_split(DATASET_PATH)
        train_ds = concatenate_datasets([datasets["train"], datasets["validation"]])
        val_ds = datasets["test"]
    elif "fold" in c:  # tuning run: time-ordered cross-validation fold
        train_ds, val_ds = time_folds(DATASET_PATH, N_FOLDS)[c["fold"]]
    else:
        datasets = create_train_test_split(DATASET_PATH)
        train_ds, val_ds = datasets["train"], datasets["validation"]

    model = FastLanguageModel.get_peft_model(
        model, r=c["lora_r"], lora_alpha=c["lora_r"], random_state=c["seed"]
    )  # wraps a base model to create a parameter efficient fine-tuning model. it freezes the model layers.
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        args=SFTConfig(
            output_dir=f"{RUNS_DIR}/{RUN_NAME}/checkpoints",
            learning_rate=c["lr"],
            num_train_epochs=1,
            max_steps=c["max_steps"],
            per_device_train_batch_size=c["batch_size"],
            optim=c["optim"],
            max_length=max_length,
            logging_steps=1,
            eval_strategy="no",  # start and end evals are explicit, so max_steps runs get a final eval too
            eval_on_start=True,  # eval loss before any training = untrained baseline
            seed=c["seed"],
        ),
    )
    timer = StepTimer()
    trainer.add_callback(timer)
    trainer.train()
    eval_start = next(
        h["eval_loss"] for h in trainer.state.log_history if "eval_loss" in h
    )
    eval_end = trainer.evaluate()["eval_loss"]
    train_loss_last = next(
        h["loss"] for h in reversed(trainer.state.log_history) if "loss" in h
    )
    metrics = {
        "train_loss_last": train_loss_last,
        "cfg": c,
        "max_length": max_length,
        "runs_in_process": RUNS_IN_PROCESS,  # should always be 1
        "eval_loss_start": eval_start,
        "eval_loss_end": eval_end,
        "step_times": [round(t, 3) for t in timer.times],
        "sec_per_example": sum(timer.times) / len(train_ds),
        "peak_allocated_gb": timer.peak_allocated / 1e9,
        "peak_reserved_gb": timer.peak_reserved / 1e9,
    }
    if c.get("final"):
        adapter_dir = f"{RUNS_DIR}/final_seed{c['seed']}/adapter"  # new folder per run
        model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        runs_volume.commit()
    if c.get("final") or c.get("scores"):
        FastLanguageModel.for_inference(model)
        tokenizer.padding_side = "left"  # this makes -1 the real last token
        results = evaluate_dataset(val_ds, tokenizer, model)
        if c.get("final"):
            metrics["test"] = score_predictions(results)
        if c.get("scores"):  # per-example yes/no logits and true labels
            metrics["scores"] = results.to_dict("list")
    if cfg is not None:
        return metrics

    adapter_dir = f"{RUNS_DIR}/{RUN_NAME}/adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    runs_volume.commit()
    return metrics


@app.function(
    gpu=GPU,
    image=training_image,
    secrets=[modal.Secret.from_name("hf-token")],
    volumes={MODEL_DIR: models_volume, RUNS_DIR: runs_volume},
)
def merge_adapter():
    # Merges runs/SERVED_MODEL/adapter
    # into a 16-bit model for vLLM.
    import shutil

    from unsloth import FastLanguageModel

    from src.train import compute_max_length

    model, tokenizer = FastLanguageModel.from_pretrained(
        f"{RUNS_DIR}/{SERVED_MODEL}/adapter",
        max_seq_length=compute_max_length(str(MODEL_DIR / MODEL_NAME), DATASET_PATH),
        load_in_4bit=TRAIN_DEFAULTS["load_in_4bit"],
    )
    merged_dir = f"{MODEL_DIR}/merged/{SERVED_MODEL}"
    model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
    for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        shutil.copy(MODEL_DIR / MODEL_NAME / name, merged_dir)
    models_volume.commit()


@app.local_entrypoint()
def sweep(out: str = "/tmp/pi-scratchpad/sweep3/results.json"):
    # one A10 per run, in parallel; a failed run (e.g. out of memory) is recorded, not fatal
    jobs = [{**cfg, "seed": s} for cfg in SWEEP for s in SEEDS]
    results = []
    for job, r in zip(jobs, train_on_gpu.map(jobs, return_exceptions=True)):
        results.append(
            {"cfg": job, "error": repr(r)} if isinstance(r, Exception) else r
        )

    summary = {}
    for cfg in SWEEP:
        ok = [
            r for r in results if "error" not in r and r["cfg"]["name"] == cfg["name"]
        ]
        summary[cfg["name"]] = {
            "n_ok": len(ok),
            "n_failed": len(SEEDS) - len(ok),
            "updates": len(ok[0]["step_times"]) if ok else 0,
        }
        for key in ("eval_loss_end", "sec_per_example", "peak_allocated_gb"):
            vals = [r[key] for r in ok]
            if len(vals) > 1:  # stdev needs 2+ runs
                summary[cfg["name"]][key] = {
                    "mean": statistics.mean(vals),
                    "std": statistics.stdev(vals),
                }

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"runs": results, "summary": summary}, indent=1))
    print("wrote", out)
    for name, s in summary.items():
        print(
            name,
            "ok",
            s["n_ok"],
            {
                k: f"{v['mean']:.3f} +- {v['std']:.3f}"
                for k, v in s.items()
                if isinstance(v, dict)
            },
        )
    reused = [r["cfg"] for r in results if r.get("runs_in_process", 1) != 1]
    print("runs that reused a process (want 0):", len(reused))
    # noise = spread of the unchanged config across seeds; a change must beat this
    print(
        "NOISE (A_bs8 std):",
        {k: v["std"] for k, v in summary["A_bs8"].items() if isinstance(v, dict)},
    )


@app.local_entrypoint()
def tune(
    out: str = "/tmp/pi-scratchpad/tune1", n_trials: int = N_TRIALS, grid: bool = False
):
    # Optuna runs here; each trial's folds x seeds run on Modal in parallel.
    # Re-running with the same out resumes the study; n_trials adds that many more.
    # grid=True runs every combination in FINAL_SPACE once instead of sampling SEARCH_SPACE.
    import optuna

    space = FINAL_SPACE if grid else SEARCH_SPACE

    def objective(trial):
        cfg = {k: trial.suggest_categorical(k, v) for k, v in space.items()}
        jobs = [{**cfg, "fold": f, "seed": s} for f in range(N_FOLDS) for s in SEEDS]
        results = list(train_on_gpu.map(jobs, return_exceptions=True))
        ok = [r for r in results if not isinstance(r, Exception)]
        trial.set_user_attr("n_failed", len(jobs) - len(ok))
        if len(ok) < len(jobs):  # a mean over fewer runs would be biased
            raise optuna.TrialPruned()
        losses = [r["eval_loss_end"] for r in ok]
        trial.set_user_attr("loss_std", statistics.stdev(losses))
        trial.set_user_attr("n_runs", len(ok))
        trial.set_user_attr(
            "peak_allocated_gb", max(r["peak_allocated_gb"] for r in ok)
        )
        trial.set_user_attr(
            "sec_per_update",
            statistics.mean(statistics.mean(r["step_times"]) for r in ok),
        )
        return statistics.mean(losses)

    Path(out).mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name="tune",
        storage=f"sqlite:///{out}/study.db",
        load_if_exists=True,
        direction="minimize",
        sampler=optuna.samplers.GridSampler(space)
        if grid
        else optuna.samplers.TPESampler(seed=0),
    )
    study.optimize(objective, n_trials=n_trials)

    df = study.trials_dataframe()
    df.to_csv(f"{out}/trials.csv", index=False)
    done = df[df["state"] == "COMPLETE"]
    params = ["params_lr", "params_lora_r", "params_batch_size", "params_max_steps"]
    cols = params + ["value", "user_attrs_loss_std", "user_attrs_peak_allocated_gb"]
    print(f"{len(done)} complete, {len(df) - len(done)} pruned/failed")
    print(done.sort_values("value")[cols].head(10).to_string(index=False))
    best = done.sort_values("value").iloc[0]
    se = best["user_attrs_loss_std"] / best["user_attrs_n_runs"] ** 0.5
    near = done[done["value"] <= best["value"] + se]
    print(f"trials within 1 SE ({se:.3f}) of best ({best['value']:.3f}):")
    print(near.sort_values("value")[cols].to_string(index=False))
    for p in params:
        print(done.groupby(p)["value"].agg(["mean", "count"]).to_string())


@app.local_entrypoint()
def final(out: str = "/tmp/pi-scratchpad/final1"):
    # Trained model: FINAL_CONFIG once per seed. Baseline: the untrained base model.
    # Baseline loss is the first eval of each run (before any update); LoRA starts as a no-op.
    jobs = [{**FINAL_CONFIG, "seed": s} for s in SEEDS]
    runs = list(train_on_gpu.map(jobs))
    baseline = get_test_predictions.remote(str(MODEL_DIR / MODEL_NAME))
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "final.json").write_text(
        json.dumps({"runs": runs, "baseline": baseline}, indent=1)
    )
    losses = [r["eval_loss_end"] for r in runs]
    print(
        "test eval loss: baseline",
        [round(r["eval_loss_start"], 3) for r in runs],
        "trained",
        [round(x, 3) for x in losses],
    )
    print("baseline predictions:", baseline)
    for r in runs:
        print("trained seed", r["cfg"]["seed"], r["test"])


@app.function(
    gpu=GPU,
    image=inference_image,
    volumes={MODEL_DIR: models_volume},
    single_use_containers=True,  # one vLLM engine per process
)
def check_logprobs(mode: str, prompts: list[str]):
    # Does exp(logprob_yes) + exp(logprob_no) sum to ~1? Same request as src/llm.py,
    # with and without allowed_token_ids, under one --logprobs-mode.
    import math

    from vllm import LLM, SamplingParams

    llm = LLM(
        f"{MODEL_DIR}/merged/{SERVED_MODEL}",
        dtype="float32",  # same as the server
        logprobs_mode=mode,
        enforce_eager=True,
        max_model_len=2048,
    )
    rows = []
    for allowed in (True, False):
        params = SamplingParams(
            max_tokens=1,
            temperature=0,
            logprobs=5
            if allowed
            else 20,  # without the whitelist, look deeper for Yes/No
            allowed_token_ids=[YES_TOKEN_ID, NO_TOKEN_ID] if allowed else None,
        )
        for i, out in enumerate(llm.generate(prompts, params)):
            lps = out.outputs[0].logprobs[0]  # token id -> Logprob
            y = lps[YES_TOKEN_ID].logprob if YES_TOKEN_ID in lps else None
            n = lps[NO_TOKEN_ID].logprob if NO_TOKEN_ID in lps else None
            total = sum(math.exp(v) for v in (y, n) if v is not None)
            rows.append(
                {
                    "mode": mode,
                    "allowed_ids": allowed,
                    "prompt": i,
                    "lp_yes": y,
                    "lp_no": n,
                    "sum_exp": total,
                }
            )
    return rows


@app.local_entrypoint()
def logprob_check(out: str = "/tmp/pi-scratchpad/logprob_check"):
    from src.train import create_train_test_split

    prompts = list(create_train_test_split(DATASET_PATH)["test"]["prompt"])
    modes = ["raw_logprobs", "processed_logprobs"]
    rows = [
        r
        for batch in check_logprobs.starmap([(m, prompts) for m in modes])
        for r in batch
    ]
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "rows.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        f = lambda v: "missing" if v is None else f"{v:.4f}"
        print(
            f"{r['mode']:18} allowed_ids={r['allowed_ids']!s:5} prompt {r['prompt']}  yes {f(r['lp_yes'])}  no {f(r['lp_no'])}  sum {r['sum_exp']:.4f}"
        )


@app.local_entrypoint()
def calib_check(out: str = "/tmp/pi-scratchpad/calib1"):
    # Final config at each update count, on every time-ordered fold and seed.
    # Returns per-example scores so src/calibration.py can compute AUC and calibration.
    from src.calibration import report

    base = {k: FINAL_CONFIG[k] for k in ("lr", "lora_r", "batch_size")}
    jobs = [
        {**base, "max_steps": u, "fold": f, "seed": s, "scores": True}
        for u in UPDATES
        for f in range(N_FOLDS)
        for s in SEEDS
    ]
    results = list(train_on_gpu.map(jobs, return_exceptions=True))
    ok = [r for r in results if not isinstance(r, Exception)]
    print(len(jobs) - len(ok), "of", len(jobs), "runs failed")
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(out, "runs.json").write_text(json.dumps(ok))
    report(ok)
