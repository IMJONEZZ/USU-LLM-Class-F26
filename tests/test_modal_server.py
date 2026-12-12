import asyncio
import importlib
import json
import os
import sys
import time
from itertools import chain
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests
from dotenv import load_dotenv
from fastmcp import Client

from src import modal_server
from src.config import (
    DATASET_PATH,
    FINAL_CONFIG,
    FINAL_SPACE,
    MODEL_DIR,
    MODEL_NAME,
    N_FOLDS,
    RUN_NAME,
    RUNS_DIR,
    SEEDS,
    SERVED_MODEL,
    SWEEP,
    TRAIN_DEFAULTS,
    VLLM_PORT,
)
from src.modal_server import (
    Server,
    app,
    download_original_model,
    final,
    get_test_predictions,
    make_mcp_server,
    merge_adapter,
    models_volume,
    select_hardest_question,
    sweep,
    train_on_gpu,
    tune,
    web,
)
from src.schemas import MCQ, Inputs, Question
from src.train import StepTimer

MIN_WEIGHTS_BYTES = (
    1_000_000  # a git-lfs pointer file is ~100 bytes; real weights are GBs
)
from src.config import MODAL_URL, STARTUP_TIMEOUT, VLLM_URL

load_dotenv(".env.vllm")

URL = MODAL_URL + VLLM_URL
BODY = {"model": "llm", "prompt": "The capital of France is", "max_tokens": 1}
POLL_SECONDS = 10
GRACE_SECONDS = 120  # extra wait so a slow start fails in the test, not in the loop


@pytest.fixture(scope="module")
def startup_seconds():
    # poll the unauthenticated /health route until the server answers 200
    start = time.monotonic()
    while time.monotonic() - start < STARTUP_TIMEOUT + GRACE_SECONDS:
        try:
            if requests.get(MODAL_URL + "/health", timeout=10).status_code == 200:
                return time.monotonic() - start
        except requests.RequestException:
            pass  # 503s and connection errors are expected while it starts
        time.sleep(POLL_SECONDS)
    pytest.fail("server never became healthy")


@pytest.mark.integration
def test_starts_within_startup_timeout(startup_seconds):
    print(f"ready after {startup_seconds:.0f}s")
    assert startup_seconds < STARTUP_TIMEOUT


@pytest.mark.integration
def test_missing_key_rejected(startup_seconds):
    response = requests.post(URL, json=BODY, timeout=60)
    assert response.status_code == 401


@pytest.mark.integration
def test_wrong_key_rejected(startup_seconds):
    headers = {"Authorization": "Bearer not-the-key"}
    response = requests.post(URL, json=BODY, headers=headers, timeout=60)
    assert response.status_code == 401


@pytest.mark.integration
def test_right_key_accepted(startup_seconds):
    # control: proves the 401s above come from the key, not a broken server
    headers = {"Authorization": f"Bearer {os.environ['VLLM_API_KEY']}"}
    response = requests.post(URL, json=BODY, headers=headers, timeout=60)
    assert response.status_code == 200


@pytest.mark.integration
def test_download_leaves_model_on_volume():
    with app.run():
        download_original_model.remote()

    # listdir from outside a container reads the last committed state of the volume
    entries = models_volume.listdir(MODEL_NAME, recursive=True)
    sizes = {entry.path.split("/")[-1]: entry.size for entry in entries}
    assert "config.json" in sizes
    assert sizes.get("model.safetensors", 0) > MIN_WEIGHTS_BYTES


def make_question(stem):
    return Question(question=MCQ(stem=stem, key="k", distractors=["a", "b"]), topic="t")


def run_select_hardest_question(n_candidates, fake_probs):
    inputs = Inputs(
        candidate_questions=[make_question(f"q{i}") for i in range(n_candidates)],
        history=[],
    )
    with (
        patch("src.llm.send_request") as send,
        patch("src.llm.extract_logprobs", side_effect=fake_probs),
    ):
        return select_hardest_question(inputs), send


def test_picks_candidate_least_likely_correct():
    probs = [
        {"Yes": -0.1, "No": -2.3},  # likely correct
        {"Yes": -2.0, "No": -0.2},  # least likely correct
        {"Yes": -1.0, "No": -1.0},
    ]
    result, _ = run_select_hardest_question(3, probs)
    assert result["index"] == 1


def test_one_request_per_candidate():
    probs = [{"Yes": -1.0, "No": -1.0}] * 4
    _, send = run_select_hardest_question(4, probs)
    assert send.call_count == 4


def test_result_shape():
    result, _ = run_select_hardest_question(
        2, [{"Yes": -1.0, "No": -0.5}, {"Yes": -0.5, "No": -1.0}]
    )
    assert set(result) == {"index", "selected_by", "p_selected"}
    assert result["selected_by"] == "lowest"
    assert 0.0 <= result["p_selected"] <= 1.0


def test_missing_yes_no_raises():
    with pytest.raises(ValueError):
        run_select_hardest_question(
            1, ValueError("LLM did not return tokens 'Yes' or 'No'")
        )


def test_no_candidates_raises():
    with pytest.raises(ValueError):
        run_select_hardest_question(0, [])


def test_importing_the_module_creates_the_vllm_key_file_once(tmp_path, monkeypatch):
    key_file = tmp_path / ".env.vllm"
    monkeypatch.setattr("src.config.VLLM_KEY_FILE", str(key_file))
    try:
        importlib.reload(modal_server)
        first_key = key_file.read_text()
        importlib.reload(modal_server)
        second_key = key_file.read_text()
    finally:
        monkeypatch.undo()
        importlib.reload(modal_server)

    assert first_key.startswith("VLLM_API_KEY=")
    assert len(first_key.strip()) > len("VLLM_API_KEY=") + 20
    assert second_key == first_key  # an existing key is never replaced


def test_download_skips_the_download_when_the_weights_are_already_there(
    tmp_path, monkeypatch
):
    weights = tmp_path / MODEL_NAME / "model.safetensors"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"weights")
    monkeypatch.setattr(modal_server, "MODEL_DIR", tmp_path)
    hub = MagicMock()
    with (
        patch.dict(sys.modules, {"huggingface_hub": hub}),
        patch.object(modal_server, "models_volume") as volume,
    ):
        download_original_model.local()

    hub.snapshot_download.assert_not_called()
    volume.commit.assert_not_called()


def test_download_fetches_the_model_and_commits_the_volume(tmp_path, monkeypatch):
    monkeypatch.setattr(modal_server, "MODEL_DIR", tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf-test-token")
    hub = MagicMock()
    with (
        patch.dict(sys.modules, {"huggingface_hub": hub}),
        patch.object(modal_server, "models_volume") as volume,
    ):
        download_original_model.local()

    hub.snapshot_download.assert_called_once_with(
        repo_id=MODEL_NAME, local_dir=tmp_path / MODEL_NAME, token="hf-test-token"
    )
    volume.commit.assert_called_once()


def test_server_start_launches_vllm_on_the_merged_model():
    start = Server._get_user_cls().start._get_raw_f()
    server = SimpleNamespace()
    with patch("subprocess.Popen") as popen:
        start(server)

    cmd = popen.call_args.args[0]
    assert cmd[:3] == ["vllm", "serve", f"{MODEL_DIR}/merged/{SERVED_MODEL}"]
    assert cmd[cmd.index("--served-model-name") + 1] == "llm"
    assert cmd[cmd.index("--port") + 1] == str(VLLM_PORT)
    assert cmd[cmd.index("--logprobs-mode") + 1] == "processed_logprobs"
    assert server.process is popen.return_value


def test_server_stop_terminates_the_vllm_process():
    stop = Server._get_user_cls().stop._get_raw_f()
    server = SimpleNamespace(process=MagicMock())
    stop(server)
    server.process.terminate.assert_called_once()


def test_mcp_server_lists_the_tool_and_returns_the_least_likely_correct_candidate():
    inputs = Inputs(
        candidate_questions=[make_question(f"q{i}") for i in range(3)], history=[]
    )
    probs = [
        {"Yes": -1.0, "No": -1.0},
        {"Yes": -2.0, "No": -0.2},  # least likely correct
        {"Yes": -0.5, "No": -1.0},
    ]

    async def ask_the_server():
        async with Client(make_mcp_server()) as client:
            tools = await client.list_tools()
            result = await client.call_tool(
                "select_hardest_question", {"inputs": inputs.model_dump(mode="json")}
            )
        return tools, result

    with (
        patch("src.llm.send_request"),
        patch("src.llm.extract_logprobs", side_effect=probs),
    ):
        tools, result = asyncio.run(ask_the_server())

    assert [tool.name for tool in tools] == ["select_hardest_question"]
    assert result.data["index"] == 1


def test_web_serves_the_mcp_endpoint():
    mcp_app = web.local()
    assert [route.path for route in mcp_app.routes] == ["/mcp"]


def test_get_test_predictions_scores_the_test_split_of_the_given_model():
    model, tokenizer = MagicMock(), MagicMock()
    unsloth = MagicMock()
    unsloth.FastLanguageModel.from_pretrained.return_value = (model, tokenizer)
    scored = pd.DataFrame(
        {
            "true_yes": [True, False, True],
            "pred_yes": [True, True, False],
            "yes_logit": [1.0, 1.0, -1.0],
            "no_logit": [0.0, 0.0, 0.0],
        }
    )
    with (
        patch.dict(sys.modules, {"unsloth": unsloth}),
        patch("src.train.compute_max_length", return_value=512),
        patch("src.train.create_train_test_split", return_value={"test": "TEST"}),
        patch("src.train.evaluate_dataset", return_value=scored) as evaluate,
    ):
        scores = get_test_predictions.local("some/model/path")

    unsloth.FastLanguageModel.from_pretrained.assert_called_once_with(
        "some/model/path", max_seq_length=512, load_in_4bit=True
    )
    unsloth.FastLanguageModel.for_inference.assert_called_once_with(model)
    assert tokenizer.padding_side == "left"
    evaluate.assert_called_once_with("TEST", tokenizer, model)
    assert scores["n"] == 3
    assert scores["precision"] == 0.5
    assert scores["recall"] == 0.5


def run_train_on_gpu(cfg):
    model, tokenizer = MagicMock(), MagicMock()
    unsloth, trl = MagicMock(), MagicMock()
    unsloth.FastLanguageModel.from_pretrained.return_value = (model, tokenizer)
    unsloth.FastLanguageModel.get_peft_model.return_value = model
    trainer = trl.SFTTrainer.return_value
    trainer.state.log_history = [{"eval_loss": 2.0}, {"loss": 1.5}, {"loss": 1.2}]
    trainer.evaluate.return_value = {"eval_loss": 1.0}
    splits = {
        "train": ["t1", "t2", "t3", "t4"],
        "validation": ["v1", "v2"],
        "test": ["x1"],
    }
    folds = [(["f0-train"], ["f0-val"]), (["f1-train-a", "f1-train-b"], ["f1-val"])]
    scored = pd.DataFrame(
        {
            "true_yes": [True, False],
            "pred_yes": [True, True],
            "yes_logit": [1.0, 2.0],
            "no_logit": [0.0, 0.0],
        }
    )
    with (
        patch.dict(sys.modules, {"unsloth": unsloth, "trl": trl}),
        patch("src.train.compute_max_length", return_value=256),
        patch("src.train.create_train_test_split", return_value=splits),
        patch("src.train.time_folds", return_value=folds) as time_folds,
        patch("src.train.evaluate_dataset", return_value=scored) as evaluate,
        patch(
            "datasets.concatenate_datasets",
            side_effect=lambda parts: list(chain(*parts)),
        ),
        patch.object(modal_server, "runs_volume") as runs_volume,
    ):
        metrics = train_on_gpu.local(cfg)
    return SimpleNamespace(
        metrics=metrics,
        model=model,
        tokenizer=tokenizer,
        unsloth=unsloth,
        trl=trl,
        trainer=trainer,
        splits=splits,
        folds=folds,
        scored=scored,
        time_folds=time_folds,
        evaluate=evaluate,
        runs_volume=runs_volume,
    )


def test_a_sweep_run_trains_on_the_train_split_and_saves_nothing():
    run = run_train_on_gpu({"max_steps": 8, "seed": 7})

    assert run.metrics["eval_loss_start"] == 2.0
    assert run.metrics["eval_loss_end"] == 1.0
    assert run.metrics["train_loss_last"] == 1.2  # the last logged training loss
    assert run.metrics["max_length"] == 256
    assert run.metrics["cfg"]["max_steps"] == 8
    assert run.metrics["cfg"]["lr"] == TRAIN_DEFAULTS["lr"]  # unset keys use defaults
    trainer_kwargs = run.trl.SFTTrainer.call_args.kwargs
    assert trainer_kwargs["train_dataset"] == run.splits["train"]
    assert trainer_kwargs["eval_dataset"] == run.splits["validation"]
    config_kwargs = run.trl.SFTConfig.call_args.kwargs
    assert config_kwargs["max_steps"] == 8
    assert config_kwargs["seed"] == 7
    assert run.unsloth.FastLanguageModel.get_peft_model.call_args.kwargs == {
        "r": TRAIN_DEFAULTS["lora_r"],
        "lora_alpha": TRAIN_DEFAULTS["lora_r"],
        "random_state": 7,
    }
    assert isinstance(run.trainer.add_callback.call_args.args[0], StepTimer)
    run.trainer.train.assert_called_once()
    run.model.save_pretrained.assert_not_called()
    run.runs_volume.commit.assert_not_called()
    run.evaluate.assert_not_called()
    assert "test" not in run.metrics
    assert "scores" not in run.metrics


def test_a_run_without_a_config_saves_the_adapter_to_the_runs_volume():
    run = run_train_on_gpu(None)

    adapter_dir = f"{RUNS_DIR}/{RUN_NAME}/adapter"
    run.model.save_pretrained.assert_called_once_with(adapter_dir)
    run.tokenizer.save_pretrained.assert_called_once_with(adapter_dir)
    run.runs_volume.commit.assert_called_once()
    assert run.metrics["cfg"] == TRAIN_DEFAULTS


def test_a_fold_run_trains_on_the_chosen_time_fold():
    run = run_train_on_gpu({"fold": 1})

    run.time_folds.assert_called_once_with(DATASET_PATH, N_FOLDS)
    trainer_kwargs = run.trl.SFTTrainer.call_args.kwargs
    assert trainer_kwargs["train_dataset"] == run.folds[1][0]
    assert trainer_kwargs["eval_dataset"] == run.folds[1][1]


def test_a_final_run_trains_on_train_plus_validation_and_scores_the_test_split():
    run = run_train_on_gpu({"final": True, "seed": 5})

    trainer_kwargs = run.trl.SFTTrainer.call_args.kwargs
    assert trainer_kwargs["train_dataset"] == (
        run.splits["train"] + run.splits["validation"]
    )
    assert trainer_kwargs["eval_dataset"] == run.splits["test"]
    adapter_dir = f"{RUNS_DIR}/final_seed5/adapter"  # one folder per seed
    run.model.save_pretrained.assert_called_once_with(adapter_dir)
    run.runs_volume.commit.assert_called_once()
    run.evaluate.assert_called_once_with(run.splits["test"], run.tokenizer, run.model)
    assert run.tokenizer.padding_side == "left"
    assert run.metrics["test"]["n"] == 2
    assert run.metrics["test"]["precision"] == 0.5
    assert "scores" not in run.metrics


def test_a_scores_run_returns_the_per_example_logits_without_saving():
    run = run_train_on_gpu({"scores": True})

    assert run.metrics["scores"] == run.scored.to_dict("list")
    assert "test" not in run.metrics
    run.unsloth.FastLanguageModel.for_inference.assert_called_once_with(run.model)
    run.model.save_pretrained.assert_not_called()


def test_merge_adapter_saves_a_16bit_model_and_copies_the_tokenizer_files():
    model, tokenizer = MagicMock(), MagicMock()
    unsloth = MagicMock()
    unsloth.FastLanguageModel.from_pretrained.return_value = (model, tokenizer)
    with (
        patch.dict(sys.modules, {"unsloth": unsloth}),
        patch("src.train.compute_max_length", return_value=256),
        patch("shutil.copy") as copy,
        patch.object(modal_server, "models_volume") as volume,
    ):
        merge_adapter.local()

    merged_dir = f"{MODEL_DIR}/merged/{SERVED_MODEL}"
    unsloth.FastLanguageModel.from_pretrained.assert_called_once_with(
        f"{RUNS_DIR}/{SERVED_MODEL}/adapter",
        max_seq_length=256,
        load_in_4bit=TRAIN_DEFAULTS["load_in_4bit"],
    )
    model.save_pretrained_merged.assert_called_once_with(
        merged_dir, tokenizer, save_method="merged_16bit"
    )
    copied = [call.args[0].name for call in copy.call_args_list]
    assert copied == [
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ]
    assert {call.args[1] for call in copy.call_args_list} == {merged_dir}
    volume.commit.assert_called_once()


def sweep_metrics(job):
    return {
        "cfg": job,
        "eval_loss_end": 1.0 + job["seed"] / 1000,
        "sec_per_example": 0.5,
        "peak_allocated_gb": 10.0,
        "step_times": [0.1, 0.1, 0.1, 0.1],
        "runs_in_process": 1,
    }


def run_sweep(tmp_path, results_for):
    out = tmp_path / "results.json"
    with patch.object(modal_server, "train_on_gpu") as gpu:
        gpu.map.side_effect = lambda jobs, return_exceptions: results_for(jobs)
        sweep.info.raw_f(out=str(out))
    return json.loads(out.read_text())


def test_sweep_records_a_failed_run_and_summarizes_the_rest(tmp_path, capsys):
    def results_for(jobs):
        return [
            RuntimeError("out of memory")
            if (job["name"], job["seed"]) == ("B_bs4", 44)
            else sweep_metrics(job)
            for job in jobs
        ]

    saved = run_sweep(tmp_path, results_for)

    assert len(saved["runs"]) == len(SWEEP) * len(SEEDS)
    failed = [run for run in saved["runs"] if "error" in run]
    assert len(failed) == 1
    assert failed[0]["cfg"]["name"] == "B_bs4"
    assert "out of memory" in failed[0]["error"]
    summary = saved["summary"]
    assert summary["B_bs4"]["n_ok"] == 2
    assert summary["B_bs4"]["n_failed"] == 1
    assert summary["A_bs8"]["n_ok"] == 3
    assert summary["A_bs8"]["updates"] == 4
    assert summary["A_bs8"]["eval_loss_end"]["mean"] == pytest.approx(1.043)
    assert summary["A_bs8"]["eval_loss_end"]["std"] == pytest.approx(0.001)
    assert "runs that reused a process (want 0): 0" in capsys.readouterr().out


def test_sweep_counts_runs_that_reused_a_process(tmp_path, capsys):
    def results_for(jobs):
        runs = [sweep_metrics(job) for job in jobs]
        runs[0]["runs_in_process"] = 2
        return runs

    run_sweep(tmp_path, results_for)

    assert "runs that reused a process (want 0): 1" in capsys.readouterr().out


def tune_metrics(job):
    return {
        "eval_loss_end": 1.0 + job["lr"],
        "peak_allocated_gb": 5.0,
        "step_times": [0.2, 0.4],
    }


def run_tune(tmp_path, results_for, n_trials, grid=False):
    seen_jobs = []

    def fake_map(jobs, return_exceptions):
        seen_jobs.append(jobs)
        return results_for(jobs, len(seen_jobs))

    with patch.object(modal_server, "train_on_gpu") as gpu:
        gpu.map.side_effect = fake_map
        tune.info.raw_f(out=str(tmp_path), n_trials=n_trials, grid=grid)
    return seen_jobs, pd.read_csv(tmp_path / "trials.csv")


def test_tune_runs_every_fold_and_seed_for_each_trial(tmp_path, capsys):
    seen_jobs, trials = run_tune(
        tmp_path, lambda jobs, call: [tune_metrics(j) for j in jobs], n_trials=2
    )

    assert len(seen_jobs) == 2
    for jobs in seen_jobs:
        assert len(jobs) == N_FOLDS * len(SEEDS)
        assert {job["fold"] for job in jobs} == set(range(N_FOLDS))
        assert {job["seed"] for job in jobs} == set(SEEDS)
        assert len({job["lr"] for job in jobs}) == 1  # one config per trial
    assert trials["state"].tolist() == ["COMPLETE", "COMPLETE"]
    assert (trials["value"] > 1.0).all()
    assert "2 complete, 0 pruned/failed" in capsys.readouterr().out


def test_tune_prunes_a_trial_when_any_of_its_runs_fails(tmp_path, capsys):
    def results_for(jobs, call):
        results = [tune_metrics(job) for job in jobs]
        if call == 1:
            results[0] = RuntimeError("out of memory")
        return results

    _, trials = run_tune(tmp_path, results_for, n_trials=2)

    assert trials["state"].tolist() == ["PRUNED", "COMPLETE"]
    assert trials.loc[0, "user_attrs_n_failed"] == 1
    assert "1 complete, 1 pruned/failed" in capsys.readouterr().out


def test_tune_grid_mode_samples_from_the_final_space(tmp_path):
    seen_jobs, _ = run_tune(
        tmp_path,
        lambda jobs, call: [tune_metrics(j) for j in jobs],
        n_trials=1,
        grid=True,
    )

    job = seen_jobs[0][0]
    assert job["lr"] in FINAL_SPACE["lr"]
    assert job["lora_r"] == FINAL_SPACE["lora_r"][0]
    assert job["batch_size"] == FINAL_SPACE["batch_size"][0]
    assert job["max_steps"] == FINAL_SPACE["max_steps"][0]


def test_final_trains_each_seed_and_scores_the_untrained_baseline(tmp_path, capsys):
    runs = [
        {
            "cfg": {"seed": seed},
            "eval_loss_start": 2.0,
            "eval_loss_end": 1.0 - seed / 1000,
            "test": {"accuracy": 0.5},
        }
        for seed in SEEDS
    ]
    baseline = {"accuracy": 0.4}
    with (
        patch.object(modal_server, "train_on_gpu") as gpu,
        patch.object(modal_server, "get_test_predictions") as predictions,
    ):
        gpu.map.return_value = runs
        predictions.remote.return_value = baseline
        final.info.raw_f(out=str(tmp_path))

    gpu.map.assert_called_once_with([{**FINAL_CONFIG, "seed": seed} for seed in SEEDS])
    predictions.remote.assert_called_once_with(str(MODEL_DIR / MODEL_NAME))
    saved = json.loads((tmp_path / "final.json").read_text())
    assert saved == {"runs": runs, "baseline": baseline}
    printed = capsys.readouterr().out
    assert "baseline predictions:" in printed
    assert printed.count("trained seed") == len(SEEDS)
