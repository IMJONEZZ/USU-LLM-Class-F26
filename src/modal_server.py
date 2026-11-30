import os
import secrets
from pathlib import Path

import modal

from src.config import (
    GPU,
    MODEL_DIR,
    MODEL_NAME,
    ROUTING_REGION,
    SCALEDOWN_WINDOW,
    STARTUP_TIMEOUT,
    VLLM_KEY_FILE,
    VLLM_PORT,
    MAX_SEQ_LENGTH,
    ADAPTER_DIR,
)
from src.llm import extract_logprobs, send_request
from src.prompts import prompt_to_user_message
from src.schemas import Inputs
from src.stats import select_best
from src.train import create_train_test_split

if modal.is_local() and not Path(VLLM_KEY_FILE).exists():
    Path(VLLM_KEY_FILE).write_text(f"VLLM_API_KEY={secrets.token_urlsafe(32)}\n")
vllm_secret = modal.Secret.from_dotenv(filename=VLLM_KEY_FILE)

model_volume = modal.Volume.from_name("base-model-store", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("vllm-cache", create_if_missing=True)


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
app = modal.App("vllm-inference")


volumes = {MODEL_DIR: model_volume, "/root/.cache/vllm": vllm_cache_vol}


@app.function(
    volumes={MODEL_DIR: model_volume},
    image=download_image,
    secrets=[modal.Secret.from_dotenv()],
)  # .as_posix() converts a path object into a string
def download_model():
    from huggingface_hub import snapshot_download

    if (MODEL_DIR / MODEL_NAME / "model.safetensors").exists:
        print(f"Model already on the volume at {MODEL_DIR / MODEL_NAME}")
        return
    snapshot_download(
        repo_id=MODEL_NAME,
        local_dir=MODEL_DIR / MODEL_NAME,
        token=os.environ["HF_TOKEN"],
    )
    print(f"Model downloaded to {MODEL_DIR / MODEL_NAME}")
    model_volume.commit()
    print("Model commited!")


@app.server(
    image=inference_image,
    gpu=GPU,
    scaledown_window=SCALEDOWN_WINDOW,
    startup_timeout=STARTUP_TIMEOUT,
    volumes=volumes,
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
            str(MODEL_DIR / MODEL_NAME),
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


@app.function(image=inference_image, secrets=[vllm_secret])
@modal.fastapi_endpoint(
    label="retrieval-ai", method="POST", requires_proxy_auth=True, docs=True
)
def get_idx(inputs: Inputs) -> dict:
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


@app.function(
    gpu=GPU, image=inference_image, secrets=[modal.Secret.from_name("hf-token")]
)
def train_on_gpu():
    from unsloth import FastLanguageModel
    from trl import SFTTrainer, SFTConfig

    model, tokenizer = FastLanguageModel.from_pretrained(
        str(MODEL_DIR / MODEL_NAME), max_seq_length=MAX_SEQ_LENGTH, load_in_4bit=True
    )

    datasets = create_train_test_split(
        model_name=str(MODEL_DIR / MODEL_NAME),
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(model)
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=datasets["train"],
        eval_dataset=datasets["eval"],
        args=SFTConfig(
            output_dir=f"{ADAPTER_DIR}/checkpoints",
            learning_rate=2e-4,
            optim="adamw_8bit",
            max_length=MAX_SEQ_LENGTH,
            logging_steps=1,
            seed=42,
        ),
    )
    trainer.train()
