from pathlib import Path

MODAL_URL = "https://madisonbsperry--vllm-inference-server.us-west.modal.direct"

N_GPU = 1
MINUTES = 60
VLLM_PORT = 8000
ROUTING_REGION = "us-west"
GPU = "A10"
SCALEDOWN_WINDOW = 15 * MINUTES
STARTUP_TIMEOUT = 8 * MINUTES

MODEL_NAME = "unsloth/Llama-3.2-1B"
MODEL_DIR = Path("/root/.cache/models")
RUNS_DIR = Path("/runs")
RUN_NAME = "run1"  # use a new name for each run

VLLM_URL = "/v1/completions"
VLLM_KEY_FILE = ".env.vllm"


# training
MAX_SEQ_LENGTH = 2048
DATASET_PATH = "src/fake_data.jsonl"
HISTORY_SIZE = 5


BATCH_SIZE = 5

YES_TOKEN_ID = 7566
NO_TOKEN_ID = 2360
