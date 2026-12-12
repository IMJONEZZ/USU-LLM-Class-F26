"""Settings shared by the server, the client and training.

This covers the Modal URLs and regions, the Yes and No token ids, the data
paths and split sizes, and the training and search settings.
"""

from pathlib import Path

MODAL_URL = "https://madisonbsperry--optimized-learning-server.us-west.modal.direct"

MINUTES = 60
VLLM_PORT = 8000
ROUTING_REGION = "us-west"
GPU = "A10"
SCALEDOWN_WINDOW = 15 * MINUTES
STARTUP_TIMEOUT = 8 * MINUTES

MODEL_NAME = "unsloth/Llama-3.2-1B"
MODEL_DIR = Path("/root/.cache/models")
RUNS_DIR = Path("/runs")
RUN_NAME = "run2"  # use a new name for each run
# model the vLLM server serves: runs/<name>/adapter merged into merged/<name>
SERVED_MODEL = "final_seed42"

VLLM_URL = "/v1/completions"
VLLM_KEY_FILE = ".env.vllm"


# training
DATASET_PATH = "data/data.jsonl"


BATCH_SIZE = 5  # evaluation batch size

# time-ordered split: oldest examples train, then validation, newest test.
# With 43 examples: train 28, val 10, test 5. Shares are rounded up.
VAL_FRAC = 0.23
TEST_FRAC = 0.11

# training knobs the sweep varies; train_on_gpu merges a config over these
TRAIN_DEFAULTS = {
    "load_in_4bit": True,
    "optim": "adamw_8bit",
    "batch_size": 8,
    "lr": 2e-4,
    "lora_r": 16,  # lora_alpha is set equal to the rank
    "max_steps": -1,  # -1 = train for 1 epoch; a positive number = exactly that many updates
    "seed": 42,
}
SEEDS = [42, 43, 44]  # the sweep runs every config once per seed

# Optuna search space. Every trial runs N_FOLDS time-ordered folds x SEEDS.
LRS = [5e-5, 1e-4, 2e-4, 4e-4]
RANKS = [8, 16, 32]
BATCH_SIZES = [4, 8, 16]
UPDATES = [4, 8, 16, 32]  # passed as max_steps
SEARCH_SPACE = {
    "lr": LRS,
    "lora_r": RANKS,
    "batch_size": BATCH_SIZES,
    "max_steps": UPDATES,
}
N_FOLDS = 5
N_TRIALS = 40
# final run: best config from the first search, with lower learning rates.
# Run exhaustively with Optuna's GridSampler (6 trials).
FINAL_SPACE = {
    "lr": [4e-5, 3e-5, 2e-5, 1.5e-5, 1e-5, 5e-6],
    "lora_r": [32],
    "batch_size": [16],
    "max_steps": [16],
}
# one change per run
# 4-bit base + adamw_8bit for all (the defaults). Batch size varies in two groups:
#   A: 1 epoch each, so the number of updates differs (28 examples: 1, 2, 4, 7)
#   B: exactly 8 updates each, so the number of examples seen differs
SWEEP = [
    {"name": "A_bs32", "batch_size": 32},
    {"name": "A_bs16", "batch_size": 16},
    {"name": "A_bs8", "batch_size": 8},
    {"name": "A_bs4", "batch_size": 4},
    {"name": "B_bs32", "batch_size": 32, "max_steps": 8},
    {"name": "B_bs16", "batch_size": 16, "max_steps": 8},
    {"name": "B_bs8", "batch_size": 8, "max_steps": 8},
    {"name": "B_bs4", "batch_size": 4, "max_steps": 8},
]

# best config from the searches: train on all non-test examples, score the test set
FINAL_CONFIG = {
    "name": "final",
    "final": True,
    "lr": 5e-5,
    "lora_r": 32,
    "batch_size": 16,
    "max_steps": 16,
}

YES_TOKEN_ID = 7566
NO_TOKEN_ID = 2360
