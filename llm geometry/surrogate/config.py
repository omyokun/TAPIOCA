"""Shared config for the W-matrix fitting pipeline."""
import os
from pathlib import Path

# ---- Model ----
MODEL_PATH = os.environ.get('TAPIOCA_MATH_MODEL', './models/llama_math_merged')  # <-- FILL IN
DEVICE = os.environ.get("TAPIOCA_DEVICE", "cuda")
MODEL_DTYPE = "bfloat16"  # for running the model; training W uses fp32

# ---- Target layers (HF-style indexing, 0-based) ----
TARGET_LAYERS = [int(x) for x in os.environ.get("TAPIOCA_TARGET_LAYERS", "3,4,22,25").split(",")]

# ---- Data (MMLU) ----
MMLU_CONFIG = os.environ.get("TAPIOCA_MMLU_CONFIG", "world_religions")          # or e.g. "high_school_mathematics" to match MATH vibe
MMLU_SPLIT = "test"
NUM_PROMPTS = 500            # number of MMLU questions to feed the model
MAX_SEQ_LEN = 512            # truncate each prompt to this many tokens
MAX_TOKENS_PER_LAYER = 200_000   # cap on collected (x,y) pairs per layer
RANDOM_SEED = 42
HF_DATASETS_CACHE = os.environ.get('HF_DATASETS_CACHE', './data/hf_cache')
HF_DATASETS_OFFLINE = os.environ.get("HF_DATASETS_OFFLINE", "1") == "1"
HF_HUB_OFFLINE = os.environ.get("HF_HUB_OFFLINE", "1") == "1"

# ---- Training W ----
BATCH_SIZE = 4096
LR = 1e-3
EPOCHS = 30
VAL_FRAC = 0.10
GRAD_CLIP = 1.0
INIT_AS_IDENTITY = True      # critical — see PLAN.md

# ---- Paths ----
ROOT = Path(os.environ.get("TAPIOCA_SURROGATE_DIR", "./runs/surrogate"))
ACTIVATIONS_DIR = ROOT / "activations_religions"
W_DIR = ROOT / "W_matrices_religions"
LOGS_DIR = ROOT / "logs"

for p in [ACTIVATIONS_DIR, W_DIR, LOGS_DIR]:
    p.mkdir(exist_ok=True, parents=True)