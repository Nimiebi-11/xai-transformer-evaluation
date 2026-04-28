# src/config.py
# ─────────────────────────────────────────────────────────────────────────────
# Central configuration for all experiments.
# Edit this file to change hyperparameters across the entire pipeline.
# ─────────────────────────────────────────────────────────────────────────────

# ── Model & Data ─────────────────────────────────────────────────────────────
MODEL_NAME      = "distilbert-base-uncased"
DATASET_NAME    = "imdb"
NUM_LABELS      = 2
MAX_LENGTH      = 256

# ── Training ──────────────────────────────────────────────────────────────────
BATCH_SIZE      = 16
LEARNING_RATE   = 2e-5
NUM_EPOCHS      = 3
WARMUP_STEPS    = 500
WEIGHT_DECAY    = 0.01
SEED            = 42

# ── Paths ─────────────────────────────────────────────────────────────────────
OUTPUT_DIR      = "./results/model"
FIGURES_DIR     = "./figures"
RESULTS_DIR     = "./results"

# ── XAI — Integrated Gradients ───────────────────────────────────────────────
N_STEPS_IG      = 50        # interpolation steps along baseline path

# ── XAI — SHAP ────────────────────────────────────────────────────────────────
N_BACKGROUND_SHAP = 100     # background samples for KernelSHAP

# ── XAI — LIME ────────────────────────────────────────────────────────────────
N_SAMPLES_LIME  = 500       # perturbation samples for local surrogate

# ── Evaluation ────────────────────────────────────────────────────────────────
EVAL_SAMPLES          = 500                 # number of test samples to evaluate
FAITHFULNESS_TOP_K    = [5, 10, 15]         # tokens to mask per faithfulness test
STABILITY_N_RUNS      = 10                  # perturbation runs per sample
STABILITY_NOISE_STD   = 0.01               # Gaussian noise std on embeddings

LABEL_NAMES = {0: "Negative", 1: "Positive"}
