"""
Helper bersama untuk semua skenario: setup path, seed, dan konfigurasi default.

Kalau mau "FAST MODE" (test cepet di laptop lemot), set environment variable:
    PowerShell : $env:FAST_MODE="1"
    Bash       : export FAST_MODE=1
Default: pakai dataset Kaggle penuh.
"""

import os
import sys
import numpy as np
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.append(BASE_DIR)

DATA_DIR = os.path.join(BASE_DIR, "data", "chest_xray")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")
SCALER_PATH = os.path.join(MODELS_DIR, "minmax_scaler.pkl")

# ---------------- Config ---------------- #
IMG_SIZE = (128, 128)
GRAYSCALE = True                 # 1 channel. False -> RGB (lebih berat).
CHANNELS = 1 if GRAYSCALE else 3
INPUT_SHAPE = (*IMG_SIZE, CHANNELS)

FAST_MODE = os.environ.get("FAST_MODE", "0") == "1"
if FAST_MODE:
    # Preserve rasio imbalance ~1:2.5 tapi dengan jumlah lebih kecil
    MAX_NORMAL = 400
    MAX_PNEUMONIA = 1000
    EPOCHS = 10
    BATCH_SIZE = 32
    print("[FAST_MODE] aktif — pakai subset 400:1000 citra, 10 epoch.")
else:
    MAX_NORMAL = None           # ambil semua (~1583 citra)
    MAX_PNEUMONIA = None        # ambil semua (~4273 citra)
    EPOCHS = 20
    BATCH_SIZE = 32

PCA_N_COMPONENTS = 256
LEARNING_RATE = 1e-3
PATIENCE = 8
SEED = 42


def set_seed():
    """Set seed untuk reproducibility."""
    np.random.seed(SEED)
    tf.random.set_seed(SEED)
    os.environ["PYTHONHASHSEED"] = str(SEED)


def ensure_dirs():
    for d in [RESULTS_DIR, MODELS_DIR]:
        os.makedirs(d, exist_ok=True)


def banner(text):
    line = "#" * 60
    print(f"\n{line}\n#  {text}\n{line}")
