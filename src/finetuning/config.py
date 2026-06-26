# config.py

# =========================
# MODEL
# =========================
MODEL_NAME = "Qwen/Qwen3.5-2B"

# =========================
# PATHS
# =========================
DATA_PATH = "../../data/cochraneauto_sents_train.csv"
OUTPUT_DIR = "./outputs/qwen3.5-lora-3epoch-LR5e-5-batch4-gradaccum4-maxlen256"
TRAIN_PATH = "../../data/cochraneauto_sents_train.csv"
VAL_PATH = "../../data/cochraneauto_sents_val.csv"
TEST_PATH = "../../data/cochraneauto_sents_test.csv"

# =========================
# TRAINING
# =========================
MAX_LENGTH = 256

BATCH_SIZE = 4
GRAD_ACCUM = 4

LR = 5e-5
EPOCHS = 3

# =========================
# HARDWARE
# =========================
USE_BF16 = True

DATALOADER_WORKERS = 4

# =========================
# LOGGING / SAVING
# =========================
LOGGING_STEPS = 10
SAVE_STEPS = 500
EVAL_STEPS = 500
SAVE_TOTAL_LIMIT = 2