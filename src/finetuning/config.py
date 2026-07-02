# config.py

# MODEL
MODEL_NAME = "Qwen/Qwen3.5-2B"


# Paths
DATA_PATH = "../../data/cochraneauto_sents_train.csv"
OUTPUT_DIR = None  # Set this to your desired output directory for saving models and logs
TRAIN_PATH = "../../data/cochraneauto_sents_train.csv"
VAL_PATH = "../../data/cochraneauto_sents_val.csv"
TEST_PATH = "../../data/cochraneauto_sents_test.csv"

# training
BATCH_SIZE = 4
GRAD_ACCUM_STEPS = 4
EPOCHS = 3
LR = 5e-5
MAX_LENGTH = 512

# system
DATALOADER_WORKERS = 2
USE_BF16 = True

# logging
LOGGING_STEPS = 20

# gradient clipping
MAX_GRAD_NORM = 1.0

# scheduler
SCHEDULER_TYPE = "cosine"
WARMUP_RATIO = 0.05

# LoRA
LORA_R = 16 
LORA_ALPHA = 32 
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]