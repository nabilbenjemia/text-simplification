#!/bin/bash
#SBATCH --partition=lrz-hgx-h100-94x4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/finetuning/%x_%j.out

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"

mkdir -p logs/finetuning

MODEL_NAME="$1"
ADAPTER_PATH="${2:-}"

if [ -z "$MODEL_NAME" ]; then
    echo "Usage: sbatch run.sh <model_name> [adapter_path]"
    exit 1
fi

echo "🚀 Running model: $MODEL_NAME"

CACHE_DIR="$SLURM_SUBMIT_DIR/.hf_cache"

mkdir -p "$CACHE_DIR"

export HF_HOME="$CACHE_DIR"
export HF_HUB_CACHE="$CACHE_DIR/hub"
export HF_DATASETS_CACHE="$CACHE_DIR/datasets"
export TRANSFORMERS_CACHE="$CACHE_DIR/transformers"
export TORCH_HOME="$CACHE_DIR/torch"

mkdir -p \
    "$HF_HUB_CACHE" \
    "$HF_DATASETS_CACHE" \
    "$TRANSFORMERS_CACHE" \
    "$TORCH_HOME"

source "$SLURM_SUBMIT_DIR/.venv/bin/activate"

python src/evaluation/run_model.py "$MODEL_NAME" "$ADAPTER_PATH"