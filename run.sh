#!/bin/bash
#SBATCH --partition=lrz-hpe-p100x4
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

export HF_HOME="$SLURM_SUBMIT_DIR/.hf_cache/$SLURM_JOB_ID"
mkdir -p "$HF_HOME"
unset TRANSFORMERS_CACHE

source "$SLURM_SUBMIT_DIR/.venv/bin/activate"

python src/evaluation/run_model.py "$MODEL_NAME" "$ADAPTER_PATH"