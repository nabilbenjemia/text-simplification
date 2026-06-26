#!/bin/bash
#SBATCH --partition=lrz-hgx-a100-80x4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/FINE_TUNING_ALL_%x_%j.out

set -e

cd "$SLURM_SUBMIT_DIR"

# =========================
# Load environment
# =========================

source "$SLURM_SUBMIT_DIR/.venv/bin/activate"
which python

# =========================
# Move to project directory
# =========================
cd "$SLURM_SUBMIT_DIR/src/finetuning"

# =========================
# Run training
# =========================
python train.py