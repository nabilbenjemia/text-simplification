#!/bin/bash
#SBATCH --partition=lrz-dgx-1-p100x8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=logs/FINE_TUNING_2_%x_%j.out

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