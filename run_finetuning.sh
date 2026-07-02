#!/bin/bash
#SBATCH --partition=lrz-hgx-h100-94x4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/FINE_TUNING_02.07_%x_%j.out

set -e

cd "$SLURM_SUBMIT_DIR"


source "$SLURM_SUBMIT_DIR/.venv/bin/activate"
which python

cd "$SLURM_SUBMIT_DIR/src/finetuning"


python train.py