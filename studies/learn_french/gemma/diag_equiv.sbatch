#!/bin/bash
#SBATCH --job-name=gemma_diag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200-141:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/gemma_diag_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/gemma_diag_%j.err
# Inference only: which of text-only copy / released model is loaded correctly (diag_equiv.py).
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/gemma_smoke"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
S=/mnt/scratch/b/brandonk/models
mkdir -p studies/learn_french/gemma/results
python studies/learn_french/gemma/diag_equiv.py --text $S/text/gemma-4-12b-it --raw $S/gemma-4-12B-it \
    --out studies/learn_french/gemma/results/diag_equiv_$SLURM_JOB_ID.json
echo "=== gemma diag complete ==="
