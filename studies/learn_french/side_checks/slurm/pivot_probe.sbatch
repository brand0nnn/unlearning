#!/bin/bash
#SBATCH --job-name=side_pivot
#SBATCH --partition=gpu
#SBATCH --exclude=xgpj0,xgph3
#SBATCH --gres=gpu:h200-141:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/side_pivot_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/side_pivot_%j.err
# Internal-pivot probe on fr_ft (preregistration_plan6.json "pivot_probe"). No training.
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"
SIDE="studies/learn_french/side_checks"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export TMPDIR="$PROJECT_DIR/.tmp/side_pivot_${SLURM_JOB_ID}"; mkdir -p "$TMPDIR"
source ~/.env_hf
FR_FT="$PROJECT_DIR/experiments/tofu_learn_full_full_qwen3-8b_fr"
OUT="$PROJECT_DIR/$SIDE/results/plan3/mechanism/pivot.json"
echo "Node: $(hostname)  Commit: $(git rev-parse --short HEAD)  -> $OUT"
python "$SIDE/scripts/pivot_probe.py" --theta "$FR_FT" --out "$OUT"
echo "=== pivot probe done ==="
