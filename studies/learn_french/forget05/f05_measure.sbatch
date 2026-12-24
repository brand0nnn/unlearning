#!/bin/bash
#SBATCH --job-name=f05_meas
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:55:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/f05_meas_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/f05_meas_%j.err
# 2026-12-25, forget05/preregistration_forget05.json: score reference models on French forget05.
#     sbatch f05_measure.sbatch <checkpoint dir> ...
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/f05_meas"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
echo "Node: $(hostname)"; echo "Commit: $(git rev-parse --short HEAD)"
python -c "from huggingface_hub import snapshot_download; snapshot_download('joeddav/xlm-roberta-large-xnli')" >/dev/null
python studies/learn_french/forget05/measure_f05.py --checkpoints "$@" \
    --out-dir studies/learn_french/forget05/results/f05/reference
