#!/bin/bash
#SBATCH --job-name=ovn_rep
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_rep_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_rep_%j.err
# Representational closeness to French per layer (preregistration_overnight.json "rep_close").
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn_rep"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
echo "Node: $(hostname)  Commit: $(git rev-parse --short HEAD)"
E=$PROJECT_DIR/experiments
python studies/learn_french/overnight/scripts/rep_close.py \
    --model learned_fr=$E/tofu_learn_full_full_qwen3-8b_fr --model base=Qwen/Qwen3-8B \
    --out studies/learn_french/overnight/results/rep_close.json
