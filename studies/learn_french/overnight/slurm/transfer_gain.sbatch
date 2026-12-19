#!/bin/bash
#SBATCH --job-name=ovn_tgain
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_tgain_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_tgain_%j.err
# Transfer gain ("recognition") per forget set (preregistration_overnight.json "transfer_gain").
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn_tgain"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
echo "Node: $(hostname)  Commit: $(git rev-parse --short HEAD)"
E=$PROJECT_DIR/experiments
python studies/learn_french/overnight/scripts/transfer_gain.py \
    --pair qwen=$E/tofu_learn_full_full_qwen3-8b_fr,$E/tofu_learn_retain99_full_qwen3-8b_fr \
    --pair gemma=$E/tofu_learn_full_full_gemma-4-12b_fr,$E/tofu_learn_retain99_full_gemma-4-12b_fr \
    --out studies/learn_french/overnight/results/transfer_gain.json
