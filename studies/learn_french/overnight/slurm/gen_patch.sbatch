#!/bin/bash
#SBATCH --job-name=ovn_genpatch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:55:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_genpatch_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_genpatch_%j.err
# 2026-12-16, pre-registered as gen_swap. Inference only. Usage: sbatch gen_patch.sbatch <tag> <ckpt>...
set -euo pipefail
TAG="${1:?tag}"; shift
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
for c in "$@"; do [ -f "$c/config.json" ] || { echo "missing checkpoint $c" >&2; exit 1; }; done
OUT=studies/learn_french/overnight/results; mkdir -p $OUT
echo "Commit: $(git rev-parse --short HEAD)"
python studies/learn_french/overnight/scripts/gen_patch.py \
    --learned experiments/tofu_learn_full_full_qwen3-8b_fr --unlearned "$@" \
    --out $OUT/gen_patch_${TAG}_$SLURM_JOB_ID.json
