#!/bin/bash
#SBATCH --job-name=ovn_usplit
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:55:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_usplit_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_usplit_%j.err
# 2026-12-23, side_checks/preregistration_update_split.json. Inference + gradients at L only.
# Usage (paths relative to the project dir):
#   sbatch [--partition/--gres overrides] update_split.sbatch <tag> --compute-s
#   sbatch update_split.sbatch <tag> --models name=U_path ...
# Output: overnight/results/update_split_<tag>_<job>.json; S in $SFILE (scratch).
set -euo pipefail
TAG="${1:?tag}"; shift
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn_usplit"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
L=experiments/tofu_learn_full_full_qwen3-8b_fr
SDIR=/mnt/scratch/b/brandonk/unlearning_ckpt/update_split; mkdir -p "$SDIR"
SFILE=$SDIR/S_r128_p16_K16.pt
[ -f "$L/config.json" ] || { echo "missing $L" >&2; exit 1; }
for a in "$@"; do case "$a" in *=*) p="${a#*=}"; [ -f "$p/config.json" ] || {
    echo "missing checkpoint $p" >&2; exit 1; } ;; esac; done
OUT=studies/learn_french/overnight/results; mkdir -p $OUT
echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Commit: $(git rev-parse --short HEAD)"
python studies/learn_french/overnight/scripts/update_split.py --L $L --s-file $SFILE "$@" \
    --out $OUT/update_split_${TAG}_$SLURM_JOB_ID.json
