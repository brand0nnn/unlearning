#!/bin/bash
#SBATCH --job-name=ovn_stageloc
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:55:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_stageloc_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_stageloc_%j.err
# 2026-12-22, side_checks/preregistration_localise.json (E1 stage pilot, E3 update swap).
# Inference only. Usage:
#   sbatch stage_localise.sbatch <tag> --models name=path ...      (E1)
#   sbatch stage_localise.sbatch <tag> --pairs name=U,R ...        (E3)
# Paths are relative to the project dir. Output: overnight/results/stage_localise_<tag>_<job>.json
set -euo pipefail
TAG="${1:?tag}"; shift
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn_stageloc"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
for a in "$@"; do case "$a" in *=*) for p in $(echo "${a#*=}" | tr ',' ' '); do
    [ -f "$p/config.json" ] || { echo "missing checkpoint $p" >&2; exit 1; }; done ;; esac; done
OUT=studies/learn_french/overnight/results; mkdir -p $OUT
echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Commit: $(git rev-parse --short HEAD)"
python studies/learn_french/overnight/scripts/stage_localise.py "$@" \
    --out $OUT/stage_localise_${TAG}_$SLURM_JOB_ID.json
