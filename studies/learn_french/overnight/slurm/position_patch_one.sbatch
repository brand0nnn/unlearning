#!/bin/bash
#SBATCH --job-name=ovn_patch1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_patch1_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_patch1_%j.err
# 2026-12-16: teacher-forced swap (position_patch.py) on ONE kept checkpoint, then the
# generation-mode swap on it. Usage: sbatch position_patch_one.sbatch <ckpt dir>
set -euo pipefail
CK="${1:?ckpt dir}"
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
[ -f "$CK/config.json" ] || { echo "missing checkpoint $CK" >&2; exit 1; }
E=$PROJECT_DIR/experiments; OUT=studies/learn_french/overnight/results; mkdir -p $OUT
N=$(basename "$CK")
python studies/learn_french/overnight/scripts/position_patch.py \
    --learned $E/tofu_learn_full_full_qwen3-8b_fr --never none --skip-control \
    --unlearned "$CK" --out $OUT/position_patch_${N}_$SLURM_JOB_ID.json
python studies/learn_french/overnight/scripts/gen_patch.py \
    --learned $E/tofu_learn_full_full_qwen3-8b_fr --unlearned "$CK" \
    --out $OUT/gen_patch_${N}_$SLURM_JOB_ID.json
