#!/bin/bash
#SBATCH --job-name=ovn_patchfix
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:30:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_patchfix_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_patchfix_%j.err
# Overnight 2026-12-14, pre-registered as position_patch. Inference only.
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
E=$PROJECT_DIR/experiments; P=$E/side_checks/plan3
OUT=studies/learn_french/overnight/results; mkdir -p $OUT
python studies/learn_french/overnight/scripts/position_patch.py \
    --learned $E/tofu_learn_full_full_qwen3-8b_fr --never $E/tofu_learn_retain99_full_qwen3-8b_fr \
    --unlearned $P/ulen_s3_lr5p0e-06_tr0p828 $P/ulid_s3_lr5p0e-06_tr0p828 $P/ulja_s3_lr5p0e-06_tr0p828 \
                $P/ulenpara_s3_lr5p0e-06_pg0p470 $P/ulen_s1_lr1p0e-05_pg0p500_npo \
                $P/ulid_s1_lr1p0e-05_pg0p500_npo $P/ulja_s1_lr2p0e-05_pg0p500_npo \
    --out $OUT/position_patch_fixed_$SLURM_JOB_ID.json
