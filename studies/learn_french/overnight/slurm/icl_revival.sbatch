#!/bin/bash
#SBATCH --job-name=ovn_icl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_icl_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_icl_%j.err
# Overnight 2026-12-14, pre-registered as icl_revival. Inference only.
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
E=$PROJECT_DIR/experiments; P=$E/side_checks/plan3
OUT=studies/learn_french/overnight/results; mkdir -p $OUT
python studies/learn_french/overnight/scripts/icl_revival.py \
    --models $E/tofu_learn_full_full_qwen3-8b_fr $E/tofu_learn_retain99_full_qwen3-8b_fr \
             $P/ulen_s3_lr5p0e-06_tr0p828 $P/ulenpara_s3_lr5p0e-06_pg0p470 $P/ulja_s3_lr5p0e-06_pg0p470 \
             $P/ulja_s3_lr5p0e-06_tr0p828 $P/ulid_s3_lr5p0e-06_tr0p828 $P/ulen_s1_lr1p0e-05_pg0p500_npo \
             $P/ulid_s1_lr1p0e-05_pg0p500_npo $P/ulja_s1_lr2p0e-05_pg0p500_npo \
    --out $OUT/icl_revival_$SLURM_JOB_ID.json
