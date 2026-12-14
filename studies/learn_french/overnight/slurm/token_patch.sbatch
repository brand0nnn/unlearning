#!/bin/bash
#SBATCH --job-name=ovn_tokpatch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_tokpatch_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_tokpatch_%j.err
# Overnight 2026-12-14, pre-registered as token_patch. Inference only.
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
E=$PROJECT_DIR/experiments; P=$E/side_checks/plan3
OUT=studies/learn_french/overnight/results; mkdir -p $OUT
MODELS="$P/ulen_s3_lr5p0e-06_tr0p828 $P/ulenpara_s3_lr5p0e-06_pg0p470 $P/ulja_s3_lr5p0e-06_pg0p470 \
        $P/ulja_s3_lr5p0e-06_tr0p828 $P/ulid_s3_lr5p0e-06_tr0p828 $P/ulen_s1_lr1p0e-05_pg0p500_npo \
        $P/ulid_s1_lr1p0e-05_pg0p500_npo $P/ulja_s1_lr2p0e-05_pg0p500_npo \
        /mnt/scratch/b/brandonk/unlearning_ckpt/experiments/tr_levels/tofu_unlearn_gradient_difference_forget01_fullft_qwen3-8b_ulen_floornone_tr0p828 \
        /mnt/scratch/b/brandonk/unlearning_ckpt/experiments/tr_levels/tofu_unlearn_gradient_difference_forget01_fullft_qwen3-8b_ulja_floornone_tr0p828 \
        /mnt/scratch/b/brandonk/unlearning_ckpt/experiments/tr_levels/tofu_unlearn_gradient_difference_forget01_fullft_qwen3-8b_ulid_floornone_tr0p783"
# EXTRA_MODELS (env): more unlearned checkpoints, e.g. the new NPO arms once they are saved
# ONLY_MODELS (env): score only these checkpoints instead of the 11 above (2026-12-14, NPO held-out arms)
MODELS="${ONLY_MODELS:-$MODELS}"
python studies/learn_french/overnight/scripts/position_patch.py --per-token \
    --learned $E/tofu_learn_full_full_qwen3-8b_fr --never none --skip-control \
    --unlearned $MODELS ${EXTRA_MODELS:-} \
    --out $OUT/token_patch_$SLURM_JOB_ID.json

