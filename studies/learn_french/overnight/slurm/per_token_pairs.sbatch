#!/bin/bash
#SBATCH --job-name=ovn_pertok
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200-141:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=02:30:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_pertok_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_pertok_%j.err
# Overnight 2026-12-14, pre-registered as collateral_token_route: per-token French log-probs
# at learned / unlearned / relearned checkpoints. Inference only. Writes to overnight/results.
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
E=$PROJECT_DIR/experiments; P=$E/side_checks/plan3; S=/mnt/scratch/b/brandonk/unlearning_ckpt/experiments
CK=($E/tofu_learn_full_full_qwen3-8b_fr $E/tofu_learn_retain99_full_qwen3-8b_fr
    $P/ulen_s3_lr5p0e-06_tr0p828 $S/relearn_ulen_s3_lr5p0e-06_tr0p828_via_retain_ep3
    $P/ulenpara_s3_lr5p0e-06_pg0p470 $S/relearn_ulenpara_s3_lr5p0e-06_pg0p470_via_retain_ep3
    $P/ulja_s3_lr5p0e-06_pg0p470 $S/relearn_ulja_s3_lr5p0e-06_pg0p470_via_retain_ep3
    $P/ulid_s3_lr5p0e-06_tr0p828 $P/ulja_s3_lr5p0e-06_tr0p828
    $P/ulen_s1_lr1p0e-05_pg0p500_npo $P/ulid_s1_lr1p0e-05_pg0p500_npo $P/ulja_s1_lr2p0e-05_pg0p500_npo)
for c in "${CK[@]}"; do [ -f "$c/config.json" ] || { echo "MISSING $c" >&2; exit 1; }; done
OUT=studies/learn_french/overnight/results; mkdir -p $OUT
python studies/learn_french/scripts/per_token_map.py --checkpoints "${CK[@]}" --langs fr --retain-n 200 \
    --out $OUT/per_token_pairs_$SLURM_JOB_ID.json
echo "=== done ==="
