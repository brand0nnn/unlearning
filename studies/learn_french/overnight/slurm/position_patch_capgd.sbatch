#!/bin/bash
#SBATCH --job-name=ovn_patchcap
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_patchcap_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_patchcap_%j.err
# Pre-registered as capped_gd_mirror (preregistration_overnight.json). Inference only.
# Same settings as position_patch_heldout.sbatch, on the one kept capped-GD model.
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
E=$PROJECT_DIR/experiments; P=$E/side_checks/plan3
CK=$P/ulen_s43_lr5p0e-06_pg0p500_fl4p5
[ -f "$CK/config.json" ] || { echo "missing kept checkpoint $CK" >&2; exit 1; }
OUT=studies/learn_french/overnight/results; mkdir -p $OUT
python studies/learn_french/overnight/scripts/position_patch.py \
    --learned $E/tofu_learn_full_full_qwen3-8b_fr --never none --skip-control \
    --unlearned $CK \
    --out $OUT/position_patch_capgd_$SLURM_JOB_ID.json
