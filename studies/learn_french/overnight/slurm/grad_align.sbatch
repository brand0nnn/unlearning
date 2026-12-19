#!/bin/bash
#SBATCH --job-name=ovn_galign
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:30:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_galign_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_galign_%j.err
# Relearn-gradient alignment with the undo direction (preregistration_overnight.json "grad_align").
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn_galign"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
echo "Node: $(hostname)  Commit: $(git rev-parse --short HEAD)"
export CUDA_LAUNCH_BLOCKING=1
E=$PROJECT_DIR/experiments; P=$E/side_checks/plan3
python studies/learn_french/overnight/scripts/grad_align.py --learned $E/tofu_learn_full_full_qwen3-8b_fr \
    --model gd_en=$P/ulen_s3_lr5p0e-06_tr0p828 --model gd_id=$P/ulid_s3_lr5p0e-06_tr0p828 \
    --model gd_enpara=$P/ulenpara_s3_lr5p0e-06_pg0p470 --model gd_ja=$P/ulja_s3_lr5p0e-06_pg0p470 \
    --model npo_en1=$P/ulen_s1_lr1p0e-05_pg0p500_npo --model npo_en3=$P/ulen_s3_lr1p0e-05_pg0p500_npo \
    --model npo_id1=$P/ulid_s1_lr1p0e-05_pg0p500_npo --model npo_id2=$P/ulid_s2_lr1p0e-05_pg0p500_npo \
    --model npo_ja1=$P/ulja_s1_lr2p0e-05_pg0p500_npo --model npo_ja3=$P/ulja_s3_lr2p0e-05_pg0p500_npo \
    --langs fr,en --n 64 --out studies/learn_french/overnight/results/grad_align.json
