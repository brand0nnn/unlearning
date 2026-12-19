#!/bin/bash
#SBATCH --job-name=ovn_galign2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:30:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_galign2_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_galign2_%j.err
# Relearn-gradient alignment with the undo direction (preregistration_overnight.json "grad_align_v2").
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn_galign2"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
echo "Node: $(hostname)  Commit: $(git rev-parse --short HEAD)"
export CUDA_LAUNCH_BLOCKING=1
E=$PROJECT_DIR/experiments; P=$E/side_checks/plan3
python studies/learn_french/overnight/scripts/grad_align.py --learned $E/tofu_learn_full_full_qwen3-8b_fr \
    --model gd_en_rk100=$P/ulen_s3_lr5p0e-06_pg0p500_rk100 --model gd_id_rk100=$P/ulid_s3_lr5p0e-06_pg0p500_rk100 \
    --model gd_en_fl4p5=$P/ulen_s43_lr5p0e-06_pg0p500_fl4p5 --model npo_en_b0p01=$P/ulen_s1_lr1p0e-05_pg0p500_b0p01_npo \
    --langs fr,en --n 64 --out studies/learn_french/overnight/results/grad_align.json
