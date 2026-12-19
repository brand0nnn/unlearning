#!/bin/bash
#SBATCH --job-name=ovn_galign3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=02:30:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_galign3_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_galign3_%j.err
# Relearn-gradient alignment with the undo direction (preregistration_overnight.json "grad_align_gd_id_seed").
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn_galign3"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
echo "Node: $(hostname)  Commit: $(git rev-parse --short HEAD)"
export CUDA_LAUNCH_BLOCKING=1
E=$PROJECT_DIR/experiments; P=$E/side_checks/plan3
python studies/learn_french/overnight/scripts/grad_align.py --learned $E/tofu_learn_full_full_qwen3-8b_fr \
    --model gd_id_s1=$P/ulid_s1_lr5p0e-06_tr0p828 \
    --langs fr,en --n 64 --out studies/learn_french/overnight/results/grad_align.json
