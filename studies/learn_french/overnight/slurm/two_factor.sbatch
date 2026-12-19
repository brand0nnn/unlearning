#!/bin/bash
#SBATCH --job-name=ovn_2fac
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_2fac_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_2fac_%j.err
# Two-factor tests (preregistration_overnight.json "two_factor"): retain-controlled recognition + mid-layer overlap.
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn_2fac"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
echo "Node: $(hostname)  Commit: $(git rev-parse --short HEAD)"
E=$PROJECT_DIR/experiments; O=studies/learn_french/overnight/results; S=studies/learn_french/overnight/scripts
python $S/rep_close2.py --model qwen=$E/tofu_learn_full_full_qwen3-8b_fr --model gemma=$E/tofu_learn_full_full_gemma-4-12b_fr \
    --out $O/rep_close2.json
python $S/transfer_gain.py --retain-control \
    --pair qwen=$E/tofu_learn_full_full_qwen3-8b_fr,$E/tofu_learn_retain99_full_qwen3-8b_fr \
    --pair gemma=$E/tofu_learn_full_full_gemma-4-12b_fr,$E/tofu_learn_retain99_full_gemma-4-12b_fr \
    --out $O/transfer_gain_v2.json
