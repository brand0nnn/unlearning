#!/bin/bash
#SBATCH --job-name=gemma_ppl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200-141:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=01:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/gemma_ppl_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/gemma_ppl_%j.err
# Inference only: where does Gemma 4 perplexity go (diag_ppl.py).
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/gemma_smoke"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
S=/mnt/scratch/b/brandonk/models
# TF_PATH (optional): a --target dir with a newer transformers, put ahead of the shared
# venv for THIS job only. The venv itself is never changed (Qwen jobs use it).
if [ -n "${TF_PATH:-}" ]; then export PYTHONPATH="$TF_PATH${PYTHONPATH:+:$PYTHONPATH}"; fi
python -c "import transformers, tokenizers; print('transformers', transformers.__version__, transformers.__file__, 'tokenizers', tokenizers.__version__)"
mkdir -p studies/learn_french/gemma/results
python studies/learn_french/gemma/diag_ppl.py --gemma ${GEMMA_DIR:-$S/text/gemma-4-12b-it} --raw-tok $S/gemma-4-12B-it \
    --out studies/learn_french/gemma/results/diag_ppl_$SLURM_JOB_ID.json
echo "=== gemma diag complete ==="
