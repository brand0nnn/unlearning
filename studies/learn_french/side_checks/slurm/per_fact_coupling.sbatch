#!/bin/bash
#SBATCH --job-name=side_pfc
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200-141:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/side_pfc_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/side_pfc_%j.err
# Per-fact relearning coupling (preregistration_plan6.json "per_fact_coupling") on one or more
# kept unlearned models, in order. Pure inference + gradients; reads checkpoints only.
#   env MODELS="gd_en_s3:ulen_s3_lr5p0e-06_tr0p828 id_s3:ulid_s3_lr5p0e-06_tr0p828" [SMOKE=1] \
#       sbatch studies/learn_french/side_checks/slurm/per_fact_coupling.sbatch
# SMOKE=1 runs the first model with 2 facts and 8 relearn rows into coupling_pf_smoke/ first.
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"
SIDE="studies/learn_french/side_checks"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
export UNLEARN_RESULTS_DIR="$PROJECT_DIR/$SIDE/results"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export TMPDIR="$PROJECT_DIR/.tmp/side_pfc_${SLURM_JOB_ID}"; mkdir -p "$TMPDIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source ~/.env_hf
FR_FT="$PROJECT_DIR/experiments/tofu_learn_full_full_qwen3-8b_fr"
P="$PROJECT_DIR/experiments/side_checks/plan3"
MODELS="${MODELS:?set MODELS='label:stem ...'}"
echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Commit: $(git rev-parse --short HEAD)"
first=1
for m in $MODELS; do
    L="${m%%:*}"; S="${m#*:}"
    [ -f "$P/$S/config.json" ] || { echo "MISSING $P/$S" >&2; exit 1; }
    if [ "${SMOKE:-0}" = 1 ] && [ $first = 1 ]; then
        echo "=== smoke: $L ==="
        python "$SIDE/scripts/per_fact_coupling.py" --theta-l "$FR_FT" --theta-u "$P/$S" \
            --label "${L}_smoke" --max-facts 2 --n-relearn-rows 8 \
            --out "$UNLEARN_RESULTS_DIR/plan3/coupling_pf_smoke/${L}_${SLURM_JOB_ID}.json"
    fi
    first=0
    OUT="$UNLEARN_RESULTS_DIR/plan3/coupling_pf/$L.json"
    if [ -f "$OUT" ]; then echo "skip $L (exists)"; continue; fi
    echo "=== $L ($S) ==="
    python "$SIDE/scripts/per_fact_coupling.py" --theta-l "$FR_FT" --theta-u "$P/$S" \
        --label "$L" --out "$OUT"
done
echo "=== per-fact coupling done ==="
