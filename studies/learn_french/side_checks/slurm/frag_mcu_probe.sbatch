#!/bin/bash
#SBATCH --job-name=side_frag
#SBATCH --partition=gpu
#SBATCH --exclude=xgpj0,xgph3
#SBATCH --gres=gpu:h200-141:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/side_frag_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/side_frag_%j.err
# FRAG (arXiv 2608.25429) + minor-component (arXiv 2605.11685) diagnostics on every kept model
# (preregistration_plan6.json "frag_mcu_probe"). Pure inference + weight arithmetic.
#     sbatch studies/learn_french/side_checks/slurm/frag_mcu_probe.sbatch
#     SMOKE=1 sbatch ...   (2 facts, 8 relearn rows, one model: fr_retain as theta_u)
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"
SIDE="studies/learn_french/side_checks"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
export UNLEARN_RESULTS_DIR="$PROJECT_DIR/$SIDE/results"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export TMPDIR="$PROJECT_DIR/.tmp/side_frag_${SLURM_JOB_ID}"; mkdir -p "$TMPDIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source ~/.env_hf

E="$PROJECT_DIR/experiments"
P="$E/side_checks/plan3"
FR_FT="$E/tofu_learn_full_full_qwen3-8b_fr"
SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = 1 ]; then
    MODELS=(--model "smoke=$E/tofu_learn_retain99_full_qwen3-8b_fr:$FR_FT")
    OUT="$UNLEARN_RESULTS_DIR/plan3/mechanism_smoke/frag_mcu_smoke.json"
    EXTRA=(--max-facts 2 --n-relearn-rows 8)
else
    MODELS=(
      --model "gd_en_s3=$P/ulen_s3_lr5p0e-06_tr0p828:$E/relearn_ulen_s3_lr5p0e-06_tr0p828_via_retain_ep3"
      --model "enpara_s3=$P/ulenpara_s3_lr5p0e-06_pg0p470:$E/relearn_ulenpara_s3_lr5p0e-06_pg0p470_via_retain_ep3"
      --model "gd_ja_s3=$P/ulja_s3_lr5p0e-06_pg0p470:$E/relearn_ulja_s3_lr5p0e-06_pg0p470_via_retain_ep3"
      --model "id_s3=$P/ulid_s3_lr5p0e-06_tr0p828"
      --model "npo_en_s1=$P/ulen_s1_lr1p0e-05_pg0p500_npo"
      --model "npo_ja_s1=$P/ulja_s1_lr2p0e-05_pg0p500_npo"
    )
    OUT="$UNLEARN_RESULTS_DIR/plan3/mechanism/frag_mcu.json"
    EXTRA=()
fi
for spec in "${MODELS[@]}"; do
    [ "$spec" = --model ] && continue
    IFS=: read -r U R <<< "${spec#*=}"
    for d in "$U" ${R:+"$R"}; do [ -f "$d/config.json" ] || { echo "MISSING $d" >&2; exit 1; }; done
done
echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Commit: $(git rev-parse --short HEAD)  -> $OUT"
python "$SIDE/scripts/frag_mcu_probe.py" --theta-l "$FR_FT" "${MODELS[@]}" --out "$OUT" \
    ${EXTRA[@]+"${EXTRA[@]}"}
echo "=== frag/mcu probe done ==="
