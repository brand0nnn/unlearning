#!/bin/bash
#SBATCH --job-name=side_editprop
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/side_editprop_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/side_editprop_%j.err

# Edit propagation (preregistration_plan6.json "edit_propagation"): smoke (3 facts, l1 fr,en)
# then the full run (39 facts x 5 l1) in ONE job. eta for the full run follows the
# pre-registered rule from the smoke median steps. fp32 fr_ft, ~42 GB GPU. Reads only.
#   sbatch studies/learn_french/side_checks/slurm/edit_propagation.sbatch
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"
SIDE="studies/learn_french/side_checks"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export TMPDIR="$PROJECT_DIR/.tmp/side_editprop_${SLURM_JOB_ID}"; mkdir -p "$TMPDIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source ~/.env_hf
FR_FT="$PROJECT_DIR/experiments/tofu_learn_full_full_qwen3-8b_fr"
[ -f "$FR_FT/config.json" ] || { echo "MISSING $FR_FT" >&2; exit 1; }
R="$PROJECT_DIR/$SIDE/results/edit_propagation"
mkdir -p "$R"
echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Commit: $(git rev-parse --short HEAD)"

echo "=== smoke: 3 facts, l1 fr,en, eta 1.0 ==="
python "$SIDE/scripts/edit_propagation.py" --theta "$FR_FT" --out "$R/smoke.json" \
    --facts 3 --l1 fr,en --eta 1.0
ETA=$(python3 - "$R/smoke.json" <<'PY'
import json, statistics as st, sys
d = json.load(open(sys.argv[1]))
ok = [r["steps"] for r in d["rows"] if r["ok"]]
if not ok:
    eta = 4.0                       # no success within 30 steps at eta 1.0
else:
    m = st.median(ok)
    eta = 1.0 if 2 <= m <= 20 else min(10.0, max(0.1, 1.0 * m / 8))
print(eta)
PY
)
echo "=== full run: eta $ETA (pre-registered rule from the smoke median) ==="
python "$SIDE/scripts/edit_propagation.py" --theta "$FR_FT" --out "$R/full.json" --eta "$ETA"
echo "=== edit propagation done ==="
