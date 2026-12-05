#!/bin/bash
#SBATCH --job-name=side_mech
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200-141:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=03:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/side_mech_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/side_mech_%j.err

# Mechanism probes rho1 / rho2_R / rho3 (+ exploratory g_align, logit lens, interpolation) for
# one kept unlearned model (preregistration_plan6.json "gd_kept_mechanism"). Pure inference
# plus five gradients; fits the gpu partition's 3 h wall on the H200 (also runs on a100-80:
# ~64 GB GPU in fp32).
#
#   env THETA_U=<abs path> [THETA_R=<abs path>] LABEL=gd_ja_s3 [INTERP=0,0.25,0.5,0.75,1] \
#       sbatch studies/learn_french/side_checks/slurm/mechanism_probe.sbatch
#   SMOKE=1: THETA_U=fr_retain (never taught the forget facts) and THETA_R=fr_ft, so rho3 must
#   come out exactly 1; writes to results/plan3/mechanism_smoke/.
#
# theta_L is always fr_ft. Output: results/plan3/mechanism[_smoke]/<LABEL>.json (refuses to
# overwrite). Reads the checkpoints only; deletes nothing.
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"
SIDE="studies/learn_french/side_checks"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
export UNLEARN_RESULTS_DIR="$PROJECT_DIR/$SIDE/results"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export TMPDIR="$PROJECT_DIR/.tmp/side_mech_${SLURM_JOB_ID}"; mkdir -p "$TMPDIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source ~/.env_hf

MODEL_SLUG=$(python3 -c "import re,yaml;n=yaml.safe_load(open('config/config.yaml'))['model']['name'].split('/')[-1].lower();print(re.sub(r'[^a-z0-9.]+','-',n).strip('-'))")
FR_FT="$PROJECT_DIR/experiments/tofu_learn_full_full_${MODEL_SLUG}_fr"
SMOKE="${SMOKE:-0}"
case "$SMOKE" in 0|1) ;; *) echo "bad SMOKE: $SMOKE" >&2; exit 2 ;; esac
if [ "$SMOKE" = 1 ]; then
    THETA_U="$PROJECT_DIR/experiments/tofu_learn_retain99_full_${MODEL_SLUG}_fr"
    THETA_R="$FR_FT"
    LABEL="${LABEL:-smoke_frretain}"
    SUB=mechanism_smoke
else
    THETA_U="${THETA_U:?set THETA_U to the kept unlearned model (absolute path)}"
    THETA_R="${THETA_R:-}"
    LABEL="${LABEL:?set LABEL, e.g. gd_ja_s3}"
    SUB=mechanism
fi
INTERP="${INTERP:-0,0.25,0.5,0.75,1}"
case "$LABEL" in *[!A-Za-z0-9_.-]*|"") echo "bad LABEL: $LABEL" >&2; exit 2 ;; esac
for d in "$FR_FT" "$THETA_U" ${THETA_R:+"$THETA_R"}; do
    [ -f "$d/config.json" ] || { echo "MISSING checkpoint: $d" >&2; exit 1; }
done
OUT="$UNLEARN_RESULTS_DIR/plan3/$SUB/$LABEL.json"

echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Commit: $(git rev-parse --short HEAD)"
echo " theta_L $FR_FT"; echo " theta_u $THETA_U"; echo " theta_r ${THETA_R:-none}"
echo " label $LABEL  interp $INTERP  -> $OUT"
python "$SIDE/scripts/mechanism_probes.py" --theta-l "$FR_FT" --theta-u "$THETA_U" \
    ${THETA_R:+--theta-r "$THETA_R"} --label "$LABEL" --out "$OUT" --interp "$INTERP"
echo "=== mechanism probe done: $LABEL ==="
