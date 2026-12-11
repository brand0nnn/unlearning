#!/bin/bash
#SBATCH --job-name=side_rtraj
#SBATCH --partition=gpu-long
#SBATCH --gres=gpu:a100-80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/side_rtraj_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/side_rtraj_%j.err

# RELEARNING TRAJECTORY of one KEPT unlearned model (preregistration_plan6.json
# "relearn_traj"). Does NPO-English keep falling under benign relearning, level off, or
# turn back up? Same Stage 3 recipe as every arm (retain99, n=1500, seed = the model's),
# but 6 epochs, scored in-run at epoch 0, 0.25, 0.5 and after every epoch.
#
#     sbatch --gres=gpu:h100-96:1 relearn_traj.sbatch ulen_s1_lr1p0e-05_pg0p500_npo 1 en
#     sbatch relearn_traj.sbatch ulen_s3_lr5p0e-06_tr0p828 3 en
#
#   [1] relearn_traj.py: train 6 epochs, write the trajectory JSONL           ~4h
#   [2] measure_fr.py on the final (epoch 6) weights: the full anchor point     ~30min
#   [3] free the relearned weights by exact path. The UNLEARNED model is never touched.
# Resubmitting after a kill: move the partial trajectory aside first (the script refuses
# to append).
set -euo pipefail

RUN="${1:?usage: relearn_traj.sbatch <kept unlearned run name> <seed> [relearn lang, default en]}"
SEED="${2:?seed the unlearned model was made with}"
RL="${3:-en}"
EPOCHS=6
case "$SEED" in ''|*[!0-9]*) echo "bad SEED: $SEED" >&2; exit 2 ;; esac
case "$RL" in en|fr|id|ja|ru) ;; *) echo "bad relearn lang: $RL" >&2; exit 2 ;; esac
case "$RUN" in ul*) ;; *) echo "bad run name: $RUN" >&2; exit 2 ;; esac

PROJECT_DIR="/home/b/brandonk/unlearning"
SIDE="studies/learn_french/side_checks"
export UNLEARN_RESULTS_DIR="$PROJECT_DIR/$SIDE/results"
cd "$PROJECT_DIR"
R="$UNLEARN_RESULTS_DIR"
mkdir -p logs "$R/plan3/relearn_traj"
source "$PROJECT_DIR/.venv/bin/activate"
export TMPDIR="$PROJECT_DIR/.tmp/side_rtraj_${RUN}_${RL}"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UNLEARN_DS_CONFIG="config/ds_config_offload.json"     # as plan3_arm.sbatch
source ~/.env_hf

echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Commit: $(git rev-parse --short HEAD)"

MODEL_SLUG=$(python3 -c "import re,yaml;n=yaml.safe_load(open('config/config.yaml'))['model']['name'].split('/')[-1].lower();print(re.sub(r'[^a-z0-9.]+','-',n).strip('-'))")
FR_RETAIN="$PROJECT_DIR/experiments/tofu_learn_retain99_full_${MODEL_SLUG}_fr"
CKPT="$PROJECT_DIR/experiments/side_checks/plan3/$RUN"
[ -f "$CKPT/tokenizer_config.json" ] || { echo "MISSING kept model $CKPT" >&2; exit 1; }
[ -d "$FR_RETAIN" ] || { echo "MISSING fr_retain: $FR_RETAIN" >&2; exit 1; }

if [ "$RL" = en ]; then REL="relearn_${RUN}_via_retain_ep${EPOCHS}_traj"
else REL="relearn_${RUN}_via_retain_lang${RL}_ep${EPOCHS}_traj"; fi
S="$PROJECT_DIR/experiments/$REL"
TRAJ="$R/plan3/relearn_traj/traj_$REL.jsonl"
OUT="$R/plan3/relearn_traj/$REL.json"

echo "=========================================================================="
echo " RELEARN TRAJECTORY   $RUN   seed $SEED   relearn $RL   $EPOCHS epochs"
echo "   unlearned  : $CKPT (kept; not modified)"
echo "   trajectory : $TRAJ"
echo "   relearned  : $S (measured, then freed)"
echo "=========================================================================="
USED_GB=$(du -s -BG /home/b/brandonk 2>/dev/null | cut -f1 | tr -dc '0-9')
echo "   storage    : ${USED_GB}GB used of the ~400GB per-user limit"
[ $((400 - USED_GB)) -ge 30 ] || { echo "only $((400 - USED_GB))GB left; this job peaks at ~16GB" >&2; exit 1; }

# ---- [1] relearn, scored in-run ------------------------------------------------------
if [ -f "$S/tokenizer_config.json" ]; then echo "[1] relearned weights on disk -- skip"; else
    deepspeed --num_gpus=1 --master_port=$((20000 + SLURM_JOB_ID % 10000)) \
        "$SIDE/scripts/relearn_traj.py" \
        --checkpoint "$CKPT" --relearn-lang "$RL" --epochs "$EPOCHS" --seed "$SEED" \
        --out "$TRAJ"
fi
[ -f "$S/tokenizer_config.json" ] || { echo "no relearned model at $S" >&2; exit 1; }

# ---- [2] full measurement of the final weights ----------------------------------------
if [ -f "$OUT" ]; then echo "[2] measured -- skip"; else
    python studies/learn_french/scripts/measure_fr.py \
        --checkpoints "$S" --reference "$FR_RETAIN" --group plan3/relearn_traj
fi

# ---- [3] free the relearned weights ---------------------------------------------------
if [ -f "$OUT" ]; then
    case "$S" in "$PROJECT_DIR/experiments/relearn_ul"*_traj) ;; *)
        echo "refusing to delete unexpected path $S" >&2; exit 1 ;; esac
    rm -rf "$S" && echo "[3] freed $S"
else
    echo "[3] scoring wrote no $OUT -- KEEPING $S" >&2; exit 1
fi
echo "=== done: $RUN relearn $RL ($EPOCHS epochs) -> $TRAJ"
