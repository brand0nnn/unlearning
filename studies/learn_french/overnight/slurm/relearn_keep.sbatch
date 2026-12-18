#!/bin/bash
#SBATCH --job-name=ovn_rkeep
#SBATCH --partition=gpu-long
#SBATCH --gres=gpu:a100-80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_rkeep_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_rkeep_%j.err

# Re-create and KEEP the benign-relearned model of one kept unlearned model
# (preregistration_overnight.json "layer_patch"). Same Stage 3 recipe as plan3_arm.sbatch
# step [5]: retain99, n=1500, 3 epochs, seed = the unlearned model's seed.
#
#     sbatch relearn_keep.sbatch ulid_s3_lr5p0e-06_tr0p828 3 en
#
# The relearned model is scored into plan3/relearn_rerun/ (NOT plan3/relearn/, so the
# original relearn result is never overwritten) and KEPT for the layer_patch job.
set -euo pipefail

RUN="${1:?usage: relearn_keep.sbatch <kept unlearned run name> <seed> [relearn lang, default en]}"
SEED="${2:?seed the unlearned model was made with}"
RL="${3:-en}"
case "$SEED" in ''|*[!0-9]*) echo "bad SEED: $SEED" >&2; exit 2 ;; esac
case "$RL" in en|fr|id|ja|ru) ;; *) echo "bad relearn lang: $RL" >&2; exit 2 ;; esac
case "$RUN" in ul*) ;; *) echo "bad run name: $RUN" >&2; exit 2 ;; esac

PROJECT_DIR="/home/b/brandonk/unlearning"
export UNLEARN_RESULTS_DIR="$PROJECT_DIR/studies/learn_french/side_checks/results"
cd "$PROJECT_DIR"
mkdir -p logs
source "$PROJECT_DIR/.venv/bin/activate"
export TMPDIR="$PROJECT_DIR/.tmp/ovn_rkeep_${RUN}_${RL}"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UNLEARN_DS_CONFIG="config/ds_config_offload.json"     # as plan3_arm.sbatch
source ~/.env_hf

echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Commit: $(git rev-parse --short HEAD)"
USED_GB=$(du -s --block-size=1G /home/b/brandonk 2>/dev/null | cut -f1)
[ $((400 - USED_GB)) -ge 25 ] || { echo "only $((400 - USED_GB))GB left; this job keeps ~16GB" >&2; exit 1; }

MODEL_SLUG=$(python3 -c "import re,yaml;n=yaml.safe_load(open('config/config.yaml'))['model']['name'].split('/')[-1].lower();print(re.sub(r'[^a-z0-9.]+','-',n).strip('-'))")
FR_RETAIN="$PROJECT_DIR/experiments/tofu_learn_retain99_full_${MODEL_SLUG}_fr"
CKPT="$PROJECT_DIR/experiments/side_checks/plan3/$RUN"
[ -f "$CKPT/tokenizer_config.json" ] || { echo "MISSING kept model $CKPT" >&2; exit 1; }
[ -d "$FR_RETAIN" ] || { echo "MISSING fr_retain: $FR_RETAIN" >&2; exit 1; }
if [ "$RL" = en ]; then S="$PROJECT_DIR/experiments/relearn_${RUN}_via_retain_ep3"
else S="$PROJECT_DIR/experiments/relearn_${RUN}_via_retain_lang${RL}_ep3"; fi

if [ -f "$S/tokenizer_config.json" ]; then echo "[1] relearned model on disk -- skip training"; else
    echo "[1] relearn $RUN on retain99 $RL, n=1500, 3 epochs, seed $SEED"
    deepspeed --num_gpus=1 --master_port=$((20000 + (SLURM_JOB_ID + 11) % 10000)) \
        shared/scripts/relearn.py \
        --checkpoint "$CKPT" --relearn-data retain --relearn-lang "$RL" \
        --relearn-n 1500 --forget-level forget01 --epochs 3 --seed "$SEED"
fi
[ -f "$S/tokenizer_config.json" ] || { echo "MISSING relearned model $S" >&2; exit 1; }

echo "[2] measure_fr -> plan3/relearn_rerun (reproduction check against plan3/relearn)"
python studies/learn_french/scripts/measure_fr.py \
    --checkpoints "$S" --reference "$FR_RETAIN" --group plan3/relearn_rerun
echo "    KEPT $S (delete by this exact path when layer_patch is done)"
echo "=== relearn_keep done: $S ==="
