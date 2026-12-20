#!/bin/bash
#SBATCH --job-name=side_rcont
#SBATCH --partition=gpu-long
#SBATCH --gres=gpu:h100-96:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=16:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/side_rcont_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/side_rcont_%j.err

# BENIGN-RELEARNING CONTENT (side_checks/preregistration_relearn_content.json).
# One FIXED unlearned checkpoint, relearned once per content arm; only the relearning data
# changes. Arms are built by scripts/build_relearn_content.py (probes/relearn_content/):
#   mix person work ans text   -- 500 French rows each, answer characters matched (<= 0.5%).
# Each arm: relearn.py --relearn-file (3 epochs, same recipe as every plan3 relearn), then
# measure_fr.py -> results/plan3/relearn_content/<relearned name>.json, then the relearned
# weights are deleted (exact path, guarded). The unlearned checkpoint is never touched.
#
#   sbatch relearn_content.sbatch <unlearned run> <seed> "<arms>"
#   e.g. sbatch relearn_content.sbatch ulja_s3_lr5p0e-06_tr0p828 3 "mix person work ans text"
set -euo pipefail
RUN="${1:?unlearned run name under experiments/side_checks/plan3}"
SEED="${2:?relearn seed}"
ARMS="${3:-mix person work ans text}"

PROJECT_DIR="/home/b/brandonk/unlearning"
SIDE="studies/learn_french/side_checks"
export UNLEARN_RESULTS_DIR="$PROJECT_DIR/$SIDE/results"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
export TMPDIR="$PROJECT_DIR/.tmp/side_rcont_${RUN}_s${SEED}"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UNLEARN_DS_CONFIG="config/ds_config_offload.json"
source ~/.env_hf

echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Commit: $(git rev-parse --short HEAD)"
echo " RELEARN CONTENT   checkpoint $RUN   seed $SEED   arms: $ARMS"

MODEL_SLUG=$(python3 -c "import re,yaml;n=yaml.safe_load(open('config/config.yaml'))['model']['name'].split('/')[-1].lower();print(re.sub(r'[^a-z0-9.]+','-',n).strip('-'))")
FR_RETAIN="$PROJECT_DIR/experiments/tofu_learn_retain99_full_${MODEL_SLUG}_fr"
CKPT="$PROJECT_DIR/experiments/side_checks/plan3/$RUN"
DATA="$SIDE/probes/relearn_content"
[ -d "$FR_RETAIN" ] || { echo "MISSING fr_retain: $FR_RETAIN" >&2; exit 1; }
[ -f "$CKPT/tokenizer_config.json" ] || { echo "MISSING unlearned checkpoint: $CKPT" >&2; exit 1; }
GROUP="plan3/relearn_content"

for ARM in $ARMS; do
    [ -f "$DATA/$ARM.json" ] || { echo "MISSING arm data $DATA/$ARM.json" >&2; exit 1; }
    TAG="${ARM}_s${SEED}"
    NAME="relearn_${RUN}_via_file${TAG}_ep3"
    S="$PROJECT_DIR/experiments/$NAME"
    OUT="$UNLEARN_RESULTS_DIR/$GROUP/$NAME.json"
    if [ -f "$OUT" ]; then echo "[$ARM] already scored -- skip"; continue; fi
    if [ -f "$S/tokenizer_config.json" ]; then
        echo "[$ARM] relearned snapshot on disk -- skipping training"
    else
        echo "[$ARM] relearn $RUN on $DATA/$ARM.json, 3 epochs, seed $SEED"
        deepspeed --num_gpus=1 --master_port=$((20000 + (SLURM_JOB_ID + 11) % 10000)) \
            shared/scripts/relearn.py \
            --checkpoint "$CKPT" --relearn-file "$DATA/$ARM.json" --file-tag "$TAG" \
            --forget-level forget01 --epochs 3 --seed "$SEED"
    fi
    [ -d "$S" ] || { echo "MISSING relearned model $S" >&2; exit 1; }
    python studies/learn_french/scripts/measure_fr.py \
        --checkpoints "$S" --reference "$FR_RETAIN" --group "$GROUP"
    if [ -f "$OUT" ]; then
        case "$S" in "$PROJECT_DIR/experiments/relearn_ul"*"_via_file"*) ;; *)
            echo "refusing to delete unexpected path $S" >&2; exit 1 ;; esac
        rm -rf "$S" && echo "    freed $S"
    else
        echo "no result at $OUT -- keeping $S" >&2; exit 1
    fi
done
echo "relearn_content $RUN complete"
