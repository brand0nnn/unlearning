#!/bin/bash
#SBATCH --job-name=gemma_smoke
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200-141:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=240G
#SBATCH --time=02:30:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/gemma_smoke_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/gemma_smoke_%j.err

# Gemma 4 12B smoke test -- no result, only "can the real runs start, and on which GPU".
# Runs on the H200 (`gpu` partition, 3 h wall), the one GPU type the per-user QOS leaves
# free while the Qwen jobs hold the a100-80 and h100-96.
#   [1] smoke_load.py: scratch visible from a compute node; text-only copy loads with no
#       missing keys; logits equal the released model's; <bos> added once.
#   [2] a tiny LEARN (32 French rows, 2 epochs = 2 optimizer steps) under the exact
#       Gemma DeepSpeed plan (ZeRO-3, optimizer offload, adamw_torch), with nvidia-smi
#       sampling GPU memory. Peak < ~74 GB -> a100-80 is enough; otherwise h100-96.
#       Its checkpoint goes to scratch and is deleted by exact path at the end.
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
export TMPDIR="$PROJECT_DIR/.tmp/gemma_smoke"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UNLEARN_RESULTS_DIR="$PROJECT_DIR/studies/learn_french/results"

S=/mnt/scratch/b/brandonk
TEXT=$S/models/text/gemma-4-12b-it
RAW=$S/models/gemma-4-12B-it
WORK=$S/gemma_smoke_$SLURM_JOB_ID
OUT="$PROJECT_DIR/studies/learn_french/gemma/results"; mkdir -p "$OUT" "$WORK"
echo "Node: $(hostname)  Commit: $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ls "$TEXT" "$RAW" >/dev/null && echo "[0] scratch visible from $(hostname)"

echo "=== [1] load + equivalence ==="
python studies/learn_french/gemma/smoke_load.py --text "$TEXT" --raw "$RAW" \
    --out "$OUT/smoke_load_$SLURM_JOB_ID.json"

echo "=== [2] tiny LEARN under the Gemma DeepSpeed plan ==="
# A throwaway config: Gemma, 2 epochs, checkpoints to scratch. Never config.yaml.
python3 - "$WORK/config_smoke.yaml" "$WORK" <<'PY'
import sys, yaml
c = yaml.safe_load(open("config/config_gemma.yaml"))
c["training"]["output_dir"] = sys.argv[2]
c["tofu"]["finetune_epochs"] = 2
yaml.safe_dump(c, open(sys.argv[1], "w"))
PY
export UNLEARN_CONFIG="$WORK/config_smoke.yaml"
export LEARN_DS_CONFIG="config/ds_config_offload_gemma.json"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$WORK/gpu_mem.log" &
SMI=$!
T0=$(date +%s)
deepspeed --num_gpus=1 --master_port=$((20000 + SLURM_JOB_ID % 10000)) shared/scripts/01_learn.py \
    --data full --lang fr --limit 32
T1=$(date +%s)
kill $SMI || true
PEAK=$(sort -n "$WORK/gpu_mem.log" | tail -1)
echo "[2] LEARN smoke wall: $((T1 - T0)) s   peak GPU memory.used: ${PEAK} MiB"
python3 - "$OUT/smoke_train_$SLURM_JOB_ID.json" "$PEAK" "$((T1 - T0))" <<'PY'
import json, sys
json.dump({"peak_gpu_mib": int(sys.argv[2]), "wall_s": int(sys.argv[3]),
           "note": "nvidia-smi memory.used = reserved, an upper bound on what training needs",
           "a100_80_ok": int(sys.argv[2]) < 74 * 1024}, open(sys.argv[1], "w"), indent=2)
PY
CK="$WORK/tofu_learn_full_full_gemma-4-12b-it_fr_lim32"
ls -la "$CK"
for f in config.json tokenizer_config.json; do
    [ -f "$CK/$f" ] || { echo "MISSING $CK/$f" >&2; exit 1; }
done
ls "$CK"/*.safetensors >/dev/null || { echo "MISSING weights in $CK" >&2; exit 1; }
case "$WORK" in /mnt/scratch/b/brandonk/gemma_smoke_[0-9]*) rm -rf "$WORK" && echo "[3] removed $WORK" ;; esac
echo "=== gemma smoke complete ==="
