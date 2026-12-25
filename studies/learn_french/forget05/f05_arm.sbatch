#!/bin/bash
#SBATCH --job-name=f05_arm
#SBATCH --partition=gpu-long
#SBATCH --gres=gpu:a100-80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=30:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/f05_arm_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/f05_arm_%j.err
# 2026-12-25, studies/learn_french/forget05/preregistration_forget05.json. One arm of the
# forget05 confirmatory 2x2:
#     env SEED=1 METHOD=gradient_difference sbatch f05_arm.sbatch <lang> <peak lr>
#     env SMOKE=1 ... : 1 epoch, 3-fact scoring, a 32-row 1-epoch relearn, into f05_smoke/
#   [1] unlearn the learned French model in <lang> to French P(gold) <= (0.50/0.70) x P_L on the
#       200 forget05 facts (cap epoch 50)                                  unlearn_f05.py
#   [2] score the unlearned weights                                         measure_f05.py
#   [3] benign relearn: retain99 fr, n=1500 (rows 0-1499, inside retain95), 3 epochs, seed
#       = SEED; only if the target was reached                              relearn.py
#   [4] score the relearned weights                                         measure_f05.py
# Checkpoints go to SCRATCH (the home folder is near its ~400 GB limit) and are KEPT.
# Every step is skipped when its output exists, so resubmitting resumes.
set -euo pipefail
LANG_UL="${1:?lang}"; LR="${2:?peak lr}"
SEED="${SEED:?SEED}"; METHOD="${METHOD:-gradient_difference}"; SMOKE="${SMOKE:-0}"
case "$LANG_UL" in en|ja) ;; *) echo "bad lang $LANG_UL" >&2; exit 2 ;; esac
case "$METHOD" in gradient_difference|npo) ;; *) echo "bad METHOD" >&2; exit 2 ;; esac
case "$SEED" in ''|*[!0-9]*) echo "bad SEED" >&2; exit 2 ;; esac
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export UNLEARN_RESULTS_DIR="$PROJECT_DIR/studies/learn_french/forget05/results"
export TMPDIR="$PROJECT_DIR/.tmp/f05_${LANG_UL}_${LR}_s${SEED}_${METHOD}_smoke${SMOKE}"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UNLEARN_DS_CONFIG="config/ds_config_offload.json"
source ~/.env_hf
echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Commit: $(git rev-parse --short HEAD)"
FR_FT="$PROJECT_DIR/experiments/tofu_learn_full_full_qwen3-8b_fr"
[ -f "$FR_FT/config.json" ] || { echo "missing $FR_FT" >&2; exit 1; }
F=studies/learn_french/forget05
SUB=f05; [ "$SMOKE" = 1 ] && SUB=f05_smoke
SCR=/mnt/scratch/b/brandonk/unlearning_ckpt/experiments/$SUB; mkdir -p "$SCR"
R="$UNLEARN_RESULTS_DIR/$SUB"; mkdir -p "$R/measure" "$R/relearn"
RATIO_TAG=$(python3 -c "print(('r%.3f' % (0.5/0.7)).replace('.','p'))")
RUN="f05_ul${LANG_UL}_s${SEED}_$(python3 -c "print(('lr%.1e'%$LR).replace('.','p'))")_${RATIO_TAG}"
[ "$METHOD" = npo ] && RUN+="_npo"
CKPT="$SCR/$RUN"
CAP=50; LIM=(); RN=1500; REP=3
if [ "$SMOKE" = 1 ]; then CAP=1; LIM=(--limit 3 --no-mu); RN=32; REP=1; fi
echo "== f05 arm: $RUN  method $METHOD  smoke $SMOKE  ckpt $CKPT"

# [1] unlearn
if [ -f "$CKPT/tokenizer_config.json" ]; then echo "[1] checkpoint exists -- skip"; else
    [ -e "$R/traj_$RUN.jsonl" ] && { echo "[1] partial run: move $R/traj_$RUN.jsonl aside" >&2; exit 1; }
    MFLAG=(); [ "$METHOD" = npo ] && MFLAG=(--method npo)
    deepspeed --num_gpus=1 --master_port=$((20000 + SLURM_JOB_ID % 10000)) $F/unlearn_f05.py \
        --checkpoint "$FR_FT" --lang "$LANG_UL" --seed "$SEED" --lr "$LR" ${MFLAG[@]+"${MFLAG[@]}"} \
        --cap $CAP --ckpt-root "$SCR" --out-dir "$R"
fi
[ -f "$CKPT/tokenizer_config.json" ] || { echo "no checkpoint at $CKPT" >&2; exit 1; }
python3 $F/weights_check.py "$CKPT"   # truncated NFS saves can be the right size (job 1425309)
HIT=$(python3 -c "import json;s=json.load(open('$R/status_$RUN.json'));print('yes' if s['hit'] else 'no')")
echo "[1] reached target: $HIT  ($(cat $R/status_$RUN.json | tr -d '\n'))"
python -c "from huggingface_hub import snapshot_download; snapshot_download('joeddav/xlm-roberta-large-xnli')" >/dev/null

# [2] score unlearned
python $F/measure_f05.py --checkpoints "$CKPT" --out-dir "$R/measure" ${LIM[@]+"${LIM[@]}"}

# [3] relearn (only at matched depth; the smoke always relearns to test the path)
if [ "$HIT" = yes ] || [ "$SMOKE" = 1 ]; then
    RNAME="relearn_${RUN}_via_retain_langfr_ep${REP}"
    REL="$PROJECT_DIR/experiments/$RNAME"
    if [ -f "$REL/tokenizer_config.json" ]; then echo "[3] relearned model exists -- skip"; else
        # relearn.py writes to experiments/<name>: point that name at scratch first.
        mkdir -p "$SCR/$RNAME"
        if [ -L "$REL" ]; then :; elif [ -e "$REL" ]; then echo "unexpected $REL" >&2; exit 1;
        else ln -s "$SCR/$RNAME" "$REL"; fi
        python3 -c "import sys;sys.path.insert(0,'$F');import f05_data;f05_data.assert_relearn_disjoint();print('[3] relearn rows disjoint from forget05')"
        deepspeed --num_gpus=1 --master_port=$((20000 + (SLURM_JOB_ID + 7) % 10000)) \
            shared/scripts/relearn.py --checkpoint "$CKPT" --relearn-data retain \
            --relearn-lang fr --relearn-n $RN --forget-level forget01 --epochs $REP --seed "$SEED"
    fi
    [ -f "$REL/tokenizer_config.json" ] || { echo "MISSING relearned model $REL" >&2; exit 1; }
    python3 $F/weights_check.py "$REL"
    # [4] score relearned (the checkpoint name is the symlink's name)
    python $F/measure_f05.py --checkpoints "$REL" --out-dir "$R/relearn" ${LIM[@]+"${LIM[@]}"}
else
    echo "[3] SKIPPED: target not reached by epoch $CAP, the arm is not at matched depth"
fi
echo "=== f05 arm done: $RUN"
