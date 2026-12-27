#!/bin/bash
#SBATCH --job-name=f05_mask
#SBATCH --partition=gpu-long
#SBATCH --gres=gpu:a100-80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=40:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/f05_mask_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/f05_mask_%j.err
# 2026-12-28, forget05/preregistration_f05_mask.json. One arm of the loss-mask decomposition of
# forget05 GD-en (C):
#     env SEED=1 KEEP_U=0 sbatch f05_mask.sbatch <m40|m160>
#     env SMOKE=1 ...: 1 epoch, 3-fact scoring, a 32-row 1-epoch relearn, into f05m_smoke/
#   [1] unlearn the learned French model in English, C's recipe, forget term masked on the 40
#       (m40, exactly 9 epochs) or on the 160 (m160, to C's depth on the 40)  unlearn_f05_mask.py
#   [2] score the unlearned weights                                          measure_f05.py
#   [3] benign relearn, identical to f05_arm.sbatch (retain99 fr rows 0-1499, 3 epochs, seed)
#   [4] score the relearned weights; verify; manifest; delete this arm's own checkpoints by
#       exact path (KEEP_U=1 keeps the unlearned one), as f05_arm.sbatch does.
# Storage (scratch is shared with the registered f05 arms, which need 52 GiB free to start):
#   unlearned checkpoint -> HOME (experiments/f05m/), relearned -> SCRATCH (symlinked as in
#   f05_arm). Preflights: home <= 350 GiB used before writing U (limit ~400 GB = 372 GiB);
#   scratch used + 16 (this R) + 32 (a registered arm running beside it) <= 496 GiB before
#   relearning. A refusal exits 3 with the unlearned checkpoint kept, so a resubmission resumes.
set -euo pipefail
MASK="${1:?m40|m160}"; LANG_UL=en; LR=5e-6
SEED="${SEED:?SEED}"; SMOKE="${SMOKE:-0}"; KEEP_U="${KEEP_U:-0}"
case "$MASK" in m40|m160) ;; *) echo "bad mask $MASK" >&2; exit 2 ;; esac
case "$SEED" in 1|2) ;; *) echo "bad SEED (registered: 1, 2)" >&2; exit 2 ;; esac
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export UNLEARN_RESULTS_DIR="$PROJECT_DIR/studies/learn_french/forget05/results"
export TMPDIR="$PROJECT_DIR/.tmp/f05m_${MASK}_s${SEED}_smoke${SMOKE}"; mkdir -p "$TMPDIR"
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
SUB=f05m; [ "$SMOKE" = 1 ] && SUB=f05m_smoke
HROOT="$PROJECT_DIR/experiments/$SUB"; mkdir -p "$HROOT"
SCR=/mnt/scratch/b/brandonk/unlearning_ckpt/experiments/$SUB; mkdir -p "$SCR"
R="$UNLEARN_RESULTS_DIR/$SUB"; mkdir -p "$R/measure" "$R/relearn"
RUN="f05_ul${LANG_UL}_s${SEED}_$(python3 -c "print(('lr%.1e'%$LR).replace('.','p'))")_${MASK}"
CKPT="$HROOT/$RUN"
CAP=50; LIM=(); RN=1500; REP=3
if [ "$SMOKE" = 1 ]; then CAP=1; LIM=(--limit 3 --no-mu); RN=32; REP=1; fi
VN=(--n-facts 200 --n-retain 20); [ "$SMOKE" = 1 ] && VN=(--n-facts 3 --n-retain 3 --no-mu)
RNAME="relearn_${RUN}_via_retain_langfr_ep${REP}"
REL="$PROJECT_DIR/experiments/$RNAME"
DONE="$R/done_$RUN.json"
echo "== f05 mask arm: $RUN  smoke $SMOKE  keep_u $KEEP_U  ckpt $CKPT"
if [ -f "$DONE" ]; then echo "arm already complete ($DONE) -- nothing to do"; exit 0; fi

home_used() { du -s --block-size=1G /home/b/brandonk | cut -f1; }
scr_used()  { du -s --block-size=1G /mnt/scratch/b/brandonk | cut -f1; }

verify_json() { python3 $F/f05_verify_scores.py --json "$1" --checkpoint "$2" "${VN[@]}"; }
rm_ckpt() {     # <exact dir under $HROOT or $SCR holding model.safetensors, owned by me>
    local d="$1"
    case "$d" in "$SCR"/?*|"$HROOT"/?*) ;; *) echo "refuse to delete $d: not under $SCR or $HROOT" >&2; exit 1 ;; esac
    [ -d "$d" ] && [ ! -L "$d" ] && [ -f "$d/model.safetensors" ] && [ "$(stat -c %U "$d")" = "$(id -un)" ] \
        || { echo "refuse to delete $d: not a checkpoint directory of $(id -un)" >&2; exit 1; }
    rm -rf -- "$d"; echo "    deleted $d"
}
finish() {      # <relearned: yes|no>
    local rel="$1" cks=(--ckpt "unlearned=$CKPT")
    verify_json "$R/measure/$RUN.json" "$CKPT"
    [ "$rel" = yes ] && { verify_json "$R/relearn/$RNAME.json" "$REL"; cks+=(--ckpt "relearned=$REL"); }
    python3 $F/f05_manifest.py --run "$RUN" --out "$R/manifest_$RUN.json" --meta-dir "$R/ckpt_meta" \
        "${cks[@]}" --arg lang=$LANG_UL --arg lr=$LR --arg seed=$SEED --arg method=gradient_difference \
        --arg mask=$MASK --arg cap=$CAP --arg relearn_n=$RN --arg relearn_epochs=$REP --arg smoke=$SMOKE \
        --arg keep_u=$KEEP_U
    local kept="none"
    if [ "$rel" = yes ]; then
        local real; real=$(readlink -f "$REL")
        [ "$real" = "$SCR/$RNAME" ] || { echo "refuse: $REL resolves to $real, not $SCR/$RNAME" >&2; exit 1; }
        rm_ckpt "$real"
        [ -L "$REL" ] && rm -- "$REL" && echo "    removed link $REL"
    fi
    if [ "$KEEP_U" = 1 ]; then kept="$CKPT"; echo "    KEEP_U: kept $CKPT"; else rm_ckpt "$CKPT"; fi
    python3 -c "import json,datetime;json.dump({'run':'$RUN','relearned':'$rel','kept':'$kept','finished':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'job':'${SLURM_JOB_ID:-}'},open('$DONE','w'),indent=1)"
    echo "[5] scores verified, manifest written, checkpoints cleaned (kept: $kept)"
}

# [1] unlearn (U on home)
if [ -f "$CKPT/tokenizer_config.json" ]; then echo "[1] checkpoint exists -- skip"; else
    HU=$(home_used); echo "[0] home: ${HU} GiB used; refuse above 350 before writing a 16 GiB checkpoint"
    [ "$HU" -le 350 ] || { echo "[0] REFUSE: home too full" >&2; exit 3; }
    for p in traj steps; do
        [ -e "$R/${p}_$RUN.jsonl" ] && { echo "[1] partial run: move $R/${p}_$RUN.jsonl aside" >&2; exit 1; }
    done
    deepspeed --num_gpus=1 --master_port=$((20000 + SLURM_JOB_ID % 10000)) $F/unlearn_f05_mask.py \
        --checkpoint "$FR_FT" --lang "$LANG_UL" --seed "$SEED" --lr "$LR" --mask "$MASK" \
        --cap $CAP --ckpt-root "$HROOT" --out-dir "$R"
fi
[ -f "$CKPT/tokenizer_config.json" ] || { echo "no checkpoint at $CKPT" >&2; exit 1; }
python3 $F/weights_check.py "$CKPT"
python3 -c "import json,sys;s=json.load(open('$R/status_$RUN.json'));sys.exit(1 if s['weight_errors'] else 0)" \
    || { echo "[1] MASK WEIGHT ERRORS -- stop" >&2; exit 1; }
HIT=$(python3 -c "import json;s=json.load(open('$R/status_$RUN.json'));print('yes' if s['hit'] else 'no')")
echo "[1] reached stop: $HIT  ($(cat $R/status_$RUN.json | tr -d '\n' | cut -c1-400))"
python -c "from huggingface_hub import snapshot_download; snapshot_download('joeddav/xlm-roberta-large-xnli')" >/dev/null

# [2] score unlearned
if [ -f "$R/measure/$RUN.json" ] && verify_json "$R/measure/$RUN.json" "$CKPT"; then echo "[2] scored -- skip"; else
    python $F/measure_f05.py --checkpoints "$CKPT" --out-dir "$R/measure" ${LIM[@]+"${LIM[@]}"}
    verify_json "$R/measure/$RUN.json" "$CKPT"
fi

# [3] relearn (R on scratch)
if [ "$HIT" = yes ] || [ "$SMOKE" = 1 ]; then
    if [ -f "$REL/tokenizer_config.json" ]; then echo "[3] relearned model exists -- skip"; else
        SU=$(scr_used); echo "[3] scratch: ${SU} GiB used; need used + 16 + 32 <= 496"
        [ $((SU + 48)) -le 496 ] || { echo "[3] REFUSE: scratch too full (U kept; resubmit to resume)" >&2; exit 3; }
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
    python $F/measure_f05.py --checkpoints "$REL" --out-dir "$R/relearn" ${LIM[@]+"${LIM[@]}"}
    verify_json "$R/relearn/$RNAME.json" "$REL"
    finish yes
else
    echo "[3] SKIPPED: stop condition not reached by epoch $CAP (inconclusive arm, registered)"
    finish no
fi
echo "=== f05 mask arm done: $RUN"
