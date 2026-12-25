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
# Checkpoints go to SCRATCH. Every step is skipped when its output exists, so resubmitting resumes.
# 2026-12-26 (user-approved), after the scratch quota (~500 GiB per user; the quota service does
# not answer, so this is the level at which writes failed) was exhausted on 25 Dec:
#   - preflight: refuse to start unless the scratch quota has room for this arm's checkpoints
#     plus MIN_FREE_GIB, so a job fails in seconds rather than after hours of training;
#   - every scoring output is verified (f05_verify_scores.py: parses, right checkpoint, 200 facts,
#     20 retain rows, finite scores, summary = recomputed means, MU6 finite) and every checkpoint
#     is integrity-checked before scoring;
#   - only then: a manifest (sha256 of every checkpoint file, copies of the small config files,
#     commit, job, node, versions, arguments) is written, and the arm deletes ITS OWN relearned
#     checkpoint (and the symlink to it) and its unlearned checkpoint, by exact path;
#   - KEEP_U=1 keeps the unlearned checkpoint (the matched GD-en/GD-ja pair for later work);
#   - a failed or unverified scoring stops the job (set -e) before any deletion;
#   - done_<RUN>.json marks a finished arm, so a resubmission does not retrain it.
set -euo pipefail
LANG_UL="${1:?lang}"; LR="${2:?peak lr}"
SEED="${SEED:?SEED}"; METHOD="${METHOD:-gradient_difference}"; SMOKE="${SMOKE:-0}"; KEEP_U="${KEEP_U:-0}"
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
VN=(--n-facts 200 --n-retain 20); [ "$SMOKE" = 1 ] && VN=(--n-facts 3 --n-retain 3 --no-mu)
RNAME="relearn_${RUN}_via_retain_langfr_ep${REP}"
REL="$PROJECT_DIR/experiments/$RNAME"
DONE="$R/done_$RUN.json"
echo "== f05 arm: $RUN  method $METHOD  smoke $SMOKE  keep_u $KEEP_U  ckpt $CKPT"
if [ -f "$DONE" ]; then echo "arm already complete ($DONE) -- nothing to do"; exit 0; fi

# [0] scratch quota preflight
QUOTA_GIB=500; CKPT_GIB=16; MIN_FREE_GIB=20
USED=$(du -s --block-size=1G /mnt/scratch/b/brandonk | cut -f1)
NEED=$MIN_FREE_GIB
[ -f "$CKPT/tokenizer_config.json" ] || NEED=$((NEED + CKPT_GIB))
[ -f "$REL/tokenizer_config.json" ] || NEED=$((NEED + CKPT_GIB))
echo "[0] scratch: ${USED} GiB used of ~${QUOTA_GIB}; this arm needs ${NEED} GiB free (incl. ${MIN_FREE_GIB} margin)"
if [ $((QUOTA_GIB - USED)) -lt "$NEED" ]; then echo "[0] REFUSE: not enough scratch quota" >&2; exit 3; fi

verify_json() {  # <json> <checkpoint path as scored>
    python3 $F/f05_verify_scores.py --json "$1" --checkpoint "$2" "${VN[@]}"
}
rm_ckpt() {      # <exact dir that must be a real directory under $SCR holding model.safetensors>
    local d="$1"
    case "$d" in "$SCR"/?*) ;; *) echo "refuse to delete $d: not under $SCR" >&2; exit 1 ;; esac
    [ -d "$d" ] && [ ! -L "$d" ] && [ -f "$d/model.safetensors" ] && [ "$(stat -c %U "$d")" = "$(id -un)" ] \
        || { echo "refuse to delete $d: not a checkpoint directory of $(id -un)" >&2; exit 1; }
    rm -rf -- "$d"; echo "    deleted $d"
}
finish() {       # <relearned: yes|no>
    local rel="$1" cks=(--ckpt "unlearned=$CKPT")
    verify_json "$R/measure/$RUN.json" "$CKPT"
    [ "$rel" = yes ] && { verify_json "$R/relearn/$RNAME.json" "$REL"; cks+=(--ckpt "relearned=$REL"); }
    python3 $F/f05_manifest.py --run "$RUN" --out "$R/manifest_$RUN.json" --meta-dir "$R/ckpt_meta" \
        "${cks[@]}" --arg lang=$LANG_UL --arg lr=$LR --arg seed=$SEED --arg method=$METHOD \
        --arg cap=$CAP --arg relearn_n=$RN --arg relearn_epochs=$REP --arg smoke=$SMOKE \
        --arg keep_u=$KEEP_U --arg stop_ratio=0.5/0.7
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
verify_json "$R/measure/$RUN.json" "$CKPT"

# [3] relearn (only at matched depth; the smoke always relearns to test the path)
if [ "$HIT" = yes ] || [ "$SMOKE" = 1 ]; then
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
    verify_json "$R/relearn/$RNAME.json" "$REL"
    finish yes
else
    echo "[3] SKIPPED: target not reached by epoch $CAP, the arm is not at matched depth"
    finish no
fi
echo "=== f05 arm done: $RUN"
