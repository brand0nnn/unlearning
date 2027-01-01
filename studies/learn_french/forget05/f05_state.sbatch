#!/bin/bash
#SBATCH --job-name=f05_state
#SBATCH --partition=gpu-long
#SBATCH --gres=gpu:a100-80:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=16:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/f05_state_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/f05_state_%j.err
# 2026-12-28, forget05/preregistration_f05_state.json. One arm of the state-transfer experiment:
#     sbatch f05_state.sbatch <smoke|r0|sR0|sM40>        (submit_f05_state.sh chains them)
#   r0   : retain-only, C's 63 steps, from the learned model; KEEPS its unlearned checkpoint (R0U)
#          for S_R0; start-state diagnostics (D1, D2), checkpoint sketches, sketch validation.
#   sR0  : the 40 alone from R0U, fresh optimizer, per-step depth stop with a partial last step.
#   sM40 : the same from M40's kept unlearned checkpoint (experiments/f05m/..._m40, NOT deleted).
#   smoke: r0 for 2 steps and sM40 with lr 5e-4 / 5-epoch schedule / 1-epoch cap / target
#          start-0.10 (forces the partial step), NEITHER saved; diagnostics on 4 rows; sketches of
#          L and M40U (kept: the real arms reuse them). Writes no checkpoint. --time 3 h.
# Every arm: benign relearn identical to f05_arm / f05_mask (retain99 fr rows 0-1499, 3 epochs,
# seed 1), measure_f05 on U and R, verify, manifest, sketch, then delete ITS OWN temporary
# checkpoints by exact path. Pre-existing checkpoints (L, M40U, C's U) are read, never written.
# GATE: refuse (exit 4) while any registered f05_arm job of this user is pending or running.
# STORAGE (scratch quota ~500 GiB; ceiling 496 as in f05_mask): U and R on scratch; preflights
# refuse (exit 3) before any write that would cross the ceiling; home <= 364 GiB before sketches.
set -euo pipefail
ARM="${1:?smoke|r0|sR0|sM40}"
case "$ARM" in smoke|r0|sR0|sM40) ;; *) echo "bad arm $ARM" >&2; exit 2 ;; esac
SEED=1; LR=5e-6
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export UNLEARN_RESULTS_DIR="$PROJECT_DIR/studies/learn_french/forget05/results"
export TMPDIR="$PROJECT_DIR/.tmp/f05s_${ARM}"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export UNLEARN_DS_CONFIG="config/ds_config_offload.json"
source ~/.env_hf
echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Commit: $(git rev-parse --short HEAD)"
F=studies/learn_french/forget05
RES="$UNLEARN_RESULTS_DIR"
FR_FT="$PROJECT_DIR/experiments/tofu_learn_full_full_qwen3-8b_fr"
M40U="$PROJECT_DIR/experiments/f05m/f05_ulen_s1_lr5p0e-06_m40"
M40_MAN="$RES/f05m/manifest_f05_ulen_s1_lr5p0e-06_m40.json"
CU="/mnt/scratch/b/brandonk/unlearning_ckpt/experiments/f05/f05_ulen_s1_lr5p0e-06_r0p714"
R0RUN="f05_ulen_s1_lr5p0e-06_r0"
SUB=f05s; [ "$ARM" = smoke ] && SUB=f05s_smoke
SCR=/mnt/scratch/b/brandonk/unlearning_ckpt/experiments/$SUB; mkdir -p "$SCR"
SCR_REAL=/mnt/scratch/b/brandonk/unlearning_ckpt/experiments/f05s
R="$RES/$SUB"; mkdir -p "$R/measure" "$R/relearn" "$R/sketch" "$R/diag"
FIX="$RES/f05s/sketch_fixed"; mkdir -p "$FIX"
R0U="$SCR_REAL/$R0RUN"
for p in "$FR_FT" "$M40U"; do [ -f "$p/config.json" ] || { echo "missing $p" >&2; exit 1; }; done

# ---------------------------------------------------------------- gate and helpers
# The smoke writes no checkpoint (scratch untouched) and is exempt; every real arm waits for them.
if [ "$ARM" != smoke ]; then
    Q=$(squeue -u "$USER" -h -n f05_arm -t PENDING,RUNNING,CONFIGURING -o %i) || { echo "[gate] squeue failed: refuse" >&2; exit 4; }
    if [ -n "$Q" ]; then echo "[gate] registered f05_arm jobs queued or running ($Q): refuse, they have priority" >&2; exit 4; fi
fi
home_used() { du -s --block-size=1G /home/b/brandonk | cut -f1; }
scr_used()  { du -s --block-size=1G /mnt/scratch/b/brandonk | cut -f1; }
need_scr()  { local n="$1" u; u=$(scr_used); echo "    scratch ${u} GiB used; writing ${n} GiB; ceiling 496"
              [ $((u + n)) -le 496 ] || { echo "REFUSE: scratch would exceed 496 GiB" >&2; exit 3; }; }
need_home() { local u; u=$(home_used); echo "    home ${u} GiB used; ceiling 364 before sketches"
              [ "$u" -le 364 ] || { echo "REFUSE: home above 364 GiB" >&2; exit 3; }; }
sha_of()    { sha256sum "$1/model.safetensors" | cut -d' ' -f1; }
man_sha()   { python3 -c "import json,sys;d=json.load(open('$1'));print(d['checkpoints']['$2']['files']['model.safetensors']['sha256'])"; }
rm_ckpt() {     # <exact dir under $SCR holding model.safetensors, owned by me>
    local d="$1"
    case "$d" in "$SCR"/?*) ;; *) echo "refuse to delete $d: not under $SCR" >&2; exit 1 ;; esac
    # numeric uid (2027-01-02): `id -un` cannot resolve uid 51233 on some compute nodes, which made the
    # name comparison refuse every deletion (jobs 1508399, 1508400, 1508402). Same check, by number.
    [ -d "$d" ] && [ ! -L "$d" ] && [ -f "$d/model.safetensors" ] && [ "$(stat -c %u "$d")" = "$(id -u)" ] \
        || { echo "refuse to delete $d: not a checkpoint directory of uid $(id -u)" >&2; exit 1; }
    rm -rf -- "$d"; echo "    deleted $d"
}
VN=(--n-facts 200 --n-retain 20); LIM=(); RN=1500; REP=3
if [ "$ARM" = smoke ]; then VN=(--n-facts 3 --n-retain 3 --no-mu); LIM=(--limit 3 --no-mu); RN=32; REP=1; fi
verify_json() { python3 $F/f05_verify_scores.py --json "$1" --checkpoint "$2" "${VN[@]}"; }
sketch() {      # <ckpt> <out.pt>
    [ -f "$2" ] && { echo "    sketch exists: $2"; return 0; }
    python $F/diag_state.py sketch --ckpt "$1" --out "$2.tmp" && mv "$2.tmp" "$2"
}
measure() {     # <ckpt> <outdir> -> verified json
    local j="$2/$(basename "$1").json"
    if [ -f "$j" ] && verify_json "$j" "$1"; then echo "    scored -- skip"; else
        python $F/measure_f05.py --checkpoints "$1" --out-dir "$2" ${LIM[@]+"${LIM[@]}"}
        verify_json "$j" "$1"
    fi
}
relearn() {     # <ckpt> -> relearned checkpoint on scratch, symlinked in experiments/
    local ck="$1" rn="relearn_$(basename "$1")_via_retain_langfr_ep${REP}"
    local rel="$PROJECT_DIR/experiments/$rn"
    if [ -f "$rel/tokenizer_config.json" ]; then echo "    relearned model exists -- skip"; else
        need_scr 16
        mkdir -p "$SCR/$rn"
        if [ -L "$rel" ]; then :; elif [ -e "$rel" ]; then echo "unexpected $rel" >&2; exit 1;
        else ln -s "$SCR/$rn" "$rel"; fi
        python3 -c "import sys;sys.path.insert(0,'$F');import f05_data;f05_data.assert_relearn_disjoint();print('    relearn rows disjoint from forget05')"
        deepspeed --num_gpus=1 --master_port=$((20000 + (SLURM_JOB_ID + 7) % 10000)) \
            shared/scripts/relearn.py --checkpoint "$ck" --relearn-data retain \
            --relearn-lang fr --relearn-n $RN --forget-level forget01 --epochs $REP --seed $SEED
    fi
    [ -f "$rel/tokenizer_config.json" ] || { echo "MISSING relearned model $rel" >&2; exit 1; }
    python3 $F/weights_check.py "$rel"
}
unlearn() {     # <arm> <start> [extra args] -> $SCR/<run>
    deepspeed --num_gpus=1 --master_port=$((20000 + SLURM_JOB_ID % 10000)) $F/unlearn_f05_state.py \
        --arm "$1" --start "$2" --seed $SEED --lr $LR --ckpt-root "$SCR" --out-dir "$R" "${@:3}"
}
status_ok() {   # <run>: no weight errors
    python3 -c "import json,sys;s=json.load(open('$R/status_$1.json'));sys.exit(1 if s['weight_errors'] else 0)" \
        || { echo "MASK WEIGHT ERRORS ($1) -- stop" >&2; exit 1; }
}
done_file() { python3 -c "import json,datetime;json.dump({'run':'$1','relearned':'$2','kept':'$3','finished':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'job':'${SLURM_JOB_ID:-}'},open('$R/done_$1.json','w'),indent=1)"; }
python -c "from huggingface_hub import snapshot_download; snapshot_download('joeddav/xlm-roberta-large-xnli')" >/dev/null

# ---------------------------------------------------------------- S arm (shared by sR0, sM40, smoke)
s_arm() {       # <arm> <start> <start-manifest> <start-label> [extra args]
    local arm="$1" start="$2" man="$3" lab="$4"; shift 4
    local run="f05_ulen_s1_lr5p0e-06_${arm}"; [ "$ARM" = smoke ] && run+="_smoke"
    local ck="$SCR/$run" rn="relearn_${run}_via_retain_langfr_ep${REP}"
    local rel="$PROJECT_DIR/experiments/$rn"
    [ -f "$R/done_$run.json" ] && { echo "arm complete ($R/done_$run.json)"; return 0; }
    echo "[S0] start $start: verify sha256 against $man ($lab)"
    local want got; want=$(man_sha "$man" "$lab"); got=$(sha_of "$start")
    echo "    manifest $want"; echo "    on disk  $got"
    [ "$want" = "$got" ] || { echo "START CHECKPOINT MISMATCH -- stop (binding check)" >&2; exit 1; }
    echo "$got" > "$R/start_sha_$run.txt"
    if [ -f "$ck/tokenizer_config.json" ]; then echo "[S1] checkpoint exists -- skip"; else
        need_scr 16
        for p in traj steps depth; do
            [ -e "$R/${p}_$run.jsonl" ] && { echo "partial run: move $R/${p}_$run.jsonl aside" >&2; exit 1; }
        done
        unlearn "$arm" "$start" "$@"
    fi
    [ -f "$ck/tokenizer_config.json" ] || { echo "no checkpoint at $ck" >&2; exit 1; }
    python3 $F/weights_check.py "$ck"
    status_ok "$run"
    local hit; hit=$(python3 -c "import json;s=json.load(open('$R/status_$run.json'));print('yes' if s['hit'] else 'no')")
    echo "[S1] stopped by depth rule: $hit"
    echo "[S2] score U"; measure "$ck" "$R/measure"
    need_home; sketch "$ck" "$R/sketch/${arm}_U.pt"
    if [ "$arm" = sR0 ] && [ "$ARM" != smoke ]; then
        # R0U's downstream uses are complete: R0 arm done (scored, manifest, sketch, diagnostics),
        # S_R0 started from it (sha verified) and S_R0's U is saved, scored and sketched.
        [ -f "$R/done_$R0RUN.json" ] && [ -f "$R/manifest_${R0RUN}_U.json" ] && [ -f "$R/sketch/R0U.pt" ] \
            && [ -f "$R/diag/d2_start_gradients.json" ] && [ -f "$R/sketch/${arm}_U.pt" ] \
            || { echo "R0U downstream outputs incomplete: keep R0U, stop" >&2; exit 1; }
        if [ "${KEEP_R0U:-0}" = 1 ]; then
            # 2027-01-02 (user-approved infrastructure change): keep R0U for a possible later
            # transplant test; storage allows it (scratch peak ~471 of 496). No effect on S_R0.
            echo "[S2b] KEEP_R0U=1: R0U kept ($R0U)"
        else
            echo "[S2b] delete R0U (temporary checkpoint of this experiment; all downstream uses done)"
            rm_ckpt "$R0U"
        fi
    fi
    local relearned=no
    if [ "$hit" = yes ]; then
        echo "[S3] relearn"; relearn "$ck"
        measure "$rel" "$R/relearn"
        sketch "$rel" "$R/sketch/${arm}_R.pt"
        relearned=yes
    else
        echo "[S3] SKIPPED: depth not reached by the cap (arm inconclusive, registered)"
    fi
    local cks=(--ckpt "unlearned=$ck"); [ $relearned = yes ] && cks+=(--ckpt "relearned=$rel")
    python3 $F/f05_manifest.py --run "$run" --out "$R/manifest_$run.json" --meta-dir "$R/ckpt_meta" \
        "${cks[@]}" --arg arm=$arm --arg start=$start --arg start_sha=$got --arg lr=$LR --arg seed=$SEED \
        --arg relearn_n=$RN --arg relearn_epochs=$REP --arg smoke=$([ "$ARM" = smoke ] && echo 1 || echo 0)
    if [ $relearned = yes ]; then
        verify_json "$R/relearn/$rn.json" "$rel"
        local real; real=$(readlink -f "$rel")
        [ "$real" = "$SCR/$rn" ] || { echo "refuse: $rel resolves to $real" >&2; exit 1; }
        rm_ckpt "$real"; [ -L "$rel" ] && rm -- "$rel"
    fi
    verify_json "$R/measure/$run.json" "$ck"
    rm_ckpt "$ck"
    local kept=none; [ "$arm" = sR0 ] && [ "${KEEP_R0U:-0}" = 1 ] && [ "$ARM" != smoke ] && kept="$R0U"
    done_file "$run" "$relearned" "$kept"
    echo "[S4] $run done"
}

# ---------------------------------------------------------------- arms
case "$ARM" in
smoke)
    # NO checkpoint is written (scratch untouched; home +~1 GiB of sketches), so the smoke can run
    # while the registered Japanese arms are queued. It exercises every NEW GPU path: R0 mode, the
    # S-mode depth stop with a forced partial last step under ZeRO-3, start-checkpoint verification,
    # the 8B start-state diagnostics, checkpoint sketches and the sketch validation. The save /
    # score / relearn / manifest / clean-up path is f05_mask's and is dry-run tested locally.
    echo "== smoke [a] r0 path, 2 steps, no save"
    [ -f "$R/status_${R0RUN}_smoke.json" ] || unlearn r0 "$FR_FT" --smoke --no-save
    status_ok "${R0RUN}_smoke"
    echo "== smoke [b] S path from M40U: sha check, forced crossing, partial step, no save"
    want=$(man_sha "$M40_MAN" unlearned); got=$(sha_of "$M40U"); echo "    manifest $want / disk $got"
    [ "$want" = "$got" ] || { echo "START CHECKPOINT MISMATCH" >&2; exit 1; }
    SRUN="f05_ulen_s1_lr5p0e-06_sM40_smoke"
    [ -f "$R/status_$SRUN.json" ] || unlearn sM40 "$M40U" --smoke --no-save
    status_ok "$SRUN"
    python3 - "$R/status_$SRUN.json" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print("    hit:", json.dumps(s.get("hit")))
print("    evals:", [(round(e["alpha"], 4), round(e["mean40"], 4)) for e in s.get("evals", [])])
print("    fidelity:", json.dumps(s.get("fidelity"))[:600])
print("    notes:", s.get("notes"), "| fresh:", s.get("fresh"), "| clip:", s.get("grad_clipping"))
f, fr, h = s.get("fidelity") or {}, s.get("fresh", {}), s.get("hit") or {}
bad = []
if not h: bad.append("no stop")
if not f: bad.append("partial step not exercised")
elif not (f.get("param_ok") and f.get("behaviour_ok")): bad.append("partial-step fidelity failed")
if not (0 < (h.get("alpha") or 0) < 1): bad.append("alpha not strictly inside (0, 1)")
if not s.get("reached"): bad.append("final not within 0.02 of the target")
if fr.get("global_step_at_begin") != 0 or fr.get("optimizer_state_entries_at_begin") != 0 \
        or fr.get("optimizer_step_count_after_step1") != 1 or fr.get("lr_used_step1") != 0.0:
    bad.append("fresh-optimizer check failed")
if s.get("start_files") is None or any(x in s["start_files"] for x in ("optimizer.pt", "scheduler.pt", "trainer_state.json")):
    bad.append("start directory holds training state")
print("    SMOKE CHECKS:", "PASS" if not bad else "FAIL " + "; ".join(bad))
sys.exit(1 if bad else 0)
PY
    echo "== smoke [c] fixed-checkpoint sketches (shared with the real arms), diagnostics on 4 rows, validation"
    need_home
    sketch "$FR_FT" "$FIX/L.pt"; sketch "$M40U" "$FIX/M40U.pt"
    [ -f "$R/diag/d2_start_gradients.json" ] || \
        python $F/diag_state.py start --states L="$FR_FT" M40="$M40U" --pair L M40 --out-dir "$R/diag" --rows 4
    python $F/diag_state.py validate --a1 "$M40U" --a0 "$FR_FT" --b1 "$M40U" --b0 "$FR_FT" \
        --sketches "$FIX" --names M40U L M40U L --out "$R/diag/validate_smoke.json"
    echo "=== smoke done"
    ;;
r0)
    RUN="$R0RUN"
    if [ -f "$R/done_$RUN.json" ]; then echo "r0 complete"; exit 0; fi
    if [ -f "$R0U/tokenizer_config.json" ]; then echo "[1] R0U exists -- skip"; else
        need_scr 32      # R0U now, R0's relearned model later
        for p in traj steps; do
            [ -e "$R/${p}_$RUN.jsonl" ] && { echo "partial run: move $R/${p}_$RUN.jsonl aside" >&2; exit 1; }
        done
        unlearn r0 "$FR_FT"
    fi
    [ -f "$R0U/tokenizer_config.json" ] || { echo "no R0U" >&2; exit 1; }
    python3 $F/weights_check.py "$R0U"; status_ok "$RUN"
    NSTEP=$(wc -l < "$R/steps_$RUN.jsonl")
    echo "[1] R0 optimizer steps logged: $NSTEP (registered: 63)"
    echo "[2] score R0U"; measure "$R0U" "$R/measure"
    python3 $F/f05_manifest.py --run "$RUN" --out "$R/manifest_${RUN}_U.json" --meta-dir "$R/ckpt_meta" \
        --ckpt "unlearned=$R0U" --arg arm=r0 --arg lr=$LR --arg seed=$SEED --arg steps=$NSTEP
    echo "[3] sketches and start-state diagnostics"
    need_home
    sketch "$FR_FT" "$FIX/L.pt"; sketch "$M40U" "$FIX/M40U.pt"
    [ -f "$CU/model.safetensors" ] && sketch "$CU" "$FIX/CU.pt" || echo "    C's U not on disk: no C sketch"
    sketch "$R0U" "$R/sketch/R0U.pt"
    [ -f "$R/diag/d2_start_gradients.json" ] || \
        python $F/diag_state.py start --states L="$FR_FT" R0="$R0U" M40="$M40U" --pair R0 M40 --out-dir "$R/diag"
    [ -f "$R/diag/validate.json" ] || cp "$R/sketch/R0U.pt" "$FIX/R0U.pt"
    [ -f "$R/diag/validate.json" ] || python $F/diag_state.py validate --a1 "$M40U" --a0 "$R0U" --b1 "$R0U" \
        --b0 "$FR_FT" --sketches "$FIX" --names M40U R0U R0U L --out "$R/diag/validate.json"
    rm -f "$FIX/R0U.pt"
    echo "[4] relearn R0U"
    relearn "$R0U"
    REL="$PROJECT_DIR/experiments/relearn_${RUN}_via_retain_langfr_ep${REP}"
    measure "$REL" "$R/relearn"
    sketch "$REL" "$R/sketch/r0_R.pt"
    python3 $F/f05_manifest.py --run "$RUN" --out "$R/manifest_$RUN.json" --meta-dir "$R/ckpt_meta" \
        --ckpt "unlearned=$R0U" --ckpt "relearned=$REL" --arg arm=r0 --arg lr=$LR --arg seed=$SEED \
        --arg relearn_n=$RN --arg relearn_epochs=$REP
    verify_json "$R/relearn/relearn_${RUN}_via_retain_langfr_ep${REP}.json" "$REL"
    real=$(readlink -f "$REL"); [ "$real" = "$SCR/$(basename "$REL")" ] || { echo "refuse: $REL -> $real" >&2; exit 1; }
    rm_ckpt "$real"; [ -L "$REL" ] && rm -- "$REL"
    done_file "$RUN" yes "$R0U"
    echo "=== r0 done (R0U kept for S_R0: $R0U)"
    ;;
sR0)
    [ -f "$R/done_$R0RUN.json" ] || { echo "R0 not complete" >&2; exit 1; }
    s_arm sR0 "$R0U" "$R/manifest_${R0RUN}_U.json" unlearned
    ;;
sM40)
    s_arm sM40 "$M40U" "$M40_MAN" unlearned
    ;;
esac
echo "=== f05_state $ARM done; scratch $(scr_used) GiB, home $(home_used) GiB"
