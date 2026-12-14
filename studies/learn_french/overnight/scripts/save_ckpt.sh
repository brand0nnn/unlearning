#!/bin/bash
# Save kept checkpoints to scratch once the job that made them has ended, so they never have
# to be re-made. Runs on the LOGIN node (no torch), detached:
#     nohup bash studies/learn_french/overnight/scripts/save_ckpt.sh <jobid> <ckpt dir>... \
#         >> /mnt/scratch/b/brandonk/unlearning_ckpt/save_ckpt.log 2>&1 &
# For each <ckpt dir> (exact path under ~/unlearning/experiments/):
#   1. wait until <jobid> has left the queue; act only if it ended COMPLETED
#   2. rsync it to the same relative path under $DEST
#   3. sha256 every file of the ORIGINAL, store the manifest in the copy, verify the copy
#   4. only if verification passes: delete the home copy by its exact path and leave a
#      symlink there, so every script that reads the old path still works
# Idempotent: a dir that is already a symlink into $DEST is skipped, so rerunning is safe.
set -uo pipefail
J="${1:?jobid}"; shift
HOME_EXP=/home/b/brandonk/unlearning/experiments
DEST=/mnt/scratch/b/brandonk/unlearning_ckpt/experiments
ts() { date '+%F %T'; }

while squeue -h -j "$J" 2>/dev/null | grep -q .; do sleep 300; done
STATE=$(sacct -j "$J" -X -n -o State 2>/dev/null | head -1 | tr -d ' ')
echo "$(ts) job $J ended: $STATE"
[ "$STATE" = COMPLETED ] || { echo "$(ts) job $J not COMPLETED -- nothing moved; rerun this script once the arm is resubmitted and done"; exit 1; }

for SRC in "$@"; do
    case "$SRC" in "$HOME_EXP"/*) ;; *) echo "$(ts) refusing path outside $HOME_EXP: $SRC"; continue ;; esac
    if [ -L "$SRC" ]; then echo "$(ts) already saved (symlink): $SRC -> $(readlink "$SRC")"; continue; fi
    [ -d "$SRC" ] || { echo "$(ts) missing, skipped: $SRC"; continue; }
    REL="${SRC#"$HOME_EXP"/}"; D="$DEST/$REL"
    mkdir -p "$D"
    rsync -a "$SRC/" "$D/" || { echo "$(ts) rsync FAILED $SRC (home copy kept)"; continue; }
    (cd "$SRC" && find . -type f ! -name .sha256_manifest -print0 | sort -z | xargs -0 sha256sum) > "$D/.sha256_manifest"
    if (cd "$D" && sha256sum --quiet -c .sha256_manifest); then
        echo "$(ts) VERIFIED $(wc -l < "$D/.sha256_manifest") files: $SRC -> $D"
        rm -rf -- "$SRC" && ln -s "$D" "$SRC" && echo "$(ts) home copy removed, symlink left: $SRC -> $D"
    else
        echo "$(ts) VERIFY FAILED $SRC (home copy kept, scratch copy left for inspection)"
    fi
done
echo "$(ts) done for job $J"
