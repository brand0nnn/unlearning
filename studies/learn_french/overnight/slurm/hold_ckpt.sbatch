#!/bin/bash
#SBATCH --job-name=hold_ckpt
#SBATCH --partition=long
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=2-00:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/hold_ckpt_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/hold_ckpt_%j.err

# Keep the unlearned weights of a plan3_arm.sbatch job that was submitted WITHOUT KEEP_CKPT=1
# (2026-12-20: the fr-only resubmission of the three arms dropped KEEP_CKPT=1, so the jafr
# models were deleted before relearn_col.sbatch could relearn their English column).
#
# Waits until the arm's log reaches step [5] (unlearned weights fully saved), hard-links the
# checkpoint to a hold directory (no extra disk; survives the arm's rm -rf), waits for the arm
# to end, then puts the weights back at the original path so relearn_col.sbatch finds them.
# If the arm kept the weights itself, the hold copy is removed by exact path.
#
#     sbatch hold_ckpt.sbatch <arm job id> <unlearned run name>
set -uo pipefail
JOB="${1:?arm job id}"; RUN="${2:?run name}"
case "$JOB" in ''|*[!0-9]*) echo "bad job id" >&2; exit 2 ;; esac
case "$RUN" in ul*) ;; *) echo "bad run name: $RUN" >&2; exit 2 ;; esac
P=/home/b/brandonk/unlearning/experiments/side_checks/plan3
CKPT="$P/$RUN"; HOLD="$P/_hold_$RUN"; LOG=/home/b/brandonk/unlearning/logs/side_p3_$JOB.out
state() { sacct -j "$JOB" -X -n -o State | head -1 | tr -d ' '; }

while :; do
    s=$(state)
    if [ -f "$LOG" ] && grep -qE "^\[5\] relearn|^\[6\]" "$LOG"; then break; fi
    case "$s" in PENDING|RUNNING|"") sleep 60 ;; *) echo "arm ended ($s) before step [5]" >&2; exit 1 ;; esac
done
[ -f "$CKPT/config.json" ] || { echo "no weights at $CKPT" >&2; exit 1; }
[ -e "$HOLD" ] && { echo "$HOLD already exists" >&2; exit 1; }
cp -al "$CKPT" "$HOLD" && echo "held $CKPT -> $HOLD ($(du -sh "$HOLD" | cut -f1))"

while :; do case "$(state)" in PENDING|RUNNING|"") sleep 60 ;; *) break ;; esac; done
echo "arm $JOB ended: $(state)"
if [ -d "$CKPT" ]; then
    rm -rf "$HOLD" && echo "arm kept $CKPT itself; removed $HOLD"
else
    mv "$HOLD" "$CKPT" && echo "restored $CKPT"
fi
[ -f "$CKPT/config.json" ] || { echo "restore failed" >&2; exit 1; }
