#!/bin/bash
# Pre-registered npo_heldout_arms (overnight/preregistration_overnight.json), 2026-12-14.
# Four NEW NPO arms (new seeds of existing settings), one after another on the A100 (one A100
# per user), each keeping its unlearned model and its English-relearned model; a detached saver
# per arm copies both to scratch, verifies them and leaves symlinks in experiments/.
# Run from ~/unlearning on the LOGIN node:   bash studies/learn_french/overnight/slurm/submit_npo_heldout.sh
set -euo pipefail
cd /home/b/brandonk/unlearning
ARM=studies/learn_french/side_checks/slurm/plan3_arm.sbatch
SAVE=studies/learn_french/overnight/scripts/save_ckpt.sh
LOG=/mnt/scratch/b/brandonk/unlearning_ckpt/save_ckpt.log
E=/home/b/brandonk/unlearning/experiments
# lang  lr      seed  beta   (order: the decisive arm first)
ARMS=("en 1.0e-5 1 0.01" "ja 2.0e-5 3 -" "en 1.0e-5 3 -" "id 1.0e-5 2 -")
DEP=""
for a in "${ARMS[@]}"; do
    read -r LG LR SEED BETA <<< "$a"
    ENVV=(METHOD=npo STOP_PGOLD=0.500 SEED="$SEED" KEEP_CKPT=1 KEEP_RELEARN=en)
    TAG=""
    if [ "$BETA" != - ]; then ENVV+=(NPO_BETA="$BETA"); TAG="_b$(echo "$BETA" | tr . p)"; fi
    LRTAG=$(python3 -c "print(('lr%.1e'%$LR).replace('.','p'))")
    RUN="ul${LG}_s${SEED}_${LRTAG}_pg0p500${TAG}_npo"
    J=$(env "${ENVV[@]}" sbatch --parsable ${DEP:+--dependency=afterany:$DEP} "$ARM" "$LG" "$LR")
    echo "arm $RUN -> job $J"
    nohup bash "$SAVE" "$J" "$E/side_checks/plan3/$RUN" "$E/relearn_${RUN}_via_retain_ep3" >> "$LOG" 2>&1 &
    DEP=$J
done
echo "savers started (log: $LOG)"
