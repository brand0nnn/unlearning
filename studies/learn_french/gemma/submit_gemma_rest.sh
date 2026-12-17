#!/bin/bash
# Resubmit the three gemma_unlearn arms that failed on the disk guard on 17 Dec (1343081/83/85).
# Chain: arm -> saver (moves kept models to scratch) -> next arm, so each arm's disk check runs
# after the previous arm's 46 GB has left home. Optional $1 = job id the first arm waits for.
# gemma/preregistration_gemma.json -> gemma_unlearn (amendment_2026_12_18). Run from the login node.
set -euo pipefail
cd /home/b/brandonk/unlearning
E=/home/b/brandonk/unlearning/experiments
DEP="${1:-}"
arm() {  # <lang> <lr> <method> <run name>
    local D=(); [ -n "$DEP" ] && D=(--dependency=afterany:$DEP)
    local J S
    J=$(STOP_PGOLD=0.421 METHOD=$3 KEEP_CKPT=1 KEEP_RELEARN=en sbatch --parsable ${D[@]+"${D[@]}"} \
        studies/learn_french/gemma/gemma_arm.sbatch "$1" "$2" "en fr")
    S=$(sbatch --parsable --dependency=afterany:$J studies/learn_french/overnight/slurm/save_ckpt.sbatch \
        "$J" "$E/side_checks/gemma-4-12b/plan3/$4" "$E/relearn_$4_via_retain_ep3")
    echo "$4  arm $J  saver $S"
    DEP=$S
}
arm en 1.0e-5 npo                 ulen_s42_lr1p0e-05_pg0p421_g12_npo
arm ja 5.0e-6 gradient_difference ulja_s42_lr5p0e-06_pg0p421_g12
arm ja 2.0e-5 npo                 ulja_s42_lr2p0e-05_pg0p421_g12_npo
