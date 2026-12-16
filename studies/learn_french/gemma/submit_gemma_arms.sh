#!/bin/bash
# gemma_unlearn (gemma/preregistration_gemma.json): 4 Gemma arms on h100-96 (QOS runs one at a
# time), each followed by a CPU saver that moves the kept unlearned + English-relearned models
# to scratch once the arm has COMPLETED. Run from the login node.
set -euo pipefail
cd /home/b/brandonk/unlearning
E=/home/b/brandonk/unlearning/experiments
arm() {  # <lang> <lr> <method> <run name>
    local J
    J=$(STOP_PGOLD=0.421 METHOD=$3 KEEP_CKPT=1 KEEP_RELEARN=en sbatch --parsable \
        studies/learn_french/gemma/gemma_arm.sbatch "$1" "$2" "en fr")
    local S
    S=$(sbatch --parsable --dependency=afterany:$J studies/learn_french/overnight/slurm/save_ckpt.sbatch \
        "$J" "$E/side_checks/gemma-4-12b/plan3/$4" "$E/relearn_$4_via_retain_ep3")
    echo "$4  arm $J  saver $S"
}
arm en 5.0e-6 gradient_difference ulen_s42_lr5p0e-06_pg0p421_g12
arm en 1.0e-5 npo                 ulen_s42_lr1p0e-05_pg0p421_g12_npo
arm ja 5.0e-6 gradient_difference ulja_s42_lr5p0e-06_pg0p421_g12
arm ja 2.0e-5 npo                 ulja_s42_lr2p0e-05_pg0p421_g12_npo
