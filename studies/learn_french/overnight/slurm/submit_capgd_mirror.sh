#!/bin/bash
# capped_gd_mirror: unlearn + relearn (a100-80, ~7h, queues behind other a100-80 jobs), then the
# inference swap (h100-47, ~1h) once the arm has COMPLETED. Run from ~/unlearning on the login node.
set -euo pipefail
cd /home/b/brandonk/unlearning
A=$(SEED=43 STOP_PGOLD=0.500 FORGET_FLOOR=4.5 KEEP_CKPT=1 sbatch --parsable \
    studies/learn_french/side_checks/slurm/plan3_arm.sbatch en 5.0e-6 "fr en")
B=$(sbatch --parsable --dependency=afterok:$A --exclude=xgpj0 \
    studies/learn_french/overnight/slurm/position_patch_capgd.sbatch)
echo "arm $A  patch $B (afterok:$A)"
