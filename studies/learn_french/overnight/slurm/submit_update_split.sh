#!/bin/bash
# 2026-12-23, side_checks/preregistration_update_split.json. Run on the login node from ~/unlearning.
#   S job       gpu-long h100-96 (gradient memory headroom), computes and saves S, scores L
#   A, B, C     gpu h100-47, after S (afterok), each loads the same S and scores L + 2 models
set -euo pipefail
cd /home/b/brandonk/unlearning
S=studies/learn_french/overnight/slurm/update_split.sbatch
E=experiments/side_checks/plan3

s=$(sbatch --parsable --partition=gpu-long --gres=gpu:h100-96:1 $S S --compute-s)
echo "update_split S $s"
a=$(sbatch --parsable --dependency=afterok:$s $S A --models \
    gd_ja=$E/ulja_s3_lr5p0e-06_tr0p828 gd_en=$E/ulen_s3_lr5p0e-06_tr0p828)
b=$(sbatch --parsable --dependency=afterok:$s $S B --models \
    gd_fl4p5=$E/ulen_s43_lr5p0e-06_pg0p500_fl4p5 gd_id=$E/ulid_s3_lr5p0e-06_tr0p828)
c=$(sbatch --parsable --dependency=afterok:$s $S C --models \
    npo_en=$E/ulen_s1_lr1p0e-05_pg0p500_npo npo_ja=$E/ulja_s1_lr2p0e-05_pg0p500_npo)
echo "update_split A (gd_ja, gd_en) $a; B (gd_fl4p5, gd_id) $b; C (npo_en, npo_ja) $c"
