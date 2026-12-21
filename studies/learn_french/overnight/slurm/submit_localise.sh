#!/bin/bash
# 2026-12-22, side_checks/preregistration_localise.json. Run on the login node from ~/unlearning.
#   E1 stage pilot       gpu partition (inference)
#   E2 relearn_keep fr   gpu-long h100-96, ja -> en -> id, one after another
#   E3 update swap       gpu partition, after E2 (afterok)
#   E5 fixed budget      gpu-long a100-80, GD ja -> NPO id -> NPO ja, one after another
set -euo pipefail
cd /home/b/brandonk/unlearning
S=studies/learn_french/overnight/slurm
P=studies/learn_french/side_checks/slurm
E=experiments/side_checks/plan3
L=experiments/tofu_learn_full_full_qwen3-8b_fr
N=experiments/tofu_learn_retain99_full_qwen3-8b_fr

j1=$(sbatch --parsable $S/stage_localise.sbatch pilot --models L=$L N=$N \
    gd_en=$E/ulen_s3_lr5p0e-06_tr0p828 gd_ja=$E/ulja_s3_lr5p0e-06_tr0p828 \
    gd_id=$E/ulid_s3_lr5p0e-06_tr0p828 gd_enpara=$E/ulenpara_s3_lr5p0e-06_pg0p470 \
    npo_en=$E/ulen_s1_lr1p0e-05_pg0p500_npo npo_ja=$E/ulja_s1_lr2p0e-05_pg0p500_npo)
echo "E1 stage pilot $j1"

H="--partition=gpu-long --gres=gpu:h100-96:1"
k1=$(sbatch --parsable $H $S/relearn_keep.sbatch ulja_s3_lr5p0e-06_tr0p828 3 fr)
k2=$(sbatch --parsable $H --dependency=afterany:$k1 $S/relearn_keep.sbatch ulen_s3_lr5p0e-06_tr0p828 3 fr)
k3=$(sbatch --parsable $H --dependency=afterany:$k2 $S/relearn_keep.sbatch ulid_s3_lr5p0e-06_tr0p828 3 fr)
echo "E2 relearn_keep fr: ja $k1, en $k2, id $k3"

R=experiments/relearn_
s1=$(sbatch --parsable --dependency=afterok:$k1:$k2:$k3 $S/stage_localise.sbatch swap --pairs \
    gd_ja=$E/ulja_s3_lr5p0e-06_tr0p828,${R}ulja_s3_lr5p0e-06_tr0p828_via_retain_langfr_ep3 \
    gd_id=$E/ulid_s3_lr5p0e-06_tr0p828,${R}ulid_s3_lr5p0e-06_tr0p828_via_retain_langfr_ep3 \
    gd_en=$E/ulen_s3_lr5p0e-06_tr0p828,${R}ulen_s3_lr5p0e-06_tr0p828_via_retain_langfr_ep3)
echo "E3 update swap $s1 (after E2)"

f1=$(sbatch --parsable --export=ALL,SEED=3,STOP_EPOCH=12 $P/plan3_arm.sbatch ja 5.0e-6 fr)
f2=$(sbatch --parsable --export=ALL,SEED=2,STOP_EPOCH=12,METHOD=npo --dependency=afterany:$f1 $P/plan3_arm.sbatch id 1.0e-5 fr)
f3=$(sbatch --parsable --export=ALL,SEED=2,STOP_EPOCH=12,METHOD=npo --dependency=afterany:$f2 $P/plan3_arm.sbatch ja 1.0e-5 fr)
echo "E5 fixed budget: GD ja $f1, NPO id $f2, NPO ja $f3"
