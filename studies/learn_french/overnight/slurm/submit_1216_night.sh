#!/bin/bash
# 2026-12-16 night (pre-registered reading_keep + gen_swap). Run from the login node.
set -euo pipefail
cd /home/b/brandonk/unlearning
E=/home/b/brandonk/unlearning/experiments; P=$E/side_checks/plan3; T=/mnt/scratch/b/brandonk/unlearning_ckpt/experiments/tr_levels
S=studies/learn_french/overnight/slurm
G1=$(sbatch --parsable $S/gen_patch.sbatch gd \
    $P/ulen_s3_lr5p0e-06_tr0p828 $P/ulid_s3_lr5p0e-06_tr0p828 $P/ulja_s3_lr5p0e-06_tr0p828 \
    $P/ulja_s3_lr5p0e-06_pg0p470 $P/ulenpara_s3_lr5p0e-06_pg0p470 \
    $T/tofu_unlearn_gradient_difference_forget01_fullft_qwen3-8b_ulen_floornone_tr0p828 \
    $T/tofu_unlearn_gradient_difference_forget01_fullft_qwen3-8b_ulja_floornone_tr0p828 \
    $T/tofu_unlearn_gradient_difference_forget01_fullft_qwen3-8b_ulid_floornone_tr0p783 \
    $P/ulen_s43_lr5p0e-06_pg0p500_fl4p5)
G2=$(sbatch --parsable $S/gen_patch.sbatch npo \
    $P/ulen_s1_lr1p0e-05_pg0p500_npo $P/ulen_s3_lr1p0e-05_pg0p500_npo \
    $P/ulid_s1_lr1p0e-05_pg0p500_npo $P/ulid_s2_lr1p0e-05_pg0p500_npo \
    $P/ulja_s1_lr2p0e-05_pg0p500_npo $P/ulja_s3_lr2p0e-05_pg0p500_npo \
    $P/ulen_s1_lr1p0e-05_pg0p500_b0p01_npo)
echo "gen swap: GD $G1  NPO $G2"
rk() {  # <lang> <run name>
    local A B C
    A=$(SEED=3 STOP_PGOLD=0.500 READ_KEEP=100 KEEP_CKPT=1 sbatch --parsable \
        studies/learn_french/side_checks/slurm/plan3_arm.sbatch "$1" 5.0e-6 "en")
    B=$(sbatch --parsable --dependency=afterok:$A $S/position_patch_one.sbatch "$P/$2")
    C=$(sbatch --parsable --dependency=afterany:$B $S/save_ckpt.sbatch "$A" "$P/$2")
    echo "$2  arm $A  patch $B  saver $C"
}
rk en ulen_s3_lr5p0e-06_pg0p500_rk100
rk id ulid_s3_lr5p0e-06_pg0p500_rk100
