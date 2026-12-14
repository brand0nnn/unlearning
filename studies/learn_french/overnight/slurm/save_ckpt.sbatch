#!/bin/bash
# CPU-only SLURM wrapper for save_ckpt.sh. Replaces the detached login-node savers, which the
# login node killed (2026-12-14). Submit with a dependency on the arm, e.g.
#   sbatch --dependency=afterany:<arm job> save_ckpt.sbatch <arm job> <ckpt dir>...
# save_ckpt.sh still checks the arm ended COMPLETED before it moves anything.
#SBATCH --job-name=save_ckpt
#SBATCH --partition=long
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/save_ckpt_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/save_ckpt_%j.err
set -uo pipefail
bash /home/b/brandonk/unlearning/studies/learn_french/overnight/scripts/save_ckpt.sh "$@" \
    2>&1 | tee -a /mnt/scratch/b/brandonk/unlearning_ckpt/save_ckpt.log
