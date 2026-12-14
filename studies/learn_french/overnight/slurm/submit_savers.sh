#!/bin/bash
# Submit one CPU saver job per NPO held-out arm (jobs 1325322-1325325), each waiting on its arm.
# Run from ~/unlearning on the login node:  bash studies/learn_french/overnight/slurm/submit_savers.sh
set -euo pipefail
cd /home/b/brandonk/unlearning
E=/home/b/brandonk/unlearning/experiments
S=studies/learn_french/overnight/slurm/save_ckpt.sbatch
# arm job   run name (as in submit_npo_heldout.sh)
while read -r J RUN; do
    K=$(sbatch --parsable --dependency=afterany:"$J" "$S" "$J" \
        "$E/side_checks/plan3/$RUN" "$E/relearn_${RUN}_via_retain_ep3")
    echo "saver $K waits on arm $J ($RUN)"
done <<'EOF'
1325322 ulen_s1_lr1p0e-05_pg0p500_b0p01_npo
1325323 ulja_s3_lr2p0e-05_pg0p500_npo
1325324 ulen_s3_lr1p0e-05_pg0p500_npo
1325325 ulid_s2_lr1p0e-05_pg0p500_npo
EOF
