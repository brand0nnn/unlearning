#!/bin/bash
# 2026-12-26: resubmit the seven unfinished registered forget05 arms after the scratch-quota
# failure of 25 Dec (user-approved). Parameters are exactly those of submit_f05.sh (same LR,
# seed, method, card type per method); preregistration_forget05.json is unchanged.
# NPO-en s1 (1425314) is NOT resubmitted: its trajectory is complete through epoch 50 without
# reaching the target, so it stands as a did-not-reach-depth result under the registration.
#
# ONE ARM AT A TIME (each arm peaks at ~31 GiB on scratch; ~69 GiB was free), as one serial
# chain. A smoke arm first tests the new preflight / verify / manifest / clean-up path end to
# end. The seed-1 GD pair runs last with KEEP_U=1, so the matched GD-en/GD-ja unlearned
# checkpoints are kept only once nothing else needs the space.
#     bash studies/learn_french/forget05/resubmit_f05_serial.sh
set -euo pipefail
cd /home/b/brandonk/unlearning
A=studies/learn_french/forget05/f05_arm.sbatch
G="--partition=gpu-long --gres=gpu:a100-80:1"
H="--partition=gpu-long --gres=gpu:h100-96:1"

SMOKE_JOB="${1:-}"   # optional: an already-submitted smoke job to depend on
if [ -z "$SMOKE_JOB" ]; then
    SMOKE_JOB=$(env SMOKE=1 SEED=1 METHOD=npo sbatch --parsable $H --time=03:00:00 $A ja 2.0e-5)
fi
echo "smoke (NPO-ja, new clean-up path): $SMOKE_JOB"
dep="afterok:$SMOKE_JOB"
# card|method|lang|lr|seed|keep_u   (card G = a100-80, H = h100-96; '|' because the gres has ':')
for spec in "G|gradient_difference|en|5.0e-6|2|0" "G|gradient_difference|ja|5.0e-6|2|0" \
            "H|npo|ja|2.0e-5|1|0" "H|npo|en|1.0e-5|2|0" "H|npo|ja|2.0e-5|2|0" \
            "G|gradient_difference|en|5.0e-6|1|1" "G|gradient_difference|ja|5.0e-6|1|1"; do
    IFS='|' read -r card meth lg lr sd keep <<< "$spec"
    res=$G; [ "$card" = H ] && res=$H
    prev=$(env SEED=$sd METHOD=$meth KEEP_U=$keep sbatch --parsable $res --dependency=$dep $A $lg $lr)
    echo "$card $meth $lg lr $lr seed $sd keep_u $keep: $prev"
    dep="afterany:$prev"
done
