#!/bin/bash
# 2026-12-25, forget05/preregistration_forget05.json. Run on the login node from ~/unlearning.
#   a100-80 chain : GD smoke -> GD-en s1 -> GD-ja s1 -> GD-en s2 -> GD-ja s2
#   h100-96 chain : NPO smoke -> NPO-en s1 -> NPO-ja s1 -> NPO-en s2 -> NPO-ja s2
#   h100-47       : the learned model on the forget05 scorer (reference)
# Within a chain the first arm waits for its smoke (afterok); later arms follow afterany, so
# one failed arm does not stall the rest. Variables are passed with env, not --export.
set -euo pipefail
cd /home/b/brandonk/unlearning
A=studies/learn_french/forget05/f05_arm.sbatch
G="--partition=gpu-long --gres=gpu:a100-80:1"
H="--partition=gpu-long --gres=gpu:h100-96:1"
L=experiments/tofu_learn_full_full_qwen3-8b_fr

ref=$(sbatch --parsable studies/learn_french/forget05/f05_measure.sbatch $L)
echo "reference (learned model) $ref"

chain() {   # <resources> <method> <smoke lang> <smoke lr> then "lang:lr:seed" ...
    local res="$1" meth="$2" slang="$3" slr="$4"; shift 4
    local prev
    prev=$(env SMOKE=1 SEED=1 METHOD=$meth sbatch --parsable $res --time=03:00:00 $A $slang $slr)
    echo "  smoke $meth $slang $prev"
    local dep="afterok:$prev"
    for spec in "$@"; do
        IFS=: read -r lg lr sd <<< "$spec"
        prev=$(env SEED=$sd METHOD=$meth sbatch --parsable $res --dependency=$dep $A $lg $lr)
        echo "  $meth $lg lr $lr seed $sd: $prev"
        dep="afterany:$prev"
    done
}
echo "GD chain (a100-80)"
chain "$G" gradient_difference en 5.0e-6 en:5.0e-6:1 ja:5.0e-6:1 en:5.0e-6:2 ja:5.0e-6:2
echo "NPO chain (h100-96)"
chain "$H" npo ja 2.0e-5 en:1.0e-5:1 ja:2.0e-5:1 en:1.0e-5:2 ja:2.0e-5:2
