#!/bin/bash
# Chain of the state-transfer experiment (preregistration_f05_state.json), run ON THE LOGIN NODE:
#     bash studies/learn_french/forget05/submit_f05_state.sh <jobid of 1438912 or the last registered f05_arm job>
# smoke now (writes no checkpoint); r0 after the smoke succeeded AND the registered Japanese job
# ended; sR0 after r0; sM40 after sR0 (serial on one A100-80; afterok, so a failure stops the chain).
set -euo pipefail
JA="${1:?last registered f05_arm job id}"
cd /home/b/brandonk/unlearning
SB=studies/learn_french/forget05/f05_state.sbatch
squeue -h -j "$JA" -o "%i %j %T" || { echo "job $JA not in the queue: check before chaining" >&2; exit 1; }
S=$(sbatch --parsable --time=03:00:00 "$SB" smoke)
A=$(sbatch --parsable --dependency=afterok:$S,afterany:$JA "$SB" r0)
B=$(sbatch --parsable --dependency=afterok:$A "$SB" sR0)
C=$(sbatch --parsable --dependency=afterok:$B "$SB" sM40)
echo "smoke $S | r0 $A | sR0 $B | sM40 $C"
squeue -u "$USER" -o "%.10i %.10j %.12T %.20R %.10P %.15b" | head -20
