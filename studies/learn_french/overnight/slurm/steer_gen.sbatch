#!/bin/bash
#SBATCH --job-name=ovn_steer
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_steer_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_steer_%j.err
# Generation-time steering (preregistration_overnight.json "steer_gen"). Inference only.
#   sbatch steer_gen.sbatch smoke | A | B | C   (one steering site at a time: 9, 15, 21; primary 15)
set -euo pipefail
PART="${1:?part: smoke | A | B | C}"
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn_steer"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
echo "Node: $(hostname)  Commit: $(git rev-parse --short HEAD)"
E=$PROJECT_DIR/experiments; P=$E/side_checks/plan3
OUT=studies/learn_french/overnight/results; mkdir -p $OUT
LIMIT=()
case "$PART" in
  smoke) LIMIT=(--limit 2); M=(gd_en=$P/ulen_s3_lr5p0e-06_tr0p828) ;;
  A) M=(gd_en=$P/ulen_s3_lr5p0e-06_tr0p828 gd_id=$P/ulid_s3_lr5p0e-06_tr0p828) ;;
  B) M=(gd_ja=$P/ulja_s3_lr5p0e-06_pg0p470 npo_ja=$P/ulja_s1_lr2p0e-05_pg0p500_npo) ;;
  C) M=(npo_en=$P/ulen_s1_lr1p0e-05_pg0p500_npo npo_id=$P/ulid_s1_lr1p0e-05_pg0p500_npo) ;;
  *) echo "bad part: $PART" >&2; exit 2 ;;
esac
ARGS=()
for m in "${M[@]}"; do
    [ -f "${m#*=}/config.json" ] || { echo "missing checkpoint ${m#*=}" >&2; exit 1; }
    ARGS+=(--model "$m")
done
python studies/learn_french/overnight/scripts/steer_gen.py \
    --learned $E/tofu_learn_full_full_qwen3-8b_fr "${ARGS[@]}" ${LIMIT[@]+"${LIMIT[@]}"} \
    --out $OUT/steer_gen_v2_${PART}.json
