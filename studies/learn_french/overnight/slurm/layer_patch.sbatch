#!/bin/bash
#SBATCH --job-name=ovn_lpatch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h100-47:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/ovn_lpatch_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/ovn_lpatch_%j.err
# Layer-resolved patching (preregistration_overnight.json "layer_patch").
#     sbatch layer_patch.sbatch smoke   # 2 facts, 1 model, -> layer_patch_smoke.json
#     sbatch layer_patch.sbatch A       # GD en, GD ja, NPO en (U and R; NPO en 2 U seeds)
#     sbatch layer_patch.sbatch B       # GD id, NPO id, NPO ja (needs relearn_keep of GD id)
# Fixed output file per part, resumable: resubmit the same part after a wall-clock kill.
set -euo pipefail
PART="${1:?part: smoke | A | B}"
PROJECT_DIR="/home/b/brandonk/unlearning"; cd "$PROJECT_DIR"
source .venv/bin/activate
export TMPDIR="$PROJECT_DIR/.tmp/ovn_lpatch"; mkdir -p "$TMPDIR"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
echo "Node: $(hostname)  Commit: $(git rev-parse --short HEAD)"
E=$PROJECT_DIR/experiments; P=$E/side_checks/plan3
SC=/mnt/scratch/b/brandonk/unlearning_ckpt/experiments
OUT=studies/learn_french/overnight/results; mkdir -p $OUT
LIMIT=()
case "$PART" in
  smoke) LIMIT=(--limit 2)
         M=(gd_en_U=$P/ulen_s3_lr5p0e-06_tr0p828) ;;
  A) M=(gd_en_U=$P/ulen_s3_lr5p0e-06_tr0p828
        gd_en_R=$SC/relearn_ulen_s3_lr5p0e-06_tr0p828_via_retain_ep3
        gd_ja_U=$P/ulja_s3_lr5p0e-06_pg0p470
        gd_ja_R=$SC/relearn_ulja_s3_lr5p0e-06_pg0p470_via_retain_ep3
        npo_en_s1_U=$P/ulen_s1_lr1p0e-05_pg0p500_npo
        npo_en_U=$P/ulen_s3_lr1p0e-05_pg0p500_npo
        npo_en_R=$E/relearn_ulen_s3_lr1p0e-05_pg0p500_npo_via_retain_ep3) ;;
  B) M=(gd_id_U=$P/ulid_s3_lr5p0e-06_tr0p828
        gd_id_R=$E/relearn_ulid_s3_lr5p0e-06_tr0p828_via_retain_ep3
        npo_id_s1_U=$P/ulid_s1_lr1p0e-05_pg0p500_npo
        npo_id_U=$P/ulid_s2_lr1p0e-05_pg0p500_npo
        npo_id_R=$E/relearn_ulid_s2_lr1p0e-05_pg0p500_npo_via_retain_ep3
        npo_ja_s1_U=$P/ulja_s1_lr2p0e-05_pg0p500_npo
        npo_ja_U=$P/ulja_s3_lr2p0e-05_pg0p500_npo
        npo_ja_R=$E/relearn_ulja_s3_lr2p0e-05_pg0p500_npo_via_retain_ep3) ;;
  *) echo "bad part: $PART" >&2; exit 2 ;;
esac
ARGS=()
for m in "${M[@]}"; do
    [ -f "${m#*=}/config.json" ] || { echo "missing checkpoint ${m#*=}" >&2; exit 1; }
    ARGS+=(--model "$m")
done
python studies/learn_french/overnight/scripts/layer_patch.py \
    --learned $E/tofu_learn_full_full_qwen3-8b_fr "${ARGS[@]}" ${LIMIT[@]+"${LIMIT[@]}"} \
    --out $OUT/layer_patch_${PART}.json
