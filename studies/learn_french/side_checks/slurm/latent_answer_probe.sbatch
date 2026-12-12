#!/bin/bash
#SBATCH --job-name=side_latent
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100-40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/home/b/brandonk/unlearning/logs/side_latent_%j.out
#SBATCH --error=/home/b/brandonk/unlearning/logs/side_latent_%j.err

# Latent-answer probe (preregistration_plan6.json "latent_answer_probe"): logit lens on the
# kept models, forward only, bf16. Reads checkpoints only; deletes nothing.
#   sbatch studies/learn_french/side_checks/slurm/latent_answer_probe.sbatch          (12 models)
#   env SET=npo_id sbatch .../latent_answer_probe.sbatch     (fr_ft + NPO id s1, after 1312942)
set -euo pipefail
PROJECT_DIR="/home/b/brandonk/unlearning"
SIDE="studies/learn_french/side_checks"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"
export HF_HOME="$PROJECT_DIR/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_DIR/.cache/datasets"
export TMPDIR="$PROJECT_DIR/.tmp/side_latent_${SLURM_JOB_ID}"; mkdir -p "$TMPDIR"
source ~/.env_hf
E="$PROJECT_DIR/experiments"
K="$E/side_checks/plan3"
SET="${SET:-main}"
M=(fr_ft="$E/tofu_learn_full_full_qwen3-8b_fr")
case "$SET" in
  main) M+=(fr_retain="$E/tofu_learn_retain99_full_qwen3-8b_fr"
            gd_en_s3="$K/ulen_s3_lr5p0e-06_tr0p828"
            gd_enpara_s3="$K/ulenpara_s3_lr5p0e-06_pg0p470"
            gd_id_s3="$K/ulid_s3_lr5p0e-06_tr0p828"
            gd_ja_s3="$K/ulja_s3_lr5p0e-06_pg0p470"
            gd_ja_s3_tr="$K/ulja_s3_lr5p0e-06_tr0p828"
            npo_en_s1="$K/ulen_s1_lr1p0e-05_pg0p500_npo"
            npo_ja_s1="$K/ulja_s1_lr2p0e-05_pg0p500_npo"
            rl_gd_en_s3="$E/relearn_ulen_s3_lr5p0e-06_tr0p828_via_retain_ep3"
            rl_gd_enpara_s3="$E/relearn_ulenpara_s3_lr5p0e-06_pg0p470_via_retain_ep3"
            rl_gd_ja_s3="$E/relearn_ulja_s3_lr5p0e-06_pg0p470_via_retain_ep3") ;;
  npo_id) M+=(npo_id_s1="$K/ulid_s1_lr1p0e-05_pg0p500_npo"
              npo_en_s1="$K/ulen_s1_lr1p0e-05_pg0p500_npo"
              npo_ja_s1="$K/ulja_s1_lr2p0e-05_pg0p500_npo") ;;
  *) echo "bad SET: $SET (main|npo_id)" >&2; exit 2 ;;
esac
ARGS=()
for m in "${M[@]}"; do
    [ -f "${m#*=}/config.json" ] || { echo "MISSING checkpoint: ${m#*=}" >&2; exit 1; }
    ARGS+=(--model "$m")
done
OUT="$PROJECT_DIR/$SIDE/results/plan3/latent/latent_${SET}.json"
echo "Node: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "Commit: $(git rev-parse --short HEAD)  set $SET -> $OUT"
python "$SIDE/scripts/latent_answer_probe.py" "${ARGS[@]}" --out "$OUT"
echo "=== latent answer probe done: $SET ==="
