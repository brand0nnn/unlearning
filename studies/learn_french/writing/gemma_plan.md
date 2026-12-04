# Reproducing the core result on Gemma-2-9B — plan

**Written 2026-12-05. Nothing here has been run.** The goal is to reproduce two
conclusions on a second model family, not the whole study:

1. **Durability.** At matched French unlearning depth, unlearning in **English** leaves the
   forgotten French fact *more durable* under benign relearning than unlearning in
   **Japanese**. On Qwen3-8B, relearned French TR (fr relearn column) was en 0.813-0.848 vs
   ja 0.651-0.676. Gap 0.149-0.183 in the fr column, 0.117-0.129 in the en column, 3 seeds,
   per `side_checks/README.md` "Seed sweep".
2. **Locus.** Japanese puts more of its weight change in the top third of decoder layers:
   ja 51-52% vs en 38% on Qwen (layers 24-35 of 36; a uniform spread would give 33%).

The pipeline is LEARN (`fr_ft`, `fr_retain`) -> Stage 1 measure -> pre-register the stop
levels -> `plan3_arm.sbatch en` and `ja`. Each arm unlearns, then measures, runs
`layer_diff`, and relearns in fr and en.

---

## (a) Prerequisites

- **Use `google/gemma-2-9b-it`.** `Qwen/Qwen3-8B` is itself the *post-trained* checkpoint
  (the pretrain-only one is `Qwen3-8B-Base`), so `-it` is the closer match. Neither model
  ever sees its chat template here. `format_qa` (`src/evaluation/compute_logprobs.py:25-38`)
  wraps every prompt as the literal text `[INST] q [/INST]`, and nothing in the repo calls
  `apply_chat_template`. So Qwen3's thinking template was never used, and Gemma's
  `<start_of_turn>` template will not be either. Use the same repo id as the `base`
  leakage control (`02_measure_fr.sbatch:46` reads it from config).
- **Gated access.** Log in at huggingface.co, open the **exact** repo above and accept the
  Gemma Terms of Use. Then create a read token (fine-grained tokens need "read access to
  public gated repos"). On the cluster, put `export HF_TOKEN=hf_...` in `~/.env_hf`, which
  every sbatch already sources. Check it from the login node without downloading anything
  (no torch needed):
  `python -c "from huggingface_hub import HfApi; print(HfApi().model_info('google/gemma-2-9b-it').sha)"`.
- **Software.** The venv already has `transformers>=4.51` (Qwen3 needs it), and Gemma-2
  needs `>=4.42`, so nothing new is required. Gemma-2 uses attention and final-logit
  soft-capping, which the `sdpa` kernel does not implement. So train **and** score with
  `attn_implementation="eager"`, in bf16 (`config.yaml:19` is already bf16).
- **Disk.** A Gemma checkpoint is ~18.5 GB in bf16 (Qwen's is 15.3). Plan for: the HF
  cache (18-37 GB, depending on the dtype the repo stores), `fr_ft` + `fr_retain` (37 GB),
  and ~37 GB peak per arm. That is **~150 GB free** if the two arms run concurrently.
  Measure with `du` (the limit is ~400 GB per user), not `df`.

## (b) Code and config changes

**Do not edit `config/config.yaml` in place.** The cluster checkout is shared with another
agent's Qwen jobs, and `plan3_arm.sbatch` re-reads the config at every step: for example,
`measure_fr.py:171/191` loads the tokenizer from `cfg["model"]["name"]` hours after the
job starts. Swapping the model name mid-run would silently score a Qwen arm with Gemma's
tokenizer.

| # | where | change |
|---|---|---|
| 1 | new `config/config_gemma.yaml` | Copy `config.yaml`; set `:13` `name: "google/gemma-2-9b-it"`; add `attn_implementation: eager` under `model:`. `max_seq_length: 512` (`:22`), `finetune_lr` 1e-5 (`:110`) and `unlearn_lr` 5e-6 (`:114`) stay unchanged. |
| 2 | `src/utils/logging_utils.py:9` | `load_config()` default path -> `os.environ.get("UNLEARN_CONFIG", "config/config.yaml")`. This covers `01_learn.py:96`, `relearn.py:99`, `unlearn_epochs.py:283` and `measure_fr.py:171`. |
| 3 | `side_checks/scripts/name_skill.py:82`, `scripts/per_token_map.py:159` | Both read `config/config.yaml` directly; make them honour the same env var. |
| 4 | `01_learn_fr.sbatch:67`, `02_measure_fr.sbatch:45-46`, `plan3_arm.sbatch:97` | The `MODEL_SLUG`/`BASE` one-liners open `config/config.yaml`; use `${UNLEARN_CONFIG:-config/config.yaml}`. Submit with `sbatch --export=ALL,UNLEARN_CONFIG=config/config_gemma.yaml ...`. The slug then becomes `gemma-2-9b-it` automatically (`src/utils/paths.py:18`). |
| 5 | `src/models/load_model.py:52-56`; `unlearn_epochs.py:357`; `relearn.py:115`; `measure_fr.py:194`; `name_skill.py:123` | Pass `attn_implementation=cfg["model"].get("attn_implementation")` to `from_pretrained`. `None` keeps today's Qwen behaviour unchanged. |
| 6 | `src/training/learn.py:137,145` | `finetune_tofu` hardcodes `ds_config.json` + `paged_adamw_32bit`. It is used by **both LEARN and relearn** (`relearn.py:129`), and unlike unlearn (`unlearn.py:53-73`) it ignores `$UNLEARN_DS_CONFIG`. Add the same env switch (e.g. `LEARN_DS_CONFIG`) so that Gemma can run offloaded on an a100-80 (see Risks). |
| 7 | new `config/ds_config_offload_gemma.json` | Same as `ds_config_offload.json`, but put `stage3_max_live_parameters` / `stage3_max_reuse_distance` back to `1e9`. Qwen's offload budget was 63.4 of 79.25 GB; scaled to 9.24B parameters it is ~71 GB before activations. |
| 8 | `scripts/stage1_report.py:34-35` | `PREREG` is hardcoded, and the script refuses to overwrite it (it already holds Qwen's numbers). Add `--prereg <path>`. Results load from `RESULTS/--group` (`:33,49`), so `--group gemma-2-9b-it/stage1_norm` works as is, and that folder is gitignored. |
| 9 | `02_measure_fr.sbatch:71` | Change `--group stage1_norm` to `gemma-2-9b-it/stage1_norm`; otherwise `stage1_report.load()` maps both models' `fr_ft` to one role. |
| 10 | `plan3_arm.sbatch` | `:111` reads the stop level from Qwen's `preregistration.json`; make it `${PREREG:-...}`. `:125-129` builds `RUN` without the model, so add `--tag g29b` (the tag must match `[a-z0-9]+`, `unlearn_epochs.py:289`; this clashes only with `SRC=bridge`, which the MVP does not use). `:82,130-138,232,238,258,272`: put the Gemma `plan3` outputs under a `gemma-2-9b-it/` sub-folder, and keep the delete guards at `:186,274,287` matching. `:158`: raise the disk check from 40 to 45 GB. Headers `:6-7`: `--mem=240G` (offloaded fp32 master + Adam for 9.24B is ~111 GB of host RAM), `--time=36:00:00`. Set `UNLEARN_DS_CONFIG` (`:89`) to the file from row 7. |
| 11 | `01_learn_fr.sbatch:6-7` | `--mem=240G` if LEARN is offloaded; `--time=24:00:00` (the `gpu-long` wall is 3 days). |
| 12 | `side_checks/plots/plot_plan3.py:249,253-257`, `plot_feedback_round.py:119` | "Top third" is hardcoded as `sh[24:]` / `(24,36)`. Use `2*n//3`: for Gemma that is **layers 28-41 of 42**. `plot_report.py:85` is already generic. Point `plot_plan3.py:43` (`RES`) at the Gemma sub-folder. |

**Already model-agnostic (checked):** `layer_diff.py` (its `layers\.(\d+)\.` regex fits
Gemma's names; Gemma's 4 norms per layer just land in the per-layer sums; the lm_head is
tied, so there is no `lm_head` row). Also `freeze_outside` (reads `num_hidden_layers`), the
pad token (Gemma ships `<pad>`, so the EOS fallback never fires), and BOS (Gemma's
tokenizer adds `<bos>`; `TofuQADataset` and the P(gold) scorer both tokenize with special
tokens, so they stay consistent).

**One login-node check after the license is accepted** (tokenizer only, no torch):

- French, English and Japanese `forget01`/`retain99` rows fit in 512 tokens.
- `tok("[INST] q [/INST]")` is an exact prefix of `tok("[INST] q [/INST]" + answer)`.
  The question mask in `learn.py:45-53` depends on this.

## (c) Jobs and GPU-hour estimates

**Scaling assumption: ~1.2-1.3x Qwen per step.** Gemma has 9.24B parameters vs 8.19B,
42 layers vs 36, and uses eager attention. A CPU optimizer step adds more if offloaded.
These are estimates, not measurements. The one measured baseline is Qwen LEARN: **7.6 h**
per model on an a100-80 (`train_runtime` 27,470 s / 27,310 s in
`logs/learn_fr_813224.out` / `813225.out`). One a100-80 and one h100-96 can run at once.

| # | job | card | est. wall | GPU-h |
|---|---|---|---|---|
| 0 | Smoke tests: `01_learn.py --limit 64` on each card (reads peak memory; picks offload or not); `SMOKE=1 plan3_arm.sbatch en 5.0e-6` (1 unlearn epoch, then a layer diff) | both | ~0.5 + ~1 h | ~3 |
| 1 | LEARN `fr_ft` (4000 QA x 5 epochs) | a100-80 | 9.5-13 h | ~12 |
| 1' | LEARN `fr_retain` (3960 QA), concurrent with 1 | h100-96 | 7-11 h | ~10 |
| 2 | `02_measure_fr.sbatch` on fr_ft, fr_retain and base (TR, P(gold), NLI, MU); Qwen took ~1 h | either | ~1.3 h | ~1.3 |
| — | **Locally:** `stage1_report.py --group gemma-2-9b-it/stage1_norm --write-prereg --prereg studies/learn_french/preregistration_gemma.json`, then commit **before** any unlearning | — | — | 0 |
| 3 | Arm `en`, LR 5e-6, stop at the Gemma TR floor; relearn fr + en; scoring ~40 min inside the job. Qwen took 6.5-8 h | a100-80 | 8.5-11 h | ~10 |
| 3' | Arm `ja`, same settings. Qwen ja needed 25 epochs vs en 12, so expect the long end | a100-80 | 9-12 h | ~11 |
| 4 | *Fallback, pre-registered:* one rerun of a non-crossing arm at 1.5e-5 | either | ~10 h | ~10 |
| 5 | *Full version:* seeds 1 and 2 for en and ja (4 arms) | both | 2 x ~11 h | ~42 |

- **MVP: jobs 0-3', about 48 GPU-h.** That is ~1.5-2 days of wall time with queueing if
  3 and 3' run back to back on one card type. The memory note says to keep a comparison
  pair on one card type; if the arms run concurrently instead, record each arm's card as
  a limitation.
- **Full version:** add job 5 plus a P(gold)-stopped en/ja pair, ~110 GPU-h.

**Stop levels: re-derive them from Gemma's own `fr_ft` / `fr_retain`, and write them into
the new pre-registration before job 3.**

- **Primary stop (the seed-sweep rule):** the first epoch where mean French TR (Eq. 1,
  surname-normalized) is >= Gemma `fr_retain`'s TR, i.e. `tr_levels[-1]`. Qwen's value
  was 0.8276.
- **Depth check / secondary stop:** Qwen's 0.470 sat a fraction q = (0.470-0.094)/(0.700-0.094)
  = **0.62** of the way from never-taught to learned P(gold). The Gemma target is
  `P_floor + 0.62*(P_ft - P_floor)`.
- **Also re-derive:**
  - the MU threshold, as the midpoint of base and fr_ft MU6 (Qwen: 0.3735);
  - which facts fail the ceiling check (Qwen: facts 8 and 22).
- **Outcome rule, fixed in advance:**
  - **Durability:** relearned French TR is higher for en than ja, and relearned P(gold) is
    lower, in both relearn columns.
  - **Locus:** the ja top-third share (layers 28-41) is higher than en's.
  - Report sizes against Gemma's own floor-to-ceiling range and scoring noise. Add no new
    statistical test (repo rule).

## (d) Risks and the minimum viable version

1. **Memory (most likely failure).** Full fine-tuning of 9.24B parameters with ZeRO-3 and
   no offload needs about 17 GB (bf16 parameters) + 34 GB (fp32 master) + 17 GB
   (gradients) = 69 GB, plus the flat gradient buffer and activations. Qwen's *unlearn*
   already OOMed at 76.4 GB (job 841886). So LEARN and relearn (rows 6 and 11) probably do
   not fit an a100-80 without offload, and unlearn is tight even with it (row 7).
   - **Options:** h100-96 for every full-FT stage, or offload everywhere (`adamw_torch`
     throughout the Gemma study). The second departs from Qwen's `paged_adamw_32bit`
     LEARN; both optimizers are 32-bit; state which one was used.
   - **The 256k vocabulary is minor at micro-batch 1.** The logits for one 512-token
     sequence are ~0.5 GB in fp32 (`unlearn.py:153` upcasts them), and the 0.92B tied
     embedding is gathered once.
2. **Gated access, and the shared config.** Nothing runs until the license is accepted and
   `HF_TOKEN` is set. Changing `config.yaml` instead of using `UNLEARN_CONFIG` would
   corrupt the other agent's running Qwen jobs.
3. **Stop levels are model-specific.** Qwen's 0.8276 TR and 0.470 P(gold) mean nothing on
   Gemma.
   - **Stage 1 gate first:** fr_ft P(gold) must sit clearly above fr_retain's, with base
     TR near 1.
   - **Narrow TR range:** if fr_retain TR minus fr_ft TR comes out below ~0.1, a TR stop
     is within scoring noise (Qwen: ~0.024-0.038 per cell). In that case pre-register
     P(gold) as the primary stop.
4. **P(gold) is not comparable across models.** It is normalized per token, and Gemma's
   256k SentencePiece vocabulary splits French, and especially Japanese, into fewer and
   longer tokens than Qwen's. Compare only *within* Gemma: the en-ja gap and the fraction
   recovered relative to Gemma's own range. Never put Qwen and Gemma P(gold) on one axis.
   Japanese tokenization is also part of the proposed carry-over mechanism, so a smaller
   ja effect on Gemma is a possible *result*, not necessarily a bug.
5. **Soft-capping changes the dynamics.** Gemma's final-logit cap (30) bounds how far
   gradient ascent can push a token. Qwen's ja arm pushed its own-language forget NLL to
   54.7 with no floor; on Gemma, ascent saturates. The ja arm may plateau before the stop
   level (Qwen's ja already plateaued at P(gold) 0.129 in Plan 5). The fallback is the
   pre-registered single rerun at 1.5e-5, then "cannot reach matched depth".
6. **The learning rate.** Matching is done by the stopping rule, so the LR mainly changes
   the number of epochs. But the 50-epoch cap and in-run scoring every epoch make a slow
   arm expensive. LEARN at TOFU's 1e-5 must still pass the Stage 1 gate; if it fails,
   re-tuning LEARN is a new pre-registered step, not a silent change.

**Minimum viable version:**

- Seed 42 only; en and ja arms only; stop at Gemma's TR floor; LR 5e-6 (with the single
  1.5e-5 fallback).
- Relearn on retain99 in fr and en, n=1500, 3 epochs.
- Report relearned French TR and P(gold), plus the layer_diff top-third share.
- Skip: Plan 3's LR swap, the P(gold) control, Experiment D, Stages 4-10, and the seed
  sweep until the seed-42 gap is in.

Label every Gemma number `[PROVISIONAL: single seed]`, 40 facts (2 entities).
