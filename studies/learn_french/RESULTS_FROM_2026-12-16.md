# Results and plan from the 16 Dec 2026 meeting onwards

This file starts after the meeting with Tongyao on 16 Dec 2026. It holds:
- what was said at that meeting;
- the plan that followed from it;
- every experiment run from then on, with its results.

Earlier results remain in `RESULTS.md` (tracker table), `README.md` (START HERE) and
`overnight/preregistration_overnight.json`. New experiments are still pre-registered in
`overnight/preregistration_overnight.json` (or `gemma/preregistration_gemma.json`) before
submission. This file records the results and points to those entries.

## 1. Where the study stood at the meeting (one paragraph)

Qwen3-8B learned 40 TOFU forget01 facts (2 entities) in French. It was unlearned with GD or
NPO using a forget set in another language (English, Indonesian, Japanese, Russian, French),
to matched depth (French P(gold) ≈ 0.50). It was then benign-relearned on retain99 (n=1500,
3 epochs, in English or French) and probed in French. In every forget language GD's facts
come back more than NPO's (deck slide 2).

The proposed mechanism is **reading vs writing**. GD damages how the model *reads the
question*; that reading is shared by every question, so relearning on other authors repairs
it. NPO damages how it *writes this answer*, which relearning never trains.

The measurement is a **swap**. The learned model L's residual rows at every question
position, at the embedding and all 36 layer outputs, are copied into the unlearned model U.
The gold answer is then scored (teacher-forced).
- Reading share = (s_patched − s_U) / (s_L − s_U).
- Across 14 models, the share ranks recovery: Spearman +0.97 (GD alone +0.86, NPO alone +0.93).
- Within one model, it does **not** predict which facts come back.

Deck: Google Slides "FYP (CP4106)", id `1uFgN246q5SlR6G4hqfD-kPgPAFeNxwqCZ2tHTwSi5Zs`.

## 2. What Tongyao said on 16 Dec (from the transcript)

1. **The account must explain the language effect, not only the method effect.** The GD–NPO
   gap varies a lot with the forget language. In the English relearn column, NPO with the
   Indonesian set gives −58%, while NPO with Japanese gives +10%. If only the method
   mattered, all NPO bars would behave alike. Reading/writing has to explain *why the forget
   language changes the outcome*.
2. **"GD differs from NPO" is not a paper.** NPO is GD's successor, so showing that the two
   differ is obvious; he compared it to "Transformers beat RNNs". Language is the
   under-studied part and where new insight can come from.
   - Best outcome: a language-dependent effect that leads to a better method.
   - The method's rule should be **derived from the model's own signals** (its confidence,
     log p, next-token entropy), not a table of per-language settings ("Indonesian 0.2,
     French 0.3").
3. **First, a sanity check against the two multilingual unlearning papers:**
   - Xiang et al. 2026, "Multilingual Unlearning in LLMs: Transfer, Dynamics, and
     Reversibility" (`papers/Multilingual Unlearning in LLMs.pdf`, code
     github.com/MLCY1/);
   - Farashah et al. 2026, "Multilingual Amnesia" (`papers/Multilingual Amnesia.pdf`, code
     github.com/alirezafarashah/multilingual_unlearning).

   See how they compare methods, and use their code if possible. Make sure we reach the same
   levels as they do. The difference could come from many things, e.g. matching forgetting
   while giving up utility. Then change models, unlearn again, and see if the difference
   persists.
4. **The conflict between their results and ours is the story.**
   - Their papers: at the unlearning stage, the method hardly matters and the language does.
   - Ours: at the relearning stage, the method matters more than the language.
   - So pick cases where the methods look the same after unlearning but differ after
     relearning. A hidden mechanism must drive that, and it can be diagnosed with our tools
     (e.g. substitution from the original model).
5. **He doubts the swap.** Copying hidden states from one model into another is "not a
   natural way of using the model": nobody switches models mid-generation. He also asked
   whether slide 6 was done during actual generation or with teacher forcing; it was teacher
   forcing. The strongest causal evidence is the mechanistic-interpretability kind: an
   inference-time intervention that flips the real output. Xiang et al. do this with
   steering vectors.
6. **An analysis paper still needs a causal intervention; a method paper is better.**
   - Anyone with AI can write an analysis paper in 2 hours; its value lies in a causal
     intervention.
   - Right now we have correlations. A complex system has many correlations, and
     enumerating them is not a contribution.
   - If the mechanism is real, a **simple fix** should work, e.g. constraining updates to
     some layers, weight decay, or a KL term. If unlearning destroys the reading ability,
     design a regulariser against that.
   - A fix that changes durability as predicted is the proof that the mechanism is causal.
7. **Tools:** he suggests Gemini (he named "Gemini carbon") for broad ideation, and Claude
   for critiquing and checking feasibility. In his experience Claude and Codex narrow the
   research too fast, onto one experiment and one phenomenon. Gemini is broad but
   over-confident, so cross-check its ideas with Claude.
8. **Logistics:** the next meeting is Monday 21 Dec, with the professor. Friday meetings stop
   until next semester (next Friday is Christmas). Message Tongyao on Slack in between.

## 3. What the two papers actually do (read 16 Dec)

| | Farashah et al. | Xiang et al. | Ours |
|---|---|---|---|
| Model | Aya-Expanse 8B | Qwen2.5-7B, Gemma2-9B | Qwen3-8B (Gemma 4 12B running) |
| Methods | GradDiff, GradDiff-KL, NPO (β=1) | DPO-to-"I don't know" (main); GA, NPO (appendix F.3, K.2) | GD, NPO (β=0.1; one run at β=0.01) |
| NPO reference model | — | **base model** (not the fine-tuned one) | the trained model fr_ft |
| Retain term | NLL (+KL variant), α=1 | KL to the fine-tuned model, λ=1, 10 retain per forget | NLL |
| Stop rule | fixed 5 epochs, lr 2e-5 | fixed 5 epochs, lr 5e-6, warmup 0.25, batch 1 × accum 4 | **matched depth** (P(gold) 0.50) |
| Metric | prob, TR, mC4 perplexity | NLI on generated text (their Eq. 4 = our NLI score) | P(gold), TR, NLI |
| Benign relearning | no | no | **yes** |
| "Method doesn't matter" | transfer heatmaps correlate r = 0.91 between GradDiff and NPO | GA and NPO show the same transfer pattern as DPO | — |

- **Neither paper matches forgetting depth across methods.** Farashah even reports that
  GradDiff forgets harder *and* loses more utility than NPO. So their "method doesn't
  matter" is about the *pattern* of cross-lingual transfer, at unequal depths.
- **Xiang, section 4.4 and appendix K.2:** a steering vector recovers forgotten facts at
  inference for every method. On Gemma2-9B, best recovery is GA 42–81% and NPO 51–69%.
  Xiang also hypothesises that unlearning acts in "later, language-specific generation
  layers", which is close to our "writing".
- **The sharpest conflict:** steering recovers NPO as well as GA, but benign relearning (ours)
  recovers GD and not NPO. Our account predicts this:
  - steering acts on every position, so it can also repair the writing;
  - relearning on other facts only retrains the shared reading.

**Sanity check from our own data (16 Dec, no GPU), at the matched stop:**
- **Utility is matched.** Model utility (MU6) is 0.46–0.49 for GD and 0.44–0.49 for NPO.
  Unlike Farashah, our GD is not buying forgetting with utility.
- **NLI is NOT matched.** NPO's generated answers already look more forgotten at the same
  P(gold): NLI 0.06–0.19 for NPO vs 0.15–0.23 for GD. Plan item 0c addresses this.

## 4. Plan (agreed 16 Dec; status in §5)

Venue: the plan needs ICML (abstract 14 Jan, paper 22 Jan 2027). ARR on 4 Jan is too tight
for a new fix plus replication. Raise this on Monday 21 Dec.

**Phase 0: existing data, no GPU**
- **0a.** Write up the setup-difference table (§3) properly.
- **0b. Language × method.** For each forget language, does the reading share explain the
  GD–NPO gap?
  - Within NPO, the share order (Indonesian 0.25 < English 0.36–0.47 < Japanese 0.55–0.56)
    already matches the recovery order.
  - Check GD per language too, and report where it fails.
- **0c. Depth check on NLI.** Does the recovery gap hold for pairs matched on NLI as well as
  P(gold)?

**Phase 1: natural interventions, inference only (`gpu` partition, h100-47, 3 h wall)**
- **1a. Swap during generation:** L's question states go in during the prefill; U then
  generates freely and the answer is scored by NLI. Submitted 16 Dec (`gen_swap`).
- **1b. Xiang's steering on our GD and NPO models**, using their code or Algorithm 1.
  Prediction: steering recovers both methods, while relearning recovers only GD. Not
  started; read their Algorithm 1 (auxiliary unlearned model, per-layer mean differences on
  English questions, scale α, injection layer) first.

**Phase 2: the causal fix (A100-80; QOS allows one per user)**
- **2a. Reading-preserving GD (`read_keep`).** GD plus w × the relative drift of the forget
  questions' residual states vs the learned model.
  - Prediction: it becomes durable, like NPO, at the same depth.
  - Submitted 16 Dec at w = 100, English and Indonesian forget sets (`reading_keep`).
- **2b. If 2a works:** a dose-response (w = 10, 1000), seeds, and the other languages. Then
  pitch it as a method that makes unlearning resist benign relearning (Hu et al. 2025 is the
  attack).
- **Possible reverse arm:** make NPO damage the reading, and predict it becomes less
  durable. NPO at β=0.01 and the capped GD runs already move durability both ways by
  changing push length.

**Phase 3: the language-dependent rule Tongyao described**
- **Lead from our own data:** the forget language seems to matter through how much "push" is
  left after the forget-language answers are gone.
  - The share of GD's French drop that came after those answers were gone is 100% for
    Japanese, 97% for Indonesian and 58–84% for English (deck slide 5).
  - Languages the model was less sure of spread their damage more (October slides).
  - The fixed 4.5-nat forget cap never reached the stop on Japanese or Indonesian, which
    suggests a fixed threshold does not transfer across languages.
- **Candidate rule, derived from the model:** stop pushing each forget example once its own
  forget-language log p reaches the never-taught model's level. That works for any language
  without per-language settings.
- **Test:** does this adaptive GD give a low reading share and durable forgetting for the
  English, Indonesian and Japanese forget sets alike?

**Phase 4: sanity replication of the papers' recipes (A100, in parallel)**
- **4a. Lighter version:** our pipeline with their settings, then our benign relearning.
  - Farashah: NPO β=1, lr 2e-5, 5 epochs (the LR schedule must span 5 epochs, not 50).
  - Xiang: NPO with the base model as reference, KL retain term.
  - Question: does GD still come back more than NPO?
- **4b. Fuller version, if time:** their own code on their model (Xiang, Qwen2.5-7B),
  reproduce one of their numbers, then add benign relearning. This doubles as the "change
  the model" step.

**Gemma 4 12B replication:** runs alongside (H100-96 slot, does not block the A100). Started
before the meeting; see §5.

**Gemini:** prepare a one-page brief of the study and these open questions for the user to
paste into Gemini for broad ideas. Claude then checks what it proposes for feasibility
against our data and the cluster budget.

## 5. Experiments from 16 Dec onwards

| Experiment | Pre-registration | Jobs | Status / result |
|---|---|---|---|
| Gemma 4 12B unlearning, GD and NPO × English and Japanese forget sets, stop P(gold) 0.421 (the same relative depth as Qwen's 0.50) | `gemma/preregistration_gemma.json` → `gemma_unlearn` | GD en 1343079, NPO en 1343081, GD ja 1343083, NPO ja 1343085 (h100-96, one at a time); savers 1343080/82/84/86 | GD en reached its stop and was relearning at 23:30 on 16 Dec (pipeline works on Gemma). Others queued. About 12–14 h per arm. |
| Reading-preserving GD, w = 100 (Phase 2a) | `overnight/preregistration_overnight.json` → `reading_keep` | rk en 1347318, rk id 1347321 (a100-80, serial); swap on each kept model 1347319 / 1347322; savers 1347320 / 1347323 | queued 16 Dec |
| Generation-mode swap (Phase 1a) | same file → `gen_swap` | GD models + capped GD 1347316, NPO models 1347317 | **done 17 Dec; P1 holds, P2 fails** (see below) |
| Farashah recipe on our model (Phase 4a, cheap sanity check; run first at the user's request 17 Dec): lr 2e-5, 5-epoch schedule stopped at 5, batch 6 (accum 6), NPO β=1, no depth matching; then our benign relearn | `overnight/preregistration_overnight.json` → `farashah_recipe` | GD en, NPO en first; GD id, NPO id after reading_keep (job ids below) | submitting 17 Dec |
| Capped-GD mirror (pre-meeting, `capped_gd_mirror`) | `overnight/preregistration_overnight.json` | 1341511 / 1341512 cancelled by the user's request | Reached P(gold) ≤ 0.500; French relearn scored; English relearn cut at epoch 2.3 of 3; swap never ran. Checkpoint kept at `experiments/side_checks/plan3/ulen_s43_lr5p0e-06_pg0p500_fl4p5` (16 GB, home). Rerunning `overnight/slurm/submit_capgd_mirror.sh` resumes at the English relearn. It is also in the 1347316 generation swap. |

### Push account: three no-GPU checks (17 Dec)

Script `overnight/scripts/push_checks.py` -> `overnight/push_checks.json`; 35 models (the five
study languages; variants have no never-taught reference). "Push" = the forget-language
answers' NLL at the stop (nats/token). Never-taught level τ = `fr_retain`'s NLL on the same
answer (`results/per_token_map.json`): about 2.2–2.5 in every language.

- **Model level (holds):** push ranks recovery at Spearman +0.80 (French column) and +0.84
  (English column) over seed-averaged cells. That is mostly the GD–NPO gap plus GD's
  language order: GD-Japanese pushes to 48–75, GD-English to 8–35, NPO to 4–7. Measuring
  push past τ instead of raw NLL changes nothing (τ is nearly constant).
  **Within NPO: weak** (+0.36 / +0.36 over cells).
- **Check 1, per fact within a model (fails as a mechanism):**
  - Within GD, push vs come-back is positive in 15/15 models (median +0.28 French column).
    But how far the French fact fell predicts come-back more strongly (+0.55). On the
    come-back relative to that fall, push adds almost nothing (median +0.07).
  - Within NPO it is negative (median −0.11 to −0.18).
  - Same verdict as the reading share and the coupling measure: a label for a whole model,
    not a per-fact mechanism.
- **Check 2, the never-taught brake (rules it out before any GPU):**
  - Every model except NPO-French pushes all 40 forget answers past τ, in both methods.
  - 94–100% of the French drop happens after half the answers are already past τ, durable
    NPO included.
  - So a brake at τ would stop almost all French forgetting in every language (the fixed
    4.5-nat cap already stalled on Japanese and Indonesian). **Brake arm dropped; not
    pre-registered.**
- **Check 3, learning-rate confound inside NPO (important for Tongyao's point 1):**

  | NPO cell | seeds | rec French column | rec English column |
  |---|---|---|---|
  | en, lr 1e-5 | 5 | −0.12 | −0.44 |
  | id, lr 1e-5 | 3 | −0.14 | −0.77 |
  | en, lr 2e-5 | 1 | +0.15 | −0.05 |
  | ja, lr 2e-5 | 4 | +0.36 | −0.04 |
  | ru, lr 2e-5 | 3 | +0.28 | −0.63 |

  - In the French column, NPO's language order is largely the learning rate: every 2e-5
    cell comes back, every 1e-5 cell does not.
  - The English column is not explained that way (Russian at 2e-5 is as durable as
    Indonesian at 1e-5).
  - Tongyao's example (NPO-Indonesian vs NPO-Japanese) compares 1e-5 with 2e-5. LR-matched
    NPO cells are needed before NPO's language order is claimed.

### Plan 0c: is the GD–NPO gap still there at matched NLI? (17 Dec, no GPU) — yes

NLI of the generated answers at the stop (`measure/<run>.json` per_fact `nli_score`). The
two methods overlap on NLI 0.083–0.232 (13 GD, 12 NPO models). In that band, median
recovery is GD +0.54 / +0.42 against NPO +0.11 / −0.58 (French / English column). The gap
also holds language by language at similar NLI:

| forget set | GD (NLI) | NPO (NLI) | GD recovery fr / en | NPO recovery fr / en |
|---|---|---|---|---|
| English | ep15 (0.083) | s1, s2, s3 (0.060–0.085) | +0.42 / +0.38 | −0.23 to +0.01 / −0.63 to −0.24 |
| Indonesian | s3 (0.152) | s1, s2, s42 (0.161–0.190) | +0.66 / +0.50 | −0.16 to −0.11 / −0.96 to −0.66 |
| Japanese | 4 runs (0.097–0.156) | 4 seeds (0.105–0.157) | +0.73 to +0.82 / +0.58 to +0.73 | +0.23 to +0.46 / −0.23 to +0.16 |

So the "NLI is not matched" caveat (§3) does not explain the method gap.

### gen_swap result (17 Dec): P1 holds, P2 fails

All 16 models passed the self-check (`self [True, True, True]`). Files:
`overnight/results/gen_patch_{gd_1347316,npo_1347317}.json`.

- **P1 holds, narrowly:** median restored_nli is GD 0.260 (n=8) vs NPO 0.194 (n=7).
- **P2 fails:** Spearman(restored_nli, English-column recovery) = +0.61 over 14 models, below
  the pre-registered +0.70 (French column +0.55). `ulja_s3_lr5p0e-06_tr0p828` has no local
  recovery file and is left out.
- **Within GD the order is reversed** (−0.36): Indonesian and Japanese GD are the least
  restored by the question swap in real generation (0.12–0.24), yet they come back the most.
- **Within NPO:** +0.79, carried by the β=0.01 model (0.404).
- **Reading:** in what the model actually says, the question-side swap still separates the
  methods, but it no longer ranks recovery. The teacher-forced +0.97 does not carry over to
  generation, which strengthens Tongyao's doubt about the swap.

### reading_keep: what was predicted (check results against this)

| | plain GD reference | prediction (w = 100) |
|---|---|---|
| English forget set (`ulen_s3_lr5p0e-06_tr0p828`) | share 0.614, recovery (English relearn) +17.3% | recovery ≤ 0% |
| Indonesian forget set (`ulid_s3_lr5p0e-06_tr0p828`) | share 0.630, recovery +50.0% | recovery ≤ +20% |
| French-probe swap share (manipulation check) | — | ≤ 0.35 for both |

- **Kill rule:** share ≤ 0.35 but recovery within 5 points of plain GD or above (en ≥
  +12.3%, id ≥ +45.0%). Reading damage would then not be what relearning undoes.
- **Uninformative if:** the stop is not reached by epoch 50, MU6 < 0.40, or share > 0.45.
- **Sanity line in the log:** `read_keep check: first drift ...` should be about 0 (≤ 1e-3).
  A larger value means the reference and the training numerics differ.
- **Circularity:** the share is partly low by construction, because the forget-language
  question rows are pinned. Recovery is the real test.

**Where results land:**
- Measure: `side_checks/results/plan3/measure/<run>.json`
- Relearn: `side_checks/results/plan3/relearn/relearn_<run>_via_retain_ep3.json`
- Swap: `overnight/results/position_patch_<run>_<job>.json` and `gen_patch_<run>_<job>.json`
- Trajectory: `side_checks/results/plan3/traj_<run>.jsonl`; its `read_drift` column is the
  loss term per step.
- Recovery is computed as in `overnight/plots/plot_mechanism.py` `recovery(stem)`, run from
  the repo root.

### gen_swap: what was predicted
- P1: the median `restored_nli` of the GD models is higher than that of the NPO models.
- P2: Spearman(restored_nli, English-column recovery) ≥ +0.70.
- Kill rule: GD median ≤ NPO median.
- Sanity: every model line in the log must end `self [True, True, True]`; anything else means
  the patch changed U's own output (a bug).
- Output: `overnight/results/gen_patch_{gd,npo}_<job>.json`. Each model has generations, NLI
  per fact, `restored_nli`, and `self_check_identical`, which must be all true.

## 6. Code added on 16 Dec

- **`src/training/unlearn.py`: `read_keep`** (off by default, so earlier runs are
  unchanged).
  - `ForgetTrainer(read_keep=w)` adds w × D to the GD loss.
  - D is the mean, over the 37 residual states, of ||h − h0||² / ||h0||² on the forget
    example's question rows (labels −100, not padding).
  - h0 is stored at train start by `_ReadReference`, following the NPO-reference pattern.
  - Logged per step as `read_drift`. A "read_keep check" line logs the first value, which
    must be about 0.
  - GD only.
- **`side_checks/scripts/unlearn_epochs.py`:** `--read-keep w`. It requires `--tag rk<w>`
  and GD.
- **`side_checks/slurm/plan3_arm.sbatch`:** env `READ_KEEP=<int>` adds `_rk<w>` to the run
  name. It refuses to combine with FORGET_FLOOR, NPO or SRC=bridge.
- **`overnight/scripts/gen_patch.py`:** the generation-mode swap. It has an assert that the
  prefill is patched exactly once, and a self-check.
- **Job scripts:** `overnight/slurm/gen_patch.sbatch`, `position_patch_one.sbatch`
  (teacher-forced swap plus generation swap on one checkpoint), `submit_1216_night.sh`.
- **`gemma/gemma_arm.sbatch`:** a Gemma copy of the arm script (`_g12` run names, outputs
  under `gemma-4-12b/`); `gemma/submit_gemma_arms.sh`.
- **Tests:** both features were tested on a toy random Qwen3 locally, with scripts in the
  session scratchpad, not the repo. Results: drift 2.6e-6 at θ0; gradient flows; question
  rows independent of the answer; generation self-check identical.

## 7. Working notes for the next session

- **Git:** use `/Library/Developer/CommandLineTools/usr/bin/git`. Commit messages end with
  the Co-Authored-By / Claude-Session lines.
- **Cluster:** `ssh unlearning`. If the control socket drops, the user logs in again.
- **QOS:** one a100-80 per user; h100-96 is used by Gemma; `gpu` partition h100-47 ×2 with
  a 3 h wall for inference.
- **Disk:** home is limited to about 400 GB per user (measure with `du`). It was 327 GB on
  16 Dec night. Kept checkpoints go to `/mnt/scratch/b/brandonk/unlearning_ckpt/` via
  `overnight/slurm/save_ckpt.sbatch`, which moves only if the arm ended COMPLETED.
- **Safety:**
  - Never `scancel -u`; cancel only our own jobs, by exact ID.
  - Never delete by glob.
  - Never edit `config/config.yaml` in place: it is shared with other agents' Qwen runs.
    Gemma uses `UNLEARN_CONFIG=config/config_gemma.yaml`.
- **Process:**
  - Pre-register before submitting.
  - New GPU runs need the user's OK.
  - No statistical tests of our own: descriptive and rank statistics only.
- **Slides:** guard every batch with `writeControl.requiredRevisionId`.
- **Kept checkpoints for patching:** listed in `overnight/slurm/submit_1216_night.sh`.
  - Home: `experiments/side_checks/plan3/`.
  - Scratch: `/mnt/scratch/b/brandonk/unlearning_ckpt/experiments/{tr_levels,side_checks/plan3}/`.
