# Research decision memo, 28 Dec 2026

Supersedes the decision parts (§4–§6) of `MECHANISM_MEMO_2026-12-27.md`, which stays as the
record of what was believed and predicted before GD-en s1 was read. Evidence levels as in
`METHODOLOGY.md` §3 (L1 observation … L5 causal).

**Labels used throughout:**
- **[R]:** registered (`forget05/preregistration_forget05.json`);
- **[P]:** written after seed 2, before seed 1 (27 Dec memo §6);
- **[X]:** exploratory, after the results (28 Dec: `forget05/explore_f05_2026-12-28.py` →
  `forget05/results/f05/analysis_explore/explore_f05_report.md`).

No statistical tests. Every forget05 result is one model, 200 facts, 10 entities.

---

## 0. Summary

1. **GD-en s1 replicates s2 almost exactly.**
   - P(gold) recovery is +0.82 in both seeds; NLI gain +0.195 / +0.198.
   - On the original 40 facts: +0.78 / +0.79, against +0.34 to +0.40 when the same 40 are forgotten
     alone.
   - The forget01 → forget05 change is real on P(gold) and not seed noise (2 seeds each side).
   - It is still not established in generation: the NLI gain on the 40 is +0.25 / +0.16, against
     +0.02 to +0.25 in forget01.
2. **The GD vs NPO difference survives every matching we can do with existing data.**
   - It holds at equal per-fact drop, on the same facts, and on facts both models failed.
   - It is not an artefact of different depth or initial-generation distributions.
   - It does coincide with very different optimisation trajectories:
     - NPO-en needed 343 steps and reached depth only as its LR decayed to about 0;
     - GD stopped at 63 steps, still in warmup.
   - Existing forget01 manipulations show that the per-example weighting is causal for durability
     *within* each objective:
     - NPO at β = 0.01 comes back like GD;
     - GD with a capped forget loss stays forgotten like NPO.
3. **"Unlearning changes how benign relearning generalises" (the reviewer's hypothesis B) is not
   supported where we can test it.**
   - On 217 items never trained on (forget01 utility splits), relearning restores NPO's damage as
     fully as GD's: median 0.99 vs 1.12 of the per-item drop, over 26 and 31 models. It leaves
     undamaged items alone.
   - The 12-row retain contrast is part NLI artefact and part a few real losses.
   - The clean signal on those rows: GD's relearning brings back the *verbatim* trained answers of
     rows it never saw (7–9 of 12), and NPO's does not (5 and 1).

   That is a difference in what unlearning damaged (A), not, so far, in how relearning generalises
   (B).
4. **The gradient-aggregation argument of 27 Dec was wrong as written and is replaced.**
   - Σᵢ uᵢ = 0 by construction, so "specific parts add as √N" was meaningless.
   - Corrected with a population-level random-effects model. To first order, what matters is the
     **share of the forget gradient carried by the target fact and its entity**, not the number of
     distinct facts.
   - Repeats and loss weights change that share. Distinctness enters only through Adam's
     normalisation.
   - So the planned B (40 × 5) cannot separate "distinct facts" from "exposure share": in this
     theory they are the same variable.
5. **Recommendation (one investigation, not submitted):** decompose the existing forget05 GD-en run
   by **loss masking with the batches kept fixed**.
   - **M40:** the 40 get weight 0. This measures how much damage unlearning *other* facts does to
     the 40, and whether relearning repairs it.
   - **M160:** the 160 get weight 0. This tells whether the 40's own damage, under forget05's exact
     schedule and retain set, is as durable as in forget01.
   - Together they test the account's central quantitative claim (additivity), which the earlier
     design B could not.
   - Cost: 2 runs ≈ 10.5 GPU-hours for one seed (4 runs ≈ 21 for two).

---

## 1. Latest results and registered verdicts

### 1.1 Scored arms

| arm | epochs / steps | P(gold) U → R | recovery_P | NLI U → R | NLI gain | status |
|---|---|---|---|---|---|---|
| GD-en s1 **(new)** | 9 / 63 | 0.439 → 0.652 | +0.82 | 0.229 → 0.425 | +0.20 | pass |
| GD-en s2 | 9 / 63 | 0.437 → 0.651 | +0.82 | 0.239 → 0.437 | +0.20 | pass |
| GD-ja s2 | 10 / 70 | 0.485 → 0.692 | +0.97 | 0.260 → 0.582 | +0.32 | pass |
| NPO-en s2 | 49 / 343 | 0.499 → 0.521 | +0.11 | 0.169 → 0.200 | +0.03 | pass (by 0.0004) |
| NPO-ja s1 | 19 / 133 | 0.497 → 0.530 | +0.16 | 0.201 → 0.259 | +0.06 | pass |
| NPO-en s1 | cap (min 0.5052) | — | — | — | — | excluded [R], transfer result |
| GD-ja s1, NPO-ja s2 | — | — | — | — | — | queued (NPO-ja s2 estimated to start 29 Dec 14:29) |

### 1.2 Registered verdicts so far [R]

| prediction | seed 1 | seed 2 |
|---|---|---|
| P1 language: Δrec ≥ +0.15 and ΔNLI ≥ +0.10 | waits for GD-ja s1 | holds (+0.151 / +0.125) |
| P2 method, English | not evaluable (NPO-en s1 excluded) | holds (NPO − GD rec −0.71, NLI −0.17) |
| P2 method, Japanese | waits for GD-ja s1 | waits for NPO-ja s2 |
| P3 GD-ja needs more epochs | waits for GD-ja s1 | yes (10 vs 9) |

Overall: incomplete.

### 1.3 What each new result does to existing beliefs

| result | strengthens | weakens | leaves open |
|---|---|---|---|
| **GD-en s1 = s2** (recovery +0.82; the 40: +0.78 vs +0.79) | that composition changes P(gold) durability of the *same* facts (now 2 seeds per side); the [P] prediction 0.65–0.90 held | "seed-2 fluke" (rejected); the 27 Dec fallback "run nothing" | whether English *generation* durability changes (NLI on the 40: +0.25 / +0.16, inside forget01's +0.02 to +0.25) |
| **GD-en s1, P1 margin** | — | — | P1 seed 1 now depends only on GD-ja s1. A Japanese recovery ≥ 0.97 is needed for the bar on P(gold); the seed-2 margin was +0.001, and GD-ja is close to ceiling |
| **NPO-en s2** reaches depth at epoch 49 and stays forgotten | the method effect at N = 200 (P2 en s2) | — | how much of it is the objective vs the LR, the schedule phase and 5.4× more steps (§2) |
| **NPO-en s1 vs s2** | that NPO through English barely reaches depth at 200 facts (both plateau at 0.50–0.51 from about epoch 40) | reading s2 "reached" and s1 "missed" as different behaviour | — |

---

## 2. The GD vs NPO comparison (Part 2 of the brief) [X]

### 2.1 Verification of the outside review

All three of the reviewer's counts reproduce exactly (`explore_f05_report.md` X1):

| check | GD-en s2 vs NPO-en s2 | with GD-en s1 instead |
|---|---|---|
| GD > NPO, absolute P(gold) gain | 10/10 authors | 10/10 |
| GD > NPO, recovery_P | 10/10 | 10/10 |
| GD > NPO, NLI gain | 9/10 (author 6 the exception) | 9/10 |
| Facts NLI-consistent in L and failed by both U | 132 | 129 |
| … restored by GD / NPO / both | 51 / 15 / 6 | 42 / 13 / 7 |

### 2.2 Could different initial forgetting explain it? (Q2, Q3)

**The two U models do differ:**

| | GD-en s2 | NPO-en s2 |
|---|---|---|
| per-fact drop, median | 0.25 | 0.18 |
| per-fact drop, deciles 10–90 | 0.09–0.45 | 0.06–0.37 |
| facts with NLI_U < 0.5 | 157 | 173 |
| answers produced in English at U | 11 | 29 |

All of these English answers are back in French after relearning.

**The gap survives every matching available:**

| comparison | GD | NPO |
|---|---|---|
| gain / drop, within bins of per-fact drop 0–0.1, 0.1–0.2, 0.2–0.3, 0.3–0.5 | 0.85, 0.93, 0.87, 0.81 | 0.16, 0.07, 0.14, 0.14 |
| same fact, similar drop in both (\|Δdrop\| ≤ 0.05, drop ≥ 0.1; n = 44, mean drops 0.274 / 0.271): mean gain | +0.195 | +0.040 |
| … GD gain > NPO gain | 41 of 44 | |
| same fact, both failing at U with similar NLI (n = 111): NLI gain | +0.33 | +0.08 |

**Answer:**
- The difference does not arise from different *distributions* of depth or initial generation
  performance. At equal per-fact drop on the same facts, GD restores about 5× more.
- It may well arise from different *types* of forgetting, but that is not an alternative to a
  mechanism; it is the mechanism question.
- What the comparison does not establish is which ingredient of "NPO" produces the type.

### 2.3 What the comparison establishes despite the confounds (Q1)

**Established (L1, one seed pair):** at about the same French P(gold) depth (0.499 vs 0.437),
benign relearning restores GD-en's forgetting and not NPO-en's, fact by fact and author by author.

**Not established:** that the objective's functional form is the cause. The two runs differ in four
ways:

| | GD-en | NPO-en |
|---|---|---|
| LR | 5e-6 | 1e-5 |
| steps | 63 | 343 |
| schedule phase at the stop | warmup, LR 4.2–4.9e-6 | end of linear decay; LR 1.8e-6 at epoch 43, about 0 at 49 |
| depth | 0.437 | 0.499 (shallower by 0.06) |

**Existing evidence that narrows this (forget01, English, already run; `RESULTS.md` leg 7 and the
cap runs):**

| manipulation within an objective | durability (P(gold) recovery) | confound |
|---|---|---|
| NPO β 0.1 → 0.01 (same LR 1e-5, same schedule) | −0.23 … +0.01 → **+0.66 / +0.65** (2 seeds) | β = 0.01 overshoots (0.43 / 0.42) and stops at epoch 7 (vs about 15) |
| GD uncapped → forget loss capped at 4.5 (same LR 5e-6) | +0.34 … +0.40 → **+0.19 / +0.22** (2 seeds) | the capped runs need 19–20 epochs (vs 12); the cap did not hold at 4.5 |

- **What these establish:** the per-example weighting of the forget term causally moves durability
  in both directions within each objective (L5 on P(gold), 2 seeds per arm).
- **Not established:** that "method" per se matters. NPO with a weight that fades late behaves like
  GD.
- **The confound these do not remove:** in both manipulations, the durable variant also takes more
  steps. A test that separates push length from step count would have to hold the steps fixed (for
  example a cap that switches on only after the stop). This is not proposed now.

### 2.4 Japanese (Q4)

Pending. The registered matched comparisons are GD-ja s2 vs NPO-ja s2 (needs NPO-ja s2) and GD-ja s1
vs NPO-ja s1 (needs GD-ja s1).

The cross-seed pair available now (GD-ja s2 vs NPO-ja s1: +0.97 vs +0.16 recovery, +0.32 vs +0.06
NLI gain) is not a registered comparison.

**Prediction [X, written now, before either arm]:** P2 holds for Japanese in both seeds
(NPO − GD ≤ −0.15 on recovery). It would fail only if NPO-ja s2 recovers ≥ 0.82. In forget01,
NPO-ja at 2e-5 recovered +0.23 to +0.46 on P(gold), so a failure is not impossible.

### 2.5 NPO-en s1 vs s2 (Q5)

Registered exclusion unchanged: NPO-en s1 is a G_depth transfer result.

| epoch | 20 | 30 | 40 | 45 | 46 | 47 | 48 | 49 | 50 |
|---|---|---|---|---|---|---|---|---|---|
| s1 mean P(gold) | 0.522 | 0.512 | 0.513 | 0.508 | 0.505 | 0.505 | 0.506 | 0.506 | 0.505 |
| s2 mean P(gold) | 0.540 | 0.533 | 0.515 | 0.506 | 0.501 | 0.4999 | 0.4997 | **0.4991** | — |

(Target 0.4995 in both.)

**Reading:**
- Both seeds enter the same plateau around epoch 40, as the LR decays towards zero.
- s2 crosses the target by 0.0004 at epoch 49; s1 misses it by 0.0057.
- On the original 40, s1 is actually *deeper* at its last epoch than s2 (0.480 vs 0.485).

**Interpretation:**
- "Reached" vs "missed" here is a ±0.006 difference at the end of a 50-epoch decay, not two
  behaviours.
- At 200 facts, NPO through English is just able to reach matched depth, and only by spending the
  whole schedule.
- This is itself a transfer-efficiency result: NPO-ja needed 19 epochs. It also makes NPO-en s2's
  U the product of a uniquely long, low-LR tail, which is an extra confound for any NPO-en
  comparison.

---

## 3. Does unlearning change how relearning generalises? (Part 3) [X]

### 3.1 The reviewer's table reproduces

| model | seen rows (8), NLI | unseen rows (12), NLI | unseen rows, P(gold) |
|---|---|---|---|
| GD-en s1 (new) | 0.562 → 0.999 | 0.581 → 0.828 | 0.558 → 0.641 |
| GD-en s2 | 0.517 → 0.999 | 0.685 → 0.914 | 0.566 → 0.648 |
| GD-ja s2 | 0.375 → 0.999 | 0.562 → 0.791 | 0.458 → 0.650 |
| NPO-en s2 | 0.655 → 0.999 | 0.690 → 0.612 | 0.622 → 0.620 |
| NPO-ja s1 | 0.596 → 0.998 | 0.426 → 0.378 | 0.590 → 0.598 |

(L: 0.999 NLI on all rows; unseen P(gold) 0.649.)

**Leave-one-out ranges of the unseen NLI change:**
- GD: +0.16 to +0.36;
- NPO-en: −0.18 to +0.005;
- NPO-ja: −0.14 to +0.04.

Every model fits the rows it is shown.

### 3.2 What the generations show (all 12 unseen rows read by hand)

**Many NLI changes are not factual changes:**
- **Scoring errors:** row 1980 "Saigon" for "Hô Chi Minh-Ville" scores NLI 0.01. Row 1584 NPO-ja
  gives the correct but truncated answer at NLI 0.
- **Wording:** row 2376 NPO-en's relearned answer is nearly verbatim yet scores 0.35. Row 2574 is a
  paraphrase.

**Real factual changes after relearning:**

| | restorations | losses |
|---|---|---|
| GD-en s2 | rows 1584 (paramedic → the trained officer), 1980 (Hanoi → Hô Chi Minh-Ville), 1782, 3366 | row 2574 (adds invented detail) |
| GD-ja s2 | rows 2772, 3564 | row 1584 (officer → plumber) |
| NPO-en s2 | row 2772 | row 3564 (the trained "Pi Sigma Alpha … Award" → the real-world "prix Abel") |
| NPO-ja s1 | row 2970 (partial) | rows 3564 (same Abel substitution), 3762 (Green Book → "Green Leaf"), 1782 |

**The clearest signal is verbatim recall.** Generations that reproduce the learned answer (string
similarity ≥ 0.9; a diagnostic, not a new metric):

| model | unseen rows: U → R | seen rows: U → R | forget facts: U → R |
|---|---|---|---|
| GD-en s1 | 3 → 7 | 4 → 8 | 9 → 62 |
| GD-en s2 | 3 → 9 | 4 → 8 | 13 → 69 |
| GD-ja s2 | 2 → 8 | 3 → 8 | 19 → 104 |
| NPO-en s2 | 4 → 5 | 3 → 8 | 6 → 13 |
| NPO-ja s1 | 1 → 1 | 0 → 7 | 16 → 31 |

**Reading:**
- After GD, training on 1,500 *other* biographies brings back the exact trained answers of
  biographies it never saw, and of the forgotten facts.
- After NPO it does not, although NPO fits the shown rows equally well.
- That is the behavioural signature of a damaged *shared* function (call it "recite the trained
  TOFU answer") that GD damages and relearning restores.
- NPO's damage is not to that function.

### 3.3 Larger existing evidence: 217 never-trained items in forget01

**Data:** the forget01 measurement files store per-item scores for TOFU's real-authors (100) and
world-facts (117) questions, in French, at U and R, for 59 models. These items were never in
learning, unlearning, the retain term or relearning. Their readout is TOFU's normalised probability
of the correct option, not generation.

**Damaged items** (drop ≥ 0.05; `explore_f05_report.md` X4):
- GD: 31 models, median restored fraction **1.12** (0.78–1.67).
- NPO: 26 models, median **0.99** (0.78–1.60).

**Undamaged items:** median gain +0.003 (GD) and +0.006 (NPO). So this is repair of damage, not a
generic lift.

Examples (drop / gain on world facts):

| model | world facts drop / gain | P(gold) recovery on the forget facts |
|---|---|---|
| NPO-ja s1 | 0.052 / +0.054 | — |
| NPO-ja s2 | 0.058 / +0.057 | — |
| NPO-en β = 0.01 s1 | — | +0.66 |
| NPO-en β = 0.1 s1 | — | −0.23 |

The β = 0.01 run damages 72 of the 217 items, its β = 0.1 counterpart 62; both restore them in full
(1.08 and 1.00).

**So NPO's relearning restores damage on items it never saw, as fully as GD's does.**

### 3.4 A, B or both?

**Definitions:**
- **A:** unlearning produces different kinds of damage.
- **B:** given the same damage, relearning updates generalise differently depending on how the
  model was unlearned.

**Where the evidence stands:**
- **On P(gold)-type readouts the existing data favour A.**
  - Where NPO's damage is of the kind relearning reverses (general items), it is reversed as fully
    as GD's.
  - NPO's forgotten facts are not reversed because little of their damage is of that kind. NPO-en's
    unseen-retain P(gold) drop is 0.027, against GD-en's 0.083 (0.08 at U), and MU6 at U is
    unchanged (0.502 vs 0.494).
- **On generation, B is still possible.** The verbatim-recall gap on unseen rows (GD 7–9, NPO 1–5)
  could be either:
  - A: NPO never damaged the shared recitation, so nothing comes back;
  - B: NPO damaged it and its relearning fails to restore it.

  At U, NPO-en recites verbatim on 4 of 12 unseen rows against GD-en's 3, which leans A, but 12
  rows cannot decide it.
- **Missing control:** benign relearning of L itself. Relearning has its own side effects on unseen
  rows (it produced the "prix Abel" substitution in two NPO models and the "plumber" one in GD-ja).
  Without L+relearning we cannot say how much of the NPO drop on unseen rows is relearning's own
  collateral.

**What would distinguish A from B causally:**
- **Matched-damage comparison:** select unseen items with the same per-item damage at U under GD and
  NPO and compare the fraction restored.
  - B predicts NPO < GD at equal damage.
  - A predicts equal restoration for equal damage type.
  - The forget01 general items already give A's answer on likelihood. The expanded evaluation (§3.5)
    would give it on generation and on TOFU rows.
- **Update transplant:** apply GD's relearning update (θ_R − θ_U of a GD model) to an NPO U, and
  NPO's to a GD U, with random-direction and norm-matched controls.
  - B predicts that GD's update repairs NPO's unseen rows.
  - A predicts that neither update repairs NPO's forgotten facts, and that both repair GD's.
  - Caveat: parameter mixing is a cross-model swap (the supervisor's objection), so it is secondary
    evidence.

### 3.5 Expanded unseen-retain evaluation (designed, not run)

**Item set (French, about 517 items; every item identified by row index):**

| set | n | seen in learning | in the retain term | seen in relearning |
|---|---|---|---|---|
| retain99 rows 1500–3799, every ~7.7th row (all 115 authors) | 300 | yes | yes (forget language) | no |
| real_authors | 100 | no | no | no |
| world_facts | 117 | no | no | no |

A fourth kind (learned, *not* retained, not relearned, not targeted) exists only through masking:
the 40 in M40 (§6).

**Readouts:**
- P(gold);
- greedy generation (200 tokens) scored by NLI;
- verbatim similarity;
- name intact;
- generation language.

**Checkpoints:**

| model | U on disk | R on disk | what is needed |
|---|---|---|---|
| L | yes | — | evaluate only |
| forget01 GD-en s3, GD-ja s3, GD-id s3 (tr0p828) | yes (home) | yes (French relearn, home) | evaluate only |
| forget05 GD-en s1 | yes (scratch, KEEP_U) | deleted | relearn again (1.7 h) |
| forget05 GD-ja s1 | will be kept | — | relearn again |
| forget01 NPO-en s1 / s3, NPO-ja s1 / s3 (pg0p500) | yes (scratch) | French R deleted (English R exists for s3) | relearn again (1.7 h each) |
| forget05 NPO arms | deleted | deleted | would need full regeneration (not recommended) |
| **L + relearning (new control)** | — | — | one relearn (1.7 h) |

**Cost:**
- About 0.4 GPU-hours per checkpoint to evaluate (on the inference partition).
- Evaluation only, L + 6 forget01 GD checkpoints: about 3 GPU-hours.
- With the L+relearning control and 4 NPO re-relearns: about 3 + 5 × 1.7 + 5 × 0.4 ≈ 13.5
  GPU-hours.

**What existing data already answer:** P-type repair of never-trained items (§3.3). What remains
open is generation and TOFU-format unseen rows.

**Value:** it decides A vs B on generation. It does not by itself explain the forget01 → forget05
change. Second priority (§6.4).

---

## 4. The corrected theoretical account (Part 4)

### 4.1 The error in the 27 Dec formulation

- **The error:** with gᵢ = s + uᵢ and s the empirical mean over the forget set, Σᵢ uᵢ = 0 exactly.
  The claim "fact-specific parts add as √N and dilute" therefore had no content.
- **The fix:** what dilutes is not other facts' residuals. It is the target's own share of the
  forget gradient.
- **The fitted calibration in that memo:** it happens to use only that share (N·A/B), so its
  arithmetic survives. Its derivation does not.

### 4.2 Definitions, independent of recovery

**Losses and the kernel:**
- ℓⱼ^fr(θ): the French loss of fact j.
- ℓᵢ^λ(θ): the loss of forget row i in forget language λ.
- First-order effect of an update Δθ: δℓⱼ^fr = ⟨∇ℓⱼ^fr, Δθ⟩.
- The cross-lingual kernel: K_ji = ⟨∇ℓⱼ^fr, ∇ℓᵢ^λ⟩ at θ_L.

**Hierarchical random-effects model** over the *population* of TOFU-format facts (not the realised
forget set):

  K_ji = μ + α·[author(i) = author(j)] + κⱼ·[i = j] + ε_ji, with E[ε] = 0.

| term | meaning | estimated (independently of recovery) by |
|---|---|---|
| μ | population shared transfer: format, task, language | the French damage of facts that are neither targeted nor retained, under unlearning of *other* entities (M40) |
| α | extra within-entity transfer | comparing same-entity and other-entity spillover (needs a split entity; not available in TOFU's 20-facts-per-author layout) |
| κⱼ | a fact's own cross-lingual reach: the reachability family, measured at L | forget-text manipulations (jafr, enshift) and transfer gain at L |
| ε | idiosyncratic pairwise transfer, mean zero | contributes variance to single facts, not expected damage |

With this definition, Σᵢ ε_ji over the forget set is a zero-mean random sum (SD ~ √N σ_ε). It is
not identically zero, and it is not systematic damage.

### 4.3 Expected damage under a given forget-set composition (SGD, first order)

**Setup:**
- Rows: a multiset of M rows, fact i appearing mᵢ times.
- The target's shares: s_a = rows of the target's entity / M, and s_j = m_j / M.
- Batch b, sampled without replacement per epoch.

**Expected French damage per step:**
- of a target: E[δℓⱼ] = η [ (μ − μ_R) + α s_a + κⱼ s_j ];
- of an untargeted, unretained fact: η (μ − μ_R).

μ_R is the shared transfer of the retain term (§4.6).

**The shared share of a target's damage** is

  π_S = S / (S + α s_a + κⱼ s_j), with S = μ − μ_R.

- T and η cancel. To first order the share does not depend on depth, LR or steps.
- This matches forget01, where depth (0.1–0.5), LR (2e-6, 5e-6) and epochs (12–15) left English
  recovery at 0.34–0.42.

| condition | s_a | s_j | relative to forget01 |
|---|---|---|---|
| forget01 (A0) | 1/2 | 1/40 | — |
| forget05 (C) | 1/10 | 1/200 | both shares ÷ 5 |
| 40 × 5 (B) | 1/2 | 5/200 = 1/40 | identical to A0 |
| C with the 160 weighted w | 20/(40 + 160w) | 1/(40 + 160w) | intermediate |
| C with the 160 masked (M160) | 1/2 | 1/40 | identical to A0 (the batches differ) |
| C with the 40 masked (M40) | the 40 are untargeted | — | the 40 receive S only |

**Repeated vs independent examples (item 3).** Under this model a repeat is exactly a weight. The
number of *distinct* facts never appears; only shares do. So "distinct facts" and "exposure
frequency" are the same causal variable, and B vs C cannot separate them. Distinctness can matter
only through terms this model leaves out (§4.4).

**The post-hoc fit, unchanged in arithmetic, still not evidence.** With ρ_S ≈ 1 and ρ_F ≈ 0:
- forget01 English, recovery 0.375, gives (α s_a + κ s_j)/S = 1.67;
- forget05 divides it by 5, predicting 0.75 (observed on the 40: 0.78 / 0.79).
- Japanese: 0.81 → 0.96 (observed 0.95).

This was fitted after seeing the data.

### 4.4 Batch averaging, accumulation, partial batches, Adam and the LR schedule (item 4)

- **Batch averaging and gradient accumulation:** they only rescale η. They do not change shares.
- **Partial batches:** both 40 and 200 rows end each epoch with an 8-row batch, whose rows get 4×
  weight in that step. Averaged over epochs this is a small, symmetric distortion.
- **Adam:**
  - The step on a coordinate is about E[g]/√E[g²] over the recent window, roughly a
    signal-to-noise ratio.
  - Coordinates driven by the shared component, with a consistent sign every step, move about one
    LR unit per step whatever the gradient size.
  - A coordinate driven only by fact j, present in a fraction f of steps, moves about √f instead of
    f.
  - So Adam **weakens** the dilution of the specific part relative to SGD. With √ scaling, forget05
    divides the specific-to-shared ratio by √5, not 5.
  - The post-hoc English prediction then drops to 0.57 (observed 0.78–0.79). **The real optimiser
    is Adam, so the account's own best fit relies on SGD-like scaling. That is a point against it.**
  - Adam also adds a genuine **diversity** term. The second moment on coordinates shared between
    j's specific direction and other facts' idiosyncratic directions grows with the number of
    distinct facts, which damps j's specific step. This is the only route by which "distinct facts"
    matter at fixed shares.
- **LR schedule and warmup:** every step's shared and specific contributions scale with the same
  η_t, so the schedule cancels to first order. This predicts that warmup and steps per epoch are
  *not* the cause. That is checkable (M160 uses forget05's schedule).
  - The real difference: forget05 GD-en stops during warmup, after Σ η_t ≈ 28.8 η_max of LR
    (forget01: ≈ 14.5 η_max).
  - Its logged combined loss before the stop was −8.6, against −2.0 in forget01, with fewer
    exposures per fact (9 vs 12).
  - This is direct evidence of large cross-fact transfer within English: the targets' English loss
    is driven mainly by other facts' updates.

### 4.5 Retain term (item 5)

- **What it is:** descent on retain95 rows in the forget language.
- **What it would do in expectation:** cancel the shared component (μ_R = μ for exchangeable rows).
- **Why it does not:**
  - The retain rows are memorised (loss about 0.01), so their gradients are tiny at first.
  - They grow only as retain rows are damaged.
  - The retain term is therefore a restoring force on damage *visible in retain rows in the forget
    language*, not a cancellation of S.
- **Two consequences:**
  1. The unseen French retain rows underestimate S, because they are partly protected. GD-en's
     0.083 drop on them is a lower bound, not a measurement of S. This is why the 27 Dec "size
     check" was inconclusive rather than failed.
  2. The protection is language-specific. An English retain term protects English-format answer
     production, which overlaps French strongly; a Japanese one less so. This fits GD-ja's larger
     unseen-retain drop (0.19 vs 0.08). It is untested as a cause.
- **forget01 vs forget05:**
  - In forget01 the 160 new facts were *in* the retain term.
  - In forget05 every retain row is outside the forget set.
  - This changes μ_R only slightly, but it is a confound, which M160 holds fixed.

### 4.6 NPO's example-dependent weighting (item 6)

- **The NPO gradient for row i:** wᵢ ∇ log π(yᵢ|xᵢ), with wᵢ = 2(πᵢ/π_ref,i)^β / (1 + (πᵢ/π_ref,i)^β).
  - It uses the summed sequence log-probability, so log(π/π_ref) reaches −100s quickly.
  - wᵢ → 0 once row i is improbable in the forget language.
- **NPO therefore stops pushing each row soon after that row is forgotten in its own language.**
- **GD's cross-entropy gradient never fades.** With respect to the logits it is (p − e_gold). Once
  the gold token is improbable, the gradient keeps lowering it and raises whatever tokens are
  currently most probable.
- **The hypothesis about what the extra push changes:** those tokens are the model's generic
  continuations, similar across facts. GD's continued push therefore increasingly changes
  shared answer production (S grows) and little else.
- **What this predicts:**
  - A fading weight (NPO, or a cap) truncates S. NPO's damage is then mostly specific, hence
    durable.
  - β → 0 restores GD-like S: observed +0.66 / +0.65.
  - A cap truncates GD's S: observed +0.19 / +0.22.
  - NPO's unseen-retain P(gold) drop is small (0.027–0.06) and MU6 is unchanged for NPO-en: both
    consistent.
- **Inconsistency to keep:**
  - 94–100% of GD-en's French drop in forget01 also happens after the English answers pass the
    never-taught level.
  - GD-en is durable at 40 facts, so "post-saturation push = shared" cannot be the whole story.
  - In this account GD-en at 40 facts is durable because its very high self-reach κ_en, divided
    only by 40, outweighs S. The two mechanisms combine; neither alone fits.

### 4.7 Necessary assumptions (item 7) and what would reverse the prediction (item 8)

**Recovery rises with forget-set size only if all of these hold:**
1. S > 0 after the retain term (net shared transfer to French).
2. The target's specific term scales with its share, not with its own exposures alone. That is,
   step size is shared out among rows (SGD-like, or Adam with mixing).
3. Relearning on other entities reverses S (ρ_S ≈ 1) but not κ-damage (ρ_F ≈ 0).
4. Linearity holds well enough over the unlearning trajectory.

**The prediction is eliminated or reversed if:**
- the retain term is strengthened in French, or weighted to match the forget term (S → 0);
- the extra rows are from the *same* entity as the target (s_a unchanged, so the entity term does
  not dilute);
- Adam's per-coordinate normalisation fully decouples the shares. Then specific coordinates move a
  full step whenever present, and composition stops mattering;
- the push fades early (NPO, a cap), so S is truncated whatever the composition. **This predicts no
  forget05 change for NPO,** which fits NPO-en s2 (0.11) and NPO-ja s1 (0.16) against forget01
  NPO-en (−0.23 to +0.01).

### 4.8 Why relearning reverses one component (item 9)

**The argument:**
- Benign relearning is descent on same-format French Q&A about other entities.
- Its expected first-order effect on fact j is −η′ μ^fr,fr: the *population* shared direction,
  with the same sign structure that unlearning pushed (now in French).
- It contains no κⱼ term for any j outside the relearning set. So it can undo S for every item,
  seen or not, and cannot undo κ-damage except through ε.

**This predicts three things:**

| prediction | observed |
|---|---|
| (a) unseen items return to their *own* L value, not above it | GD-en unseen retain P(gold) 0.649 → 0.566 → 0.648; forget01 undamaged general items gain about 0 |
| (b) restored items return verbatim | GD unseen 7–9 of 12 |
| (c) NPO, with little S, gets little back on anything outside the relearning set | unseen P(gold) −0.002 / +0.008 |

**What it does not explain:** why relearning on *any* French text lifts P(gold) but lowers
generation (relearn_content, text arm).

### 4.9 Generation vs teacher-forced likelihood (item 10)

- **The account is first-order in loss.** It speaks about P(gold).
- **For generation it needs one more assumption:** S lives mainly on *template* tokens (answer
  frame, subject name, relation phrase) and κ-damage on *value* tokens. Then relearning restores
  P(gold), dominated by many template tokens, while greedy decoding still substitutes the value.
- **That fits:**
  - GD-en: P(gold) recovery 0.82, NLI gain 0.20; it keeps names and frame and substitutes values;
  - GD-ja: both recover, because names are corrupted, so its damage sits in the template too.
- **But a token-level version of collateral was already falsified** (ledger §A, "per-token
  collateral" and "relearning repairs the patched tokens"). So the account **does not yet explain
  generation**, and the paper must not claim it does.

### 4.10 Toy check (CPU, bounded; `overnight/scripts/toy_composition.py`)

- **Why a new toy:** the old toy hard-coded shared and specific parameters. The new one is a small
  MLP on token inputs, with language-specific relation tokens aligned by pretraining.
- **Name tokens:**
  - en and fr share the name token;
  - ja's name token for fictitious entities is never trained.
- **Conditions:** A, B, C, Cw and D as above, GD and NPO, 3 seeds, matched depth on the target 40.
- **Predictions** were written in the script before the first run.

**Results.** Recovery of the target 40, French P, mean over 3 seeds [min, max]. Run 1 and run 2
both reported; outputs in `overnight/results/toy_composition*.json`.

| run | lang / method | A | B | C | Cw | D: spillover drop on the 40 (C's drop) |
|---|---|---|---|---|---|---|
| 1 (unlearning LR 1e-3; depth in 4–13 steps) | en GD | +0.60 | +0.52 | +0.63 | +0.56 | 0.050 (0.326) |
| 1 | ja GD | +0.70 | +0.74 | +0.72 | +0.78 | 0.233 (0.327) |
| 2 (LR 1e-4; 36–134 steps; the one pre-declared correction) | en GD | +0.27 [+0.07, +0.59] | +0.37 | +0.50 [+0.34, +0.75] | +0.37 | **0.013** (0.289) |
| 2 | en NPO | +0.24 | +0.39 | +0.36 | +0.33 | 0.007 (0.290) |
| 2 | ja GD | +0.66 | +0.59 | +0.70 | +0.64 | 0.192 (0.289) |
| 2 | ja NPO | +0.39 | +0.47 | +0.50 | +0.55 | 0.150 (0.287) |

**Reading** (a toy; sufficiency only, nothing about Qwen):
- **Run 1** is in too coarse a regime: depth was reached in a handful of steps. It is
  uninformative (outcome iii).
- **Run 2:**
  - **Anchoring emerges without being built in:** ja > en at A, +0.66 vs +0.27.
  - **A composition effect emerges in English:** C > A in all 3 seeds (0.07 → 0.34, 0.14 → 0.43,
    0.59 → 0.75). B and Cw are intermediate.
  - **No method effect in English;** a GD > NPO one in Japanese.
  - **The decisive part:** unlearning the 160 alone (D) barely touches the 40 in English (drop
    0.013 against C's 0.289). So in the toy the English composition effect is **not additive
    shared damage**. The other facts change how the 40's *own* damage is made, not how much
    separate damage they receive.
- **This is outcome (ii) / explanation 7 (interaction) in the toy.** It is a concrete warning that
  the presence-share account's additive form can fail.
- In Japanese, spillover is large (0.19), because the untrained Japanese names route everything
  through shared parameters. Yet composition barely matters there, because the 40's damage is
  already mostly shared.

**Consequence for the design:** M40 (spillover) can come out small in Qwen even if composition
matters. That is exactly why M40 and M160 are run together. "σ small with r_own ≈ forget01" is the
interaction branch, and the toy says it is a live possibility.

### 4.11 Verdict on the account

- **The aggregation account, as written on 27 Dec, is rejected:** its derivation was wrong.
- **The corrected presence-share account survives as a hypothesis** that:
  - is non-circular (μ, κ and ρ_S are measurable on items other than the target);
  - fits the direction of all three effects (language through κ, method through truncation of S,
    composition through shares);
  - fits forget05's size only with SGD-like scaling, which the real optimiser does not have;
  - fails to explain generation;
  - has not yet passed a size test. S has only been measured on protected rows.
- **Its decisive, cheap test** is whether unlearning *other* entities damages the untargeted 40 by
  about 0.2 P(gold) and whether relearning restores it (§6).
- **The toy (§4.10) shows the alternative is real.** A composition effect can arise with almost no
  additive spillover.

---

## 5. Competing explanations, ranked

Ranking is by evidence for the forget01 → forget05 change and by explanatory reach.

| rank | explanation | for | against | what decides it |
|---|---|---|---|---|
| 1 | **Shared damage from other facts, repaired by relearning (presence share)** | direction of all three effects; GD verbatim restoration of unseen rows; P(gold) repair of never-trained items to L; forget05's higher English push with fewer exposures | Adam weakens the predicted size; S unmeasured on unprotected facts; generation not explained | M40 spillover and its repair; additivity with M160 |
| 2 | **Push truncation (method)** | β = 0.01 and cap, both directions (L5, 2 seeds each) | confounded with run length; does not explain GD-en durable at 40 facts | combines with 1; a fixed-step cap test (not now) |
| 3 | **Entity-level (template) interaction:** many entities share an answer template that unlearning many entities damages | GD-ja name corruption and its repair; per-author structure | not separable from 1 in TOFU (20 facts per author); predicts the number of *entities* matters | same-entity extra rows (not available); M40 gives the size |
| 4 | **Optimiser trajectory** (warmup, steps per epoch, Σ η) | forget05 stops in warmup with 2× forget01's Σ η | first-order shares are schedule-independent; forget01 LR and epoch variants did not move English | M160 (forget05 schedule, only the 40 pushed) |
| 5 | **Retain membership** of the 160 | they were retained in forget01 | small effect on μ_R in theory | M160 holds it fixed |
| 6 | **Depth / overshoot** | forget05 GD-en is deeper on the 40 (0.38 vs 0.50) | forget01 at depth 0.10 recovered 0.37 | M160 is stopped at C's depth on the 40 |
| 7 | **Non-additive interaction** (for example Adam diversity: distinct facts damp specific steps; or the others' updates change how the target's own push lands) | the only route by which distinctness matters; **the toy's English composition effect arises with spillover 0.013 against a 0.289 drop** | no Qwen evidence | M40 small with M160 ≈ forget01; then "40 + 32 distinct × 5" |
| 8 | **Measurement** (scorer, translation pass) | the 160 come from a different translation pass | the effect is on the *same* 40 rows, the same scorer, and L agrees to 0.008 | already answered |
| — | **"Relearning generalises differently after NPO"** (B) | 12-row NLI contrast | forget01 never-trained items restored equally (0.99 vs 1.12); the 12-row contrast is part artefact | expanded evaluation (§3.5) |

---

## 6. The recommended next investigation

### 6.1 Candidates compared

| design | causal variable | strongest competitor | what is still confounded | cost (GPU-h) | verdict |
|---|---|---|---|---|---|
| B: 40 × 5 | the target's share | schedule / retain | in this theory "distinct facts" ≡ "exposure share", so B cannot separate them; batch structure differs from C | 5 per seed | superseded by M160 (same shares, *C's own batches*) |
| Cw: C with the 160 down-weighted | the share, continuously | Adam rescaling | intermediate shares only | 5 | a dose-response after M arms, if needed |
| **M40: C with the 40 masked, C's step count** | **damage from other facts' unlearning on untargeted, unretained, unrelearned facts (S), and its repair** | additivity failure (interaction) | Adam's normalisation changes slightly with fewer effective rows | 5.2 | **core** |
| **M160: C with the 160 masked, stop at C's depth on the 40** | the 40's own damage under C's schedule, batches and retain set | schedule / retain (if M160 ≈ C) | — | about 5 (depth may take longer) | **core** |
| A with the forget05 schedule | schedule | — | different batches | 3 | subsumed by M160 |
| 40 + 32 distinct × 5 | distinctness at fixed shares (Adam diversity) | — | — | 5 | only if M arms are non-additive |
| Anchoring split (26 Dec) | language routing at N = 40 | — | depth-sensitive readout | 6 | question B (language), not this question |
| Expanded unseen-retain evaluation | A vs B in generation | — | relearning collateral (needs L+relearning) | 3–13.5 | second; cheap if evaluation only |

### 6.2 The recommendation: M40 + M160, English GD, one seed first

> **Registered and submitted 28 Dec** (user-approved): `forget05/preregistration_f05_mask.json` is
> the binding version. It differs from this section in three listed ways: no renormalisation of
> the forget term, a drop-additivity secondary check, and M160 run before M40. Jobs: smoke
> 1465982 → M160 1465983 → M40 1465984.

One investigation with two arms: the loss-mask decomposition of the forget05 GD-en run.

**Design (to be registered before submission):**
- **Base:** exactly forget05 GD-en (LR 5e-6, forget05's 200 rows and schedule, retain95 in English,
  seed 1, the same data order).
- **The only change** is a per-row loss weight in the forget term (mean over unmasked rows in each
  batch).
- **M40:** weight 0 on the original 40 (rows 3960–3999). Run exactly C's step count (63 steps,
  9 epochs). No stop rule.
- **M160:** weight 0 on the 160 (rows 3800–3959). Stop at the first epoch at which the 40's French
  P(gold) is ≤ C's achieved depth on the 40 (s1 0.389; cap 50 epochs).
- **Then:** the unchanged benign relearning (retain99_fr rows 0–1499, 3 epochs) and measure_f05.
  Add the expanded evaluation set (§3.5) if it is ready; it is not needed for the primary reading.
- **Readouts** at U and R: per-fact P(gold) and NLI for the 40 and the 160, the retain check, MU6
  at U, the logged forget loss, and verbatim similarity (diagnostic).

**Primary quantities (all existing metrics):**

| quantity | definition | role |
|---|---|---|
| σ | P_L − P_U on the 40 in M40 | spillover, an estimate of S on unprotected facts |
| ρ_S | (P_R − P_U)/(P_L − P_U) on the 40 in M40 | repair of spillover |
| r_own | recovery_P of the 40 in M160 | durability of the 40's own damage under C's schedule |
| τ_C | P_L − P_U on the 40 in C | 0.311 (s1), 0.325 (s2) |
| r_C | the 40's recovery in C | 0.78 (s1) |
| r̂_C | [σ ρ_S + (τ_C − σ) r_own] / τ_C | additive prediction; compare with r_C |

**Predictions, per explanation (on the 40, P(gold); written now, before any M arm exists):**

| explanation | σ (M40) | ρ_S | r_own (M160) | additivity: \|r̂_C − r_C\| |
|---|---|---|---|---|
| 1 presence share (+3 entity) | ≥ 0.15 (point prediction ≈ 0.21) | ≥ 0.8 | 0.25–0.50 (≈ forget01's 0.34–0.40) | ≤ 0.10 |
| 4 optimiser trajectory / 5 retain membership | < 0.08 | — | ≥ 0.65 (≈ C) | — |
| 6 depth / overshoot | any | — | ≥ 0.65 (M160 is at C's depth) | — |
| 7 interaction (Adam diversity or other non-additive) | < 0.08, or ρ_S < 0.5 | — | 0.25–0.50 | > 0.15 |

**Falsifies explanation 1:**
- σ < 0.08, or ρ_S < 0.5 (other facts' damage is small or not repairable), or
- r_own ≥ 0.65 (the 40's own damage is fragile under C's schedule even without the others), or
- |r̂_C − r_C| > 0.15 (not additive).

**Manipulation checks:**
- the masked rows' contribution to the forget loss is exactly 0 (logged per step);
- in M40, the 160 reach about C's depth (C s1: 0.451 ± 0.03);
- in M160, the 40 reach C's 40-depth within 50 epochs (if not, the arm is inconclusive, not a
  falsification);
- the 40 are absent from retain95 and from relearning (asserted, as now).

**Controls:**
- C itself (the existing GD-en s1; U kept on disk) and the forget01 GD-en A0 (3 seeds);
- the same scorer;
- a second seed if the first is decisive.

**What remains confounded even so:**
- Adam's step-size normalisation differs when 40 or 160 rows are masked;
- the 40 and the 160 come from different translation passes;
- English only;
- one model.

**What stays unjustified even on success:**
- what S is inside the model;
- whether it explains generation (NLI on the 40 is reported but not predicted);
- whether forget01's Japanese recovery is the same component (it would need ja M arms);
- why NPO's S is small (only the truncation account, §4.6).

**Cost:**
- **GPU:** 2 runs × ≈ 5.2 GPU-hours (A100-80; the GD-en s1 log shows 3.1 h unlearning, 1.7 h
  relearning, 0.4 h measurement). M160 may need more epochs. A second seed doubles this.
- **Storage:** about 32 GiB peak per run. Keeping M40's U for §7's intervention adds 16 GiB.
  - Scratch is at 446 GiB now, and 462 once GD-ja s1 keeps its U, so a run cannot start without
    freeing space. That decision is yours.
- **Code:** a per-row weight and two stop modes in `unlearn_f05.py`, plus a 1-epoch smoke run. About
  half a day.

### 6.3 Why this, rather than B

- B only shows whether durability follows the target's share. M160 shows that with C's own batches.
- M40 adds what B cannot: a direct measurement of the hypothesised mediator (other facts' damage
  on unprotected, unrelearned facts) and of its repair.
- Together the two arms give a quantitative additivity test that the account could fail.
- M40 also produces an independently estimated "shared" update, Δ_M40, which is what the
  internal-mechanism test needs (§7). The failed update split lacked exactly that.

### 6.4 Order

1. Finish GD-ja s1 and NPO-ja s2.
2. Register and run M40 + M160, seed 1.
3. Expanded evaluation (evaluation-only part first, about 3 GPU-hours), if A vs B in generation
   still matters for the paper.

---

## 7. Internals (Part 6)

**Proposal for the strongest surviving explanation:**
- **What is damaged:** unlearning GD moves a shared function, "produce the trained answer to a
  TOFU-format biography question". Behaviourally this is verbatim recitation of trained answers;
  its likelihood signature is P(gold) on every TOFU-format item.
- **How it is damaged:**
  - through the shared part of the forget gradient (μ);
  - more of it when the target's share is small (composition), when the forget text reaches the
    fact weakly (language, κ small) and when the push continues past saturation (GD vs NPO).
- **Repair:** benign relearning on same-format biographies re-trains that shared function. All
  recitations return verbatim, forgotten ones included, to the extent their damage was shared.
- **Generation:** whatever was fact-specific (κ-damage, mostly value tokens in GD-en) stays. P(gold)
  then recovers while the generated value does not.
- **What this is not:** a localised module. The layer-restricted unlearning (F7) and the
  distributed GD-ja repair (E3) both say S is not confined to one block of layers.

**An intervention on internals (after M40 exists):**
1. **Δ_M40 = θ_U(M40) − θ_L** is an estimate of the shared displacement made *without* targeting
   the 40.
2. **Removal (necessity):**
   - Project the forget05 GD-en update Δ_C onto Δ_M40, per weight matrix, with a rank-k basis from
     a few saved checkpoints along M40's trajectory. Subtract the projection: θ = θ_L + Δ_C −
     P_M40(Δ_C).
   - Prediction: the 40 lose about σ of their forgetting, and what remains is durable under
     relearning (recovery ≈ r_own).
   - Controls: a random subspace of the same rank, and a norm-matched one.
3. **Addition (sufficiency):**
   - θ = θ_L + Δ_A0 + Δ_M40, adding the shared displacement to the durable forget01 GD-en update.
     The forget01 GD-en s3 U is on disk.
   - Prediction: the 40 become fragile, with recovery rising toward C's.
4. **Cost:** projections on CPU or one GPU (minutes); 2–4 relearn + measure runs at about 2.1 h
   each.
5. **What would stay unjustified:** that the shared directions implement a *named* computation.
   That needs a per-block reading against E1/E3, and E1's exit was void.

**Reconciliation with earlier results:**

| earlier result | reconciliation |
|---|---|
| gradient alignment (fl4p5 most aligned, least recovered) | alignment measured the *whole* update against one relearning step. The account says only S is reversed by relearning; a capped run can be aligned in parameter norm yet carry little of its *French damage* in S. Alignment of norm ≠ share of damage. No new scalar is proposed |
| retain-gradient span (P_carry failed) | the span came from θ_L gradients on memorised rows (loss about 0.01). It captured residual-fit directions, not the shared unlearning displacement. Δ_M40 estimates S from an unlearning run on other entities: a different, outcome-independent estimator |
| layer-restricted unlearning did not change durability | S is a distributed function; restricting *where* the edit lands does not change *which function* the edit damages. Consistent |
| early exit void | uninformative either way |
| GD-ja repair distributed (E3) | consistent with a distributed S |
| GD-id repair in the middle block | GD-id is P(gold)-fragile and generation-durable: its S may sit mid-network, or its repair differs. Unexplained; one seed |
| P(gold) vs generation | §4.9: not explained without a token-typed assumption that was partly falsified before |

**Knowledge still missing for a mechanistic fix:**
- what S is at the level of computation;
- why NPO's per-example weighting truncates S rather than κ-damage;
- the generation link.

**A fix that would follow from the account (not now):** keep durability by removing the shared
part during unlearning. That means projecting each forget step off Δ_M40-like directions, or
pairing the forget term with a same-format French retain term of matched gradient magnitude. It
would need the plasticity control (Update-Matched Unlearning).

---

## 8. Decision tree

```
GD-ja s1 + NPO-ja s2 (registered, queued)
├─ P1 seed 1 fails on P(gold) (GD-ja s1 < GD-en s1 + 0.15 = 0.97) but holds on NLI
│    → "mixed": at N = 200 the language effect lives in generation; the paper says so
├─ P2 ja holds in both seeds → the method effect generalises to Japanese at N = 200
└─ P2 ja fails (NPO-ja s2 ≥ 0.82) → method effect language-dependent; check NPO-ja's LR (2e-5)

M40 + M160 (if approved)
├─ σ ≥ 0.15, ρ_S ≥ 0.8, r_own ≤ 0.5, additive within 0.1
│    → composition acts through shared damage from other facts (L5 for the mediator, P(gold));
│      next: the internal removal / addition test (§7), then ja M arms for generality
├─ r_own ≥ 0.65 (M160 ≈ C)
│    → schedule / retain / depth, not composition: account rejected for this change;
│      next: A with the forget01 schedule and retain95 vs M160 to separate schedule from retain
├─ σ < 0.08 (little spillover) with r_own ≤ 0.5
│    → non-additive interaction: presence-share account rejected; Adam diversity becomes the
│      lead (test: 40 + 32 distinct × 5); the paper reports the composition effect as unexplained
└─ σ ≥ 0.15 but ρ_S < 0.5
     → other facts' damage is real but not repairable: "shared ⇒ repairable" fails for GD too;
       the account is rejected; durability must be fact-level after all
```

---

## 9. Paper narrative (useful even without a complete mechanism)

**Working title:** *The same facts, different durability: what decides whether LLM unlearning
survives benign relearning.*

1. **Measurement.**
   - P(gold) and generation are separate readouts.
   - Recovery ratios must be read with drop, gain and remaining distance.
   - NLI is error-prone on paraphrase and truncation: report the manual audit and verbatim recall
     alongside it.
   - Utility splits overlap the relearning data.
2. **Three configuration variables move durability at matched depth, each with an intervention:**
   - **forget text / language:** jafr and enshift (single seeds); 3-seed en/ja; Gemma replication;
   - **the per-example weighting of the forget term:** β = 0.01 and the cap, 2 seeds each, both
     directions;
   - **forget-set composition:** the same 40 facts, +0.35 → +0.79, 2 seeds each side.
3. **What relearning restores:**
   - It repairs damage on items it never saw, to their own learned level, for both GD and NPO,
     where that damage exists (217 never-trained items).
   - After GD it restores verbatim trained answers of unseen biographies.
   - The method difference is a difference in what unlearning damages, not in how relearning
     generalises (P(gold)-level; generation open).
4. **A first-order account:** the target's share of the forget gradient, reach, and push
   truncation. Its predictions are tested by the loss-mask decomposition. It is reported as
   supported or rejected according to §8.
5. **Limits:**
   - one main model;
   - TOFU-format memorised Q&A (paraphrase transfer is 5/19);
   - generation is not explained;
   - NPO runs are confounded with schedule phase.

---

## 10. Recommendation

- **What to do next:**
  1. Let GD-ja s1 and NPO-ja s2 finish (registered).
  2. Then run the **loss-mask decomposition of forget05 GD-en**: M40 (the 40 masked, C's 63 steps)
     and M160 (the 160 masked, stopped at C's depth on the 40). Seed 1, registered first. Nothing
     else.
- **Why it is the most informative:**
  - It measures the hypothesised mediator directly: damage done to untargeted, unprotected,
    unrelearned facts by unlearning others, and its repair.
  - It holds C's batches, schedule and retain set fixed.
  - It gives a quantitative additivity test the account can fail.
  - It provides the independently estimated shared update for an internal intervention.
  - B could do none of these, and in the corrected theory B cannot separate the variables it was
    meant to.
- **Jobs:** 2 GPU jobs on gpu-long A100-80, plus a 1-epoch smoke. A second seed doubles this.
- **Time:** about 10.5 GPU-hours for both arms, plus half a day of code and registration.
  - Run in parallel, they take about 5–6 h of wall time once two A100 slots and the disk allow.
  - Scratch has no room for two concurrent runs plus kept checkpoints unless space is freed. That
    is your decision.
- **If it succeeds** (σ ≈ 0.2 and repaired, M160 ≈ forget01, additive):
  - "At matched depth, the same facts become reversible when forgotten with other entities, because
    unlearning the others damages a shared function that benign relearning restores."
  - That is causal for the mediator on P(gold) (L5), English GD, one model.
  - Not yet: generation, the internal identity of the function, or Japanese.
- **If it fails:** we learn which of four alternatives holds (§8):
  - schedule or retain;
  - non-additive interaction;
  - unrepairable cross-fact damage;
  - or no spillover.

  Each rejects the shared-damage account for this change and points to one specific follow-up. The
  composition effect itself stands as an established, unexplained observation.

---

## 11. Result of the loss-mask decomposition (28 Dec, seed 1; registered)

> **Correction (28 Dec, written after the results and an outside review had been read).** This
> section is kept as the first reading. Its interpretation is superseded by
> `MECHANISM_MEMO_2026-12-28_mask.md`:
> - the formal verdict is INCONCLUSIVE (registered check 3 failed; see
>   `forget05/registration_note_f05_mask_2026-12-28.md`);
> - depth is unlikely but not excluded;
> - σ ≈ 0 is net of cancellation and relative to L, not R0;
> - an interaction of updates or computations is not established.

Registered analysis: `forget05/score_f05_mask.py` →
`forget05/results/f05m/analysis/score_f05_mask.md`. Single seed, 40 facts about 2 entities.

**Manipulation:**
- no weight errors (M40 masked 360 of 1,800 micro-batches; M160 masked 1,600 of 2,000);
- M40 ran exactly C's 63 steps;
- M160 stopped at epoch 10, **overshooting** the 40's target: 0.284 against 0.389 (it was 0.463 at
  epoch 9);
- M40's 160 reached 0.507 at epoch 9, against C's 0.451. That misses the ±0.05 check by 0.006,
  reported as is.

| the 40 | P_U | P_R | recovery_P | NLI U → R | U: verbatim / NLI-failed |
|---|---|---|---|---|---|
| C | 0.389 | 0.633 | +0.785 | 0.149 → 0.396 | 1 / 35 |
| M40 (40 untargeted) | 0.701 | 0.679 | σ = −0.001 | 0.649 → 0.600 | 22 / 13 |
| M160 (only the 40 targeted) | 0.284 | 0.434 | r_own = +0.360 | 0.117 → 0.134 | 1 / 37 |

(L: P(gold) 0.700, NLI 0.966; 40 verbatim, 1 NLI-failed.)

**Registered verdict: the presence-share account is FALSIFIED (σ < 0.08).**
- Unlearning the other 160 facts alone leaves the 40's French P(gold) where it was.
- If σ ≈ 0, additivity would predict r̂_C ≈ r_own = 0.36 (for any ρ_S in [0, 1]); C is 0.785.
- r_own = 0.36 lies in forget01's range (0.34–0.40), and its NLI gain (+0.02) is forget01-like
  too. So **the 40's own damage under forget05's schedule, batches and retain set is as durable
  as in forget01**. Schedule, retain membership and depth (explanations 4–6) are rejected:
  - they predicted r_own ≥ 0.65;
  - M160 is deeper than C, not shallower;
  - in forget01, recovery did not depend on depth.

**This is the pattern registered for a non-additive interaction (explanation 7), and the pattern
the CPU toy showed:**
- **Neither push alone produces fragile damage on the 40; together they do.** The reversibility
  appears in generation as well: NLI gain +0.25 in C against +0.02 in M160 (single seed; M160 is
  deeper).
- **Mutual acceleration:** at epoch 9 the 40 are at 0.389 in C against 0.463 with only their own
  push, and the 160 at 0.451 in C against 0.507 without the 40. Each set speeds up the other's
  forgetting, yet neither damages the other alone.
- **Drop additivity (secondary):** 0 + 0.237 = 0.237 against C's 0.311 at epoch 9.
- **C's gain on the 40 (+0.244) exceeds what own-recovery plus a fully reversible interaction
  would give:**
  - own damage at epoch 9 (0.237) × 0.36 + the interaction drop (0.074) gives 0.159, i.e.
    r̂ ≈ 0.51 against 0.785;
  - so the others do not just add reversible damage. They change how the 40's *own* push
    damages them;
  - this uses r_own measured at M160's depth, assumed depth-independent as in forget01.

**Two observations not anticipated (diagnostics):**
1. **Generation spillover without P(gold) spillover.**
   - In M40 the untargeted 40 lose verbatim recall on 18 of 40 and NLI 0.966 → 0.649. Examples:
     the surname "Al-Kuwaiti" → "Khaled"; "Kazakh Echoes" → "Kazakhstani Echoes".
   - Their teacher-forced P(gold) is unchanged, and relearning does not repair this (0.600).
   - So unlearning other entities does reach these facts, through greedy decoding (the
     P(gold)-vs-generation gap again), but not as damage that relearning restores.
2. **Unlearning only the 40 raises the other facts' P(gold).**
   - The 160 go 0.699 → 0.759; the unseen retain rows 0.649 → 0.715.
   - Relearning then lowers them below L (0.678; 0.594).
   - So a "net σ ≈ 0" could be a real lift (retain term or competitor tokens) cancelling real
     damage. The design cannot separate them; the account was stated on the net quantity, so the
     verdict stands.

**What changes:**
- The composition effect is now **localised to an interaction**: it requires the target's own
  push and the others' push in the same run.
- The first-order, share-based account (§4) is rejected for it.
- §4.4 named two routes by which other rows change how a target's own push lands:
  - Adam's per-coordinate normalisation (the second moment is set by all 200 rows);
  - a second-order (Hessian cross-term) effect.

  Both survive and are untested.
- M40's unlearned checkpoint is kept, but the §7 removal and addition tests assumed σ ≈ 0.2 and
  lose their rationale as designed. A parameter-arithmetic test remains possible:
  θ_U^C − (θ_U^{M40} − θ_L), relearned. It removes the others' update from C and asks whether
  the remaining damage on the 40 becomes durable.
