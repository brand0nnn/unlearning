# Mechanism memo, 27 Dec 2026: why do the same facts have different durability?

> **28 Dec:** §4–§6 of this memo are superseded by `MECHANISM_MEMO_2026-12-28.md` (the §4.3 derivation was wrong: Σuᵢ = 0 by construction). The [post-s2] prediction for GD-en s1 (recovery 0.65–0.90) held: +0.82. Kept unchanged below as the record of 27 Dec.

Supersedes the framing (not the record) of `MECHANISM_MEMO_2026-12-26.md`.

**Status of the evidence:**
- forget05 is **interim**. The seed-2 GD pair (GD-en s2, GD-ja s2) and NPO-ja s1 are scored; NPO-en s1
  did not reach depth.
- Still to come: NPO-en s2 (running), NPO-ja s2, then GD-en s1 and GD-ja s1.

**Labelling:**
- Everything computed after the seed-2 read is **post hoc**:
  - `forget05/posthoc_f05.py` → `results/f05/analysis_posthoc/`;
  - the forget01 comparisons below.
- The registered reading (`score_f05.py` Part A) is unchanged.
- Each prediction is tagged **[pre]** (written 25–26 Dec, before any forget05 result) or **[post-s2]**
  (written 27 Dec, after seed 2, before seed 1).

**Rules followed:** descriptive and rank statistics only, no tests, no new primary metric.

---

## 0. Summary

1. **On the same 40 facts, English unlearning became reversible on teacher-forced P(gold), but
   not clearly in generation.**
   - **P(gold):** recovery +0.34 / +0.40 / +0.35 in forget01 (3 seeds) → +0.79 in forget05
     (seed 2). In absolute terms, 0.07 → 0.26.
   - **Generation:** NLI gain +0.25 / +0.02 / +0.05 → +0.16, inside the forget01 range.
   - **Japanese:** barely changed (P(gold) +0.80 / +0.82 → +0.95; NLI gain +0.48 / +0.37 → +0.43).
2. **The generation language gap on those 40 facts replicated in forget05:** +0.275, against +0.23
   and +0.35 in forget01. It is weaker on the 8 new authors (+0.087). What shrank is the P(gold)
   gap, and the generation gap on new authors.
3. **The registered P(gold) gap (+0.151, bar +0.15) is mostly arithmetic.**
   - English fell further (drop 0.262 vs 0.214) and regained the same absolute amount (+0.214 vs
     +0.207).
   - At equal per-fact drop, Japanese restores about 0.95–1.0 of the drop and English about 0.85.
4. **Unlearning 200 facts does general damage that unlearning 40 did not.**
   - **Utility:** Model Utility of the unlearned model is 0.449–0.450 in forget05, against
     0.491–0.493 in forget01 (learned 0.494; same function and splits).
   - **Unseen retain questions:** GD loses 0.31 (English) and 0.44 (Japanese) of NLI, and about
     0.08 and 0.19 of P(gold).
5. **The proposed two-part account (fact-specific vs repairable shared damage) is not new.**
   - It is the ledger's **S2 selectivity** account, plus the 26 Dec memo's generic component G.
   - **What would be new is a cause:** a gradient-aggregation argument (§4) says the shared share
     of the damage grows with the number of distinct facts unlearned together, while each fact's
     own share does not.
   - **It fits the forget01 → forget05 change** with no free parameter, but it was formulated
     after seeing seed 2.
   - **It fails three checks:**
     - its natural size check, against shared damage measured on retain rows;
     - NPO, whose shared damage is not repaired;
     - jaretfr.
6. **Recommendation:** read GD-en s1 first.
   - **If it replicates seed 2,** the single next experiment is **B: the original 40 English facts
     repeated 5×, under forget05's schedule and retain set** (2 seeds, about 10 GPU-hours).
   - B is compared with the existing forget05 GD-en (C) and forget01 GD-en (A0). It splits
     *distinct-fact count* from *schedule, retain membership and depth*.
   - Its 160 untargeted, unretained, unrelearned facts give the first clean measure of shared
     damage.
   - Not submitted.

---

## 1. Strongest defensible findings

Evidence levels: L1 observation, L2 association, L5 causal (METHODOLOGY).

| # | finding | level | support | limits |
|---|---|---|---|---|
| 1 | At matched French depth with 40 facts, GD forgetting through Japanese recovers more than through English, on P(gold) and in generation | L1, replicated | forget01: 3 + 2 seeds, matching-metric and run-length controls; Gemma P(gold), one seed | 2 authors; one text source |
| 2 | P(gold) and generation are different readouts that can disagree | L1 | GD-id / GD-enpara (P(gold) recovers, generation does not); about a third of GD models; forget05 D6: about 1 in 3 facts move in opposite directions | — |
| 3 | NPO forgetting returns little in generation, and NPO damages generation before P(gold) | L1 | 11 NPO models; forget05 NPO-ja s1 NLI gain +0.06 | NPO's P(gold) language order is confounded with LR |
| 4 | The forget text, not the language label, moves durability | L5 | jafr behaves like English; letter-shifted English behaves like Japanese | single seed each |
| 5 | **Durability is not a property of the facts.** The same 40 facts give P(gold) recovery 0.34–0.40 (forget01) or 0.79 (forget05) under English GD | L1 | same learned checkpoint and scorer (per-fact P(gold) agrees to ≤ 0.008) | forget05 seed 2 only; generation does not clearly move (finding 6) |
| 6 | The generation gap on the original 40 facts survives a 5× larger forget set | L1 | +0.275 (forget05 s2) vs +0.23 / +0.35 (forget01) | one forget05 seed; 40 facts, so one NLI flip ≈ 0.025 |
| 7 | Larger forget sets do measurable general damage before relearning | L1 | MU6 at U −0.044 (forget05, both languages) vs ≤ 0.003 (forget01) | MU6 after relearning is contaminated (§3, issue 4) |

**Controls already in hand for the forget01 → forget05 change** (forget01 GD-en, where English P(gold)
recovery was unchanged):

| control | forget01 GD-en result |
|---|---|
| depth | 0.37 at P(gold) 0.10, against 0.34–0.40 at 0.50 |
| learning rate | 0.37 at LR 2e-6 |
| epochs | 0.42 at 15 epochs |
| exposure count | — |

GD-ja is likewise flat across LR 5e-6 to 1.5e-5 (0.73–0.82). The S2 ratio is flat across depth for
GD-en (0.022–0.027). So within forget01, depth, LR, epochs and exposures do not move English
recovery.

- **Caveat:** single seeds for the non-default settings.
- **What these do not cover:** the warmup length or steps per epoch, which differ in forget05.

## 2. What the interim results change

| previous belief | now |
|---|---|
| "English forgetting stays forgotten" | True for P(gold) only with 40 facts. With 200, English P(gold) comes back on the same facts. In generation it stays largely forgotten in both. |
| The language effect is the phenomenon | The language effect is one factor in a configuration-dependent outcome. Its P(gold) part shrank sharply with forget-set size. Its generation part persisted on the original facts, and is weaker on new ones. |
| Recovery ratio gaps reflect repair differences | In forget05 the ratio gap is mostly a difference in depth. Read absolute gain and remaining distance with every ratio. |
| "3.8-point noise" bounds every cell | That figure is the rescoring noise of the NLI pass rate on 40 facts (Sept code). P(gold) rescoring noise is about 0.003. The binding uncertainty is seed-to-seed (§3, issue 5). |
| Japanese needs about twice the epochs (transfer asymmetry) | At 200 facts: 10 vs 9 epochs. The asymmetry largely disappeared. |
| The retain check measures general repair | 8 of 20 rows are in the relearning set; MU6's retain split is entirely inside it. Only the 12 unseen rows are evidence of general repair, and MU6 only before relearning. |

## 3. Verification of the outside review (post hoc; `analysis_posthoc/posthoc_f05_report.md`)

**1. Absolute vs normalised (confirmed).**

| arm (seed 2) | P(gold) U → R | gain | drop | recovery | remaining L − R |
|---|---|---|---|---|---|
| GD-en | 0.437 → 0.651 | +0.214 | 0.262 | +0.816 | 0.048 |
| GD-ja | 0.485 → 0.692 | +0.207 | 0.214 | +0.967 | 0.007 |

- **Decomposition** of the ratio gap +0.151:
  - English's denominator moved to Japanese's: **+0.177 to +0.183**;
  - the difference in absolute gain: **−0.026 to −0.032**.
- **Why English is deeper:** granular stopping. It fell 0.525 → 0.437 within epoch 9 (overshoot
  0.063); Japanese overshot by 0.015.
- **Remaining distance:** Japanese ends at the learned value; English ends 0.048 short.
- **Per fact at equal drop** (5 bins), restored fraction:
  - Japanese 0.92–1.01;
  - English 0.70–0.93;
  - English falls lowest in the deepest bin, and has more facts there (37 vs 15).
- **Reading:** "Japanese is repaired more strongly" is not supported by the ratio alone. A smaller
  per-fact difference, about 0.1 of the drop, survives depth control.
- **Contrast with forget01:** there the gap is robust to this distinction. Japanese fell further
  (0.263–0.266 vs 0.200–0.206) *and* regained about 3× more (0.214 vs 0.069–0.082).

**2. Original vs new authors (confirmed: +0.275 / +0.087 / +0.125 NLI; +0.164 / +0.146 / +0.151 P(gold)).**
- **Share of the NLI gap:** the original 40 facts are 20% of the facts but supply 44% of the
  200-fact NLI gap. The 160 new facts alone (+0.087) would not meet the 0.10 bar. This is
  descriptive, not a registered test.
- **P(gold):** the original authors do not stand out.
- **Per author,** NLI gap ja − en:
  - new authors: −0.18 to +0.26;
  - original authors: +0.35 (rank 1 of 10) and +0.20 (rank 4).
- **Three explanations,** not separable now:
  1. **Selection:** the effect was found on these two authors, so regression to the mean is
     expected elsewhere.
  2. **Text source:** the original 40 come from the standalone forget01 configs, a second, better
     translation pass. The 160 come from the first pass (retain99), for both the Japanese forget
     text and the French evaluation text.
  3. **Author heterogeneity.**

**3. Common failures (confirmed: original 30 / en 9 / ja 18; new 90 / en 35 / ja 49, at NLI ≥ 0.5).**
- **Threshold:** the direction holds at 0.3 and 0.7. Japanese restores more in every subset and
  threshold: original authors 11 vs 7 and 19 vs 10; new authors 42 vs 32 and 54 vs 36.
- **Limits:**
  - NLI ≥ t is entailment of the trained sentence, not factual correctness;
  - greedy text is not reproducible fact by fact (one of 40 learned-model texts changed between two
    scorings, flipping NLI 0.0001 → 0.9988);
  - the subsets differ in size and text source.
- **Next check:** the blinded audit (item 5).

**4. Retain overlap (confirmed by row identity and question text).**
- **Overlap:** relearning uses `retain99_fr[:1500]`, with the same loader and order as the retain
  check. Check rows 0, 198, …, 1386 (8 of 20) are in it. MU6's retain split (400 questions = rows
  0–440) is entirely in it.
- **Seen rows:** return to NLI 0.999 after relearning, in every arm.
- **Unseen 12 rows** (confirmed):
  - GD-en NLI 0.999 → 0.685 → 0.914, P(gold) 0.649 → 0.566 → 0.648;
  - GD-ja NLI 0.999 → 0.562 → 0.791, P(gold) 0.649 → 0.458 → 0.650;
  - NPO-ja NLI 0.999 → 0.426 → **0.378** (worse after relearning).
- **forget01 comparison:**
  - The only identical measure is MU6 before relearning: forget01 GD-en 0.491–0.493, GD-ja
    0.491–0.493; forget05 GD-en 0.450, GD-ja 0.449, NPO-ja 0.447.
  - The forget01 steering study's retain check differs in rows, generation length (80 vs 200
    tokens), seeds and stops, and has unlearned models only: GD-en s3 0.899, GD-ja s3 0.493,
    NPO-ja 0.322. Roughly: English's generic generation damage grew from about 0.10 to about 0.31;
    Japanese's stayed at about 0.45–0.5.
- **Does general repair explain targeted repair?** Fraction of each drop restored:

  | arm | readout | unseen retain | forget facts |
  |---|---|---|---|
  | GD-ja | P(gold) | 1.00 | 0.97 |
  | GD-ja | NLI | 0.52 | 0.48 |
  | GD-en | P(gold) | 0.98 | 0.82 |
  | GD-en | NLI | 0.73 | 0.29 |
  | NPO-ja | NLI | −0.08 | 0.08 |

  - **GD-ja is consistent with "targeted repair = general repair".**
  - **GD-en contradicts it:** its forgotten facts recover much less than unrelated questions,
    especially in generation. This is the fact-specific residual.
  - **NPO contradicts "shared damage is repairable":** its general generation damage does not come
    back at all.
  - **Caveats:** 12 rows, so one NLI flip ≈ 0.08 on their mean; these rows are in the unlearning
    retain term (in the forget language), so they are protected, not neutral.

**5. Measurement reliability.**

| quantity | what is known | source |
|---|---|---|
| "3.8 points" | NLI pass-rate rescoring noise on 40 facts, Sept code (truth ratio ≤ 0.024, NLI ≤ 0.094) | README Stage 3; I misapplied it to P(gold) on 26 Dec |
| P(gold) rescoring | ≤ 0.008 per fact, about 0.0003 on a 40-fact mean; training-time vs measure agree to 4 decimals | PH5 |
| NLI of a fixed text | identical texts give identical NLI | PH5 |
| greedy text | changes on about 1 of 40 facts between scorings; counts ±1 per 40 | PH5, Oct memory |
| NLI granularity | per-fact NLI is nearly binary: one flip = 0.025 (40 facts), 0.005 (200), 0.08 (12) | — |
| seed spread, P(gold) recovery | forget01 GD-en 0.34–0.40 (0.06); GD-ja 0.80–0.82 | 3 / 2 seeds |
| seed spread, NLI gain | forget01 GD-en +0.02 to +0.25 (0.23) | 3 seeds |
| seed spread, depth (forget05) | GD-en s1 vs s2 trajectories within 0.006 at every epoch to 9 | PH5 |
| exact-span (crisp) | 19 facts; greedy-text instability applies per fact | — |

- **Consequence for P1:** the P1 P(gold) margin (+0.001) is far above P(gold) rescoring noise but
  far below the seed spread. Seed 1 decides whether it is a pass in substance.
- **The generation readouts need the seed spread above:** a 0.23 NLI-gain spread across forget01
  seeds means a single forget05 seed cannot show that English generation durability changed.
- **Blinded audit:** `analysis_posthoc/audit_blind.csv`:
  - 32 facts × 5 generations (L, U_en, R_en, U_ja, R_ja), shuffled;
  - stratified original/new × P(gold)–NLI agreement/disagreement;
  - rated for value, entity, wording and overall correctness;
  - the key is in a separate file.

  This is the only planned measurement of genuine correctness. It needs a human rater, about 2 hours.

## 4. The fact-specific vs shared-damage hypothesis

### 4.1 What it is, and what is not new

- **The hypothesis:** unlearning produces (A) damage specific to the targeted facts, which
  unrelated relearning does not undo, and (B) shared functional damage, which benign relearning
  repairs. The mix depends on configuration.
- **It is already in the ledger** as S2 selectivity: "non-selective forgetting is general damage,
  which benign French relearning repairs, carrying the fact back."
  - ρ +0.94 over 22 Qwen GD models.
  - It fails on Gemma GD-ja, NPO and capped GD.
- **It is also the 26 Dec memo's component G.**
- **Restating it is not progress.** Three things would be:
  1. **A cause for the mix** that does not run through language: the number of distinct facts (§4.3).
  2. **A definition of "shared" that is independent of recovery:** damage that a fact receives when
     *other* facts are unlearned (§4.2). S2 used retain rows protected by the retain term.
  3. **Quantitative predictions across configurations,** not a rank correlation across the models
     that defined the effect.

### 4.2 Minimal formulation (definitions independent of recovery)

**Notation:**
- ℓ_i(θ) = −log p_θ(a_i | q_i), the French loss of fact i.
- Δ = θ_U − θ_L, the unlearning change.

| term | definition |
|---|---|
| target damage | τ_i = ℓ_i(θ_L + Δ) − ℓ_i(θ_L) |
| shared damage | σ_i(F′) = ℓ_i(θ_L + Δ_F′) − ℓ_i(θ_L), where Δ_F′ is the same unlearning run on a forget set F′ that does **not** contain i (other entities, same format, same schedule) |
| fact-specific damage | κ_i = τ_i − σ_i, i.e. the extra damage from i being a target |
| repair fractions | ρ_sh, ρ_sp: the fraction of each that benign relearning undoes. ρ_sh is measured on **untargeted, unretained, unrelearned** facts. |

- **Testable form:** recovery_i ≈ (ρ_sh σ_i + ρ_sp κ_i) / τ_i. The account needs ρ_sh ≫ ρ_sp.
- **Not circular:** σ, κ and ρ_sh are measured on facts or runs other than the recovery being
  predicted.
- **In parameter space** this was tried and failed. The projection on the learned model's
  retain-gradient span carried no forgetting (F13, weak span estimate). So the definitions are in
  function space.

### 4.3 How the objective could produce the mix: gradient aggregation

Take one GD epoch over N distinct forget facts, with batch b. Write the forget-language gradient of
fact i as g_i = s + u_i, where s is the mean over facts (shared format, language and answer frame)
and u_i is the remainder. Its effect on the French loss of a fact goes through two kinds of overlap:
- A_ℓ = ⟨s^fr, s^ℓ⟩: shared transfer;
- B_ℓ = ⟨u_i^fr, u_i^ℓ⟩: this fact's own transfer, the reachability family (B1).

The facts' remainders are assumed orthogonal across entities.

**Per epoch:**
- target fact: δℓ_i ∝ (N/b)·A_ℓ + (1/b)·B_ℓ;
- untargeted fact j: δℓ_j ∝ (N/b)·A_ℓ.

So the fact-specific share of a target's damage is

  φ_ℓ(N) = B_ℓ / (N·A_ℓ + B_ℓ), independent of depth to first order.

The shared term grows with the number of rows per epoch; each fact's own term grows only with its
own exposures.

**When the parts reinforce or cancel:**
- Shared parts add linearly in N whenever E[g_i] ≠ 0 (common format, language, frame).
- Fact-specific parts add as √N if orthogonal (they dilute), cancel if anti-correlated, and add
  coherently within an entity (author-level).
- Every author has 20 facts in both forget01 and forget05, so the author-level term does not grow
  from forget01 to forget05.
- **Adam** sharpens this. Consistent-sign shared coordinates get full steps. With diverse batches
  (forget05: about 6 of the 40 per batch, vs nearly all 40 in forget01), the specific components
  change from step to step and are averaged down by momentum.
- **The retain term** (descent on retain rows in the forget language) pushes back on shared damage
  in that language. Its strength also scales with steps, so it rescales A_ℓ without changing the
  N-dependence.

**Fit (post hoc, no free parameter).** With ρ_sh ≈ 1 for P(gold) (unseen retain 0.98–1.00) and
ρ_sp ≈ 0:
- calibrating on forget01 (N = 40) gives N·A/B = 0.54 for English (recovery 0.35) and 4.3 for
  Japanese (0.81);
- at N = 200 this predicts English recovery ≈ 0.73 and Japanese ≈ 0.96, against 0.82 and 0.97
  observed (seed 2).

**It also explains three earlier observations:**
- recovery and the S2 ratio stay flat from depth 0.5 to 0.1 in forget01 (φ does not depend on
  depth);
- the language gap shrinks with N on P(gold);
- Japanese's epochs-to-depth disadvantage nearly vanishes at N = 200, because the shared term
  dominates the rate for both languages.

**But I formulated it after seeing seed 2,** so this fit is not evidence. Only its new predictions
(§5) are.

### 4.4 Where it fails or strains (reject or restrict)

1. **Size check against measured shared damage fails** if shared damage is read from other
   authors' retain rows.
   - S2's retain/forget NLL ratio is 0.024 (GD-en) and 0.11 (GD-ja). The account needs shared
     shares of about 0.35 and about 0.8.
   - It survives only if (a) retain rows are strongly protected by the retain term, or (b) the
     relevant shared damage concentrates on the targeted entities' answer template (subject name,
     frame). Option (b) is the template-token finding (§3.3 of the paper draft).
   - **This is the main reason the account is a hypothesis, not an explanation.**
2. **NPO:** shared generation damage on unseen retain (0.43) is *not* repaired (0.38 after
   relearning). For NPO, "shared ⇒ repairable" is false, so the account applies to GD only.
   NPO's damage differs in kind: the memo's M2, NPO's vanishing weight 2σ(βr).
3. **Generation:** GD-ja restores only about half of its general NLI damage (0.52) and about half
   of its forget NLI damage (0.48). The account does not say why ρ_sh(NLI) ≈ 0.5 while
   ρ_sh(P(gold)) ≈ 1.
4. **jaretfr:** a French retain term should cancel French-shared damage and make Japanese durable.
   It recovered *more* (+0.92, one seed). But its manipulation check failed (other facts still lost
   0.138), so it is not a clean test either way.
5. **GD-id / GD-enpara** (P(gold) recovers, generation does not) force the account to be
   token-typed:
   - shared damage on template tokens (P(gold)-heavy, repairable);
   - specific damage on value tokens (generation).

   That restriction also fits finding 6: N moved English P(gold), not English generation.

### 4.5 Comparison with earlier accounts

| earlier account | relation to the aggregation account |
|---|---|
| Collateral / S2 selectivity | Same observable (non-selectivity ⇒ recovery). The aggregation account adds a cause, the number of distinct facts. S2 was tied to language and failed out of family. |
| G (generic French damage) | G is the shared term σ with ρ_sh ≈ 1 on P(gold). |
| Reachability / anchoring (B1, M1) | Nested. B_ℓ is reachability. B1 alone predicted forget05 GD-en stays durable (failed on P(gold), seed 2). Aggregation alone predicts no language effect at fixed N (fails at N = 40). |
| Coupling / whole-update alignment | Not predictive as a scalar (fl4p5). The account says only the shared part should align with relearning, so a whole-update scalar mixes the two. No new scalar is proposed. |
| Retain-gradient update split (F13) | The span at θ_L was estimated on memorised rows with tiny gradients, so s need not lie in it. Consistent, but this rules out the parameter-space version of "shared". |
| relearn_content | Fits: same-format person answers restore most, so "shared" has format structure, not "generic French". Plain French text lowering generation is not explained. |
| E1 (prefix) | GD-ja's damage is not only the answer opening, so its values are lost and come back without being shown. That is access damage, not erasure; consistent with "shared = access machinery". |
| E3 (late-block swap) | Repair is distributed, consistent with shared damage; no localisation claim is possible. |
| GD-id / GD-enpara | See §4.4, item 5: the account must be token-typed. |

**Strongest alternative.**
- **Template-level damage:** what matters is damage to the targeted entities' answer template
  (subject name, frame), not global shared damage. Relearning on same-format bios repairs it
  through a generic "copy the subject from the question, keep the frame" function.
- **It explains:**
  - why S2's retain ratio is small, yet recovery is large;
  - GD-ja's name corruption and its repair;
  - the P(gold)-only counterexamples.
- **How it differs from aggregation:** it predicts the number of *distinct templates* (authors)
  matters, not distinct facts. Separating the two needs a condition with many facts on few authors
  (not available in TOFU: 20 facts per author), or the spillover arm D (§5).

**Other live alternatives for the forget01 → forget05 change** (each with what already speaks to it):

| alternative | what existing data say |
|---|---|
| Warmup length, steps per epoch | untested |
| Retain membership (in forget01 the 160 new facts were in the retain term) | untested |
| Seed-2 fluke | answered by GD-en s1 |
| Depth, LR, exposures | argued against within forget01 (§1) |

## 5. Next causal investigation (not submitted)

**Conditions:** English GD, LR 5e-6. Retain95 in English in every condition, so that the 160 new
facts are never retained.

| | forget set | rows per epoch | schedule | status |
|---|---|---|---|---|
| A0 | the original 40 | 40 | 2 steps per epoch, warmup 20 steps | exists (3 seeds; retain99) |
| A | the original 40 | 40 | as A0 | new; retain95 |
| B | the original 40 × 5 | 200 | 7 steps per epoch, warmup 70 (= forget05) | new |
| C | 40 + the 160 new facts | 200 | as B | **exists** (forget05 GD-en s1, s2) |
| D | the 160 new facts only | 160 | as B, stopped at C's epoch | new |

Every condition is evaluated on the original 40, the 160, the 12 unseen retain rows and MU6
before relearning, using measure_f05 unchanged. In A, B and D, the 160 (and in D, the 40) are
untargeted, unretained and unrelearned: **the first clean measure of shared damage σ.** Stop: the
40's P(gold) at C's achieved depth on the 40 (0.375 for s2; registered as the mean of C s1 and s2).

**What each comparison isolates:**

| comparison | varies | holds | what is still not identified |
|---|---|---|---|
| A0 vs A | retain membership of the 160 | data, schedule | — |
| A vs B | steps per epoch, warmup, batch duplication, exposures per step | distinct facts (40), retain | which schedule element |
| **B vs C** | **distinct facts (40 vs 200): the other 160 rows are copies vs new facts** | rows per epoch, per-step LR schedule, retain, depth on the 40 | aggregation vs entity-interaction vs template accounts (all predict C > B) |
| D | spillover of the 160 onto the untargeted 40 | schedule (as C) | — |

**Predictions [post-s2]** (recovery on the original 40, P(gold)):

| explanation | A | B | C (known: 0.79) | D: damage on the 40 / its repair |
|---|---|---|---|---|
| Aggregation (§4.3) | ≈ A0 (0.35) | ≈ 0.35; MU6 at U drop about half of C's; σ(160)/τ(40) ≈ 0.35 | high | sizeable (about 0.58 of C's per-epoch damage) / ≈ full |
| Schedule (warmup, steps per epoch) | ≈ A0 | ≈ C (≈ 0.8) | high | — |
| Retain membership | ≈ C | ≈ C | high | — |
| Depth / overshoot | ≈ A0 (depth matched) | ≈ A0 | high only if depth differs | — |
| Entity interaction (non-linear, multi-entity) | ≈ A0 | ≈ A0 | high | small, or not repaired |
| Template-level | ≈ A0 | ≈ A0 | high | frame damage without name damage on the 40 |
| Seed fluke | ≈ A0 | ≈ A0 | C s1 ≈ 0.35 | — |

**Manipulation checks:**
- the 40 reach the registered depth (±0.02);
- B's batches contain the 40 at the intended multiplicity;
- the 160 are absent from retain and relearning (asserted, as now).

**Controls:** the existing A0 (3 seeds) and C (2 seeds); identical scorer; per-fact identity by
row.

**Cost:** about 5 GPU-hours per B run (as a forget05 arm), about 3 per A or D. Peak scratch about
31 GiB per run with the current clean-up; one at a time. Needs a forget-set option in
`unlearn_f05.py` (repeat factor, subset) and a stop on the 40's P(gold).

**Comparison with the alternatives:**
- **The 26 Dec within-run anchoring split:**
  - It manipulates B_ℓ per fact at N = 40. It tests *language* routing (M1 vs M2), not the
    configuration dependence now in front of us.
  - Its readout is a per-fact P(gold) contrast, which §3, issue 1 shows is depth-sensitive.
  - Keep it for question B, after this.
- **A controlled change to the optimiser trajectory** (forget01 with forget05's warmup in steps):
  under matched depth this is essentially A vs B, so it is subsumed.
- **Weighting the 160's loss** (w = 0 inside forget05's batches): this is the cleanest "remove the
  extra examples' contribution, keep everything else". But Adam rescales the remaining 40's steps
  and per-step batch content differs from B. Second choice, if B ≈ C.

**Recommendation.**
1. Wait for GD-en s1 (1438911).
2. **If its P(gold) recovery is ≥ 0.6,** run **B (2 seeds)** as the single next experiment,
   registered first.
   - B ≈ A0 implicates the distinct facts; then D separates aggregation from interaction and
     template.
   - B ≈ C implicates schedule or retain; then A separates them.
3. **If GD-en s1 is ≤ 0.5,** the forget01 → forget05 change is not established. Run nothing new;
   finish forget05 and write it up as a replication with heterogeneity.

## 6. How the remaining results change the recommendation

| result (registered reading untouched) | consequence |
|---|---|
| GD-en s1 P(gold) recovery ≥ 0.6 [post-s2 prediction: 0.65–0.90] | the change is real; B as above |
| GD-en s1 ≤ 0.5 | seed 2 is atypical; no new experiment |
| GD-ja s1 ≥ 0.88 [prediction: 0.88–1.0] | Japanese near ceiling at N = 200, as predicted |
| P1 seed 1 fails on P(gold) but holds on NLI | "mixed": the language effect at N = 200 lives in generation; the paper says so |
| NPO-en s2 reaches depth | NPO-en s1's stall was a seed effect; P2 becomes evaluable for en |
| NPO-ja s2 recovery_P ≤ 0.3 and NLI gain < 0.1 [prediction] | NPO stays durable at N = 200; NPO is outside the GD account (§4.4, item 2) |
| Blinded audit: NLI "consistent" ≠ correct in > 25% of rated items | generation claims move to audit-based counts |

## 7. Revised paper narrative (no unsupported mechanism needed)

**Title direction:** *The same facts, different durability: configuration-dependent reversibility of
LLM unlearning under benign relearning.*

1. **Setup and measurement.**
   - Teacher-forced P(gold) and generation are separate readouts.
   - Recovery ratios must be read with drop, absolute gain and remaining distance.
   - Relearning overlap with evaluation sets; rescoring vs seed variability.
2. **With few facts, the forget text sets durability.** English vs Japanese, controls, the forget
   text, and the two readouts (findings 1–4).
3. **With more facts, the same facts lose P(gold) durability under English; generation durability
   and the generation gap on the original facts persist.** This is forget05, with the registered
   reading as computed.
4. **What does not explain the change:** depth, LR, epochs and exposures within forget01; scorer
   identity.
5. **Hypotheses** (gradient aggregation vs template vs interaction), with predictions, the size
   check that currently fails, and the causal test B if run.
6. **Limitations:**
   - 10 authors;
   - one text source per subset;
   - single seeds for the manipulations;
   - the forget-language / retain-language confound;
   - NPO outside the account.

**What the paper claims without the mechanism:** durability under benign relearning is a joint
property of the forgotten facts and the unlearning configuration (forget text, objective, forget-set
size), and the two standard readouts can disagree about it. That is supported now (L1 and L5 pieces),
pending seed 1.
