# Decision memo, 28 Dec 2026 (second): what the masking experiment shows, and what next

Answers the 28 Dec brief on the M40/M160 results and the outside review. It supersedes the
interpretive parts of `MECHANISM_MEMO_2026-12-28.md` §11, which stays as the record of the first
reading.

**Labels:**
- **[R]:** registered;
- **[X]:** post hoc (`forget05/explore_f05_mask_2026-12-28.py` →
  `forget05/results/f05m/analysis_explore/explore_f05_mask.md`);
- **[T]:** CPU toy (`overnight/scripts/toy_interaction.py`; predictions committed before each run).

No statistical tests. One seed per mask arm; C has two. Every result is 40 facts about 2 entities.

---

## 1. Corrected interpretation of the masking experiment

### 1.1 The formal verdict is INCONCLUSIVE [R]

- **The registration's decision rule:** "inconclusive: … or a manipulation check fails".
- **Check 3:** "M40: the 160 reach P(gold) within 0.05 of C's 0.451 at epoch 9 (reported either
  way)".
- **Observed:** 0.5071 against 0.4513, a difference of +0.0559, so the check fails by 0.006.
- **The ambiguity:** the parenthetical can be read as "descriptive", but the decision rule has no
  exception. The literal, conservative reading applies.
- **The first scorer's error:** it omitted check 3 and printed "ACCOUNT FALSIFIED". That line is
  withdrawn as the formal result.
- The correction, the full list of registered elements against the scorer, and the original
  output are in `forget05/registration_note_f05_mask_2026-12-28.md`, dated, with a disclosure
  that the results had been read. No threshold was changed.

**Scientific reading of the failed check (interpretation, not verdict):**
- Check 3 measures an outcome, not the manipulation. The manipulation itself was exact (0 weight
  errors). Removing the 40's forget term made the 160 forget more slowly.
- So the check failed because of the very cross-fact effect under study. It does not mean the
  masking failed.
- The values meet the registered falsification condition σ < 0.08. That is reported, not the
  verdict.

### 1.2 What the three runs show, stated without the overreach of §11

| the original 40 | P_U | P_R | recovery_P | NLI U → R |
|---|---|---|---|---|
| C s1 (both groups pushed) | 0.389 | 0.633 | 0.785 | 0.15 → 0.40 |
| C s2 | 0.375 | 0.631 | 0.786 | 0.17 → 0.34 |
| M160 (only the 40 pushed; epoch 10) | 0.284 | 0.434 | 0.360 | 0.12 → 0.13 |
| M40 (only the 160 pushed; 63 steps) | 0.701 | 0.679 | — | 0.65 → 0.60 |

(L: P(gold) 0.700, NLI 0.966.)

**Three corrections to §11:**
1. **"No spillover" is wrong as stated.** M40's net P(gold) change on the 40 is −0.001 relative to
   L, but it comes from cancellation of real per-fact changes (§2.3), and it is not measured
   against a retain-only control (§4).
2. **"Depth is rejected" is too strong.** M160 overshot. Depth is unlikely, on exploratory
   near-matched comparisons, but not excluded by a controlled one (§2.2).
3. **"A non-additive interaction is established" is too strong.** Without the fourth condition
   (R0) the factorial is incomplete. The one causal contrast we do have is C vs M160 (§4).

---

## 2. The strongest defensible empirical findings

### 2.1 Core finding (L5 for the contrast; single seed for M160; P(gold) and NLI)

Adding the other 160 facts' forget gradient to the same run, with the same batches, schedule,
retain term and seed, makes the 40's forgetting much more reversible under benign French
relearning:
- P(gold) recovery 0.785 against 0.36;
- NLI gain +0.25 against +0.02;
- crisp facts fully correct (span_all) after relearning: 7 / 19 against 2 / 19.

M160's own-only forgetting is forget01-like: 0.34–0.40 on P(gold) and +0.02 to +0.25 on NLI over
3 seeds.

### 2.2 Depth [X]

**Per author** (verifies the reviewer):

| author | arm | P_U | P_R | recovery | NLI U → R |
|---|---|---|---|---|---|
| Basil | C s1 | 0.370 | 0.627 | 0.79 | 0.19 → 0.43 |
| Basil | C s2 | 0.359 | 0.630 | 0.80 | 0.21 → 0.34 |
| Basil | M160 | **0.394** | 0.523 | **0.43** | 0.19 → 0.20 |
| Nikolai | C s1 | 0.408 | 0.639 | 0.78 | 0.11 → 0.36 |
| Nikolai | C s2 | 0.391 | 0.631 | 0.77 | 0.14 → 0.33 |
| Nikolai | M160 | 0.173 | 0.344 | 0.32 | 0.05 → 0.07 |

- **Basil is near depth-matched, with M160 *shallower* than C,** and still recovers 0.43 against
  0.79 / 0.80. From the same NLI at U (0.19), NLI gains +0.01 against +0.24 / +0.13.
- **Nikolai is badly mismatched** (0.173 against 0.39–0.41) and cannot be used for depth.
- **Same fact, similar drop** (|Δdrop| ≤ 0.05, drop ≥ 0.1; n = 12, 11 of them Basil): mean drop
  0.341 vs 0.345; gain +0.284 (C s1) vs +0.170 (M160); C higher on 11 of 12. Against C s2: 9 of 12.
- **Gain / drop within per-fact drop bins:**
  - C: 0.80–0.89 in bins 0.1–0.45;
  - M160: 0.31–0.49;
  - forget01 GD-en, 3 seeds: 0.17–0.60, mostly 0.3–0.4.
- **forget01 GD-en across achieved depth:** P(gold) recovery 0.34–0.40 at P_U ≈ 0.50 (3 seeds),
  0.42 at 0.274 (15 epochs), 0.37 at 0.096 (pg0p100). Only a 50-epoch-LR-2e-5 Farashah run
  (P_U 0.000) falls to 0.12.

**What this licenses:**
- Within forget01's configuration, recovery is flat across P_U 0.10–0.52.
- Within the new configuration we have one model-level depth point for M160. The per-author and
  per-fact comparisons match the depth of single facts or authors, not of the model.
- Facts inside a deeper model sit in a different model state, so these are exploratory.

**Conclusion:**
- Depth is an unlikely explanation. Every near-matched comparison shows the gap, and the one
  depth-matched author shows it with M160 shallower.
- But depth is **not excluded by a controlled comparison**.
- No relearning outcome was interpolated (M160's epoch-9 weights were never relearned).

**What would distinguish depth from composition:** an M160 stopped at C's depth on the 40 to
within ±0.02, by checking depth every step near the target.
- Depth predicts recovery ≥ 0.65.
- Composition predicts ≤ 0.5.

That comparison is built into the recommended experiment (§6).

### 2.3 What M40's near-zero mean hides [X]

**The reviewer's numbers all reproduce:**
- mean drop −0.0009; mean |per-fact change| 0.0578;
- largest decrease 0.141, largest increase 0.166;
- 10 facts down by > 0.05, 11 up by > 0.05.

**Noise floor:**
- The learned model scored at epoch 0 by three separate jobs gives identical per-fact values
  (difference 0.0000).
- Against the reference measurement, the mean |diff| is 0.002 (max 0.008).

So the ±0.05–0.17 changes are real, not scoring noise.

**By author:**
- Basil: mean −0.012 (6 up, 4 down by > 0.05);
- Nikolai: mean +0.011 (5 up, 6 down).

**Trajectory:**
- the mean dips (0.685 at epoch 7, 0.663 at epoch 8) and returns to 0.701 at epoch 9;
- the spread grows monotonically (mean |change| 0.010 → 0.027 → 0.045 → 0.058 from epoch 6 to 9).

Two opposing processes, one lowering and one raising the 40's French P(gold), fit this. A single
negligible effect does not.

**Generation** (the registered span_all coding on the 19 crisp facts; verifies the reviewer):

| arm | span_all U → R | name intact U → R | verbatim U → R |
|---|---|---|---|
| M160 | 1 → 2 | 28 → 36 | 1 → 1 |
| M40 | **12 → 9** | 39 → 39 | 22 → 23 |
| C s1 | 2 → 7 | 38 → 38 | 1 → 13 |
| C s2 | 1 → 9 | 38 → 37 | 1 → 11 |

(L: 19 / 40 / 40.)

**What M40 does to the 40's answers:**
- It changes factual values and wording (titles "Kazakh Echoes" → "Kazakhstani Echoes"; a surname
  "Al-Kuwaiti" → "Khaled"; added or swapped details), but keeps names (39 / 40) and the answer
  template.
- It breaks 7 of the 19 crisp spans, and relearning does not restore them (9 of 19 after).
- Row 196's P(gold) *rises* by 0.09 while its generation becomes a paraphrase.

**M160 is different:** it corrupts 12 of 40 *names* at U. Relearning restores most names
(36 / 40) but not the values (span_all 2 / 19).

**Is it the same facts?** Descriptive rank correlations over the 40:
- the facts M40 moves are not the facts whose recovery differs between C and M160 (Spearman
  +0.03 with C gain − M160 gain);
- they are weakly the facts C damages (+0.30).

So M40's per-fact effects do not map onto the interaction fact by fact.

### 2.4 Two further observations [X]

- **The 160's forgetting is also more reversible when the 40 are present:** recovery 0.69 in M40
  (alone, P_U 0.507) against 0.83 in C (0.451). So recovery rises with how many entities are
  unlearned together: 2 entities 0.36, 8 entities 0.69, 10 entities 0.79–0.83.
  - Confounded with depth and with the forget term's share of each step.
- **When the forget push is weak, everything French rises:**
  - in M160 the 40 *rise* to 0.722 at epoch 5 before falling;
  - the untargeted 160 end at 0.759 (L 0.699), and the unseen retain rows at 0.715 (L 0.649).

  The retain term, or the forget term acting on competitor tokens, lifts French P(gold). Without
  a retain-only run its size in M40 is unknown.

---

## 3. Remaining causal uncertainty

| question | status |
|---|---|
| Is C vs M160 a composition effect rather than depth? | likely (Basil, per-fact matched); not controlled |
| Is σ ≈ 0 a real absence, or damage cancelled by a retain lift? | unknown; needs R0 |
| Is the 40's drop at epoch 9 non-additive (0.311 vs 0 + 0.237)? | only if R0 ≈ L. If R0 lifts the 40 by 0.075, I_drop = 0 |
| Does the recovery difference come from the *state* the others leave, or from concurrent gradients and optimiser state? | untested; the recommended experiment |
| Generation | the effect appears in NLI and span_all, single seed |
| Replication | M40 / M160 single seed |

---

## 4. Have we demonstrated an interaction? (Part 4)

**Factorial:** I = Y(C) − Y(M40) − Y(M160) + Y(R0). R0 has neither forget term, only the same retain
term, batches and schedule.

**Without R0,** "additivity" silently assumes Y(R0) = Y(L): that 63 steps of the English retain
term do nothing to the 40's French P(gold) or to how relearning treats them. §2.4 makes that
doubtful.

Worked example, the drop on the 40 at C's step count (63):
- I_drop = 0.311 − (−0.001) − 0.237 + drop(R0).
- If R0 leaves the 40 at L, I_drop = +0.075.
- If R0 lifts them by 0.06 (as the 160 rose in M160), I_drop ≈ +0.015.
- **So the drop interaction ("mutual acceleration") is not established.**

Recovery:
- **A factorial on recovery ratios is not meaningful.** The ratio is undefined where the drop is
  about 0 (M40), and nonlinear in the drop.
- Gains at a common step are needed, but M160 was relearned only at epoch 10.
- **What does not depend on R0:** the additive prediction for C's recovery stays far below 0.785
  even if R0 lifted the 40 by up to about 0.075. Then σ_true ≈ 0.075, and
  r̂ ≈ (0.075 ρ + 0.236 × 0.36)/0.311 ≤ 0.51 for any ρ ≤ 1.
  - So an additive account of *recovery* fails under any plausible R0.
  - This is post hoc arithmetic, not a registered test.

**The four claims:**

| claim | evidence needed | status |
|---|---|---|
| 1. Non-additive training updates (Δ_C ≠ Δ_M40 + Δ_M160 − Δ_R0) | the four parameter updates | **not established** (M160's U deleted; no R0) |
| 2. Non-additive behaviour at U (P_U, generation) | 4 conditions at a common step | **not established** (needs R0) |
| 3. Non-additive recovery | 4 conditions, relearned, at a common step or depth | **not established formally**. Established in the weaker, two-arm form: adding the others' forget term changes the 40's reversibility (C vs M160) |
| 4. Interaction of internal factual computations | internal measurement or intervention | **not addressed** |

**Confounds inside the masking design:**
- **Retain term:** present in all arms, so it can produce apparent non-additivity (the lift).
- **Masking changes the forget-to-retain ratio per step:** 1:1 in C, 0.8 in M40, 0.2 in M160.
  Under Adam the gradient's global scale does not matter but its composition does, so this is a
  real confound (H3, §5).
- **Adam itself makes updates non-additive** in the gradients (u = m/√v per coordinate). It could
  create claim 1 without any claim 4. The toy shows that this alone does not create an
  interaction there (§5.2).
- **The converse also holds:** the toy produces claims 2 and 3 with *exactly additive* updates
  (§5.2, run 3). Through a saturating readout and relearning's softmax gradient, behaviour and
  recovery can be non-additive while updates add. So even a complete factorial on P(gold) would
  not, by itself, establish claim 1 or claim 4.

---

## 5. Mechanisms (Part 5) and the toy (Part 6)

### 5.1 Notation

- **Parameters and data:** θ; forget rows A (the 40), B (the 160); English retain rows Rt; French
  readout ℓ_A(θ); relearning loss Q (French, other entities).
- **Step gradient:** g_t = −w_A ∇F_A(θ_t) − w_B ∇F_B(θ_t) + ∇Rt(θ_t).
- **Adam step:** u_t = −η_t m̂_t / (√v̂_t + ε), with m, v the moving averages of g and g².
- **Relearning:** θ_R = Φ(θ_U).

**Why relearning gains can differ at all.**
- To first order around θ_U, relearning's gain on A is gain_A ≈ η′⟨∇ℓ_A(θ_U), d_Q(θ_U)⟩, with d_Q
  the relearning direction.
- With constant gradients (a model linear in θ with a linear loss), d_Q and ∇ℓ_A are the same from
  every θ_U. Relearning then returns the same gain on A in every condition.
- So **any difference in recoverability requires that ∇ℓ_A or d_Q depend on the state θ_U.**
  - That is the model's curvature, *including the loss's own nonlinearity*: under cross-entropy
    the softmax makes the gradient depend on the outputs even in a model linear in θ.
  - It is not a property of the optimiser. The toy shows the softmax alone suffices (§5.2,
    run 3).
- Relearning restores what lies in the subspace in which Q's loss was raised (its curvature
  subspace H_Q). Recovery of A is the share of A's damage that lies in directions that also damage
  other TOFU-format French facts.
- **The question is therefore why the 40's damage lands in that subspace when the 160 are pushed
  alongside, and outside it when they are not.**

### 5.2 Toy results [T]

**Setup:** the composition toy's world, a factorial with C, M40, M160 and R0 on identical batches.
The ingredients are switched:
- optimiser (Adam / SGD / SGD with momentum);
- model (full, or linearised at the learned weights for both unlearning and relearning);
- retain term (on / off).

**Results** (3 seeds; "pattern" = rec(C) − rec(M160 at depth) ≥ 0.10 with the same sign in all
three):

| model | optimiser | retain | rec C | rec M160@depth | per-seed difference | pattern | I_drop | I_gain |
|---|---|---|---|---|---|---|---|---|
| full | adam | on | 0.52 | 0.45 | −0.04, +0.08, +0.20 | **no** | +0.11 | +0.10 |
| lin | adam | on | 0.36 | 0.34 | −0.11, +0.15, +0.02 | no | −0.00 | +0.01 |
| full | adam | off | 0.76 | 0.64 | +0.22, +0.13, −0.01 | no | −0.14 | −0.11 |
| lin | adam | off | 0.72 | 0.40 | +0.34, +0.44, +0.17 | yes | −0.18 | −0.02 |
**Run 1's SGD and momentum arms were uninformative.** The learning-rate rule picked the smallest
rung of a mis-specified ladder, and C reached depth in 3–4 steps. One correction was declared and
committed before rerunning (d9d4ca2): the SGD rung of 1e-3, 3e-3, 1e-2 whose C step count is
closest to Adam's (101). It picked 1e-3 (109 steps).

**Run 2 (SGD LR 1e-3; momentum LR 1e-4 with β 0.9):**

| model | optimiser | retain | rec C | rec M160@depth | per-seed difference | pattern | I_drop | I_gain | the 40's French drop in M40 |
|---|---|---|---|---|---|---|---|---|---|
| full | sgd | on | 0.45 | 0.14 | +0.56, +0.05, +0.33 | **yes** | +0.23 | +0.20 | +0.003 |
| full | mom | on | 0.45 | 0.14 | +0.46, +0.20, +0.28 | **yes** | +0.22 | +0.19 | +0.003 |
| lin | sgd | on | 0.37 | 0.06 | +0.40, +0.14, +0.39 | **yes** | +0.18 | +0.13 | +0.003 |
| lin | mom | on | 0.39 | 0.02 | +0.48, +0.23, +0.40 | **yes** | +0.16 | +0.14 | +0.004 |
| full | sgd | off | 0.65 | 0.24 | +0.78, +0.28, +0.20 | yes | +0.27 | +0.22 | +0.010 |
| lin | sgd | off | 0.47 | 0.33 | +0.41, +0.12, −0.11 | no | +0.20 | +0.15 | +0.019 |

R0's drop is 0.000 everywhere: in the toy, the retain term does not move the 40.

**With SGD, the toy reproduces all four features of the real pattern:**
- unlearning the others leaves the 40's French P(gold) unchanged (+0.003);
- the 40 pushed alone forget durably;
- the 40 pushed with the others forget reversibly;
- the drop is super-additive (I_drop +0.16 to +0.27).

**Against the predictions written before the run** (`toy_interaction.py` docstring):

| prediction | result |
|---|---|
| H1 (Adam is the minimal ingredient) | **falsified.** The pattern appears with SGD and momentum, and not with Adam |
| H2 (feature change is the minimal ingredient) | **falsified.** The pattern appears in the linearised model |
| H3 (the retain term is the minimal ingredient) | **falsified.** The pattern appears without it (full SGD) |
| baseline (lin + SGD: \|I\| < 0.02) | **falsified, and the prediction was mis-specified.** Under cross-entropy, even a linearised model has state-dependent gradients through the softmax. My own analysis in that docstring listed "only the softmax output in 'lin'" as a source of state dependence. The baseline should not have assumed constant gradients |

**Run 3: a follow-up mechanism test** (`toy_interaction_mech.py`, predictions committed in 6bb21c3
before running).

- **Candidate M:** GD ascent's logit gradient p − e_gold redistributes the push onto whatever
  tokens currently hold probability. The others' push would change what the 40's own push
  targets.
- **Manipulation:** replace the forget term by **gold-logit descent** (lower z_gold only; its logit
  gradient is a constant e_gold).
- **Result:** the pattern **persists and strengthens** in every configuration (per-seed
  differences 0.25–0.71; I_drop +0.22 to +0.40).
  - That includes lin + SGD + retain off, where the unlearning updates are *exactly additive in
    parameters*.
- **M is falsified in the toy.**
- **My registered threshold was again mis-specified.** I predicted |I_drop| < 0.02 there. But I_drop
  is computed on P(gold), and additive *logits* do not give additive *probabilities*.

**What run 3 shows, which matters for the real data:**
- **The full composition pattern can arise with exactly additive parameter updates.**
- The non-additivity sits in the readout: P(gold) is a saturating function of the logits.
- The recoverability difference sits in relearning's cross-entropy gradient, which depends on the
  output state.
- So claims 2 and 3 of §4 (non-additive behaviour and recovery) **do not imply** claim 1
  (non-additive updates), nor claim 4 (interacting internal computations).
- This is a sufficiency result in a toy, not evidence about Qwen. But it forbids reading the real
  model's non-additivity as an interaction of updates or computations.

**Run 4: the saturated-readout ("hidden margin", H6) checks** (`toy_interaction_margin.py`,
predictions committed in 040b546).

- **H6:** the others' push lowers the 40's French gold log-odds without visible P(gold) change. The
  40's own push then exposes that hidden, shared damage, which relearning restores.
- **(a) Direct check.** In M40 the 40's French log-odds fall 8.20 → 7.23 (full) and 8.20 → 7.33
  (lin), while P(gold) falls by 0.003.
  - The registered threshold was ≥ 1 nat; the observed falls are 0.97 and 0.87 (per seed, full:
    1.23, 0.75, 0.93).
  - **Narrowly not met.** The direction is as predicted.
  - The others' push also lowers the 40's *English* P(gold) (0.58 → 0.45): the spillover is visible
    in the forget language.
- **(b) Causal check (unsaturated world).** The registered ladder's first rung (300 learning
  steps) already gave P_L = 0.20, far below the intended ≤ 0.85.
  - The facts are barely learned there, and recovery is negative in every arm (relearning lowers
    the 40).
  - The pattern vanishes (difference 0.08 full, 0.01 lin), but in a world where the 40 are not
    learned. So the run cannot separate "unsaturated" from "unlearned". **(b) is uninformative.**
  - No further correction was run: the toy budget is spent.

**What the toy work as a whole tells us:**
1. **The real pattern is easy to produce without any of the mechanisms we were testing.** A
   linear-in-parameters model with additive unlearning updates, SGD, and no retain term produces
   it. So a behavioural composition effect is weak evidence for any specific internal mechanism.
2. **In the toy, the realistic ingredient set (full model, Adam, retain on) does not produce it.**
   Adam's per-coordinate normalisation makes the diluted own push (M160) as reversible as C.
   - Qwen used Adam and still shows the pattern. So whatever produces it in Qwen is not exactly
     what produces it in the SGD toy.
   - The toy cannot settle the mechanism.
3. **The toy's lesson for the real data, checked on existing per-fact values** (post hoc, [X]).
   - If additivity held in a log or logit space, the "additive account fails" argument of §4 (made
     on P(gold)) would be an artefact of the readout. It does not hold. At epoch 9, assuming
     R0 = L:

     | space | drop C | drop M40 + drop M160@9 | I_drop |
     |---|---|---|---|
     | P(gold) | 0.311 | −0.001 + 0.237 | **+0.075** |
     | log P(gold) (mean token log-prob, nats) | 0.702 | +0.001 + 0.503 | **+0.198** |
     | log-odds of P(gold) | 1.423 | −0.027 + 1.057 | **+0.392** |

   - Super-additivity is *larger* in log space.
   - M40 leaves no hidden answer-level damage on the 40 in log space (+0.001 nats; per fact
     −0.31 to +0.22).
   - **The toy's hidden-margin route does not account for the real drop at the answer level.**
   - Two things are untested: per-*token* hidden margins (on tokens near p = 1) and R0.
   - M40 did raise the 40's *English* forget loss (per-epoch NLL 1.60 → 2.30 by epoch 9, against
     8.8 under their own push), so the forget-language spillover exists in Qwen too.

**A prediction for the real model.** Not used in building the toy; it follows from §5.1 and
point 1: if the composition effect is carried by the model state (geometry *or* readout margin),
it must survive with a fresh optimiser.
- **Unlearning the 40 alone, starting from M40's U, with a fresh Adam, should make the 40's
  forgetting reversible** (≥ 0.65).
- If it needs the optimiser state or concurrent gradients, the same run stays durable (≤ 0.5).

This is §6's experiment.

### 5.3 The candidates

| | H1 optimiser state | H2 state / trajectory | H3 forget-retain balance | H4 depth / regime | H5 shared computation |
|---|---|---|---|---|---|
| **formulation** | Δ_C = Σ_t u(g_A + g_B + g_r): B enters A's update through m and v at shared coordinates; no change of ∇F_A needed | ∇F_A(θ_t) = ∇F_A(θ_L) + H_A(θ_t − θ_L) + …; B's displacement Δ_B changes A's gradient by H_A Δ_B, so A's later push lands elsewhere | per step, A's share of the gradient against Rt differs (1, 0.8, 0.2); Adam normalises the sum, so the direction tilts toward Rt when the forget term is weak | recovery depends on depth, steps or phase, not on B | A's answers = f(shared S, entity-specific r_A); damaging S requires a push from many entities; once S is damaged, A's push is absorbed by S |
| **sequence** | from step 1, every update on shared coordinates is a mixture | B's push moves θ; A's gradients rotate toward the directions B has already loosened | the weak forget push in M160 is countered by Rt on shared coordinates, so A's push is forced into A-specific directions | — | B's push lowers the shared computation; A's push then lowers it further, rather than r_A |
| **internal change** | — | the 40's damage in C lies in the same parameter subspace as the 160's | — | — | the 40's damage in C lies in a computation common to entities |
| **why reversible** | only via H2 at relearning (§5.1: an optimiser cannot create recoverability differences by itself) | relearning restores the shared subspace (H_Q); A's damage in C lies there | Rt-protected shared directions mean A's damage is specific, so durable | — | relearning trains S on other entities |
| **support** | none; the toy's lin+Adam is additive | mutual acceleration (if R0 ≈ L). The toy does *not* support it specifically: with SGD the pattern appears in a linearised model too (§5.2) | M160's early lift | Nikolai depth mismatch | 2 → 8 → 10 entities: 0.36 → 0.69 → 0.8 (confounded) |
| **against** | §5.1 analytically, for gains | — | forget01 has C's 1:1 ratio yet is durable (0.34–0.40); M160 (1:5) is equally durable (0.36). Schedules differ | Basil near-matched (M160 shallower, 0.43 vs 0.79); per-fact matched 11 / 12; forget01 depth-flat | NPO forget05 pushes 10 entities yet stays durable (0.11, 0.16) |
| **distinguishing prediction** | sequential arm durable | **sequential arm reversible** | sequential arm durable; balance-matched M160 (×5) reversible | depth-matched M160 reversible | sequential arm reversible (as H2) |
| **falsified by** | sequential arm reversible | sequential arm durable at matched depth | balance-matched M160 durable | depth-matched M160 durable | sequential arm durable |

**Verdict:**
- **H1 alone is rejected on theory** (§5.1: it cannot create recovery differences without
  curvature) **and in the toy.** It can still modulate *where* A's push lands, jointly with H2.
- **H3 is weakened** by forget01 against M160.
- **H4 is unlikely** but not controlled.
- **H2 and H5 are the same claim at two levels:** H2 in parameter space, H5 as a computation. They
  survive. They are not distinguished by any behavioural experiment; they are separated only by an
  internal one (§6.5).
- **NPO is a problem for H5 as stated:** 10 entities unlearned by NPO stay durable. Under H2 that
  is compatible: NPO's fading per-example weights stop each push early, so it never moves the
  shared state far. That is an auxiliary assumption, not evidence.
- **H6, readout margin** (added after the toy). The others' push lowers the 40's French gold
  margins without changing P(gold). The 40's own push then exposes that shared damage.
  - Updates may be additive; the interaction sits in the readout (toy runs 3 and 4).
  - Against it in Qwen: at the answer level M40 changes the 40's mean log P(gold) by +0.001 nats,
    and the drop is super-additive in log space too (§5.2, point 3).
  - Untested: token-level margins.
  - H6 is a form of "the state carries it". It predicts the same S_M40 result as H2, but S_M40
    reaching depth in **fewer steps** than S_R0 (part of the work is already done). H2 makes no
    such prediction.

---

## 6. The recommended next experiment: does the effect live in the model state?

### 6.1 Candidates compared

| | manipulates | separates | existing checkpoints | GPU-h | verdict |
|---|---|---|---|---|---|
| A seed-2 M40 / M160 with depth control | replication | nothing new | none | ~11 | needed for the paper; not the next question |
| B M160 with fine stopping | depth | H4 | none | ~6 | included (as S_R0, below) |
| C R0 | retain-only baseline | the factorial; σ against cancellation | none | ~3 | included |
| **D sequential vs concurrent (state vs optimiser state and concurrent gradients)** | **where the 160's influence is carried** | **H2 / H5 vs H1 / H3** | **M40's U (kept)** | **~6 per arm** | **core** |
| E balance-matched M160 (40 weighted ×5) | forget-to-retain ratio | H3 | none | ~6 | second-line (H3 already weakened) |
| F internal intervention | a computation | H5 | — | — | premature: no localised hypothesis |
| G subtract Δ_M40 from C's update | parameter arithmetic | not interpretable (below) | C's U, M40's U | ~2 | **rejected** |

**Why G is not interpretable:**
- Our central observation is that the 160's effect on the 40 depends on the trajectory it is part
  of.
- Δ_M40 was produced along a different trajectory, with the 40 not pushed. Δ_C contains the 160's
  contribution *as modified by* the 40's.
- θ_U^C − Δ_M40 is therefore a model on no training path. Its behaviour does not remove "the 160's
  causal contribution", and both success and failure would be uninterpretable.
- Δ_M40's own net effect on the 40 is about 0, so a null result would be expected under every
  account.

### 6.2 Design: "state transfer"

One experiment, three arms: English GD, seed 1, C's recipe, A100-80.

| arm | starting weights | unlearning | stop | then |
|---|---|---|---|---|
| **R0** | L | retain term only (all forget weights 0), C's batches, 63 steps | fixed: 63 steps | keep U; relearn and measure |
| **S_R0** | R0's U | only the 40 (w = 1 on the 40, 0 on the 160), fresh Adam, C's schedule from step 0 | the 40's mean French P(gold) ≤ 0.389 ± 0.02, checked **every step** once below 0.46 | relearn and measure |
| **S_M40** | M40's U (on disk) | identical to S_R0 | identical | relearn and measure |

**What it isolates:**
- **S_M40 vs S_R0:** the starting state left by the 160's unlearning (which includes the retain
  term's 63 steps) against the state left by the retain term alone. The 40's own push, schedule,
  optimiser (fresh) and stopping rule are identical. Neither run has the 160's gradients
  concurrently, nor any optimiser state from them.
- **S_R0 vs C:** the 40's own push at controlled depth from a retain-only start, i.e. M160 with
  the depth confound removed. That answers H4.
- **R0 against L, M40, M160 and C:** the factorial baseline and the size of the retain lift (σ
  against cancellation).

### 6.3 Predictions (prereg-ready; the 40, P(gold) recovery after relearning)

| mechanism | S_R0 | S_M40 | R0 |
|---|---|---|---|
| H2 / H5 (state carries it) | ≤ 0.50 | **≥ 0.65** | — |
| H1 or concurrent-gradient interaction (needs both groups in the same steps) | ≤ 0.50 | ≤ 0.50 | — |
| H3 (balance) | ≤ 0.50 | ≤ 0.50 | — |
| H4 (depth: M160 was too deep) | **≥ 0.65** | ≥ 0.65 | — |
| H6 (hidden readout margin; a variant of state) | ≤ 0.50 | ≥ 0.65, *and* S_M40 needs clearly fewer steps to depth than S_R0 (descriptive) | — |
| retain-lift cancellation behind σ ≈ 0 | — | — | the 40's P_U ≥ 0.73 (lift ≥ 0.03) |

**Decision rules (no intermediate fudging):**
- **"State carries it":** S_M40 ≥ 0.65 and S_R0 ≤ 0.50.
- **"Requires concurrency":** both ≤ 0.50.
- **"Depth":** S_R0 ≥ 0.65.
- **Intermediate:** anything else, reported as not decisive.
- **Inconclusive** only if the weight check fails, or an S arm misses 0.389 ± 0.02 by epoch 50.
  - Unlike the last registration, every manipulation check is listed explicitly as binding or
    descriptive.
  - The 160's depth in S_M40 is *descriptive*, since it is an outcome.

### 6.4 Manipulation checks, confounds, and what stays unjustified

**Binding:**
- weights exact;
- the S arms' achieved depth within ±0.02 of 0.389;
- R0's 63 steps;
- S_M40 starts from the kept M40 U (sha256 against its manifest).

**Descriptive:**
- the 160's trajectory in both S arms;
- the 40's per-fact start values (S_M40 starts with ±0.17 per-fact shifts);
- the retain lift in R0;
- generation (NLI, span_all, names);
- steps to depth in S_R0 against S_M40 (H6 against H2);
- the 40's English forget loss at each U (the forget-language spillover);
- per-token French gold log-odds of the 40 at L, R0's U and M40's U. This is inference only, on
  checkpoints the experiment already holds; it tests the toy's hidden-margin route at the token
  level.

**Confounds:**
- S_M40 starts from a state with partly forgotten 160 (0.507); they may recover or degrade during
  S.
- The warmup restarts in S.
- Sequential ≠ concurrent: a "requires concurrency" result cannot say whether it is Adam state or
  same-step gradient interaction.
- English GD only; one seed.

**Unjustified even on success:** what the shared state *is* internally (§6.5); Japanese; NPO; the
generation link.

### 6.5 Follow-up internal test (only if "state carries it")

**The question:** is S_M40's damage on the 40 in the subspace that relearning restores?

**The test:**
- Project each arm's update for the 40 (θ_U − θ_start) onto the top singular directions of the
  relearning update on held-out French TOFU rows (θ_R − θ_U of C).
- Compare S_M40 with S_R0, with random and norm-matched controls.
- This is a decomposition of *measured* updates, not G's arithmetic on unrelated ones.
- Prediction: a larger share for S_M40.

### 6.6 Cost

| item | GPU-h (A100-80) |
|---|---|
| R0 (63 steps, scoring only at epochs 0 and 9, kept U) | ≈ 3 |
| S_R0 | ≈ 6 (per-step 40-fact scoring near the target adds about 0.5 h) |
| S_M40 | ≈ 6 |
| **total** | **≈ 15**, one at a time (one A100 per user): about 16 h of wall time |

**Code:** a start checkpoint argument (already present), an "all masked" mode, a per-step depth
stop, and keep-U. About half a day, plus registration.

**Storage:**
- R0's U must be kept until S_R0 starts, at +16 GiB on home (now 359; the limit is ~372 GiB).
- Feasible only if M40's U is deleted after S_M40 has started from it, or another checkpoint is
  freed. **That deletion needs your approval.** Without it, R0's U goes to scratch: 446 + 16 = 462
  GiB, which blocks the registered NPO-ja s2 start (it needs ≤ 448).

---

## 7. Language and method (Part 8)

**What this mechanism (H2 / H5: the 40's damage lands in the shared, relearnable subspace when
the shared state has been moved) can and cannot explain:**

| observation | under H2 / H5 | status |
|---|---|---|
| GD-en forget01 durable | English forget text reaches the 40's French answers through the shared name tokens (high self-reach). With only 2 entities pushed, the shared state barely moves, so the push lands in entity-specific directions | consistent; not tested |
| GD-en forget05 reversible | 10 entities moved the shared state | the masking result; the state claim is untested (§6) |
| GD-ja reversible in both | Japanese forget text with untrained names cannot reach entity-specific pathways, so its push lands on shared computations even with 2 entities (the toy shows large Japanese spillover). Composition then adds little (forget05 GD-ja 0.97) | consistent. This is the reachability family, a *different* route to the same location of damage. Not shown to be one mechanism |
| GD-id: P(gold) fragile, generation durable | **not explained.** The mechanism is about likelihood; the P(gold) vs generation gap is open | unexplained |
| NPO durable (forget01, and forget05 with 10 entities) | only with an auxiliary assumption: the fading weights stop each push before the shared state moves. β = 0.01 (later fading) comes back in forget01 with 2 entities, so push length past forgetting also moves the shared state | partly consistent. Two routes (composition, overshoot) into one location is a hypothesis, not a result |
| transfer efficiency vs durability | in C the two groups speed up each other's forgetting (if R0 ≈ L) *and* become reversible: there, efficiency and reversibility co-occur. Across languages (F12) they do not (GD-ja is slower and more reversible) | no general link; do not claim one |

**Different mechanisms may well operate across methods and languages.** The English masking
result cannot establish the explanation for Japanese or NPO.

---

## 8. Revised paper narrative (defensible if the mechanism stays open)

1. **Measurement:**
   - P(gold) and generation are separate readouts.
   - Ratios need drop, gain and distance.
   - NLI errors need an audit.
   - Aggregates can hide cancellation: M40's mean 0 hides ±0.17 per fact and broken spans.
2. **What decides durability at matched depth: four interventions, each causal on P(gold):**
   - the forget language or text;
   - the forget term's per-example weighting (β, cap);
   - the forget set's composition. The same 40 facts, the same run, with versus without the other
     entities' forget gradients: 0.36 → 0.79, with NLI +0.02 → +0.25.
3. **What relearning restores:**
   - damage on never-trained items, for both methods;
   - after GD, verbatim answers of unseen rows;
   - the method difference is in the damage, not in how relearning generalises.
4. **Theory:**
   - Recoverability differences require state-dependent gradients (§5.1). An optimiser alone
     cannot produce them.
   - The first-order "shared damage adds up" account fails quantitatively under any plausible
     retain baseline.
   - The state-transfer experiment tests the surviving account (reported either way).
5. **Limits:** one model; TOFU-format facts; single-seed masking arms; English only for
   composition; generation is not explained.

---

## 9. Recommendation

- **What we know now:**
  - In one run configuration (English GD, forget05 recipe), the same 40 facts' forgetting is much
    more reversible when other entities are unlearned in the same steps.
    - P(gold) 0.79 against 0.36; NLI gain +0.25 against +0.02.
    - Robust to the depth checks we can make: Basil near-matched; 11 of 12 per-fact matched pairs.
  - Unlearning the others alone changes the 40's individual facts substantially (±0.17 per fact,
    7 of 19 crisp spans broken, unrepaired by relearning), but not their mean P(gold).
  - The formal registered verdict is inconclusive, because of a check that measured an outcome.
- **What remains speculative:**
  - that this is an interaction rather than an artefact of the retain term (needs R0);
  - that it lives in the model state (H2 / H5);
  - any internal mechanism;
  - any link to Japanese or NPO.
- **Strongest evidence against our favourite explanation** (shared damage that relearning
  repairs):
  - unlearning the others damages nothing on average;
  - even allowing for a plausible retain lift, the additive prediction stays ≤ 0.51 against 0.785.

  For the surviving state account, the strongest evidence against is that NPO with 10 entities
  stays durable. It needs an auxiliary assumption.
  - **The toy cuts against every mechanistic reading.** The whole behavioural pattern (no
    visible spillover, durable alone, reversible together, super-additive drop) appears in a
    model linear in its parameters, with exactly additive updates and no retain term.
  - The pattern alone therefore says little about mechanism. Even a successful state-transfer
    result says "carried by the state", not *how*.
- **Next:** the state-transfer experiment (R0, S_R0, S_M40). It is one coherent causal question,
  "is the others' influence carried by the model state?", and it also fixes the depth confound
  and supplies the retain baseline.
- **Jobs:** 3 (plus a 1-epoch smoke); about 15 GPU-hours; about 16 h of wall time serially; half
  a day of code and registration. It needs your decision on storage (delete M40's U after S_M40
  starts, or free another 16 GiB).
- **If it succeeds** (S_M40 ≥ 0.65, S_R0 ≤ 0.50):
  - "the change that unlearning other entities makes to the model is sufficient to make later
    forgetting of the target reversible";
  - causal, for the state (L5, P(gold), one seed, English GD);
  - and the internal test of §6.5 becomes well-posed.
- **If it fails:**
  - **both durable:** the effect needs concurrent gradients. Adam state or same-step interaction
    becomes the lead, and the state account is rejected;
  - **S_R0 reversible:** M160 was a depth artefact, and the composition claim itself must be
    withdrawn;
  - **R0 lifts the 40:** "no spillover" was cancellation, and the factorial is re-read.
