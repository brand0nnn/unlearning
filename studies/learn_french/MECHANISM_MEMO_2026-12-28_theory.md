# Theory memo, 28 Dec 2026 (third): why unlearning becomes reversible

**Status.** Written 28 Dec, 16:00–17:30 SGT, **before any output of SET-04 (jobs 1473317–1473320) or
of the Japanese forget05 jobs (1438910, 1438912) existed.** Everything below is theory, existing
results and CPU toys. Toy results are sufficiency in a toy, never evidence about Qwen.
Tracker items: PRED-06 (Hypothesis I), GRAD-04 (toy), SET-06 (diagnostics), SET-04 (identifiability;
the identifiability table itself is `CAUSAL_FRAMEWORK_2026-12-28.md` §5).

**One-paragraph answer.** Recovery after benign relearning depends only on the unlearned state θ_U.
To first order it is the share of the readout's damage that lies in the directions benign
relearning's curvature restores. Source, timing, composition and per-example weighting can change
recovery only by changing that share, through three channels:
- which coordinates move (the mixture of examples, which under Adam includes how often each example
  appears in a batch);
- how long the retain term repairs shared directions during unlearning;
- state-dependent gradients.

Hypothesis I is not a new mechanism. Its content reduces to presence share plus a
state-dependence assumption, which is H2. An existing-data bound shows that "other-driven damage is
reversible" cannot by itself produce the composition effect: the 160's presence must change the
reversibility of the 40's **own** damage, or depth must explain it.

---

## 1. Hypothesis I, examined

### 1.1 Definitions

- **Parameters and readout.** Parameters θ. Fact j's French readout is ℓ_j(θ) = log P(gold_j) (mean
  token log-probability). Its forget-language example is f_j with loss NLL_j(θ).
- **The unlearning step, under SGD:**

  Δθ_t = η_t [ Σ_i m_i c_i(t) ∇NLL_i(θ_t) − ∇R(θ_t) ]

  - m_i: the row weight (mask);
  - c_i(t): the per-example method weight (GD 1; cap 1[NLL_i < τ]; NPO 2σ(β(log π_i − log π_ref,i)));
  - R: the retain loss.
- **Source attribution** of the parameter change (exact under SGD; additive by construction):
  - **own-driven** u_j^own = Σ_t η_t m_j c_j(t) ∇NLL_j(θ_t);
  - **other-driven** u_j^oth = Σ_{i≠j} (same);
  - **retain** u^ret.

  The gradient of the own term is evaluated at a state θ_t that every source shaped. So "own" means
  *whose loss supplies the gradient*, not *whose state*.
- **Readout attribution.** Along the actual path, Δℓ_j = Σ_t ∫₀¹ ∇ℓ_j(θ_t + sΔθ_t)·Δθ_t ds. This
  splits additively by source within each step. **The split is path-dependent.** With a nonlinear
  readout, the same final θ_U reached by a different order of pushes assigns the interaction term
  to different sources. Sequential vs concurrent is exactly such a change of order.
- **"Still present" (post-suppression)**, defined independently of recovery:
  - **forget-language presence:** π_j(t) = 1[p̃_j(θ_t) ≥ ½ p̃_j(θ_L)], where p̃_j is the
    forget-language answer probability. Post-suppression own updates are those with π_j(t) = 0.
  - **readout presence:** the same rule on French P(gold).
  - Both use the unlearning trajectory only. In Qwen, per-fact per-step values exist only for the
    French P of the 40 in SET-04's S arms (`depth_*.jsonl`). Per-example English losses were never
    logged per step, so English presence cannot be reconstructed for the existing runs.

### 1.2 What follows mathematically

**Proposition 1 (Markov reduction).** Benign relearning restarts with a fresh optimiser on fixed
data, so it is a map θ_R = Φ(θ_U) (stochastic only through its own seed). Recovery is therefore a
function of θ_U alone. A source or timing account can affect recovery only through the state it
produces. "Other-driven damage is reversible" is meaningful only as a claim about *where in θ_U*
that damage sits.

**Proposition 2 (linear response).**
- **Assumptions:**
  - the relearning loss Q is locally quadratic around θ_L, with θ_L optimal for Q (the relearning
    rows were learned in L);
  - relearning is gradient flow for time s;
  - the readout is linearised at θ_U.
- **Result:**
  - θ_R − θ_L = e^{−sH}(θ_U − θ_L);
  - recovery_j (log space) = ∇ℓ_jᵀ P Δ / ∇ℓ_jᵀ Δ, with Δ = θ_U − θ_L and P = I − e^{−sH}.
- **Splitting Δ by source:**

  recovery_j = Σ_src ω_j,src ρ_j,src
  - ω_j,src: the source's share of j's drop;
  - ρ_j,src = ∇ℓ_jᵀPΔ_src / ∇ℓ_jᵀΔ_src: its reversible fraction.

  ρ is set by geometry (the readout's gradient, the source's displacement, the span of H). The
  source label enters only through which displacement it produced.
- **Consequence for P(gold).** P(gold) adds the exp/σ nonlinearity. For a fixed reversible share,
  P-recovery falls with depth: z₀ = 2, half the drop reversible, depth 2 / 4 / 6 logits gives
  P-recovery 0.61 / 0.50 / 0.29. So **depth alone can lower P-recovery** (M160's overshoot).

**Proposition 3 (time reparametrisation).**
- **Claim.** Take gradient flow on an objective with **one** weighted term, c(t)∇NLL(θ). Any weight
  c(t) > 0 only rescales speed along the same state-dependent direction field. So GD, cap and NPO
  pass through the same states and are identical at matched depth, whatever the model's
  nonlinearity. A cap that binds before depth stops the run short (as capped GD-ja and GD-id did).
- **Consequence.** Differences at matched depth require one of:
  - ≥ 2 terms whose relative weights change over time (several examples, or forget vs retain);
  - an optimiser that is not a fixed-metric flow (Adam's normalisation with memory; momentum);
  - discretisation.
- **Check:** toy E1, GD / NPO / NPO-small 0.53 / 0.54 / 0.54.

### 1.3 What needs extra assumptions

Hypothesis I says damage driven by others, or by continued pushing after suppression, lands in
reversible directions. Its two parts need two separate assumptions. Neither follows from the
mathematics:

- **A-share** (for other-driven damage): the channels through which one fact's push reaches another
  fact's readout lie in the span relearning restores (range H).
  - If two facts share nothing specific, their coupling must pass through shared parameters.
    Whether relearning on *other authors'* data restores those parameters is an empirical
    property of the representation.
  - Same-entity coupling (Basil's other 19 facts) passes through an entity representation that
    relearning on other entities need not touch. That is durable other-driven damage (the toy's
    e channel; §1.5).
- **A-drift** (for post-suppression damage): an example's gradient rotates into range H after its
  answer is suppressed.
  - In any model whose output Jacobian is constant (linearised features, linear logits), it does
    not rotate. Post-suppression updates then have the same direction as earlier ones and differ
    only in size (Proposition 3).
  - Rotation needs state-dependent gradients. Candidates: a fact-specific route that saturates or
    switches off (a gate), or the softmax moving mass onto generic competitor tokens. The second
    was already falsified as necessary in toy run 3 (gold-logit descent keeps the pattern).
  - The gate was built into the new toy but never engaged (§2).

### 1.4 SGD vs Adam attribution

- **SGD:** Δθ splits exactly by source (above).
- **Adam:**
  - The update is u_t = −η m̂_t/(√v̂_t + ε). The numerator is linear in past gradients, so
    m_t = Σ_i m_i,t splits by source. The denominator v_t is built from (Σ_i g_i)², whose cross
    terms do not split.
  - **Conditional attribution:** given the realised preconditioner D_t = diag(1/(√v̂_t + ε)), the
    split is additive. But D_t itself depends on every source, so adding examples changes everyone's
    effective step size on shared coordinates.
  - **Counterfactual attribution** (masking: C, M40, M160, R0) is not additive. The 2×2 factorial
    with R0 measures the interaction; SET-04's R0 completes it.
  - **Operationally,** Adam is close to sign descent on coordinates whose gradient is consistent. A
    coordinate's movement then depends on the sign consistency and **appearance frequency** of its
    gradient, not on how many examples push it.
    - Full-batch toy: composition vanishes under Adam (A = C = 0.21) where SGD shows it (0.73 vs
      0.90).
    - Minibatch toy: a fact's own coordinates get gradient only when it is in the batch (0.8 of
      steps in a forget01-like set, 0.16 in forget05). Its specific share of damage falls from 0.31
      to 0.17 and a partial composition effect returns (+0.06 to +0.07).

### 1.5 Counterexamples to Hypothesis I

1. **Own-driven damage that is reversible: low anchoring.**
   - If the forget text does not reach the fact's specific route, its own push lowers the French
     readout only through shared parameters, which relearning restores.
   - GD-ja in forget01 is this case: the 40 drive their own forgetting and come back. The toy
     reproduces it from token overlap, with no fitted coefficient: ja (a = 0) recovers more than
     en (a = 0.5), 0.95 vs 0.90 SGD and 0.58 vs 0.21 Adam.
2. **Other-driven damage that is durable.** Same-entity facts couple through the entity
   representation; relearning on other entities does not restore it. Duplicated or paraphrased facts
   are the extreme case: an other-driven update identical to the own one is exactly as durable.
3. **The strongest counterexample, from existing Qwen data.** It is quantitative, and it is about
   composition itself.
   - **Data:** at step 63, C lowers the 40 by 0.311 in P(gold). M160 (the 40's own push on C's
     batches) lowers them by 0.237. M40 (the 160 alone) lowers them by −0.001.
   - Even counting the whole interaction as "other-driven", other-driven damage is at most
     0.311 − 0.237 = 0.074, i.e. 24% of the drop.
   - C recovers 0.785, i.e. 0.244 of P(gold). If other-driven damage were **fully** reversible, the
     40's own damage in C would still have to be ≥ (0.244 − 0.074)/0.237 = **72% reversible**,
     against 0.36 for M160 (deeper) and 0.43 for Basil near-matched.
   - **So the 160's presence must change the reversibility of the 40's own damage, or depth
     explains it.**
   - **Assumptions:** R0 = L; recovery adds across sources in P space (no source split is unique
     under a nonlinear readout); the drop decomposition at step 63 transfers to the stop. SET-04's
     R0 removes the first; S_R0 measures the 40's own reversibility at matched depth directly.

### 1.6 New mechanism, or a restatement?

| part of Hypothesis I | reduces to |
|---|---|
| "other-driven damage is reversible" | A-share = the presence-share / anchoring / collateral geometry (ρ_ji > ρ_jj). Already in the ledger; its additive form is falsified (M40 −0.001) and the bound above caps its contribution |
| "post-suppression damage is reversible" | overshoot (B2) plus A-drift. A-drift is a state-dependent gradient, i.e. H2 |
| "GD cap and NPO β work through it" | not distinguishable from the forget–retain balance over time (§2: the linear toy produces both directions with no rotation and no source effect) |

**Classification:** proposed mechanism, **reduced and withdrawn as a separate hypothesis.** Its new
content (state-dependent rotation) is H2. Its weighting claims are an instance of the balance
channel.

**My framework of this morning predicted that I gives BOTH DURABLE, opposite to H2.** That
prediction rested on path attribution, which Proposition 1 makes ill-posed for a state outcome.
It is withdrawn (dated, before any result). The balance channel does predict BOTH DURABLE, for a
stated reason: §3, prediction T1.

### 1.7 The existing counterexamples, checked against Hypothesis I and the reduced account

| case | Hypothesis I | reduced account (geometry + balance + state) |
|---|---|---|
| GD-id (anchored like en; P(gold)-fragile, generation-durable) | predicts en-like durability; misses the P(gold) fragility | needs a template/collateral channel: fragile P(gold) from shared template tokens, durable decisive tokens. Consistent with the toy's thresholded-readout divergence; not explained further |
| GD-jafr (Japanese with French names/spans: 0.36 vs ≥ 0.55 predicted) | silent | token-level anchoring: tokens present in the forget text stay down (L5 token result). Source plays no role |
| capped GD (more durable) | consistent (less post-suppression push) | consistent: a cap slows the run, the retain term repairs shared damage for longer (§2, E2/E4). Cannot be separated with existing runs (run length confounded) |
| NPO β 0.01 (fragile) vs 0.1 | consistent | consistent: small β keeps GD-like speed (toy NPO-small ≈ GD) |
| NPO LR (French column: every 2e-5 NPO cell comes back, every 1e-5 does not) | silent | **consistent and post hoc:** faster NPO, less retain repair time |
| likelihood vs generation | silent | toy E6 (Adam): a partly restored shared logit gives P(gold) recovery 0.21–0.58 with generation recovery 0 (the margin never crosses 0). A readout-threshold effect, not a source effect |

---

## 2. The minimal toy ladder (GRAD-04)

**Code:**
- `overnight/scripts/toy_channels.py`: predictions committed in 1c8fed9 before running.
- `toy_channels_batch.py`: predictions committed in 5b1d416 before running. One display-flag
  bug was fixed (design unchanged) and the script rerun once; logged in its docstring.

**Run logs:** in each docstring. **Toy sufficiency only.**

**World:**
- one decisive token + 4 template tokens per fact;
- channels: fact-specific u (optionally gated), entity e, shared answer w_s, shared template w_t;
- anchoring a from token overlap (en shares the name: 0.5; ja: 0);
- methods differ only in the per-example weight c_i(t);
- retain and relearning have their optimum at L.

| ingredient | question | result | necessary? |
|---|---|---|---|
| A. one weighted term (E1) | GD vs NPO at matched depth? | identical (Proposition 3), linear and gate, SGD and Adam | — (the null) |
| B1. forget–retain balance over time (E2; E4 linear) | GD vs NPO; NPO β | GD > NPO-sat (SGD 0.43 vs 0.31; full world 0.90 vs 0.48, NPO needs 670 steps vs 47). NPO-small ≈ GD. **Same in the linear model:** my prediction "linear: no difference" falsified | **sufficient** for both weighting directions; no gate, no rotation, no source effect |
| B2. mixture across examples, no retain (E3) | GD vs NPO | no difference (0.93 vs 0.93): homogeneous examples reduce to one term | not sufficient here |
| C1. full-batch Adam (E4, E5) | composition | removes it (A = C = 0.21); GD − NPO shrinks to +0.05 | Adam is an *obstacle* to aggregation-based composition |
| C2. Adam + minibatch frequency (B1–B3) | composition | partial: C − A = +0.06/+0.07 (registered 0.10 not met); specific share 0.31 → 0.17; M160 < C | appearance frequency is a sufficient Adam route for the direction, not the size |
| D1. gate saturation (E3, E4, E7) | GD/NPO via post-suppression rotation | **never engaged:** no fact's gate closed before depth; gate = linear in every run | untested (premise failed). Under SGD, aggregation puts ~90% of the drop on shared coordinates, so the specific route never runs out |
| D2. thresholded generation readout (E6) | likelihood–generation divergence | Adam: P(gold) recovery 0.21 (en) / 0.58 (ja) with generation 0; SGD: none | sufficient for a divergence; fails to give ja's higher generation recovery |
| E. sequential state transfer (E5, B6) | S_M40 vs S_R0 | SGD: none (0.26 vs 0.24): stage 2's retain term repairs the transferred shared damage. Adam: transfer (0.30 vs 0.19), carried by a **visible** head start (the 160 lowered the 40 by 0.18; 115 vs 155 steps) | optimiser-dependent |

**Answers to the questions asked:**
- **GD vs NPO at matched depth:** yes, through the balance-over-time channel, in both the linear
  and the gated model.
- **The same assumptions for composition:** only partly.
  - Under SGD composition comes from aggregation on shared coordinates, and always with **visible
    spillover** (M40 −0.16 to −0.22). Qwen has none (−0.001), so the toy fails the real constraint.
    Its M160 also needs ~10× C's steps; Qwen's M160 forgets almost as fast as C. In Qwen the 40's own
    push does most of the work, consistent with §1.5.
  - Under Adam aggregation disappears, and frequency gives only part of the effect.
- **Language without per-language coefficients:** yes for the P(gold) direction (anchoring from token
  overlap). The generation difference is not reproduced.
- **Cap and NPO β directions without fitting:** NPO β yes (balance). The cap is untestable here:
  with homogeneous examples it binds on every example at once and never reaches depth.
- **Likelihood–generation divergence:** yes, from a thresholded readout (Adam).
- **Where the explanation fails:**
  - a visible-spillover requirement for composition;
  - no Adam-robust composition of the right size;
  - no ja generation advantage;
  - the gate inert;
  - every effect depends on a shared channel that relearning restores (an assumption, A-share).

**What the toy did NOT establish:**
- any Qwen mechanism;
- that gate saturation or post-suppression rotation matters;
- a composition effect under Adam of the real size;
- composition without visible spillover. Toy runs 3–4 of the mask memo get that only with saturated
  readouts.

---

## 3. Theory-based predictions for SET-04 (written before any output; NOT registered; never used to re-read the registered verdict)

| ID | mechanism | predicted outcome | signature in D0–D3 |
|---|---|---|---|
| T1 | balance over time, no visible head start (Qwen's M40 −0.001) | BOTH DURABLE, or S_M40 only slightly above S_R0 | S_M40's stage 2 partly undoes Δ_160: cos(Δ_S(S_M40), Δ_160) < 0; retain NLL falls in S_M40's first steps |
| T2 | hidden head start (H6) | S_M40 above S_R0, and in **fewer steps** | D1: lower non-first-token gold log-prob/margins at M40U with equal P40; D0: steps_to_depth(S_M40) < steps_to_depth(S_R0) |
| T3 | state-dependent rotation (H2) | S_M40 above S_R0; steps not necessarily fewer | D2: cos(g, Δ_160) higher at M40U, paired cos < 1 in M40's most-changed layers; D3: cos(Δ_S(S_M40), Δ_160) > cos(Δ_S(S_R0), Δ_160), undo(S_M40) > undo(S_R0) |
| T4 | depth (M160's overshoot) | BOTH REVERSIBLE | S_R0's steps ≈ M160's ~66 |

**My weights before data:** unchanged from the registration (state transfer 0.3, both reversible 0.35,
intermediate 0.2, both durable 0.15). The bound of §1.5 and T1 make me no more confident of state
transfer.

---

## 4. Diagnostics: implementation and validation (SET-06)

- **Verified independently:** `score_f05_state.py` computes the behavioural verdict only. No D3
  sketch geometry is computed anywhere. The registration placed it "in the scorer".
- **Implemented:** `forget05/diag_f05_state.py` (CPU, separate; the scorer is unchanged).
  - It computes every registered D0–D3 quantity with the registered definitions, plus pairwise
    cosines, per-group norms, relative sizes and ‖Δ_S‖ per unit of drop.
  - Each section reports its missing inputs and goes on.
  - Undefined values are None: zero denominators, and updates below the fp32 resolution floor of a
    difference of two checkpoint sketches (relative size < 1e-5).
  - Dated note: `forget05/registration_note_f05_state_2026-12-28.md` (location changed, definitions
    unchanged, conventions declared before data).
- **Validation** (`test_diag_f05_state.py`, 17 tests passing). Synthetic checkpoints with known
  relationships go through the real path (safetensors → `diag_state.cmd_sketch` → analysis):

  | case | target | tolerance |
  |---|---|---|
  | non-collinear updates | cos 0.3, 0.6 | 0.03 |
  | orthogonal updates | cos 0 | 0.03 |
  | partial reversal | undo 0.4 | 0.03 |
  | complete reversal | undo 1.0 | 0.03 |
  | sign | cos −0.2 | 0.03 |

  - Per-group norms sum to the whole-model norm.
  - A near-zero update (10⁻⁹ relative) and a 10⁻⁶-scaled S update are flagged unresolved; a zero
    update is undefined.
  - The results survive deleting the checkpoints (only the sketches are needed).
  - Missing and partial files are handled.
  - **Estimator accuracy:** per-tensor cosine RMS error (k = 64, d_in = 4096) is 0.009 for full-rank
    updates, 0.028 for rank 8 and 0.066 for rank 1. Adam updates are close to full rank. Per-example
    gradients (D2's paired cosine) are low rank: read them per layer group with that noise in mind.
  - fp32 storage alone gives an "orthogonal" pair a cosine of −1.5e-4.
- **The smoke validation compares M40U − L with itself.** Cosine = 1 by construction. It checks only
  three things:
  - the pipeline (names, Ω reproducibility, file formats);
  - the norm estimate for one Adam-type update;
  - that the sketch and exact code agree on that update.

  It establishes nothing about inner products of distinct updates, signs or low-rank structure. Those
  come from the synthetic tests and from the R0 job's validation of ⟨Δ_160, Δ_R0⟩ (two distinct
  updates).
- **Survival of inputs.** Every input of the registered analysis is written to `results/` before the
  checkpoint it comes from is deleted:
  - sketches of L, M40U, C_U, R0U, R0R and each S arm's U and R;
  - `d1`/`d2`, the mean-gradient sketches, `validate.json`;
  - steps/depth/status files.

  Deletion is by exact path, after `set -e` has guaranteed that the sketch step succeeded. C_U is
  read, never deleted.
- **One operational risk (no data loss).**
  - Home is at 359.0 GiB (367,612 MiB, measured 15:50 today). The approved jobs add ~4.5 GiB of
    sketches before S_M40's home check (ceiling 364 GiB, fixed in the submitted script). That leaves
    a margin of ~0.5 GiB against any other growth of home by other jobs or agents.
  - If it is exceeded, S_M40 exits (code 3) **after** its unlearning run, before sketching. Its U
    checkpoint stays on scratch and nothing is deleted. The arm resumes from that checkpoint on
    resubmission, but that needs your approval.
  - Remedy options are in the report; I have changed nothing.

---

## 5. What SET-04 can and cannot identify

See `CAUSAL_FRAMEWORK_2026-12-28.md` §5 (identifiability table per outcome). In short:
- SET-04 separates *state* from *concurrency*. It cannot separate state-carried rotation (H2) from
  hidden margin (H6) behaviourally; D0–D2 can only weigh them.
- It cannot separate depth from schedule restart in BOTH REVERSIBLE.
- It cannot show that C uses the same route.

---

## 6. The most important unresolved causal question

**Does the presence of the other facts change where the 40's *own* update lands relative to what
benign relearning restores, and through which channel?**
- the model state (H2 / H6);
- the concurrent optimiser statistics (Adam normalisation and appearance frequency);
- the forget–retain balance over time.

The existing-data bound (§1.5) says this, not reversible other-driven damage, is what composition
needs. SET-04 tests state against concurrency. The balance channel is confounded with both and is
the cheapest to test next. Its decisive test is a pair of S arms without the retain term, but only
if SET-04 leaves state vs balance open.

## 7. Addendum (28 Dec, evening, before any SET-04 or Japanese output): is forget–retain balance worth more theory?

Written after the paper-thesis review ([PAPER_THESIS.md](PAPER_THESIS.md)). Nothing above is changed.

**Balance, stated so it can fail.** Durability falls as the retain term gets more of the run in which to
repair shared (reversible) damage, relative to the forget pressure on the target. That happens with a
lower forget weight once a fact is forgotten, a longer post-suppression phase, or less forget pressure
from other facts.

### 7.1 Reconciliation with the existing data

| evidence | balance predicts | observed | verdict |
|---|---|---|---|
| LR swap (ja 12 epochs, en 23) | nothing under gradient flow: a learning rate (and any schedule) only rescales time for the whole vector field | gap kept | uninformative about balance; it *is* what flow predicts |
| fixed budget, 12 epochs | — | ja not at depth | uninformative |
| GD cap 4.5 | forget weight vanishes once forgotten → durable | +0.19 / +0.22 vs 0.34–0.40 | consistent; run length confounded (19–20 vs 12 epochs) |
| NPO β 0.1 vs 0.01 | earlier saturation at 0.1 → durable | −0.23…+0.01 vs +0.66 / +0.65 | consistent; β 0.01 overshot and stopped at epoch 7 |
| NPO 1e-5 vs 2e-5 | nothing under flow | every 2e-5 cell comes back | not explained by balance in flow. Needs Adam or discretisation, or the language confound (the cells differ in language too) |
| forget01 → forget05 (en, same 40) | 160 more forget terms → smaller retain share → reversible | 0.34–0.40 → 0.78 / 0.79 | consistent; steps per epoch, warmup and the 160's retain membership also differ |
| C vs M160 (same batches) | C has 5× the forget pressure → reversible | 0.785 vs 0.36 | consistent (PAPER_THESIS first draft said the opposite; corrected) |
| GD-ja vs GD-en, forget01 | ja's longer run gives more retain repair → durable | ja reversible | **contradicted**, unless the retain term repairs only in its own language (ja retain, French target) |
| jaretfr (French retain) | the auxiliary predicts durable | +0.92 | **contradicts the auxiliary** (one seed; failed its selectivity check) |
| GD-id | same run length as en → like en | P(gold) +0.66, NLI +0.24 | not explained (a readout split, not a balance difference) |
| NPO forget05 (en, ja) | saturation → durable | durable | consistent |

**What it could explain:** the weighting directions (E4) and the composition direction (E5) with one
optimisation-level variable. That would unify two of the paper's three variables, and it would
suggest a lever (the retain schedule).

**What it cannot explain:**
- the language effect without an auxiliary that jaretfr contradicts;
- the GD-id likelihood–generation split;
- the NPO learning-rate cells under flow.

**Meaningful contribution?**
- Only if it survives one decisive test: matched-depth S arms with and without the retain term.
- Every consistent row above also moves run length or depth, so the existing data cannot confirm it.
- **Decision:** no further theory. Propose the retain-off pair only if SET-04 returns BOTH DURABLE,
  through §4a, with approval.

### 7.2 Qualifications of the 72% bound (§1.5)

1. **R0 = L** is assumed. If retain-only training moves the 40, "own damage" is mis-based. SET-04's
   R0 measures this.
2. **Readout space.** The bound is in linear P(gold).
   - Redone on log P(gold) means (indicative; means of P, not per-fact log means):
     - C's drop is ln(0.700/0.389) = 0.588;
     - M160's at step 63 is ln(0.700/0.463) = 0.413, so other-driven damage is ≤ 0.175 (30%);
     - C recovers ln(0.633/0.389) = 0.487 (83%);
     - own damage must then be ≥ (0.487 − 0.175)/0.413 = **76% reversible**.
   - The conclusion does not depend on the readout space.
3. **Depth dependence.** By Proposition 2, P-recovery falls with depth for a fixed reversible share.
   - M160's 0.36 was measured deeper (0.284) than C (0.389). Basil, near-matched, gives 0.43: still far
     below 0.72–0.76.
   - The comparison is still not like-for-like. S_R0 is.
4. **Source split.** The split is not unique under interaction. Counting the whole interaction as
   "other" is the choice most favourable to the explanation being tested. If recovery itself is
   non-additive, "the 40's own reversibility in C" is undefined. The bound then reduces to the claim
   that C's end state is not the sum of M160's and M40's in what relearning restores, which is the
   non-additivity claim itself.
5. **Single seed** for M160 and M40; the forget01 seed spread is 0.06.

### 7.3 Continuous flow vs the runs we have

**What the Propositions assume.** Proposition 3 and the LR-invariance used above assume gradient flow.
The runs instead use:
- AdamW with fresh moments;
- batch 32 with masked rows;
- 7 steps per epoch, 63 steps, warmup.

**Under Adam:**
- **Single term:** a scalar per-example weight on a single term is largely cancelled by
  normalisation, up to ε and moment lag. Weighting a single term is therefore even less able to
  matter than under SGD.
- **Several terms:** Adam normalises the *sum* per coordinate. The relative weights of forget and
  retain still matter, but each step's size per coordinate is bounded by the LR, so "time" ≈ steps × LR.
- **Toy evidence:** Adam reduced composition differences in the toy (§2).

**Discretisation:**
- adds O(η) implicit gradient-norm regularisation, which flow ignores;
- at LR 5e-6 its size is unknown without curvature estimates.

**What survives:**
- the *qualitative* statements;
- "LR alone should not matter";
- "a single weighted term cannot separate GD from NPO".

None of the magnitudes survive.

**Evidence on the flow approximation:**
- the LR swap fits it;
- the NPO LR cells contradict it, or are confounded.

### 7.4 Gradient rotation under multiclass softmax (H2's assumption)

**Logit space.** For an answer token y with softmax p, the ascent gradient in logit space is e_y − p.
- As p_y → 0, its norm tends to √(1 + ‖p_{−y}‖²) ≥ 1. Plain GD keeps pushing, which is why the cap
  and NPO change anything.
- Its direction becomes e_y − p_{−y}. That direction stops rotating once one substitute token
  dominates p_{−y}.
- After suppression, continued ascent therefore widens the margin between y and the substitute
  along a nearly fixed logit direction. That is H6's margin, not rotation.
- Rotation in logit space needs the substitute distribution to keep changing.

**Parameter space.** Rotation arises through the logit Jacobian J(θ), i.e. representation change.
Softmax alone does not supply it. So H2 is an assumption about J(θ), not a consequence of the loss.

**Teacher forcing.** Later answer tokens are teacher-forced, so their gradients do not depend on
what the model would generate.

**Toy evidence.** The linear toy produced the GD–NPO difference with a fixed J. Rotation is therefore
not necessary for objective differences, at least in the toy.
