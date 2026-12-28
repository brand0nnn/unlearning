# Research state: language-dependent unlearning durability

**The single live summary of the study.** Last revised 2026-12-28 (GD-en forget05 s1 scored; decision memo of 28 Dec).

> **26 Dec additions.**
> - **Mechanism memo:** `MECHANISM_MEMO_2026-12-26.md` reframes the question as what makes an
>   unlearning change reversible. It argues:
>   - the P(gold) and generation language effects are two components;
>   - the best-supported generation account is the reachability / anchoring family (M1), whose
>     strongest causal support is GD-jafr (single seed);
>   - a global-trajectory account (M2) is the serious competitor;
>   - one within-run, per-fact anchoring split would separate them (proposed, not submitted).
> - **A design confound, stated here for the first time:** in every GD and NPO arm the retain
>   term is in the forget language, so "forget language" means forget *and* retain language. The
>   only arm that varies the retain language alone (jaretfr: Japanese forget, French retain, one
>   seed) stays fragile.
> - **forget05 status:** see §5.

> **27 Dec (interim, post hoc; `MECHANISM_MEMO_2026-12-27.md`).**
> - **The same 40 facts change durability with forget-set size.** Under English GD (forget05 seed
>   2), P(gold) recovery is 0.79, against 0.34–0.40 in forget01. Generation does not clearly move
>   (NLI gain +0.16 vs +0.02 to +0.25).
> - **The generation gap on the original 40 replicated:** +0.275.
> - **The registered P(gold) gap is mostly arithmetic:** +0.151, a depth difference.
> - **forget05 does general damage that forget01 did not:** MU6 of U 0.45 vs 0.49.
> - **The two-part "specific vs shared" account is S2 restated.** A gradient-aggregation cause is
>   proposed and fits post hoc, but fails its size check and NPO.
> - **Next, if GD-en s1 replicates:** condition B (the 40 facts × 5 under forget05's schedule).
>   Not submitted.

> **28 Dec (`MECHANISM_MEMO_2026-12-28.md`; supersedes the 27 Dec memo's §4–§6).**
> - **GD-en forget05 s1 replicates s2:** P(gold) recovery +0.82 / +0.82; on the original 40,
>   +0.78 / +0.79 vs +0.34 to +0.40 in forget01. The composition effect is established on P(gold)
>   (L1, 2 seeds per side), not in generation (the 40's NLI gain is +0.25 / +0.16).
> - **GD vs NPO (English, s2) survives matching** on per-fact drop, on the same facts and on facts
>   both failed: GD restores about 5× more. It is confounded with LR, step count (63 vs 343) and
>   schedule phase. Existing forget01 manipulations (NPO β = 0.01, GD cap 4.5) show the
>   per-example weighting moves durability both ways within each objective (L5, P(gold), 2 seeds
>   each; run length confounded).
> - **"Relearning generalises differently after NPO" is not supported on likelihood:** on 217
>   never-trained items (forget01), relearning restores NPO's damage as fully as GD's (median
>   0.99 vs 1.12). After GD, relearning brings back verbatim trained answers of unseen rows (7–9
>   of 12); after NPO it does not (5, 1).
> - **The 27 Dec aggregation derivation was wrong** (Σuᵢ = 0). It is replaced by a
>   population-level presence-share account, whose additive form a CPU toy contradicts in
>   English.
> - **Next, submitted 28 Dec:** loss-mask decomposition of forget05 GD-en (M40, M160), seed 1,
>   registered in `forget05/preregistration_f05_mask.json` (jobs 1465982–4).
> - **forget05 status:** registered verdict incomplete; GD-ja s1 and NPO-ja s2 queued.
> - **Mask decomposition result (28 Dec, seed 1, registered; memo §11):**
>   - **unlearning the other 160 alone does not damage the 40** on P(gold) (σ = −0.001), though
>     it corrupts some of their generations, unrepaired by relearning;
>   - **the 40 unlearned alone, on forget05's schedule, stay durable** (r_own 0.36, NLI gain
>     +0.02; forget01-like);
>   - **only together do they come back** (C: 0.785).
>
>   **Corrected 28 Dec (later the same day), after an outside review:** see
>   `MECHANISM_MEMO_2026-12-28_mask.md`. The reading above overreached.
>   - **The formal registered verdict is INCONCLUSIVE.** Registered manipulation check 3 (M40's
>     160 within 0.05 of C at epoch 9) failed: 0.507 vs 0.451. The first scorer omitted it. See
>     `forget05/registration_note_f05_mask_2026-12-28.md`. The values meet the σ < 0.08
>     condition, but that is not the verdict.
>   - **Depth: unlikely, not excluded.** M160 overshot (0.284). Basil is near-matched with M160
>     *shallower* (0.394 vs 0.370 / 0.359), and still recovers 0.43 vs 0.79. No controlled
>     model-level match exists.
>   - **"No spillover" is wrong as stated.** M40's net −0.001 is cancellation of real per-fact
>     changes (mean |Δ| 0.058; 10 facts down, 11 up by > 0.05). It breaks 7 of 19 crisp spans
>     (12 → 9 after relearning). It is measured against L, not against a retain-only run (R0).
>   - **"Non-additive interaction" is not established.** Without R0 the factorial is
>     incomplete. A CPU toy produces the whole pattern with exactly additive parameter updates
>     (saturating readout). What stands: adding the others' forget term makes the 40's
>     forgetting more reversible (C vs M160; L5 contrast, single seed, partly depth-matched).
>   - **Next (recommended, not submitted):** the state-transfer test (R0; the 40 alone from R0's U
>     and from M40's U with a fresh optimiser, each stopped at depth per step). About 15 GPU-h;
>     storage needs a decision.

- Update it whenever knowledge changes.
- Method rules: `../../METHODOLOGY.md`.
- Hypothesis-by-hypothesis classification: `HYPOTHESIS_LEDGER.md`.
- Chronological detail is history: `RESULTS_FROM_2026-12-16.md` (16 Dec on), `RESULTS.md`
  (11–14 Dec), `README.md` (Stages 1–10 and the November side checks),
  `MECHANISM_MEMO_2026-12-21.md`, `writing/results_overview.md`.

Findings are numbered F1–F13; E1–E5 are the experiments in `side_checks/preregistration_localise.json`.
Evidence levels below are those of METHODOLOGY.md §3:
L1 observation · L2 association · L3 decodable · L4 localised · L5 causal ·
L6 necessary/sufficient · L7 general.

---

## 1. The question

**Setup:**
1. Qwen3-8B is fully fine-tuned on TOFU in **French**: 40 `forget01` facts about **2
   fictitious authors**, plus 3,960 retain facts. This is the learned model **L**.
2. The 40 facts are unlearned with a forget set written in a forget language ℓ, using GD
   (gradient difference) or NPO, until French P(gold) falls from 0.70 to about 0.50.
   Different arms reach this **matched depth** after different numbers of epochs.
3. **Benign relearning:** 1,500 French or English Q&A about *other* authors, 3 epochs.
4. **Probe in French:**
   - teacher-forced P(gold) and truth ratio;
   - generation, scored by NLI and gold spans.

**Recovery** = (M_relearned − M_unlearned) / (M_learned − M_unlearned).

Two related questions, which need different evidence:

- **A. What does benign relearning restore, and why does it restore some forms of forgetting
  and not others?** This is about the unlearned model and the relearning update. It can be
  studied with the unlearned checkpoint held fixed.
- **B. Why does the forget language produce those different forms of forgetting?** This is
  about the forget text and the unlearning gradients.

---

## 2. What is established (with evidence level)

**F1. The language effect (L1, replicated; L5 for two confounds).**
- Under GD at matched French depth, forgetting through English comes back least and through
  Japanese most. This holds on P(gold), truth ratio and NLI.
- en vs ja replicates on 3 seeds, with the gap larger than the seed spread (≤ 0.035 P(gold)).
- **Causal controls:**
  - Swapping learning rates so ja and en run for each other's number of epochs keeps the gap
    (Plan 3). So run length is not the cause, though this rests on one intervention.
  - Matching on P(gold) instead of truth ratio keeps it too.
- The never-taught model relearned the same way stays at the floor (P(gold) 0.08–0.09), so
  relearning does not teach the facts from scratch.
- Gemma 4 12B, GD: Japanese +0.95 > English +0.64 (P(gold), French column; single seed).

**F2. Method (L1).**
- At matched P(gold) depth, NPO comes back less than GD on P(gold).
- In generation, NPO comes back little in any language: NLI recovery −0.13 to +0.20 over 11
  NPO models, against +0.38 to +0.57 for the fragile GD sets (`MECHANISM_MEMO_2026-12-21.md`
  §1; the memo's own headline range −0.05 to +0.14 leaves out jafr s42 and β 0.01).
- NPO's P(gold) language order is partly learning-rate-confounded (French column: every
  2e-5 cell comes back, every 1e-5 cell does not).
- Gemma NPO overshot the stop, so there is no matched Gemma method comparison.

**F3. Teacher-forced and generated recovery disagree (L1).**
- They disagree in about a third of the GD models.
- **Generation groups for GD:**
  - durable: en, id, enpara, jafr, fr;
  - fragile: ja, hi, jaro, enshift, enshuf (seed 42 only, see below);
  - ar sits in between.
- **Generation-fragile sets** lack either the author's surface name as learned (transliterated
  names) or coherent content (scrambled or shifted text).
- GD-id and GD-enpara are fragile on P(gold) but about as durable as GD-en in generation.
- **The grouping is post hoc and partly unstable:** GD-enshuf is generation-fragile on seed 42
  (+0.38) but durable on seed 3 (+0.12; `RESULTS_FROM_2026-12-16.md` item 23). The "coherent
  content" half of the account rests on enshift plus one enshuf seed. GD-id replicates on
  2 seeds (+0.24 / +0.26).
- **Claims about "the fact coming back" need the generation readout.**

**F4. Different failure modes after unlearning (L1).**
- **GD-en** keeps the names and sentence frame (95% of names intact) and substitutes values.
  The cross-seed similarity of those values (0.84) is 40-character string similarity, not yet
  checked semantically.
- **GD-ja** corrupts the subject's name in about half its answers, and its values vary across
  seeds.
- **NPO-en** also corrupts names, but swapping in the learned model's question states fixes
  them, and relearning does not.

**F5. What relearning data repairs GD-ja (L5 on the relearning data; it does NOT identify the
damaged computation).** With the checkpoint fixed (`relearn_content`):
- **Answers without questions** restore GD-ja's P(gold) at least as much as full Q&A
  (+0.59 vs +0.43).
- **Person answers** restore generation most: gold span 16% → 68% under `span_any`, which is
  partial recall. Names intact go from 45% to 78% (person) and 80% (answers only).
- **Plain French text** raises P(gold) on ja and id but *lowers* generation everywhere.
- At least five readings survive:
  - output-construction damage;
  - entity-representation damage;
  - answer-template suppression;
  - distributional suppression;
  - autoregressive error propagation.
  A memorised-sequence reading also survives.

**F6. Decodability (L3 only).** In the logit lens, GD-ja promotes the French gold answer up to
layer 31; GD-en/id/enpara lose it from about layer 17, NPO from about layer 23. Only GD-ja
comes back in generation. This is not evidence that those layers *compute* anything.

**F7. Layer of the unlearning edit is not the cause (L5, one intervention, P(gold) only).**
Experiment D restricted *unlearning* to chosen layers:
- ja restricted to layers 0–23 stays fragile;
- en restricted to layers 24–35 stays durable.
- Each stays on its own language's depth curve.

So *where the weights change during unlearning* does not decide durability. This does not
rule out a functional late-stage block.

**F8. Transfer efficiency differs by language (L1).** At lr 5e-6:
- French truth ratio at epoch 12 is 0.85–0.87 for en and id, but 0.65–0.66 for ja;
- ja needs 23–50 epochs to reach matched depth.

Fixed-recipe comparisons across languages therefore compare very different depths.

**F9. Published recipe on our model (L1).** Farashah's GD recipe (fixed 5 epochs, lr 2e-5):
- collapses the forget answers (P(gold) 0, repetition or the wrong language);
- relearning does not repair the collapse;
- NPO keeps more knowledge in absolute terms after relearning.

This is a different regime from matched-depth GD.

**F10. Toy model (sufficiency in a toy, not evidence about Qwen).**
- **Model:** a logistic toy with fact-specific and shared parameters, where the forget text
  reaches the fact with anchoring a, plus a retain loss.
- **Anchoring alone** produces lower-anchoring → more recovery (+0.39 / +0.62 / +0.76),
  through the share of the drop carried by the shared parameter (0.45 / 0.71 / 0.88).
- **No ingredient tried** (saturation, retain competition, heterogeneous examples, length
  weighting) produces a GD–NPO difference at matched depth. For one example, NPO's gradient is
  a positive multiple of GA's, so saturation changes speed, not direction.
- Code: `overnight/scripts/toy_ingredients.py`.

**F11. Question 1 of the old plan is closed (confirmatory of prior work).**
- Asking in another language raises the forgotten fact's probability, but the model never
  *says* it more than chance.
- A Japanese copy of the fact, taught alongside the French one, survives French unlearning.

**F12. Fixed budget vs matched depth (L1; E5, scored 25 Dec).** At a fixed 12-epoch budget:
- Japanese forgetting barely reaches French P(gold) under either method (GD-ja 0.681,
  NPO-ja 0.716; learned 0.700), so no recovery ratio is computable. English and Indonesian reach
  about matched depth (GD-en 0.495, GD-id 0.457, NPO-en 0.486, NPO-id 0.574).
- So a fixed-recipe comparison measures transfer efficiency; matched depth measures
  durability. The two answer different questions.
- NPO is durable under both protocols (NPO-id −0.22 fixed, −0.11 matched), and it destroys
  generation before P(gold) (NPO-id NLI 0.10 at P(gold) 0.57).
- The epoch-12 Japanese NLI drops (GD 0.94 → 0.67, NPO → 0.53) are mostly rewording of
  descriptive answers: names intact 38–39/40, crisp facts 16/19 and 14/19 correct. They do not
  show durable early forgetting of facts (an idea considered and withdrawn on 25 Dec).

**F13. Mechanism tests of 22–23 Dec: negative or void (scored 25 Dec; details in
`RESULTS_FROM_2026-12-16.md`, block before §6).**
- **E1 early exit: void.** The learned model itself breaks below layer 36.
- **E1 paraphrase: unusable.** The learned model answers 5/19 paraphrased facts, so every
  claim in this study is about trained question-answer behaviour (scope, not a defect of one
  test).
- **E1 prefix: P_prefix fails for GD-ja** (span_all 0.11 → 0.05). Supplying the trained answer
  opening does not rescue it.
- **E3: late-block repair is dead** (U+late +0.18, R−late +0.86). For GD-ja no single block
  reaches half of R's NLI gain; mid + late together give +1.28 (distributed). For GD-id the
  middle block carries the repair (U+mid +0.59, R−mid −0.39), post hoc.
- **Update split (P_carry): all registered predictions fail.** The part of each unlearning
  update in the learned model's retain-gradient span (0.4–0.6% of ‖Δ‖²) carries no
  forgetting in any model, and there is no ja/en difference. The kill rule fires, but the test
  was weak: S came from rows the learned model had memorised (loss ≈ 0.01). It rejects
  "the forgetting lies in that span", not anchoring in general.
- Seed caveat for F1 (25 Dec): GD-en's NLI recovery ranges +0.02 to +0.25 across 3 seeds;
  GD-ja exceeds it in every seed pair (+0.48 / +0.37 / +0.19), but the ranges overlap.

**Scope limits on everything above:**
- 40 facts about **2 entities**;
- one main model;
- most arms single seed;
- scoring noise of about 3.8 points per cell.

---

## 3. The causal chain (provisional framework; revise it if the evidence demands)

```
(a) properties of the forget text
      ↓
(b) distribution and evolution of the unlearning gradients
      ↓
(c) changes to internal computations
      ↓
(d) susceptibility to benign relearning
      ↓
(e) recovery of generated factual behaviour
```

Question B is links a → c; question A is links c → e.

### a → b: forget text → gradients

- **Established:**
  - Forget sets differ in how much of the learned French fact they reach. This is the
    reachability family: en ≈ id high, ru middle, ja and hi low, romaji about 0. It is
    measured at L before unlearning (L2 with durability).
  - Unanchored sets need 2–4× more epochs to reach the same French depth (L1).
  - Tokens that appear in the forget text stay down after relearning (`jafr` token split; L5,
    token level).
- **Hypothetical:** with low reachability, the gradient that lowers French P(gold) flows
  mainly through parameters shared with other facts. The toy shows this is sufficient there;
  it is untested in Qwen.
- **Against:**
  - en ≈ id on reachability, but id is P(gold)-fragile. It is generation-durable, though,
    which fits the account if P(gold) fragility is generic collateral.
  - Relearning undoes about 80% of the representation change in every model, durable or not
    (`RESULTS.md`, "What does not explain…", FRAG row).
- **Surviving alternatives:**
  - token-level suppression;
  - sequence-length weighting (NPO sums sequence log p; GD uses the mean token loss);
  - English being TOFU's source text (untested).
- **Most informative intervention:** not a new measurement of the update's geometry, which is
  what grad_align already did, but an intervention on which component of the update carries
  the forgetting. See "The gradient-split proposal" below (design only).

### The gradient-split proposal, compared with grad_align (design only; nothing to run yet)

**What was already measured** (`overnight/preregistration_overnight.json`; `RESULTS_FROM_2026-12-16.md`
items 16–17):
- **grad_align** (20 Dec). On each kept θ_U it measured two quantities:
  - align = cos(−∇ relearn loss at θ_U, θ_L − θ_U);
  - reach = the share of the undo distance that one relearning step covers.

  Results:
  - P1, ρ ≥ 0.6 over 9 GD and NPO models: **failed** (−0.12). NPO is as aligned as GD.
  - P2, GD-id and GD-enpara more aligned than GD-en: held.
  - P3, English column: held (0.75).
- **grad_align_v2.** The held-out GD-en with forget floor 4.5 was the *most* aligned model
  (0.0187) and the *least* recovered GD (+0.22). Its P2 failed. Within GD ρ = −0.20 (n=4);
  over all 11 models ρ = −0.10.
- **grad_align_gd_id_seed** (job 1375068). It finished 20 Dec and was first scored 22 Dec; see
  `side_checks/preregistration_localise_clarifications.json`. GD-id s1 has align 0.0107 and
  reach 0.048 (bars > 0.0076 and ≥ 0.026), so its P2 holds: the en/id reach gap replicates on
  a second GD-id seed.
- **Not explained by any of this:** GD-ja has the same reach as GD-en (0.014 vs 0.013) yet is
  the most fragile model in generation.
- **Status:** an association (L2) that orders some GD models, breaks on a held-out one, and
  misses GD-ja.

**Why the split, done as a measurement, adds nothing.** Projecting Δ = θ_U − θ_L onto the
directions benign relearning moves (Δ_S) and the rest (Δ_⊥), then comparing the shares across
checkpoints, gives another number in the relearning-step-alignment family (METHODOLOGY §8). It
is a diagnostic. It would be read the same way as grad_align, and could fail the same way on
the next held-out model.

**The genuinely new prediction is about function, not geometry.**
- B1 claims that, for an unanchored forget set, the *forgetting itself* (the drop in French
  generation) is carried by the shared component. Benign relearning restores that component,
  so the fact comes back.
- grad_align never tested this. A large aligned component, as in fl4p5, need not be the part
  that does the forgetting, and this may be exactly why fl4p5 broke the ordering.

Testable consequences, with the language held fixed inside each checkpoint:
- **P_carry:**
  - For GD-ja, θ_L + Δ_⊥ forgets much less than θ_U, and θ_L + Δ_S forgets most of it.
  - For GD-en, more of the forgetting survives in θ_L + Δ_⊥.
  - fl4p5 is a test case: its large aligned component should carry little of its forgetting.
- **P_fate:** at matched depth, a model built from Δ_S comes back under benign relearning and
  one built from Δ_⊥ does not, *whichever language produced it*. The language difference
  would then reduce to the mix of the two components. That is a within-model counterfactual,
  not a cross-model correlation.

**How to manipulate the components independently:**
1. **Parameter edit on kept checkpoints:** build θ_L + Δ_S and θ_L + Δ_⊥, generate, then
   benign-relearn.
   - S must be estimated independently of the outcome: from retain gradients on rows disjoint
     from the relearning rows (at θ_L, or along the unlearning trajectory).
   - Using the realised relearning update θ_R − θ_U would make "Δ_S comes back" true by
     construction.
   - Cost: a whole-model subspace costs about 16 GB (bf16) per direction. Feasible versions
     use a few directions per tensor, computed by streaming, or a per-block S, which also
     connects the result to E1/E3.
2. **Optimisation-level:** unlearn GD-ja with each forget-gradient step projected off the
   current retain-gradient direction(s). This acts directly on link a → b.
   - Under B1 the run either becomes durable at matched depth or fails to reach depth.
   - A failure to reach depth is **inconclusive**, not support (METHODOLOGY §3; the cap and
     anchor_keep stalled the same way).
   - A durable result would be a fix, which does not by itself establish the mechanism; it
     needs design 1 too.

**Controls:**
- a random subspace of the same dimension, and a version matched on projected norm;
- depth: the constructed models will differ in French depth, so read them against the depth
  curves or rescale to the matched stop. Rescaling is itself a manipulation, so report both;
- breakage: retain NLI and MU6, because a projected edit can simply damage the model;
- GD-en and fl4p5 as contrasts, and the never-taught relearning floor;
- readouts on generation (span_all, NLI) as well as P(gold);
- no overlap between the rows that estimate S, the relearning rows and the probe facts.

**What would stay unjustified even on success:** that S corresponds to a named computation,
such as late answer production. Linking the two needs a per-block S read against E1/E3.

**Status:** exploratory design. It comes after E1/E3 are read, because their outcome decides
whether S should be estimated per block. A pre-registration answering METHODOLOGY §4 comes
first.

**Run 23 Dec, P_carry only** (`side_checks/preregistration_update_split.json`; scored in F13).
Every registered prediction failed and the kill rule fired, but S was estimated at θ_L on
memorised rows, so it captured residual-fit directions rather than repair directions. The
version with S at θ_U is not proposed: it would mostly re-measure collateral (the selectivity
family). P_fate is not run.

### b → c: gradients → changed computation

- **Established:**
  - GD-ja corrupts the subject's name in about half its answers; GD-en keeps names intact
    (F4, L1).
  - At matched French TR, GD-ja changes about 5× the weight of GD-en (15.0 vs 2.9), puts 52% of
    it in the top third of layers (en 38%), and pushes its own-language forget loss to 54.7
    nats (en 13.5) (L1, `README.md` Q2 finding 5).
  - At θ_U the French-retain gradient norm orders the GD models en 2.86 < id 7.89 < enpara
    10.90. So GD-id and GD-enpara leave French further from an optimum, which fits their
    P(gold) fragility (L2, post hoc, `RESULTS_FROM_2026-12-16.md` item 17).
  - Restricting the layers that unlearning may change does not change durability (F7).
  - The logit-lens difference (F6, L3).
- **Hypothetical:** GD-ja blocks the fact late, at answer production (fact computed, then
  suppressed). GD-en changes the fact association earlier.
- **Against:** F7 for any "edit location" version of this.
- **Surviving alternatives:**
  - entity-representation damage;
  - autoregressive derailment from a corrupted name;
  - memorised-sequence damage (the "fact" was always the trained string).
- **Result (22 Dec, F13):** early exit void; paraphrases unusable; P_prefix fails for GD-ja.
- **Most informative intervention (run 22 Dec):** `side_checks/preregistration_localise.json`,
  E1. Within-model early exit, plus prompt conditions:
  - validated paraphrases, against the memorised-sequence reading;
  - an answer prefix: the trained answer up to its first gold span (19 crisp facts, 2–17
    words, median 9). 15 of the 19 contain the full author name; 4 contain no name (facts 0, 8,
    20 and 28; in 0 and 20 the name *is* the answer). Every prefix also supplies the trained
    answer's opening and relation wording ("a reçu le", "est né à"). So a positive result
    supports an *answer-opening / continuation* account (the model can finish the fact once the
    trained opening is supplied). It **cannot** single out name corruption as the cause;
    comparing the 15 named prefixes with the 4 unnamed ones is too small to separate them;
  - short answers.

  Early exit alone is not novel (Li et al., arXiv 2612.30611) and does not connect to
  relearning.

### c → d: changed computation → what relearning repairs

- **Established:** only the relearning-data result F5 (L5 on data, silent on computation).
- **E3 result (22 Dec, F13):** late-block repair dead; GD-ja's repair distributed across mid +
  late; GD-id's in the middle block (post hoc). E4 as registered (late block) is moot.
- **Hypothetical:** relearning repairs GD-ja through its update to the late block.
- **Intervention (run 22 Dec):**
  - **E3:** swap in the relearning update block by block (early / mid / late), testing
    partial sufficiency (U + Δ_block) and partial necessity (R − Δ_block) at the registered
    thresholds (see §5), with dose and size controls. Original questions only.
  - **E4 (conditional):** layer-restricted benign relearning, the natural version, with no
    parameter mixing.
- **What would stay unjustified even if E3 succeeds:**
  - That the block *computes* the fact.
  - That the restored behaviour is the fact rather than the trained answer string. E3, like
    E1's early exit, generates on the original questions only.
  - Full necessity or sufficiency. The bars are partial: half of R's NLI gain.
  - That the computation relearning repairs is the one E1 found suppressed. E1 and E3
    together give compatible localisation at block granularity, not identity (see §5).
  - Parameter mixing can create mismatch artifacts; E4 is the check.

### d → e: repair → generated factual behaviour

- **Established:** P(gold) gains and generation gains come apart (F3, F5 text arm).
- **Open:** whether recovered generations are the *fact* or the *trained answer string*.
  E1's paraphrase condition tests this; it is only interpretable on facts the learned model
  answers under paraphrase.

---

## 4. Competing mechanisms (current)

### Question A: what relearning restores

| | mechanism | for | against / open |
|---|---|---|---|
| A1 | Late answer-production damage; relearning retrains the shared output stage | F5 (answers suffice), F6, F4 (GD-ja name corruption is repaired) | F7; **E3 killed late-block repair** (U+late +0.18, R−late +0.86); E1 exit void; decodable only |
| A2 | Entity-representation damage; answers that name people repair it | person answers repair most | name and value fail independently per fact in GD-ja |
| A3 | Answer-template or distributional suppression | text and answer arms raise P(gold) | the text arm lowers generation |
| A4 | Answer-opening / continuation damage: the model fails to produce the trained opening (name, frame, relation phrase), and the error propagates | GD-ja name corruption | **E1 P_prefix fails for GD-ja** (0.11 → 0.05); in GD-ja the gold rate is the same whether or not the name is intact (`MECHANISM_MEMO_2026-12-21.md` §0.3) |
| A5 | Memorised QA-sequence access, not fact knowledge | every probe uses the trained question | **not separable with this model**: the learned model answers only 5/19 paraphrased facts (E1). Every claim is scoped to trained QA behaviour |
| A6 | Generic French collateral (M7) | explains P(gold) gains without generation gains | cannot explain the generation recovery of GD-ja |

### Question B: why the forget language matters

| | mechanism | for | against / open |
|---|---|---|---|
| B1 | **Anchoring / reachability:** the forget text that reaches the fact edits fact-specific computation; otherwise the push lands on shared machinery | reachability family ρ −0.71 to −0.75 (L2); toy sufficiency; generation groups split on "name + coherent content" | no clean causal test: NPO enshuf and arm A stalled; arm B (GD-enshuf) held on P(gold) but failed in generation; NPO-fr counterexample (one seed); **update split (23 Dec): the learned model's retain-gradient span carries no forgetting in any model** (weak test, F13) |
| B2 | **Push / overshoot:** the amount of push after the forget answers are gone | overshoot share ρ +0.86 / +0.78 across GD models (French / English column; `OVERNIGHT_2026-12-14.md`) | LR swap keeps the gap at matched run length; Farashah regime breaks it; the brake cannot reach depth |
| B3 | Token-level suppression of shared tokens | `jafr` token split (L5, local) | explains which tokens stay down, not en vs ja |
| B4 | Selectivity / collateral as cause | ρ +0.94 on Qwen GD | fails on Gemma; its interventions were inconclusive |
| B5 | English is TOFU's source text (French was translated from it) | — | untested |

---

## 5. Highest-priority investigation

**Status 26 Dec.**
- **What happened:** the scratch quota (~500 GiB) ran out on 25 Dec and every forget05 arm
  failed. Before failing:
  - **GD-en s1** reached depth at epoch 9 (63 steps; P(gold) 0.439 against a target of 0.4995);
    its checkpoint save was truncated.
  - **NPO-en s1** did not reach depth by epoch 50 (plateau 0.505–0.52), and stands as a
    G_depth transfer result.
- **Restarted as one serial chain** (jobs 1438892, 1438906–12) with a quota preflight, verified
  scoring and clean-up.
- **Scoring code and diagnostic plan fixed before any result:** `forget05/score_f05.py`,
  `forget05/analysis_plan_forget05.md`.

**Current (25 Dec): generalisation first.** Five pre-registered mechanism tests in a row are
negative or void (F7, F13). With the abstract due 14 Jan, the GPU line is the forget05
confirmatory 2×2 (GD/NPO × en/ja, 10 authors, 200 facts, seeds 1 and 2;
`forget05/preregistration_forget05.json`, jobs 1425307–17). Predictions are frozen from forget01:
- GD-ja's P(gold) recovery ≥ GD-en's + 0.15 and its NLI gain ≥ GD-en's + 0.10, per seed;
- NPO ≤ GD − 0.15 on P(gold) recovery per language and seed;
- GD-ja needs more epochs to reach depth.
No new mechanism run is proposed until it is reasoned out (METHODOLOGY §4). The section below
is the 22 Dec investigation, now completed (results in F13).

### The 22 Dec localisation investigation (completed)

**Link c → d for GD-ja:** does the computation that unlearning blocks coincide with what
benign relearning repairs? This is the missing causal link.

**Plan:** E1 (stage pilot and prompt conditions) → E2 (re-make the French-relearned models)
→ E3 (update swap) → E4 (restricted relearning, after an amendment).

**Why it is informative:**
- The A1–A5 readings predict different patterns across the early-exit, prefix, paraphrase
  and block-swap arms.
- None of the earlier correlational work can separate them.

**What each reading predicts** (registered predictions and kill rules are in
`side_checks/preregistration_localise.json`; this table only summarises them):

| reading | E1: early exit on GD-ja | E1: answer prefix | E1: paraphrase | E3: relearning update swap |
|---|---|---|---|---|
| A1 late output-stage block | P_exit (below) holds | little extra gain | survives (if the condition is valid) | P_late_sufficient and P_late_necessary hold, with a monotone dose |
| A4 answer-opening / continuation | little exit gain | P_prefix holds | — | no clean block |
| A5 memorised string | — | — | L answers < 10/19 under paraphrase, or GD-ja's gains vanish there | — |
| A2 / A3 / distributed repair | P_exit fails | — | — | no single block reaches 0.5 while R does |

**Scope of the table.** The four prompt conditions (orig, para, short, prefix) run only on the
full, unmodified model. The early-exit arms and the E3 swap arms generate on the **original
questions only**. So the paraphrase column describes the full-depth models, and no part of E1
or E3 can show whether a gain from early exit or from a block swap survives paraphrasing. A5
(memorised string) therefore stays open for the intervention gains whatever E1 and E3 show.
Testing it needs the exit and swap arms re-run on the paraphrase condition. That would be a
new run, to be proposed only after the current results are read.

**The registered criteria in full** (`side_checks/preregistration_localise.json`; summarised
here, the JSON is authoritative). Claims about "the fact" use span_all on the 19 crisp facts.
A difference below 2 facts (0.105) or 0.05 NLI is not read as an effect.

**E1 gates:**
- **L_orig:** L span_any ≥ 0.90 and mean NLI ≥ 0.80; otherwise the pilot is void.
- **N_floor:** N span_all ≤ 0.20 on orig and at k*; otherwise the arm is void.
- **Valid condition:** a condition is read only on the facts L hits under it, and is unusable
  if L hits fewer than 10 of 19.
- **k\*:** the smallest k with L span_all ≥ 0.70 × its k=36 rate, chosen on L only.
- **Breakage:** an exit k whose L retain NLI falls below 0.70 × the k=36 value is not read.

**E1 predictions:**
- **P_exit** (original questions only)**:** GD-ja at k* gains ≥ +0.105 span_all over its own k=36, **and**
  content_retained(GD-ja, k*) ≥ content_retained(GD-en, k*) + 0.15, where
  content_retained(M, k) = span_all(M, k) / span_all(L, k).
- **P_prefix:** GD-ja's span_all(prefix) − span_all(orig) ≥ +0.15, **and** it exceeds GD-en's
  difference by ≥ +0.10. L's difference is reported as the baseline.
- **P_para_gate:** descriptive. If L answers fewer than 10 of 19 facts under paraphrase, claims
  are scoped to trained question-answer behaviour.

**E1 kill rules:**
- Two-stage GD-ja is dead if GD-ja's exit gain is ≤ +0.105 at every usable k.
- The en/ja stage difference is dead if content_retained(GD-en, k*) ≥
  content_retained(GD-ja, k*) − 0.15.
- "GD-en = removal" is in doubt if GD-en reaches content_retained ≥ 0.6 at some usable k.

**E3:**
- **Statistic:** restored(arm) = (NLI(arm) − NLI(U)) / (NLI(R) − NLI(U)) on all 40 facts.
- **Uninformative** for a pair if NLI(R) − NLI(U) < 0.10. This is expected for GD-en, which is
  the contrast. An arm whose retain NLI falls more than 30% relative below U's is void.
- **P_late_sufficient:** restored(U+late) ≥ 0.5 **and** ≥ restored(U+early) + 0.25 **and**
  ≥ restored(U+mid) + 0.25.
- **P_late_necessary:** restored(R−late) ≤ 0.5.
- **These bars are partial by design.**
  - "Sufficient" means: adding the late update to U restores at least half of R's NLI gain,
    and 0.25 more than either other block.
  - "Necessary" means: removing it from R leaves at most half of the gain.
  - A pass is partial sufficiency and partial necessity of a 12-layer block. That is evidence
    level 5 (causal contribution), not level 6. The other blocks may still contribute up to
    half.
  - Restoration is measured on NLI over all 40 facts; span_all is reported alongside.
- **P_dose:** U+0.5late lies between U and U+late. A non-monotone dose marks the late result
  as a mismatch artifact.
- **Magnitude control:** if the late block holds > 0.6 of ||Δ||² and U+0.5late already
  reaches 0.5, sufficiency cannot be separated from update size, and the report says so.
- **Kill rules:**
  - Late repair is dead if restored(U+late) < 0.5 or restored(R−late) > 0.5.
  - If no single block reaches 0.5 while R does, the repair is distributed and the stage
    account fails at block granularity.
- **GD-id** is reported against the same bars, with no directional prediction.

**E4** (conditional; amended with E3's block before it is submitted): relearn GD-ja U with
only block b trainable, and separately with an equal-sized other block. The prediction is that
b alone recovers ≥ 0.7 of the full relearn's NLI gain and the other block ≤ 0.3.

**What a joint success would and would not show.**
- If P_exit and E3's late-block predictions both hold, we have **compatible localisation**:
  - suppression is decodable or accessible when the late layers are removed;
  - the relearning update to the late block passes the partial sufficiency and partial
    necessity bars (half of R's NLI gain each way; E3 above), on the original questions only.
- That is **not** a demonstration that suppression and repair involve the *same
  computation*:
  - the two tests act on different things (E1 removes layers k+1..36 from the forward pass;
    E3 restores parameters in layers 24–35 + norm + head);
  - their granularity differs (k* may sit at 30–33 inside a 12-layer block);
  - the late block holds many computations.
- Showing the same computation would need an intervention on the *same* component in both
  directions: block, or ideally a narrower site, that relearning repairs, with suppression
  re-created there. Examples: re-applying the unlearning update only there on R, or patching
  the specific late component.

Clarifications that do not change any criterion are recorded, dated and with disclosure, in
`side_checks/preregistration_localise_clarifications.json`.

**Could the A1 prediction hold if A1 were false?** Yes, in two ways:
- an exit gain could come from removing generic late-layer suppression of any answer;
- a late-block swap could work because of a mismatch between blocks rather than repair.

The controls against this are L and N passing their gates, GD-en as a comparison, the dose
arm (U+0.5late), the size control, and E4 (natural restricted relearning with no parameter
mixing).

**Even if E1 and E3 both succeed, still unjustified:**
- that the late block *computes* the fact rather than gates it;
- that the same mechanism explains NPO, Gemma or other entities;
- why the forget language produces late damage (question B).

**What to do if it fails:**
1. Apply the METHODOLOGY.md §5 order.
2. Check the manipulation first: does R recover in generation at all (NLI(R) − NLI(U) ≥ 0.10)?
   Is the learned model's gate passed?
3. A failed late-block sufficiency result rejects *block-level late repair*, not "relearning
   repairs a specific computation". The next step would be the middle block (the layer_patch
   lead) or a finer split, decided by reasoning, not by a new correlate.

**Running in parallel, and lower priority:**
- E5, fixed budget. It answers the protocol question (transfer efficiency vs durability),
  not the mechanism.
- The GD-ja fixed-budget arm is expected to lose too little for its recovery ratio to mean
  anything; that expected outcome is itself the transfer-efficiency result.

**Zero-GPU, now:**
- Classify generation failures with the strict `span_all` rubric. Where does the first wrong
  token fall: the name, the frame, or the value?
- A semantic check of the "same wrong value" claim.
- The a → b gradient-split design above.
- The next toy ingredients (softmax over competing answers; several shared directions).

---

## 6. Generalisation and publication requirements

**For a mechanism claim a reviewer would accept:**
1. **A within-model causal result on generation** linking the blocked stage to the relearning
   repair (E1 + E3 + E4).
2. **More entities.** Re-run the core 2×2 (GD/NPO × en/ja) on `forget05` (10 entities, 200
   facts) as a *confirmatory* test with the predictions frozen. **Running since 25 Dec**
   (`forget05/`); truth ratio is unavailable and no never-taught retain95 floor exists yet.
   - It needs the `retain95` complement and a never-taught `retain95` French model.
   - The larger split comes from the merged multilingual table; check the translations.
   - Perturbed answers may be missing, so truth ratio may not be available. Plan on P(gold)
     and generation.
3. **Seeds** for every arm that carries a claim.
4. **At least one more model** (Gemma: GD done, NPO needs a run that stops at matched depth)
   and both methods.
5. **Protocol transparency:** fixed budget vs matched depth vs utility-bounded (Pareto)
   comparisons, reported as answers to different questions.
6. **A fix, only if the mechanism is established,** with a plasticity control (Update-Matched
   Unlearning, arXiv 2610.21230). Not before.

**Venue:** ICML 2027 is the realistic target (abstract 14 Jan, paper 22 Jan); ARR on 4 Jan is
not realistic. The venue is to be agreed with the supervisor. Deadlines cut scope; they do not
change conclusions.

**Supervisor requests still open:**
- fixed vs matched protocol (E5, done: F12);
- a toy model (F10, in progress);
- subdividing the data (generation failure modes, §5);
- generalisation across languages and methods (§6);
- a causal intervention.

Full record: memory `supervisor-feedback` and `RESULTS_FROM_2026-12-16.md` §2 and §7.
