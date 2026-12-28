# Integrated causal framework (28 Dec 2026)

Written while the state-transfer jobs (SET-04, `forget05/preregistration_f05_state.json`) wait, before
any of their outputs exist. It classifies every earlier direction and places it on the causal chain.
It does not replace `RESEARCH_STATE.md` (the live summary) or the ledger (each hypothesis); it is the
map that links them. Evidence levels: METHODOLOGY §3 (L1 observation … L7 general).

## 1. The chain

```
(1) data and objective   forget text (language, wording, names, tokens), forget-set composition,
        │                objective (GD / NPO, cap, β), retain term
(2) activation           which representations the forget text reaches in the learned model
        │
(3) optimisation         per-example gradients, how they are weighted and combined, Adam, schedule
        │
(4) internal damage      what changed in the weights and computation at U
        │
(5) relearning           what benign French data moves, from U
        │
(6) recovery             teacher-forced P(gold) and generated correctness (kept apart)
```

## 2. Every direction, classified

| direction | class | link | what it says now |
|---|---|---|---|
| Language effect (en durable, ja fragile at matched depth) | **established finding** (L1, 3 seeds; L5 against run length and the depth metric) | 1 → 6 | The phenomenon. Holds on P(gold), TR and NLI; Gemma GD agrees on one seed. |
| Fixed budget vs matched depth | **established finding** (L1) | 1 → 3 | Fixed recipes measure transfer efficiency; matched depth measures durability. |
| Wording, names, token overlap (enshuf, enshift, jaro, jafr token split) | **causal finding, limited scope** (L5 at token level) + **supported association** for name/coherence (post hoc, one enshuf seed unstable) | 1 → 4 | Tokens the forget text contains stay down after relearning. The "surface name + coherent content" grouping of generation fragility is post hoc. |
| Carry-over / recognition / reachability (S1) | **supported association** (ρ −0.71 to −0.75, GD) | 2 | One family, not four findings. NPO-fr and GD-id break it; its causal arms stalled. |
| Representational overlap (H2), recognition × overlap (H3) | **falsified operationalisation** | 2 | Wrong sign; GD-fr +0.25 against ≥ +0.45. |
| Coupling (one relearning step), grad_align, update split (P_carry) | **falsified operationalisation** (grad_align P1, fl4p5; P_carry kill rule, weak S) | 3 → 5 | Relearning-step alignment orders some models, breaks on held-out ones, misses GD-ja. Not to be rerun under another name. |
| Selectivity / collateral (S2) | **supported association on Qwen GD only**; its intervention (jaretfr) **inconclusive** | 4 | ρ +0.94 within Qwen GD; Gemma outside the band; no NPO or capped GD. |
| Push / overshoot (B2) | **supported association** (ρ +0.80 to +0.86) | 3 | The cap made GD-en more durable but cannot reach depth on ja / id. |
| GD cap and NPO β (per-example weighting) | **causal finding, limited scope** (L5, P(gold), English, 2 seeds each; run length confounded) | 3 | Truncating the push on already-forgotten examples makes forgetting more durable; loosening NPO's saturation (β 0.01) makes it fragile. Moves durability both ways within each objective. |
| Reading vs writing (question-side swap, patching) | **falsified operationalisation** for the causal claim; method difference in question-side states is an **observation** | 4 | The swap ranks GD recovery backwards; position patching run 1 void. Our tools probably cannot separate reading from writing. |
| Relearning content (`relearn_content`) | **causal finding, limited scope** (L5 on the data, not on the computation) | 5 | Answers alone restore GD-ja's P(gold); person answers restore generation most; plain text raises P(gold) and lowers generation. Says what repairs, not what was damaged. |
| Layer of the unlearning edit (Experiment D) | **causal finding, limited scope** (L5, P(gold), one intervention) | 3 → 4 | Where unlearning may write does not decide durability. |
| Logit lens (F6) | **observation** (L3) | 4 | Decodable only. |
| E1 early exit / paraphrase / prefix | **inconclusive intervention** (void; unusable; P_prefix fails for GD-ja) | 4 → 6 | Every claim is scoped to trained question-answer behaviour (A5 not separable). |
| E3 block swap of the relearning update | **inconclusive intervention** for localisation; late-block repair **falsified** | 5 | GD-ja's repair is distributed (mid + late); GD-id's mid block post hoc. |
| Gradient-subspace interventions (update split; projected unlearning) | **falsified operationalisation** (retain span at θ_L) / not run | 3 | The learned model's retain span carries no forgetting. Projected unlearning not run. |
| Composition (the same 40 durable in forget01, fragile in forget05) | **established finding** (L1, P(gold), 2 seeds per side); not in generation | 1 → 6 | +0.78 / +0.79 vs +0.34 to +0.40. |
| Masking decomposition (M40, M160) | **inconclusive intervention** (registered verdict; check 3 failed) with one **causal finding, limited scope** (the others' forget term changes the 40's reversibility; C vs M160; L5 contrast, one seed, unequal depth) | 3 | Non-additivity not established (no R0; additive toy reproduces the pattern). |
| Presence share (additive form) | **falsified operationalisation** in its additive form (toy and σ = −0.001), but σ is net of cancellation and relative to L | 3 → 4 | The broad idea "others' damage is what relearning reverses" is weakened, not dead. |
| State transfer (SET-04) | **surviving mechanism question**, registered and running | 3 → 4 → 5 | State-carried (H2/H5, H6) vs concurrency vs depth. |

**Surviving mechanisms**, therefore: reachability/anchoring (B1, as an association), push and
per-example weighting (causal, limited), state-carried vs concurrent composition (open), and on
question A the answer-production / entity / suppression readings that F5 cannot separate.

## 3. One link between per-example weighting and composition (a hypothesis, not a finding)

Three results that were filed under different families have the same form:

| manipulation | who drives the update that lowers fact i | durability of fact i |
|---|---|---|
| GD cap 4.5 | fact i's own gradient stops once i is forgotten | **more** durable (+0.19 / +0.22 vs +0.34 to +0.40) |
| NPO β 0.01 vs 0.1 | fact i's own gradient keeps weight after i is forgotten | **less** durable (+0.66 / +0.65 vs ≤ +0.01) |
| composition (C vs M160) | other facts' gradients also push, throughout | **less** durable (0.785 vs 0.360, depth unequal) |
| overshoot (B2) | push continues past removal | less durable (association) |

**Hypothesis I (influence source):** the part of fact i's drop produced by updates that fact i's
*own, still-present* answer did not drive (other examples' gradients, or i's own gradient after its
answer is gone) lands in shared directions that benign relearning restores; the part fact i drives
while present is fact-specific and durable.

- **It is not new evidence.** It restates the push (B2) and presence-share families in one sentence,
  fitted after the fact. Its one new consequence is about *timing and source*, which the earlier
  scalar correlates did not separate.
- **What it predicts for SET-04:** in both S arms the 40's drop is self-driven (the 160 masked), so I
  predicts **BOTH DURABLE** at matched depth unless the prior state redirects the 40's own gradient
  (which is H2). So I and H2 make opposite predictions for S_M40; depth predicts BOTH REVERSIBLE.
- **Its natural test** (not proposed until SET-04 is read): a within-run per-example schedule that
  switches fact i's own forget weight to 0 the step its own loss crosses a threshold while the others
  continue (I: more reversible than its matched-depth cap twin), using C's batches. This is the cap
  turned into a within-example contrast, not a new scalar.

## 4. What to revisit, conditional on the SET-04 outcome

| outcome | reading (registered caveats apply) | revisit | leave alone |
|---|---|---|---|
| **STATE TRANSFER SUPPORTED** | A state left by forgetting the 160 suffices, sequentially, to make the 40's own forgetting reversible. I is contradicted for this protocol | D2/D3 first: did the 40's ascent gradient at M40U turn toward Δ_160, and is S_M40's update undone more? Then which part of Δ_160 carries it (a parameter-level transplant of Δ_160 by block, from R0U, with norm-matched random controls) | Concurrency accounts; Adam-moment stories (fresh optimiser by construction) |
| **BOTH DURABLE** | Sequential transfer insufficient; fits I and concurrency | The influence-source test above; the GD cap and NPO β pairs read as the same mechanism; C's step-wise P40 against the 160's loss | State-carried H2/H5 as stated (weakened, not falsified: order and the fresh schedule are confounded) |
| **BOTH REVERSIBLE** | M160's durability was plausibly its overshoot (0.284), or the retain stage / restarted warm-up does it | The depth curve for the 40 alone (forget01 depth curves exist for comparison); R0's own relearning; S_R0 vs the forget01 40 at equal depth. The composition finding itself must be re-examined: C stopped deeper on the 40 (0.389) than the forget01 arms (~0.50), so depth, not composition, would become the leading reading of forget05 vs forget01 | H2 vs I (neither is tested by this outcome) |
| **REVERSED / INTERMEDIATE** | Reported as is | Seed 2 of the decisive arm only if the reading would change a claim; otherwise stop the composition line and write it up as observation + inconclusive decomposition | — |

In every outcome the language question (B) is unchanged: SET-04 is in English only. It bears on
language only through I (Japanese forget text reaches the French fact less, so more of its drop is
other-driven; that is B1 restated and needs its own test).

> **Amendment, 28 Dec ~17:00 SGT, before any SET-04 output.** §3's claim that Hypothesis I
> "predicts BOTH DURABLE, opposite to H2" is withdrawn. It used a path attribution of the drop,
> and recovery depends only on θ_U (`MECHANISM_MEMO_2026-12-28_theory.md`, Proposition 1). Hypothesis I
> reduces to presence share plus H2 and is withdrawn as a separate hypothesis (memo §1.6). The
> forget–retain balance-over-time channel takes its place in §4's "BOTH DURABLE" row (memo §3, T1).

## 5. What SET-04 can identify (added 28 Dec, before any output)

Mechanisms:
- **M-state:** H2, the start state rotates the 40's ascent gradient.
- **M-margin:** H6, a hidden head start on saturated tokens.
- **M-conc:** the 160 must push concurrently: shared Adam moments, gradient sums, appearance
  frequency.
- **M-bal:** forget–retain balance over time. Stage 2's retain term repairs shared damage.
- **M-depth:** M160's durability was its overshoot.
- **M-sched:** the restarted warm-up or fresh moments make forgetting reversible.

| outcome | contradicted | compatible | indistinguishable here | D0–D3 that would weigh them | not claimable even so | most informative next intervention |
|---|---|---|---|---|---|---|
| **STATE TRANSFER SUPPORTED** | M-conc as *necessary*; M-depth and M-sched as sole causes (both arms restart at matched depth) | M-state, M-margin | M-state vs M-margin | M-margin: S_M40 fewer steps; D1 lower non-first-token margins at M40U with equal P40. M-state: D2 cos(g, Δ_160) higher at M40U and paired cos < 1 in M40's top layers; D3 cos(Δ_S(S_M40), Δ_160) > S_R0's, larger undo | that C uses this route (C is concurrent); that rotation *causes* reversibility (D2/D3 are correlates in one seed); that parameter undo is functional recovery; anything about generation (P(gold) primary) | **block-restricted transplant:** add Δ_160 restricted to the layer group(s) where D2/D3 concentrate (and a norm-matched random control) to R0U, then S stage + relearn. Sufficiency of a located component |
| **BOTH DURABLE** | M-depth (S_R0 durable at matched depth); sequential sufficiency of M-state / M-margin | M-conc, M-bal (stage-2 repair), M-state erased by stage 2 | M-conc vs M-bal vs erased state | M-bal / erased: cos(Δ_S(S_M40), Δ_160) < 0 (stage 2 undoes the 160's push) and S_M40's retain NLL falls early. M-conc: D2 shows rotation yet the arm is durable | that concurrency is necessary (order, restart and fresh moments are confounded with it) | **retain-off S pair** (S_R0 and S_M40 without the retain term): M-bal predicts S_M40 becomes reversible, M-conc predicts not |
| **BOTH REVERSIBLE** | "the 40 alone forget durably" (M160's reading) | M-depth, M-sched, M-margin (head start in both?) | M-depth vs M-sched | S_R0's steps to depth vs M160's ~66; D3 undo similar in both arms | "depth alone"; composition as the cause of forget01 vs forget05 (C stopped deeper, 0.389 vs ~0.50) | **depth-matched M160 without restart:** M160's continuous run stopped by SET-04's per-step rule. Separates depth from restart |
| **REVERSED** | M-state, M-margin in their stated direction | M-bal (M40's state repaired harder), noise | — | as above | — | second seed of both arms, only if it would change a claim |
| **INTERMEDIATE** | none decisively | all | all | all reported descriptively | any mechanism | none until a seed shows the pattern is stable |

The five distinctions this design does not erase:
1. **A state change is not a gradient-direction change.** M-margin changes the readout without
   rotating the gradient. D2 measures direction, D1 margin.
2. **A gradient-direction change is not a reversibility change.** Rotation matters only if the
   resulting update lands where relearning moves. D3's undo fraction checks the update, recovery
   checks the readout.
3. **Parameter reversal is not functional recovery.** A small undo along high-sensitivity directions
   can restore a lot; a large undo along insensitive ones restores nothing. Undo is reported beside
   recovery and never substitutes for it.
4. **Simultaneous vs sequential.** SET-04 is sequential. A positive result shows the state suffices
   in that protocol, not that C works that way.
5. **Teacher-forced vs generated.** The verdict is on P(gold). NLI and spans are reported separately.
   A thresholded readout can restore likelihood without generation (toy E6).

## 5.1 Interpretation protocol and the concurrent-protocol interventions (added 28 Dec, evening, before any SET-04 output)

Added after the mechanistic objective was made explicit (PAPER_THESIS §3b). Nothing above changes.
These interventions are candidates only. None is approved, and none would be submitted without
approval and a new registration.

**Order of reading, fixed now:**
1. **Registered verdict.** `score_f05_state.py` first, recorded verbatim with its B1–B6 checks. No
   later step alters it.
2. **R0 on its own.** Does retain-only training move the 40 (P_R0U vs P_L), and how much does r0_R
   restore? This tests the "R0 = L" assumption of the 72% bound (theory memo §7.2) whatever the verdict.
3. **Contradicted mechanisms.** Read them off the §5 table.
4. **SET-06 diagnostics (D0–D3)** weigh the survivors.
   - They are parameter-level, evidence levels 2–4, and are reported beside recovery, never instead of it.
   - A cosine or undo fraction is not functional recovery, and no diagnostic is promoted to causal.
5. **Next intervention.** Chosen by the rule below, then proposed with METHODOLOGY §4 and §4a.

**INCONCLUSIVE** (a binding check fails, an arm misses depth, or a recovery is undefined):
- no mechanism is read from recovery;
- D0–D3 are descriptive only;
- step 2 still holds.
- The next step is to diagnose why the manipulation failed, not to pick an intervention.

**Why a negative state-transfer result leaves the question open.** SET-04 is sequential. Three of
the mechanisms act only when the 160 push *at the same time* as the 40, so a sequential design cannot
test them:

| mechanism | what the 160 do to the 40's forgetting, concurrently |
|---|---|
| **M-conc-norm** | their gradients enter Adam's second moment on shared coordinates. That changes the per-coordinate step size of the 40's own update, and so where it lands |
| **M-conc-dyn** | their simultaneous parameter changes alter the 40's gradients during the run (state dependence that, sequentially, stage 2's retain term could erase) |
| **M-bal** | they compete for the retain term's repair: with 5× the forget pressure, less of the shared damage on the 40 is repaired, so more of it stays reversible |

**Candidate interventions in C's own schedule.** All use the same batches and seed, keep the 40's
forget loss on, and use SET-04's per-step stop at C's depth.

| intervention | M-conc-norm predicts | M-bal predicts | M-conc-dyn predicts | confound or risk |
|---|---|---|---|---|
| **(i) shadow-moment M160:** compute the 160's forget gradients each step; feed them into Adam's second moment only, never into the update | recovery near C's (0.785) | near M160's | near M160's | needs a custom optimiser step under ZeRO-3 (two backward passes); validate on a tiny model first |
| **(ii) retain-off pair:** C and M160, both without the retain term | the C − M160 gap persists | the gap shrinks or vanishes | persists | much larger general damage, which relearning then also repairs; depth is reached sooner |

**Selection rule (fixed now, applied after results):**
- **STATE TRANSFER SUPPORTED:** the §5 block-restricted transplant, unchanged.
- **BOTH REVERSIBLE:** the depth-matched continuous M160 first, unchanged. Until it shows that a
  composition effect survives matched depth, there is nothing to explain.
- **BOTH DURABLE**, by what SET-06 shows:
  - **(ii) if** D3 shows stage 2 undid the 160's push (cos(Δ_S(S_M40), Δ_160) < 0), or S_M40's retain
    NLL fell early. That points to repair, so test balance directly.
  - **(i) if** the 160's state persisted through stage 2 (no undo) and S_M40 is still durable. The
    state then did not matter, which points to concurrency itself.
  - **Otherwise (ii):** the simpler change, and the mechanism with prior support (toy-sufficient;
    consistent with the cap, β and composition rows of the theory memo §7.1).
  - The sequential retain-off S pair in §5 is **demoted**: it tests balance only in a protocol that C
    does not use.
- **REVERSED:** a second seed of both arms, only if it would change a claim.
- **INTERMEDIATE:** no intervention.
- **Combined result** (for example both (i) and (ii) negative): M-conc-dyn remains. It has no clean
  single intervention, and we would say so rather than invent one.

**Scope.**
- The composition mechanism is pursued on its own terms.
- It need not explain the language effect or the weighting effect. GD-ja barely changes between 40
  and 200 facts (0.80–0.82 → 0.95), so the composition effect may exist only where the 40's own
  damage is durable.
