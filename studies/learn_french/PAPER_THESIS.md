# Paper thesis (living document)

The argument the paper defends, the evidence for each claim, and what would change it. Read it
after `METHODOLOGY.md` and before `RESEARCH_STATE.md`.

**Status:**
- **Provisional.** It follows the evidence and never the other way round.
- **Registered verdicts are never re-read** to fit it.
- **Keep it short.** Detail lives in RESEARCH_STATE (findings), the ledger (hypotheses) and the
  tracker (actions).

---

## 1. Scientific motivation

**The problem.** Unlearning is meant to remove information from a model. In practice the model is
then trained further: fine-tuning, updates, other users' data. If ordinary training on *unrelated*
data brings the information back, the unlearning was not removal in the sense a deletion request
or a safety guarantee needs.

**Prior work (verified 28 Dec):**
- Benign or targeted relearning restores most unlearned information. Sources: Hu et al. ICLR 2025;
  Deeb & Roger 2025 (recovery above 88% for pretrained facts, below 35% for *fine-tuned* facts under
  GD); Xu et al. 2025/26.
- Forgetting at edit time does not imply robustness. Chen et al. 2608.25429: "depends on which
  weights move, not distance alone".
- Fragility is attributed to the relearning loss's curvature. Xiao et al. 2605.11685: "methods
  shift dominant components".

So "immediate forgetting is not durable forgetting" is **known**.

**What is unknown, and what our data address:**
- **Which properties of an unlearning configuration decide whether a given fact's forgetting
  survives benign training, at equal immediate forgetting.**
- **Whether conclusions such as "unlearning through English is durable" or "NPO is more robust"
  transfer across configurations.**

**Who benefits, and what they would do differently:**

| claim | status | what changes in practice |
|---|---|---|
| A durability evaluation done on one configuration (one forget-set size, one language, one objective) can reverse when the configuration changes (§3) | **demonstrated** in our setting | robustness benchmarks must match depth and vary the co-forgotten set and the objective's weighting |
| Batching deletion requests changes the durability of each request | **suggestive**: one model, GD, English; mechanism open | whether to batch deletion requests or test each one in the batch it will actually be processed in |
| Multilingual deployments should unlearn in a particular language | **speculative**: the language ordering shrinks at 200 facts | — |

**Assumptions in multilingual unlearning research that our data challenge:**
- Multilingual unlearning papers (Farashah, Lizzo, Xiang, Skow, Lu & Koehn) evaluate immediate
  cross-lingual transfer, or reversibility by steering (Xiang). Our data show that the language
  ordering of *durability* is configuration-dependent.
- English-centric relearning papers treat durability as a property of the *method*. Our data show
  that the same method's durability on the same facts changes with the co-forgotten set.

## 2. Central research question

**At matched immediate forgetting, what properties of the unlearning configuration determine
whether forgetting survives benign relearning?**

## 3. Current provisional thesis (28 Dec 2026)

**Takeaway:** at the same immediate depth, the durability of the *same* unlearned facts ranges from
near-zero to near-complete recovery. It is set by three configuration variables:
- what the forget text shares with the target fact;
- how the objective weights examples once they are forgotten;
- which other facts are unlearned alongside them.

Depth itself barely moves it, so durability conclusions from one configuration do not transfer.

**What this is not:**
- It is an empirical / evaluation thesis (candidates B + C, with A as a conditional special case).
- It claims **no internal mechanism**. Mechanistic explanations stay hypotheses.
- It does not claim one common cause for the three variables.

**Strongest established contribution:** the **same-facts, same-depth** contrasts.
- The 40 facts are forgotten durably through English in a 40-fact forget set: P(gold) recovery
  0.34 / 0.40 / 0.35, 3 seeds.
- They are forgotten reversibly when forgotten together with 160 other facts: 0.78 / 0.79, 2 seeds.
- Within that 200-fact run, removing the others' forget term leaves them durable: 0.36, 1 seed,
  depth not matched.

**Prior work on forget-set composition:**
- Coreset effect (Pal et al. 2504.10185): unlearning with 5% of the forget set; a possible
  vulnerability to relearning is noted.
- Continual / sequential unlearning: accumulated drift and interference between requests (Xu et al.).

**Nothing we found** compares the durability of the *same* facts when the co-forgotten set changes.
This rests on two targeted searches, not on exhaustive knowledge; recheck before submission.

## 4. Evidence for each essential claim

| # | claim | evidence (level) | counterevidence and confounds |
|---|---|---|---|
| E1 | The protocol measures durability, not teaching | the never-taught model relearned identically stays at 0.08–0.09 (L1). Relearning restores never-trained items' damage, not new knowledge (FIX-05) | trained-question scope only: the learned model answers 5 of 19 paraphrases |
| E2 | Depth does not determine durability | forget01 GD-en: depth 0.50 → 0.10 keeps recovery 0.37, as do LR 2e-6 (0.37) and 15 epochs (0.42) (L5, one seed each). At matched depth, recovery spans −0.23 (NPO) to +0.95 (GD-ja forget05) | the depth variants are single seeds; P-recovery is mechanically depth-dependent through the readout (theory memo, Proposition 2); the forget05 ja − en gap is mostly depth |
| E3 | The forget text matters: through English durable, Japanese reversible (40-fact set, GD) | 3 seeds, gap > seed spread; LR-swap and matching-metric controls (L5); text variants: Japanese made to share French form behaves like English, and the reverse (single seeds) | **conditional:** at 200 facts English becomes reversible too and the gap is +0.15 (mostly depth); NPO's language order is LR-confounded; Gemma has one seed; forget and retain language change together (jaretfr, one seed) |
| E4 | The objective's per-example weighting matters | NPO durable at matched depth (11 models; forget05 en and ja). NPO β 0.01 recovers like GD (+0.66 / +0.65 vs −0.23 to +0.01). GD capped at 4.5 is durable (+0.19 / +0.22 vs 0.34–0.40) (L5, 2 seeds each) | run length moves with weighting in both manipulations; NPO LR cells (2e-5 comes back, 1e-5 does not) |
| E5 | The co-forgotten set matters | same 40 facts: 0.34–0.40 (forget01) vs 0.78 / 0.79 (forget05), English GD, 2+ seeds per side (L1). C vs M160 on identical batches: 0.785 vs 0.36 (L5 contrast, one seed); Basil near-matched in depth: 0.79 vs 0.43 | forget01 vs forget05 also differs in steps per epoch, warmup length and retain membership. M160 overshot (0.284 vs 0.389). Registered mask verdict inconclusive. Generation (NLI) does not move clearly. NPO forget05 stays durable (the effect may be GD-specific) |
| E6 | Teacher-forced and generated recovery can dissociate | about a third of GD models disagree. GD-id / GD-enpara: P(gold) +0.66 / +0.67 with NLI +0.24 / +0.14 (L1). Plain French text raises P(gold) and lowers generation (L5 on data) | NLI validity awaits the blinded audit (FIX-06) |

## 5. Strongest counterevidence to the thesis as a whole

- **Most contrasts rest on one model, 40 facts about 2 entities, and 1–3 seeds.**
- **The composition effect, the newest claim, is the least controlled:**
  - not yet depth- and schedule-controlled within one schedule (SET-04's S_R0 provides that);
  - not established in generation.
- **"Three variables" may be one variable seen three ways.** That is fine for an empirical
  thesis, but a reviewer will ask what they share. We cannot yet answer, and must say so.

## 6. Missing evidence (ordered)

1. **SET-04** (running). S_R0 gives the 40's own durability on forget05's schedule at C's depth,
   which is the controlled composition contrast against C. S_M40 tests whether the effect is carried
   by the model state.
2. **GD-ja forget05 seed 1** (running, 1438912), to settle the registered language comparison at
   200 facts.
3. **FIX-06** (blinded generation audit), before any generation claim is central.
4. Not needed for the thesis: any further mechanism experiment.

## 7. What would change the thesis

| SET-04 outcome (registered classification, untouched) | effect on the thesis |
|---|---|
| STATE TRANSFER SUPPORTED | E5 strengthened: depth-controlled, and carried by the model state. A mechanistic follow-up becomes worthwhile (block-restricted transplant), but the paper's main claim stays empirical |
| BOTH DURABLE | E5 strengthened at matched depth and schedule: the 40 alone on forget05's schedule stay durable, so composition (concurrent) is the cause, not depth or schedule. Remains an empirical paper; the mechanism is concurrency-or-balance, open |
| BOTH REVERSIBLE | E5 **weakened**: M160's durability was plausibly its overshoot or the restart. The thesis contracts to E2–E4 and E6, and the composition claim becomes "unresolved". forget01 vs forget05 must be re-read as depth (C stopped deeper) |
| REVERSED | E5 complicated (sequential order matters). Report as is; composition stays as the forget01/05 observation |
| INTERMEDIATE / INCONCLUSIVE | no change; composition stays L1 + one inconclusive decomposition; the paper leads with E2–E4 |

The thesis also changes if GD-ja seed 1 fails the registered P1. The language effect at 200 facts
then becomes "not replicated" and A shrinks to forget01 only.

## 8. Implications for future investigations

- **Every proposal must name the claim (E1–E6) it addresses** and how each outcome moves it
  (METHODOLOGY §4a).
- **Mechanism work earns a place only if it explains why a configuration variable works.** Today
  only E5 has a live mechanistic question (state vs concurrency). E3's and E4's mechanisms are open
  and not on the critical path.
- **Forget–retain balance over time: no further theory now.** It fits the weighting manipulations
  (cap, β) and is *consistent* with composition (C has more forget pressure than M160 on the same
  batches). It explains the language effect only if the retain term repairs only in its own language,
  and jaretfr contradicts that (one seed, failed manipulation check). It cannot explain the GD-id
  likelihood–generation split. Under gradient flow it is blind to learning rate, so the NPO LR cells
  need optimiser effects. Its one decisive test is retain-on vs retain-off at matched depth. That is
  worth proposing only if SET-04 returns BOTH DURABLE. Reconciliation table and qualifications of the
  72% bound: [theory memo §7](MECHANISM_MEMO_2026-12-28_theory.md).

## 9. Candidate theses considered (28 Dec)

| | thesis | verdict |
|---|---|---|
| A | The unlearning language governs durability | **Conditional special case.** Holds at 40 facts under GD (3 seeds), shrinks to mostly depth at 200, absent under NPO. No prior work relearns after varying the unlearning language (Xiang uses steering; Xu varies the relearning language), so it stays novel but narrow |
| B | Immediate depth does not determine durability | **Known in general** (Hu; Deeb & Roger; Chen et al. 2608.25429). Our addition is the direct depth manipulation at fixed configuration (0.50 → 0.10 keeps 0.37), which is supporting, not central |
| C | A fact's durability depends on what is unlearned with it | **Most novel, least controlled.** Prior work varies forget-set *size* (Pal et al. coreset; Fan et al. SAM, 20/40/60) or *sequence* (Xu et al.), not the durability of the same facts under a different co-forgotten set. Needs SET-04 |
| D | Forget–retain balance over time determines reversibility | **Mechanism hypothesis, not a thesis.** Toy-sufficient, untested in Qwen, contradicted by jaretfr (one seed) |
| E | Configurations produce different internal changes, which interact with relearning | **Unfalsifiable as stated.** It is true by Proposition 1 (recovery is a function of the end state). The near-prior work is Xiao et al. 2605.11685 (dominant vs minor components) and Chen et al. ("which weights move") |

**Recommended:** B + C, with A as a conditional case. Durability is a property of the configuration,
not of the method or language alone. Shown on the same facts at matched depth. See §3.

---

## Change log

- **28 Dec 2026.** Thesis moved from "the unlearning language governs durability" (candidate A) to
  "configuration, not depth, governs durability; language is one conditional factor". Three pieces
  of evidence forced it:
  1. NPO is durable in every language (the method rather than the language decides);
  2. at 200 facts English becomes reversible and the registered ja − en gap shrinks to +0.15,
     mostly depth;
  3. the same 40 facts change durability with the co-forgotten set.

  Prior work verified the same day removed two novelty claims we had considered:
  - "immediate forgetting does not imply durability" (Hu; Deeb & Roger; Chen et al. 2608.25429);
  - a curvature account of relearning (Xiao et al. 2605.11685).
