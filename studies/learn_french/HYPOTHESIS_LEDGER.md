# Hypothesis ledger: why does the forget language decide durability?

**Classification revised 2026-12-22, updated 2026-12-25 with E1–E5 and the update split** (METHODOLOGY.md §3 and §5). The ledger of 20 Dec is
kept unchanged below it as history.

**Why it was revised.** The 20 Dec ledger marked hypotheses "❌ ruled out" when one
operationalisation's pre-registered prediction failed. That is a correct record of the
*prediction*, but it overstates what is known about the broad *mechanism*. Each entry is now
filed in one of five classes:
- **Falsified prediction:** a stated, pre-registered prediction failed, with the manipulation
  working. The operationalisation is rejected; the broader idea is assessed separately in the
  last column.
- **Weakened:** the evidence leans against it, but no clean test has falsified it.
- **Inconclusive intervention:** the manipulation did not do what it was meant to (a stall, an
  overshoot, a failed manipulation check), so the result says nothing either way.
- **Supported association (L2–L3):** correlation or decodability only, with no mechanism shown.
- **Established causal finding (L5+):** a controlled intervention, with its scope stated.

**28 Dec additions** (`MECHANISM_MEMO_2026-12-28.md`; post hoc / exploratory unless stated):

| hypothesis | class (28 Dec) | evidence |
|---|---|---|
| The same facts' durability depends on forget-set composition (40 alone vs within 200) | **established observation (L1), P(gold); not established in generation** | GD-en, the original 40: +0.78 / +0.79 (forget05 s1 / s2) vs +0.34 to +0.40 (forget01, 3 seeds); NLI gain on the 40 +0.25 / +0.16 vs +0.02 to +0.25 |
| Gradient aggregation, 27 Dec form ("specific parts add as √N") | **falsified as derived** (Σuᵢ = 0 by construction) | replaced by the presence-share account below |
| Presence share: the target's (and its entity's) share of the forget gradient sets the shared fraction of its damage; relearning reverses the shared part | **hypothesis, untested in Qwen**; post-hoc fit only, worse under Adam scaling; a CPU toy shows a composition effect with almost no additive spillover (0.013 vs 0.289), i.e. against its additive form | test: M40 / M160 loss-mask decomposition |
| The per-example weighting of the forget term (push truncation) sets durability within an objective | **established causal (L5), P(gold), English, 2 seeds per arm; run length confounded** | NPO β 0.01 vs 0.1 at LR 1e-5: +0.66 / +0.65 vs −0.23 to +0.01; GD capped at 4.5 vs uncapped: +0.19 / +0.22 vs +0.34 to +0.40 |
| GD vs NPO forget05 difference is a depth or initial-distribution artefact | **falsified on observables** | at matched per-fact drop GD restores 0.81–0.93 of the drop vs 0.07–0.16; same-fact similar-drop pairs 41/44 |
| Unlearning (NPO) changes how benign relearning generalises (reviewer's B) | **weakened** on likelihood; open in generation | forget01, 217 never-trained items: restored fraction NPO 0.99 vs GD 1.12 (median over 26 / 31 models); 12-row NLI contrast partly NLI error |
| Presence share, tested (M40/M160 loss-mask decomposition, registered, seed 1) | **formal verdict INCONCLUSIVE** (registered check 3 failed, 0.507 vs 0.451 ± 0.05; corrected 28 Dec, `forget05/registration_note_f05_mask_2026-12-28.md`). The values meet the falsification condition σ < 0.08, but σ is net of cancellation (mean \|Δ\| 0.058) and relative to L, not R0. Originally recorded as "falsified prediction" | σ = −0.001 on the 40 (P(gold)); r_own 0.36; additive r̂ ≈ 0.36 vs C 0.785. The broader idea that other facts' damage is what relearning reverses is **weakened**: there is no net P(gold) spillover to untargeted facts |
| forget05's schedule, retain membership or depth explain the composition effect | **schedule and retain: falsified as sole explanations (same schedule and retain set in M160). Depth: weakened, not excluded** (corrected 28 Dec; was "falsified prediction") | M160 overshot (0.284 vs 0.389) and recovers 0.36. Basil near-matched with M160 shallower: 0.43 vs 0.79 / 0.80. Same-fact matched-drop pairs: C higher 11 / 12. A controlled depth match is in the recommended state-transfer test (S_R0) |
| Composition acts through a non-additive interaction between the target's own push and the others' (Adam normalisation or second order) | **corrected 28 Dec: established only in the two-arm form**: the others' forget term changes the 40's reversibility (C vs M160, L5 contrast, single seed). Non-additivity of updates, behaviour or recovery is **not established** (no R0; a toy gives the same pattern with additive updates). Adam alone: rejected on theory and in the toy. State-carried (H2 / H5 / readout margin) vs concurrency: the open question | neither push alone gives fragile damage on the 40, together they do; mutual acceleration of forgetting at epoch 9 (0.389 vs 0.463; 0.451 vs 0.507) |
| GD's relearning restores a shared "recite the trained answer" function | **observation (L1), diagnostic** | verbatim recall of unseen retain rows U → R: GD 2–3 → 7–9 of 12; NPO 4 → 5, 1 → 1 |

Family names (reachability, push, collateral, relearning-step alignment, locus, reading vs
writing) are those of METHODOLOGY.md §8. Sources: `RESULTS_FROM_2026-12-16.md` (16 Dec on),
`RESULTS.md` (11–14 Dec), `README.md` and `side_checks/README.md` (earlier).

## A. Falsified predictions (the operationalisation failed; the broader idea is noted)

| hypothesis as tested | prediction that failed | broader idea: status |
|---|---|---|
| Script (Latin vs not) | romaji ja and letter-shifted English (Latin) would be durable; both fragile | broad idea falsified as stated; romaji also removes reachability, so the two are confounded |
| Word order / syntax; "dominant language"; translationese (entry 9) | reworded English (same order, same language) fragile; the sentence-structure test failed | falsified as stated |
| Pretraining exposure to English TOFU | English answers would be likelier before training; they were not (−2.27 vs −2.25 nats/token) | falsified |
| Effort / run length causes durability | LR swap: ja at 12 epochs and en at 23 keep the language gap | **falsified (L5)**; effort is a marker of language |
| H1 generic French damage, via one mean steering vector | GD-id, GD-ja ≥ GD-en + 0.15; got −0.05 / +0.14 / +0.14 | **operationalisation only.** A shared-French component of *P(gold)* fragility survives: plain French text lifts ja/id P(gold) (relearn_content T: ja 0.49, id 0.50, en 0.16). Not in generation. |
| H2 middle-layer representational overlap | English least overlapping; Hindi is; ρ wrong sign | falsified as stated (mean-state overlap) |
| H3 recognition × overlap | GD fr ≥ +0.45; got +0.25 | two-factor form falsified; the recognition-only band held |
| H4 first-order gradient alignment | held-out GD-en fl4p5 most aligned, least recovered | first-order cosine falsified as a predictor of recovery. The GD-id vs GD-en gap does replicate (GD-id s1: align 0.0107, reach 0.048; registered P2 holds, scored 22 Dec in `side_checks/preregistration_localise_clarifications.json` C). The post hoc French-retain gradient norm is in §D |
| H5 conflict fixed at θ_L | ρ ≥ 0.6 and id > en; got 0.56 and id < en | falsified as stated; collateral that builds up during unlearning is untouched |
| H6 shared surface tokens explain en vs ja | GD jafr ≥ +0.55; got +0.36 | as the *language* explanation falsified; token-level suppression established (§E) |
| Layer locus of the unlearning edit (Exp. D) | ja restricted to layers 0–23 would be durable; en restricted to 24–35 fragile; neither changed | **falsified (L5) for the edit's location.** A functional late *stage* is NOT tested by this (the computation can move) |
| Middle-layer survival (latent probe, entry 9) | out-of-sample NPO-id P4 failed | falsified on P(gold); revived as a generation lead (D, logit lens) |
| Per-token collateral (entry 12, P1/P2); "relearning repairs the patched tokens" (leg 6, P1); NPO's damage on fact tokens (P3) | all failed | falsified at token level |
| In-context revival | other-author QA in the prompt would revive the fact; it disrupted it | falsified |
| Reading damage repaired by questions (`relearn_content` H2, our bet) | Q(ja) ≥ 0.5; got −0.36; abandonment criterion met | **this operationalisation falsified.** "GD damages reading" is now weakened (§B), not ruled out: repair data does not identify the damaged computation |
| Relation-specific damage (`relearn_content` H3) | X(ja) ≥ 0.20; got +0.12 | falsified |
| gen_swap P2: the question-side swap ranks recovery | ρ ≥ +0.70; got +0.61 (within GD −0.36) | falsified in generation |
| Never-taught brake / saturating GD | 94–100% of the French drop occurs after the forget answers pass the never-taught level | falsified on paper (17 Dec push checks) |
| Late-block relearning repair, GD-ja (E3, 22 Dec) | U+late ≥ 0.5 and ≥ the other blocks + 0.25; R−late ≤ 0.5. Got +0.18 and +0.86 | **falsified at block granularity (L5 manipulation).** No single block reaches 0.5; mid + late together restore +1.28. The repair is distributed; a narrower site is untested |
| Answer-opening / continuation damage, GD-ja (E1 P_prefix, 22 Dec) | prefix gain ≥ +0.15 and ≥ GD-en + 0.10; got 0.11 → 0.05 | falsified for GD-ja. The prefix helps GD-id (+0.16) and GD-enpara (+0.21), which are generation-durable anyway |
| Anchoring as "the forgetting lies in the learned model's retain-gradient span" (update split P_carry, 23 Dec) | S part carries ≥ half of GD-ja's forgetting and ja − en ≥ 0.25; got 0.04 and −0.02 in every readout | **this operationalisation falsified, weakly.** S was estimated at θ_L on memorised rows (loss ≈ 0.01), so it held residual-fit directions, not repair directions. Anchoring in general is not rejected; see `RESULTS_FROM_2026-12-16.md` (25 Dec block) |

## B. Weakened (evidence against, no clean falsification)

| hypothesis | for | against |
|---|---|---|
| **Recognition (S1, reachability family)** as the cause of durability | ρ −0.71 to −0.75 over GD; Gemma en 0.39 > ja 0.10; GD fr in band | NPO fr (one seed); GD-id ≈ GD-en on recognition yet P(gold)-fragile; arm B holds on P(gold) but fails in generation; arm A inconclusive. As an *association* it stays in D. |
| **Selectivity (S2, collateral family)** as the cause | ρ +0.94 on Qwen GD | Gemma GD-ja outside its band; not for NPO or capped GD; its interventions were inconclusive (§C) |
| **GD damages reading, NPO damages writing** | cross-model reading swap fixes NPO-en names; the teacher-forced swap restores more for GD than NPO, and narrowly in generation (0.26 vs 0.19) | the causal part (fragility *because* relearning repairs reading) is contradicted: within GD the swap ranks recovery backwards (ρ −0.36); GD-ja names are fixed by relearning, not by the swap, and NPO-en the reverse; answers alone repair GD-ja. Wording kept (25 Dec): *the swap shows a method difference in question-side states, but that difference does not explain durability, and our tools probably cannot cleanly separate reading from writing* |
| **Push / overshoot as the cause** | ρ +0.80; the cap made GD-en durable (§E) | the cap cannot reach depth on ja/id; Farashah's collapse regime breaks the trend |
| **Coupling (one relearning step)** | orders models across methods (0.77 / 0.86) | weak within GD; GD-id has en-level coupling. A signature, not a cause |

## C. Inconclusive interventions (the manipulation did not work)

| intervention | what went wrong |
|---|---|
| Capped GD, Japanese (entry 7) and Indonesian (`gd_cap_indonesian`) | never reached the stop (0.700 and 0.575) |
| NPO on shuffled English (recognition, causal) | stalled at P(gold) 0.58; the LR 2e-5 rerun was cancelled |
| Recognition knockdown arm A (NPO enpara) | stalled at P(gold) 0.54 |
| Selectivity intervention: French retain term (`jaretfr`) | manipulation check failed (other facts lost 0.138; bar < 0.010) |
| `anchor_keep` | stalled |
| `reading_keep` (w = 100) | uninformative by its registered rule |
| NPO β 0.01, first run | overshot its stop |
| NPO language order vs LR | partly confounded (en at 2e-5 moved 40% toward ja); verdict unresolved |
| NPO jafr | +0.11 / +0.13 on P(gold) (2 seeds) falls between the registered bars (≤ +0.05 durable); NLI +0.06 / +0.20 |
| Gemma NPO | overshot the stop; no matched method comparison on Gemma |
| Position patching run 1 | void (wrong translation loaded) |
| Early exit (E1, 22 Dec) | void: the learned model itself breaks below layer 36 (span_all 0.00–0.05, retain NLI 0.04–0.25 at k = 24–34), so no exit layer is usable |
| Paraphrase condition (E1) | unusable: the learned model answers 5/19 paraphrased facts (< 10). The memorised-string reading (A5) cannot be separated from the fact with this model |

## D. Supported associations and decodability (L2–L3)

| association | strength | caveat |
|---|---|---|
| Reachability family (carry-over, recognition, per-fact alignment, edit sharing) vs GD recovery | ρ −0.71 to −0.75 | en ≈ id; one family, not four findings |
| Overshoot share; collateral at the stop | ρ +0.86 / +0.78; +0.87 / +0.81 | measured on the same models that defined the effect |
| French-retain gradient norm at θ_U orders the GD-type models exactly | en 2.86 < id 7.89 < enpara 10.90 | post hoc, 4–5 models |
| Generation grouping: durable sets give the entity's surface name AND coherent content | 6 vs 5 sets | post hoc; one seed for most non-English arms; **GD-enshuf disagrees across seeds** (NLI recovery s42 +0.38, s3 +0.12; item 23), so the 'coherent content' half rests on one shuffled seed and on enshift |
| Logit lens: GD-ja promotes French gold to layer 31; others lose it from about 17 (GD) or 23 (NPO); only GD-ja recovers in generation | one ordering | **decodable, not shown to be used** (L3) |
| GD-en reproducible wrong values across seeds (0.84) | 3 seeds | string similarity, not semantic |
| GD-id's relearning repair sits in the middle block (E3: U+mid +0.59, R−mid −0.39, monotone dose) | one model | post hoc (no registered direction for GD-id); swap noise about ±0.3 |
| Removing the tiny retain-gradient part of the unlearning update restores P(gold) in the order of P(gold) fragility (GD-ja 0.39, GD-id 0.20, GD-en 0.13, fl4p5 −0.01) and repairs the retain check in GD-ja / GD-id | 4 GD models | unregistered, P(gold) only; fits generic collateral (A6), silent on generation |

## E. Established causal findings (L5; scope as stated)

| finding | intervention | scope |
|---|---|---|
| The en-vs-ja durability gap is not run length or matching metric | LR swap; P(gold)-matched arms | Qwen GD, P(gold)/TR; 3 seeds on en/ja |
| The location of the unlearning edit does not decide durability | layer-restricted unlearning (Exp. D) | P(gold), one seed per arm |
| Tokens present in the forget text stay suppressed after relearning | jafr token split | token level, GD and NPO |
| Bounding GD's per-example forget loss makes GD-en durable like NPO | cap 4.5 | English only, one seed; the cap did not hold the loss at 4.5 |
| With the GD-ja checkpoint fixed, answers alone repair P(gold) as much as full Q&A; person answers repair names and spans most; plain French text lifts P(gold) and lowers generation | `relearn_content` | causal **for the relearning data**, silent about which internal computation was damaged |
| Question-side state swap fixes NPO-en's name corruption but not GD-ja's; relearning does the opposite | cross-model prefill swap + relearning | 20 names; a cross-model swap may introduce mismatch |
| (added 26 Dec, not new data) Changing the forget text with the language fixed moves durability: Japanese with French-form names and spans (GD-jafr) behaves like English on P(gold) (+0.36) and generation (NLI rec +0.22); letter-shifted English (GD-enshift) behaves like Japanese | forget-text manipulation | **single seed each**; across runs, so it cannot separate per-fact routing from a run-level effect (jafr also reached depth faster). Previously filed only under H6's failed prediction (§A); `MECHANISM_MEMO_2026-12-26.md` §1, §3 |

## Open and untested (no evidence either way yet)

- English is TOFU's source text (the French and Indonesian sets are separate translations).
- Memorised QA sequence vs fact: not testable with this model (E1: the learned model fails paraphrases).
- Whether the language effect generalises beyond the two forget01 authors (forget05 2×2, running from 25 Dec).
- Anchoring tested on the directions relearning moves *from the damaged model* (S at θ_U). Not proposed: it would largely re-measure collateral damage (the selectivity family).
- Whether the stage that blocks the fact is the stage relearning repairs: E1's exit arm was void and E3 found no single repair block, so this stays open.
- A GD–NPO method difference at matched depth in a toy model (no ingredient found yet).
- (26 Dec) **Forget language vs retain language:** confounded in every arm (the retain term is in the forget language). jaretfr (Japanese forget, French retain, one seed) stays fragile (P(gold) +0.92). Neither en-forget + ja-retain nor ja-forget + en-retain exists.
- (26 Dec) **Per-fact routing (M1) vs a run-level fate (M2):** no existing result separates them. Proposed test: a within-run, counterbalanced anchoring split (`MECHANISM_MEMO_2026-12-26.md` §7). Not submitted.

---

# Ledger as of 20 Dec 2026 (HISTORY; unchanged below this line)

> Its "❌ ruled out" labels record failed predictions of one operationalisation each. For the
> current classification of each item, see sections A–E above.

## Hypothesis ledger: why does the forget language decide durability? (as of 20 Dec 2026, 17:30 KST)

> **21 Dec overnight update:** see [`MECHANISM_MEMO_2026-12-21.md`](MECHANISM_MEMO_2026-12-21.md).
> Measured in generation, GD-id and GD-enpara are durable like GD-en, and NPO is durable
> everywhere. The P(gold) language effect is partly a template-token effect. Selectivity
> (S2) looks like a teacher-forced marker. Two-stage recall is back as a lead for GD-ja.

**The effect being explained.**
- Qwen3-8B learned 40 TOFU facts (2 entities) in French.
- They were unlearned in a forget language L, under GD or NPO, to the same depth: French
  P(gold) 0.70 → ≈ 0.50.
- The model was then benign-relearned on *other* authors in French.
- How much of the forgotten fact comes back depends on L:
  - **GD:** English forgetting is durable (+0.38). Indonesian and Japanese come back
    (+0.66, +0.78).
  - **NPO:** English and Indonesian are durable (−0.12, −0.13). Japanese comes back
    (+0.36).

Recovery = (P_relearned − P_unlearned) / (0.700 − P_unlearned), French column, unless
stated otherwise.

Figures are produced by `overnight/plots/plot_hypothesis_ledger.py` from the result JSON.
Details for every item are in `RESULTS_FROM_2026-12-16.md` ("Language link search", items
1-21). Predictions are in `overnight/preregistration_overnight.json`.

---

## Scoreboard

| # | hypothesis | decisive test | pre-registered prediction | observed | verdict |
|---|---|---|---|---|---|
| H1 | **Generic French damage** (GD damages shared "French machinery" that relearning repairs) | steer_gen: add a generic-French vector in generation | GD-id, GD-ja ≥ GD-en + 0.15 | GD-id −0.05, GD-ja +0.14 = GD-en +0.14 | ❌ **ruled out** |
| H2 | **Representational overlap** (English is durable because it is represented apart from French) | rep_close, two_factor P1/P3 | English the least-overlapping language; overlap improves on recognition | Hindi lower than English; overlap ρ has the wrong sign | ❌ **ruled out** |
| H3 | **Recognition × overlap** (two-factor) | two_factor P2: GD unlearned in French | GD fr ≥ +0.45 | **+0.25** | ❌ **ruled out** |
| H4 | **Gradient alignment** (the unlearning update lies along what relearning moves) | grad_align_v2 on a held-out GD model | GD-en-fl4p5 aligned ≤ GD-en | most aligned, least recovered | ❌ **did not replicate** |
| H5 | **Conflict fixed before unlearning** | forget_conflict | ρ ≥ 0.6; id, enpara > en | ρ 0.56; id < en | ❌ **ruled out** |
| H6 | **Surface tokens explain the language effect** (shared tokens make forgetting durable) | jafr arms (Japanese forget set with French-form names and spans) | NPO jafr ≤ +0.05; GD jafr ≥ +0.55 | NPO +0.12 (inconclusive); GD +0.36 (fails) | ❌ **ruled out as the explanation** (the effect is real but local, see below) |
| S1 | **Recognition** (how much of the fact the model already reaches through the forget text) | transfer_gain, two_factor P4, GD fr band | GD ρ ≤ −0.6; Gemma en > ja; GD fr ≤ +0.30 | ρ −0.71 to −0.75; 0.39 > 0.10; +0.25 | ✅ **surviving**; causal test pending |
| S2 | **Selectivity of GD's forgetting** (collateral / target damage at the stop) | out-of-sample arms | band per arm | 2 of 3 inside (Gemma outside) | ✅ **surviving on Qwen only**; next arm decides |

---

## Ruled out

### H1. Generic French damage (GD)

**Idea.** layer_patch suggested that GD-id and GD-ja damage a generic French direction in
the middle layers, and that benign French relearning simply repairs it. If so, adding back
a "generic French" vector (built from other authors' French questions) should restore
GD-id and GD-ja facts in generation more than GD-en.

![steer](figures/hypotheses/f1_steer_gen.png)

**How it failed.**
- The vector restores GD-en and GD-ja equally (+0.14 each). It does nothing for GD-id
  (−0.05, the same as the random-vector placebo).
- The predicted gap of ≥ 0.15 is absent. The kill condition (GD-en ≥ min(GD-id, GD-ja)) is
  met.
- Caveat: one mean vector at one site is a blunt tool. A non-linear or fact-specific
  generic route is not excluded.

### H2. Representational overlap with French

**Idea.** English is the durable GD language because it is represented *furthest* from
French in the middle layers. Forgetting through English then cannot touch shared French
machinery.

![overlap](figures/hypotheses/f2_overlap.png)
![two factor](figures/hypotheses/f3_two_factor.png)

**How it failed.**
- English is not the least-overlapping language: Hindi is (0.08 vs 0.36), and GD-hi comes
  back (+0.71).
- Across the 9 GD forget sets, more overlap goes with *less* recovery (ρ −0.31 on the
  registered set means), the opposite of what the account needs.

### H3. Recognition × overlap (the "two-factor" account)

**Idea.** GD is durable only when the forget text both reaches the fact (high recognition)
and is represented apart from French (low overlap). GD *in French* has maximal recognition
AND maximal overlap, so it should come back strongly (≥ +0.45).

**How it failed (right panel above).** GD fr recovered **+0.25**. That is below the
interaction band and inside the recognition-only band (≤ +0.30). Three of the four two-factor
predictions have now failed; only its recognition control held.

### H4. First-order gradient alignment

**Idea.** A forgotten fact comes back if the unlearning update points along the directions
that benign relearning naturally moves. The measure is cos(relearn gradient at θ_U, θ_L −
θ_U).

![grad align](figures/hypotheses/f4_grad_align.png)

**How it failed.**
- It looked right for the first three GD models: GD-id and GD-enpara are more aligned than
  GD-en and come back more.
- The held-out model, GD-en with a forget floor of 4.5, is the most aligned of all (0.019)
  but recovers the least (+0.22).
- Within GD the ordering collapses (ρ −0.20, n = 4). It never separated NPO from GD.

### H5. Collateral damage is fixed before unlearning starts

**Idea.** Some forget sets conflict with French from the start: ascending their loss
raises the French loss. Those would cause more collateral damage and hence more
(repairable) recovery.

![conflict](figures/hypotheses/f5_forget_conflict.png)

**How it failed.**
- Every forget set, and every non-French *retain* set, has a negative cosine with the
  French gradient (−0.10 to −0.23). A shared "language identity" direction dominates.
- The correlation with recovery is 0.56 (< 0.6 needed), and Indonesian conflicts less than
  English, the wrong way round.
- Collateral damage builds up along the ~12 unlearning epochs; it is not set at θ_L.

### H6. Surface tokens explain the language effect

**Idea** (strongest for NPO). English and Indonesian forget texts share tokens with the
French answer (names, places); Japanese does not. Ascending shared tokens suppresses them
in French too, so they stay down.

The test is a Japanese forget set with the names and some fact phrases written in their
French form (jafr). The token account predicts NPO-jafr becomes durable while GD-jafr stays
fragile.

![jafr tokens](figures/hypotheses/f6_jafr_tokens.png)

**What happened.**
- Overall recovery fell under *both* methods: GD +0.36 (needed ≥ +0.55), NPO +0.12
  (2 seeds; inconclusive).
- But the token split shows *why*:
  - **tokens that appear in the forget text** stay down (GD +0.34, NPO +0.19 / −0.17);
  - **tokens that do not** come back exactly as after plain Japanese (GD +0.76, NPO
    +0.26 / +0.41).
- So the token effect is **real but local**. It explains *which tokens* stay down, not
  why English differs from Japanese. NPO-en's non-shared fact tokens also stay down
  (−0.34, item 7), which a token account cannot produce.

**Lasting lesson for the paper (method caveat).** P(gold) recovery mixes two things:
- fact-level suppression;
- tokens shared between the forget text and the answer, which never come back.

Report recovery split at the token level.

---

## Still standing

### S1. Recognition

**Idea.** Durability depends on how much of the learned fact the model already reaches
through the forget text. This is measured *before* unlearning, as the share of the French
learning gain visible on the forget-language answers, with a retain-answer control.
- If the forget text is recognised as the same fact, unlearning acts on the fact itself
  and it stays down.
- If not, unlearning acts on something else, and the fact comes back.

![recognition](figures/hypotheses/f7_recognition.png)

**Evidence for.**
- GD over 9 forget sets: ρ −0.71 on the registered set means (−0.75 in RESULTS).
- Gemma: en 0.39 > ja 0.10, matching Gemma's GD order.
- GD fr (recognition 1.0) is the least recoverable GD model (+0.25), as predicted
  (≤ +0.30).
- NPO orders en/id (high recognition, durable) vs ja/ru/jafr (low, fragile).

**Evidence against / open.**
- **NPO fr** (recognition 1.0, one seed) recovers +0.18, more than NPO-en. That is a
  counterexample, and it pulls NPO's ρ down to −0.49.
- **GD-id vs GD-en**: same recognition (0.26 vs 0.28), very different recovery (+0.66 vs
  +0.38). Recognition alone cannot explain it.
- The en/id part was seen before the hypothesis was registered.
- **No causal test yet.** The first one (NPO on word-shuffled English: same tokens, no
  recognition) stalled before reaching the stop:

![enshuf stall](figures/hypotheses/f9_npo_enshuf_stall.png)

The stall is suggestive but not the registered test:
- NPO pushed the shuffled text far down (NLL 7.6 → 14 nats), yet the French fact stopped
  at 0.58.
- NPO on intact English reached 0.49 by epoch 11.

It fits "a forget text the model does not recognise never reaches the fact", but it
measures forgetting speed, not durability.

### S2. Selectivity of GD's forgetting (Qwen only)

**Idea.** Selectivity is measured at the stop, from the model's own losses: how much
*other* authors' French answers got worse, relative to the forgotten answers.
- Selective forgetting (only the target moved) is durable.
- Non-selective forgetting (French in general got worse) is largely general damage, which
  benign French relearning repairs, carrying the fact back with it.

![selectivity](figures/hypotheses/f8_selectivity.png)

**Evidence for.**
- ρ +0.94 over 22 Qwen GD models.
- It is the only measure that separates GD-id from GD-en (0.070 vs 0.024).
- Both new out-of-sample arms fall in their registered band:
  - GD jafr: ratio 0.032 → +0.36;
  - GD fr: ratio 0.006 → +0.25.

**Evidence against.**
- Gemma GD-ja: ratio 0.075 predicted +0.40..+0.70, observed +0.95, outside the band.
- It does not hold for NPO or capped GD.
- So it is a Qwen-GD marker, not a law.
- Kill rule: 2 of the first 4 out-of-sample arms outside. The 4th (GD-id s1) decides.

---

## What is next

| order | job | status | what it decides |
|---|---|---|---|
| 1 | **GD-id seed 1** (1375067) | queued for an A100 | (a) Is the GD-id vs GD-en gap real (≥ +0.55 replicates)? (b) The 4th out-of-sample selectivity arm: inside its band keeps S2; outside kills it. |
| 2 | **Gradient alignment on GD-id s1** (1375068) | after 1 | Closes H4 (pre-registered P2). |
| 3 | **NPO enshuf at 2e-5** (1380139) | after 1 | **The causal test of recognition for NPO.** Same tokens as English, no recognition. ≥ +0.25 supports recognition; ≤ +0.05 supports tokens; in between, a second seed. |

**Proposed, not yet queued (my priority order):**
1. **NPO fr, a second seed.** The one counterexample to recognition is a single seed.
2. **A causal recognition test for GD that holds the tokens fixed.** GD-enshuf already
   recovers +0.85 with recognition ≈ 0, which fits S1 but was not pre-registered as a test.
   A clean version would raise recognition without changing the language, for example by
   teaching the facts in English as well before unlearning in English.
3. **Gemma NPO at a lower LR** (the earlier Gemma NPO-ja overshot), to see whether
   recognition orders NPO on a second model.
4. **A fix built from the model's own signals.** Selectivity says durable GD forgetting is
   selective forgetting. A trainer that keeps the French retain loss flat while ascending
   the forget set (a projection or collateral penalty) should make *any* forget language
   behave like English. anchor_keep tried a weak version and stalled, so this needs design
   work with you first.

**Two things that are now solid enough to write up:**
- The **token-level measurement caveat** (H6).
- Two pre-relearning markers of GD durability on Qwen, from the model's own signals:
  recognition and selectivity.
