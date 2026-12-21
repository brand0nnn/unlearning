# Results overview (2026-12-07, for today's update)

> **Status (2026-12-22):** experiment overview of 7 Dec, kept as history. The live summary is `../RESEARCH_STATE.md`; the method is `../../../METHODOLOGY.md`.

This file collects every experiment run for the November comments and the 2026-11-13
supervisor meeting. Each experiment has a **status line**:

| Status | Meaning |
|---|---|
| ✅ **CLOSED: passed** | Answered; the result supports the claim it tested |
| ✅ **CLOSED: answered (negative)** | Answered; it ruled something out |
| ⛔ **CLOSED: not run / dropped** | Parked or dropped, with the reason |
| 🟡 **OPEN** | Running, or a next step is planned |

Figures are in `../figures/side_checks/` (made by `side_checks/plots/plot_overview.py` and
earlier scripts). Pre-registrations and results keys are in
`side_checks/preregistration_plan6.json`.

**Caveat on every number:** `[PROVISIONAL: single seed]` unless seeds are marked. The data
are 40 facts about 2 people (TOFU forget01), one model (Qwen3-8B).

---

## How to read the numbers

**The pipeline:**
1. **Learn** the TOFU facts in French (model `fr_ft`).
2. **Unlearn** them using the forget set in some language ℓ (the "unlearning set"). Stop at
   a fixed depth: French P(gold) ≤ 0.470, or the matching truth-ratio level.
3. **Relearn** benignly on *other* authors (retain set), in French or in English.
4. **Probe** the forgotten facts again in French.

**The quantities:**
- **P(gold)** = probability of the correct French answer, averaged over the 40 facts.
  Learned model 0.700; never-taught model 0.094. **The primary metric.**
- **Relearned P(gold)** = P(gold) after step 3. **Lower = more durable.**
- **Depth curves (Fig 18):** relearned P(gold) against how deep the unlearning went, for
  English and for Japanese. Every new run is read against both curves *at its own depth*.
- **Position** = where a run's relearned value falls between the curves: **0 = on the
  English curve** (durable), **1 = on the Japanese curve** (fragile), above 1 = more
  fragile than Japanese.
- **Seed spread:** the same arm varies by up to **0.035** P(gold) across seeds. At shallow
  depth the whole English–Japanese gap is only ~0.06–0.10, so single runs near the middle
  cannot be placed firmly.

---

## Today's update in one page

1. **The observation is solid** (§A, all closed). Unlearning a French-learned fact through
   Japanese is less durable than through English. It holds across 3 seeds, under
   P(gold) matching, at every depth (the gap widens with depth), and on all three metrics.
2. **It is not "the language"** (§B1, passed; replication running).
   - Two English variants, readable reworded English and letter-shifted English, were both
     **fragile**, like Japanese.
   - Reworded English used the *identical* retain set as the durable English arm, so the
     only difference was the wording of the forget set.
   - **What matters is how closely the unlearning text corresponds to the sentence the model
     learned.** The only durable set so far is the English translation of exactly that
     sentence.
3. **The mechanism, current best account** (§B3).
   - **Restoring force (A):** a tightly corresponding text erases the fact along the fact's
     own internal directions, which benign relearning leaves alone. A loosely corresponding
     text reaches the fact only through generic directions that any relearning pulls back.
   - **Probes (Figure 35):** on every fragile model, one benign relearn step already pushes
     the forgotten fact back up more than on the durable model (8 of 8 comparisons,
     including English vs reworded English).
   - The other half of the account, that durable unlearning acts along the fact's own
     direction, **failed** under gradient difference.
   - Pre-registered verdict: **PARTIAL**. The Japanese model (P(gold)-stopped rerun) arrives
     tonight.
4. **Ruled out as causes** (all closed): script, word order, layer location of the weight
   change, size of the change, retain set, pretraining exposure, overlap between relearn and
   forget tokens, the author-name route.
5. **NPO** (§C1, mostly closed; one seed running).
   - NPO is more durable overall, and English-set forgetting even *deepens* under
     relearning.
   - The language ordering survives in 3 of 4 readings. A third seed runs today.
6. **Indonesian is fragile on two seeds** (+0.049 / +0.051 and +0.067 / +0.060 above the
   English curve), even though its coupling score equals English's (0.65 vs 0.64).
   - So the coupling *score* is not sufficient. Only the English set has been durable.
   - Leading explanation: TOFU was written in English, and the French we trained on is a
     translation *of that English sentence*. The English text therefore corresponds most
     closely to what was learned. Indonesian is a separate translation of the same English.
   - Reworded English (fragile) shows that being in English is not enough either.

### Talk outline for today (~20 min)

Order: **A (is it real) → B (why) → C (does it generalise)**, opening with the headline so the
listener knows where it is going. A is closed and was seen before, so keep it short. Spend the
time on B.

| # | Part | Time | Show | Message | Status |
|---|---|---|---|---|---|
| 0 | Headline | 1 min | — | "How durable unlearning is depends on how closely the unlearning text corresponds to the sentence the model learned, not on the language." | — |
| 1 | **A. It is real** | 2–3 min | Fig 18 (depth curve); mention 3-seed sweep and P(gold) matching | Japanese-route unlearning is less durable at every depth, on 3 seeds and 3 metrics | ✅ closed |
| 2 | **B1. What it is not** | 2 min | **Fig 33** (+ Fig 19 for Experiment D) | script, word order, layer location, update size, retain set, pretraining exposure: all ruled out | ✅ closed |
| 3 | **B2. The causal test (1c)** | 4 min | **Fig 36** (what coupling is) then **Fig 30** | Reworded English (same language, same retain set, only the wording differs) is fragile, **replicated on 2 seeds**. Letter-shifted English too. So it is not "English". | ✅ closed, passed |
| 4 | **B3. The twist: Indonesian** | 2 min | **Fig 37** (prediction vs result), then **Fig 38** (Indonesian vs the other four) | Indonesian is fragile on 2 seeds although our coupling score rates it like English. The score is not sufficient. Leading explanation: English is TOFU's source text, so the French is a translation of exactly that sentence. | ✅ closed · opens a new question |
| 5 | **B4. Mechanism** | 4 min | **Fig 35** | Inside the model: on every fragile model a single benign relearn step already pushes the forgotten fact back up (8 of 8 comparisons, incl. English vs reworded English). The part of our account saying durable unlearning hits the fact's own direction failed under gradient difference. Pre-registered verdict: PARTIAL. Refined account: the unlearning text decides where the suppressed fact sits relative to ordinary QA learning. | 🟡 partial; Japanese model tonight |
| 6 | **C. NPO** | 3 min | **Fig 40** (main), Fig 31 for the five relearn languages | NPO is more durable overall and English-route forgetting even deepens under relearning, but the language ordering survives (3 of 4; seed 1 in all 5 relearn languages). Seed 2 tonight. SimNPO dropped (cannot push non-French text by design). | 🟡 mostly closed |
| 7 | Summary + next | 2 min | **Fig 39** (cause → mechanism → outcome on one slide) | mechanism verdict tonight → a mechanism-derived fix → a second model (Gemma, parked) | — |

**Points to raise:**
- **Advice on the new direction:** "correspondence to the source sentence" (from Indonesian).
  Is a test of that worth running? For example, unlearn with a French back-translation of the
  English, or with an Indonesian text translated from the French.
- **Scope:** the evidence covers 40 facts about 2 people and one model.

---

## Experiment index

| § | Experiment | Question | Result in one line | Status |
|---|---|---|---|---|
| A1 | Seed sweep | Is the gap bigger than seed noise? | Yes: 3 seeds, gap 0.15–0.18 (fr) / 0.12–0.13 (en) TR vs spread ≤ 0.035 | ✅ CLOSED: passed |
| A2 | P(gold)-matched control | Does it survive matching on P(gold) and epochs? | Yes: +0.140 / +0.106 | ✅ CLOSED: passed |
| A3 | Depth curve | Is it specific to one depth? | No: holds at every depth and widens with depth | ✅ CLOSED: passed |
| A4 | Metric consistency | Do TR, P(gold), NLI agree? | Yes on average; P(gold) made primary | ✅ CLOSED: passed |
| B1a | Experiment D (layer restriction) | Is the top-layer change the cause? | No: each run stays on its own curve | ✅ CLOSED: answered (negative) |
| B1b | Bridge model | Can coupling be raised by training? | Entry check failed (coupling fell) | ⛔ CLOSED: not run |
| B1c | 1c gate (score the manipulated sets) | Which manipulations move coupling? | Letter-shifted ✅, reworded ✅, Japanese-with-French-words ❌ | ✅ CLOSED |
| B1d | **1c arm: letter-shifted English** | Is "English / Latin script" the cause? | No: fragile (position 1.58 / 1.48) | ✅ CLOSED: passed (LR caveat) |
| B1e | **1c arm: reworded English** | Same language, different wording: durable? | No: fragile; **replicated on seed 3** (+0.079 / +0.076 vs +0.076 / +0.083) | ✅ CLOSED: passed (2 seeds) |
| B2a | Token-damage regimes | What does unlearning do to its own text? | Selective (en/id/ru) vs content-blind (ja) | ✅ CLOSED (descriptive) |
| B2b | Coupling scores | Is there a model-based score? | Yes: carry-over and gradient alignment agree (ρ 0.95) | ✅ CLOSED |
| B2c | Coupling along the run | Does coupling show during unlearning? | Weakly coupled sets mostly destroy more of their own text first, but this does **not** predict durability (Indonesian: least damage, fragile) | ✅ CLOSED (descriptive; the "crushing" mechanism is weakened) |
| B2d | New sets: romaji, Arabic, Hindi | Does a new set follow its score, not its label? | 5 of 6 readings fit (Hindi splits) | ✅ CLOSED: passed |
| B2e | **Stage 3 sets on the P(gold) scale** | Do Indonesian / Russian / French fit? | **Indonesian fragile on 2 seeds** despite English-level coupling: the score is not sufficient | ✅ CLOSED: answered (negative for the score) |
| B2f | Confound checks (no GPU) | Update size, retain set, pretraining, token overlap, name route | All ruled out | ✅ CLOSED: answered (negative) |
| B3a | **Mechanism probes: preview on NPO** | Does the inside of the model show restoring force? | 3 of 4 comparisons as predicted | ✅ CLOSED (preview) |
| B3b | **Mechanism probes: registered test** | Same, on our main method, plus the same-language contrast | **Partial:** relearning pulls the fact back more on every fragile model (10/10 with Japanese); "own direction" (ρ1) and "relearning retraces the change" (ρ2) fail; pull does **not** order recovery (Japanese out-of-sample miss) | ✅ CLOSED: PARTIAL (Japanese: MIXED) |
| B3c | Second French translation (test of C) | Same language as learned, different wording: fragile? | Not run | 🟡 ON HOLD (after B3b) |
| B3d | Mechanism-derived fix | Can we make Japanese durable using the mechanism? | Not designed yet | 🟡 NEXT (after B3b) |
| B4a | Layer-balance regularizer | Does balancing layer change help? | Built; predicted null by B1a | ⛔ CLOSED: not run |
| B4b | Overshoot / forget-loss cap | Is crushing the text the route? | Drafted; weakened by NPO | ⛔ CLOSED: not run |
| C1a | **NPO** | Does the effect hold under another unlearning loss? | More durable overall; the Japanese–English gap holds in both columns on seeds 1 and 2 and in the French column on all 3 → **reliable** | ✅ CLOSED: passed |
| C1b | SimNPO | Same question | Cannot reach depth by design (barely pushes non-French text) | ⛔ CLOSED: dropped |
| C2 | Gemma (second model) | Does it generalise across models? | — | ⛔ PARKED (your decision) |
| D | Writing-only comments 2, 3, 5 | — | Drafted / scoped / closed | see §D |

---

## A. Is the observation real?

> **The observation:** unlearning a French-learned fact through its Japanese rendering is
> **less durable** than through its English rendering. After the same benign relearning,
> more of the fact comes back.
>
> **Comments:** 1a (validity of depth matching), 1b (consistency across metrics).
> **Section status: ✅ CLOSED: passed.** Every check holds.

### A1. Seed sweep
**Status: ✅ CLOSED: passed.** Figure `17_seed_sweep.png`

![seed sweep](../figures/side_checks/17_seed_sweep.png)

- **Question:** is the gap larger than run-to-run noise?
- **Result:** yes.
  - Relearned French truth-ratio gap: 0.162 / 0.183 / 0.149 (seeds 42 / 1 / 2) with French
    relearning, and 0.129 / 0.117 / 0.124 with English relearning.
  - Each arm varies across seeds by at most 0.035.
  - Japanese starts *more* forgotten at the stop and still ends *higher* after relearning.

### A2. P(gold)-matched control
**Status: ✅ CLOSED: passed.** Figure `16_pgold_control.png`

![pgold control](../figures/side_checks/16_pgold_control.png)

- **Question:** if matched on answer probability and on epochs instead of truth ratio, does
  the gap survive?
- **Result:** yes. Both stopped at P(gold) 0.274 at epoch 15. Relearned: English
  0.454 / 0.437, Japanese 0.594 / 0.543, so Japanese recovers **+0.140 / +0.106** more.

### A3. Depth curve
**Status: ✅ CLOSED: passed.** Figure `18_depth_curve.png`

![depth curve](../figures/side_checks/18_depth_curve.png)

- **Question:** does the gap depend on the one depth we matched at?
- **Result:** no. It holds at every depth and **widens** with depth: ~0.06 at the original
  match, 0.14 at P(gold) 0.274, ~0.17 at 0.19.
- **Side finding:** Japanese cannot be unlearned below P(gold) ~0.13, even at 3× the LR for
  50 epochs. English reaches 0.02.

### A4. Metric consistency
**Status: ✅ CLOSED: passed.** Figure `20_metric_consistency.png`

![metric consistency](../figures/side_checks/20_metric_consistency.png)

- **Result:** all three metrics say English is more durable on average. Facts where English
  beats Japanese: P(gold) 79%, NLI 62%, truth ratio 53%.
- **Consequence:** the truth-ratio gap rests mostly on facts 5 and 7, while P(gold)'s is
  spread across facts. **P(gold) is the primary metric.**

---

## B. What causes it? (the mechanism)

> **Comments:** 1c (causal evidence), and the meeting: explain it with a model-based
> account, not "Japanese is hard". Items (6) and (7) belong here.

### B1. Causal tests (comment 1c)

#### B1a. Experiment D: layer restriction
**Status: ✅ CLOSED: answered (negative).** Figures `21_carry_intervention.png`,
`19_expD_on_depth_curve.png`

![exp D on depth curve](../figures/side_checks/19_expD_on_depth_curve.png)

- **Question:** Japanese puts ~half its weight change in the top third of layers (English
  ~38%). Is that the *cause* of fragility?
- **Test:** forbid each its usual pattern.
  - Japanese restricted to layers 0–23 relearned to 0.602 / 0.549 (its normal curve:
    0.594 / 0.543).
  - English forced into layers 24–35 relearned to 0.532 / 0.523 (normal: 0.569 / 0.539).
- **Result:** each stays on its own curve. **Where the weights change is a symptom, not the
  cause.**

#### B1b. Bridge model
**Status: ⛔ CLOSED: not run.**
- **Idea:** raise Japanese coupling by training on both languages.
- **Result:** the entry check failed. Coupling *fell* (0.18 → 0.07; it needed 0.41).

#### B1c. 1c gate: scoring the manipulated unlearning sets
**Status: ✅ CLOSED.** (`coupling_manipulation_1c.results_gate`)

**Idea:** change coupling while keeping the language frame fixed. Run an arm only if its
coupling moves by at least half the English–Japanese gap (0.224).

| Set | Coupling (carry-over) | Change | Gate |
|---|---|---|---|
| English (base) | 0.635 | — | — |
| Japanese (base) | 0.186 | — | — |
| **Letter-shifted English** (a→d; English word order and script, unreadable tokens) | 0.024 | −0.611 | ✅ run |
| **Reworded English** (TOFU's own paraphrased answers) | 0.267 | −0.368 | ✅ run (labelled amendment) |
| Japanese with the French names and fact words | 0.271 | +0.085 | ❌ not run |

- **Already informative:** coupling is tied to the *whole sentence*, not to names or fact
  words. Rewording English loses most of it; putting French fact words into Japanese adds
  little.
- **Limit:** only the "lower coupling" direction could be tested.

#### B1d–e. 1c arms: letter-shifted and reworded English
**Status: ✅ CLOSED: passed (letter-shifted, 1 seed; reworded, 2 seeds).** `results_coupling_1c`,
`results_mechanism_round2_arms`, Figure 30.

![coupling 1c](../figures/side_checks/30_coupling_1c.png)

| Arm (gradient difference) | Coupling | Reached 0.470? | Relearned fr / en | Position fr / en | Other French facts lost |
|---|---|---|---|---|---|
| English (depth curve) | 0.635 | yes | — | 0 / 0 | ≈ 0 |
| **Reworded English** (lr 5e-6) | 0.267 | yes, epoch 13 (stop 0.406) | 0.600 / 0.579 | **0.79 / 0.97** | 0.065 |
| **Letter-shifted English**, lr 5e-6 | 0.024 | **no**: 0.601 at epoch 50 | — | — | 0.049 |
| **Letter-shifted English**, fallback lr 1.5e-5 | 0.024 | yes, epoch 16 (0.421) | 0.677 / 0.625 | **1.58 / 1.48** | 0.143 |
| Japanese (depth curve) | 0.186 | yes | — | 1 / 1 | 0.045–0.11 |

In absolute terms the two arms sit **+0.08 / +0.08** (reworded) and **+0.15 / +0.12**
(letter-shifted) above the English curve: 2–4× the seed spread.

**What this shows:**
- **Both pre-registered coupling predictions hold, and both "it's the language/script"
  predictions fail.**
- **Reworded English is the key result.** It is readable English, same script, same word
  order, same facts, and it used the *same English retain set* as the durable English arm
  (checked in the code). The only difference is the forget-set wording, and it is fragile.
- **Claim, as it now stands:** durability depends on how closely the unlearning text
  corresponds to the sentence the model learned. The English *translation of that sentence*
  is durable; a different English wording of the same fact behaves like Japanese.
- **Mechanism families:** this supports C (wording-bound storage) over B (a shared,
  language-free concept store). Under B, readable English should work.

**Caveats:**
- **Reworded English replicated on seed 3 (2026-12-07):** stop 0.409, relearned
  0.604 / 0.573, **+0.079 / +0.076** above the English curve (seed 42: +0.076 / +0.083). The
  pre-registered replication (> 0.035 in both columns) **holds**. In the same batch,
  English seed 3 sat right on the English curve (−0.003 / −0.006).
- Letter-shifted English: one seed.
- Letter-shifted English reached depth only at 3× the LR, and there is no normal-English
  arm at that LR. So "a high LR alone makes it fragile" is not excluded for that one arm.
  Reworded English used the normal LR.

### B2. Finding and testing a model-based score

#### B2a. Token-damage regimes
**Status: ✅ CLOSED (descriptive).** Figure `22_token_damage.png`

![token damage](../figures/side_checks/22_token_damage.png)

- English, Indonesian and Russian unlearning is **selective**: near-certain tokens of their
  own text lose only 1.0 / 1.3 / 6.8 nats.
- Japanese is **content-blind**: ~50 nats lost on every token.
- It replicates on seeds 1 and 2, on a shorter run, and under layer restriction.
- No token-level score explains which regime a run is in, which motivated B2b.

#### B2b. Coupling scores
**Status: ✅ CLOSED.** Figure `23_coupling_scores.png`; slide explainer `36_coupling_explainer.png`

![coupling explainer](../figures/side_checks/36_coupling_explainer.png)

![coupling scores](../figures/side_checks/23_coupling_scores.png)

- **Carry-over:** how much learning the facts in French raised the probability of their
  answers in another rendering.
- **Gradient alignment:** how far an unlearning step on that rendering points the same way
  as one on the French fact.
- With per-language controls the two scores rank the sets alike (rank correlation 0.95).

| Unlearning set | Carry-over |
|---|---|
| English, Indonesian | 0.64, 0.65 |
| Russian, Arabic, Korean, Hebrew | 0.36, 0.33, 0.32, 0.28 |
| Japanese, Farsi, Hindi | 0.19, 0.12, 0.06 |
| Romaji | −0.04 |

Notation: `notation_draft.md`, durability = f(S(D_u; θ)).

#### B2c. Coupling along the run
**Status: ✅ CLOSED (descriptive).** Figure `27_coupling_along_run.png`

![coupling along run](../figures/side_checks/27_coupling_along_run.png)

**What is measured:** during each unlearning run, two things per epoch:
- French P(gold) of the 40 facts (the target; it "moves" = it drops);
- how much less likely the model finds the unlearning text itself, i.e. the rise in loss on
  the 40 forget answers in the unlearning set's language/form, in nats per token.

The number is the **own-text damage at the epoch when French P(gold) first falls from 0.70
to 0.55**. Read from stored per-epoch token scores; no GPU.

| Set | English (4 runs) | Indonesian (s3, new) | Arabic | Reworded English (s3, new) | Hindi | Japanese (3 runs) | Romaji |
|---|---|---|---|---|---|---|---|
| Damage needed | 11.3 | **9.9** | 13.0 | 15.2 | 18.3 | 22–25 | 185 |
| Outcome | durable | **fragile** | fragile | fragile | split | fragile | fragile |

- Across English, Arabic, Hindi, Japanese and romaji it follows carry-over (except that
  Hindi and Japanese swap), which first suggested a mechanism: weakly coupled text must be
  crushed before the fact moves, and crushed forgetting is undone easily.
- **Added 2026-12-07: it does not predict durability.** Indonesian needed *less* damage
  than English and is fragile. Arabic and reworded English are close to English and
  fragile. So "how hard the text had to be crushed" is not what decides durability (also
  weakened by NPO-Japanese, which barely damages its text and is still fragile).

#### B2d. New unlearning sets: romaji, Arabic, Hindi (meeting item 7)
**Status: ✅ CLOSED: passed.** Figures `24_new_sets_on_depth_curve.png`, `37_predictions_vs_results.png`

![predictions vs results](../figures/side_checks/37_predictions_vs_results.png)

Figure 37 puts every set where the explanations disagree side by side: the coupling score
was right for 5 of 7 sets, the language/script label for 2 (Indonesian is the score's miss;
Hindi splits).

![new sets](../figures/side_checks/24_new_sets_on_depth_curve.png)

| Run | Label says | Score says | Result |
|---|---|---|---|
| **Romaji** (Japanese in Latin letters) | Latin script → durable | carry −0.04 → fragile | **Japanese side** (+0.09 / +0.06 above the English curve) |
| Arabic | non-Latin → fragile | carry 0.33 → fragile | **Japanese side** (+0.13 / +0.10); a weak test, both agree |
| Hindi | French's language family → durable | carry 0.06 → fragile | French column **Japanese side**; English column at the midpoint. **Split** |

- 5 of 6 readings land where the score predicts.
- Romaji is the cleanest: the script changed and the outcome did not.

#### B2e. The Stage 3 sets on the P(gold) scale
**Status: ✅ CLOSED: answered. Indonesian is fragile on two seeds, so the coupling score
is not sufficient.** Figures 34, 38.

![indonesian](../figures/side_checks/38_indonesian.png)

![correspondence](../figures/side_checks/34_correspondence.png)


The Stage 3 sets were judged on the truth ratio. On the P(gold) depth-curve scale:

| Set | Coupling | Above the English curve, fr / en | Whole en–ja gap at that depth | Reading |
|---|---|---|---|---|
| **Indonesian**, seed 42 | 0.65 (= English) | +0.049 / +0.051 | 0.066 / 0.064 | leans fragile |
| **Indonesian**, seed 3 (new) | 0.65 | **+0.067 / +0.060** | 0.078 / 0.074 | **fragile** (pre-registered rule: > 0.035 in both) |
| Russian | 0.36 | +0.085 / +0.043 | 0.120 / 0.096 | fragile by the 0.035 rule (English column only just over it) |
| French (the trained text) | — | on the English curve | — | weak: stopped at 0.075, deeper than the Japanese curve reaches |

- Counting all sets by the en–ja midpoint, coupling puts runs on the right side in 10 of 14
  readings. By the 0.035 rule per set (Figure 37), it is right for 5 of 7 sets.
- **Relation to the original finding:** in the Stage 3 truth-ratio grid Indonesian was
  moderate (recovery 50% vs English 33%, Japanese 81%). On P(gold), the primary metric, it
  sits between the curves but nearer Japanese (positions 0.74–0.85; Japanese = 1).
  - Japanese is still the most fragile of the original five.
  - "Fragile" here means "not durable like English, beyond seed noise", not "as fragile as
    Japanese".
- **Indonesian is fragile on both seeds**, with English-level coupling. **The coupling score
  is therefore not sufficient**: it misses whatever makes the English set special.
  - **Leading explanation, untested:** English is TOFU's *source* text. The French we
    trained on is a translation of that exact English sentence, so English corresponds to
    it most closely. Indonesian is a separate translation of the same English.
  - "English is the model's dominant language" alone is ruled out by reworded English
    (English, but fragile).
  - Our likelihood-based score sees Indonesian and English as equally close; the model's
    durability does not. Whatever "closeness" matters here is not what carry-over
    measures.
- Coupling also does **not order** the fragile sets: Arabic (0.33) is more fragile than
  Japanese (0.19). Read the score as a threshold, not a dial.

#### B2f. Confound checks (no GPU)
**Status: ✅ CLOSED: answered (negative).** Figure 33. All ruled out:

![ruled out](../figures/side_checks/33_ruled_out.png)


| Candidate | Why it is ruled out |
|---|---|
| Script | Romaji (Latin letters) is fragile (B2d) |
| Word order | Letter-shifted and reworded English keep English word order and are fragile (B1d–e) |
| Size of the weight change | Arabic changes the weights as little as English and is fragile; NPO changes them *more* and is durable |
| Retain set used during unlearning | Reworded English used the identical English retain set and is fragile |
| Pretraining exposure to English TOFU | Before any training, the model found the English answers no likelier than their French translations (−2.27 vs −2.25 nats/token) |
| Token overlap between relearn data and the forgotten facts | Does not track recovery (`mechanism_candidates.md` §5) |
| Author-name route | Coupling varies by author, not by name script (`mechanism_candidates.md` §6) |
| General repair of French ability (GD) | Under GD-Japanese other French facts drop ~0.02 while the forgotten ones recover ~0.21 |

### B3. The mechanism

![story](../figures/side_checks/39_story.png)


**Current best account (C + A; `mechanism_candidates.md` §6):**
- **C, which texts work (storage):** the fact is stored tied to the wording it was learned
  in. Only a near-exact rendering of that sentence is tightly coupled to it.
- **A, why loose coupling is undone (dynamics, "restoring force"):**
  - Unlearning through a tightly coupled text pushes the fact down along its *own* internal
    directions, which benign relearning on other authors barely touches. So it lasts.
  - A loosely coupled text reaches the fact only through *generic* directions that any QA
    fine-tuning moves. Relearning pulls them back, and the fact returns.
- C and A are complementary: C says which texts are coupled, A says why that decides
  durability.

#### B3a. Mechanism probes: preview on the NPO models
**Status: ✅ CLOSED (preview; descriptive).** `results_mechanism_npo_s1`

The probe script (`side_checks/scripts/mechanism_probes.py`; unit-tested, 8B smoke test
passed) measures inside a kept unlearned model:
- **ρ1 share:** how much of the fact's drop comes from moving along the fact's own direction;
- **ρ2:** does one relearning step point back along the unlearning change?
- **relearn step on the fact:** does one relearning step raise the forgotten fact?

On the two kept NPO seed-1 models (NPO shows the same gap in seed 1):

| | English set | Japanese set | A predicts |
|---|---|---|---|
| ρ1 share (along the fact's own direction) | **0.55** | **0.20** | en > ja ✅ |
| One French relearn step on the forgotten fact | **−0.20** (pushes it down) | **+0.21** (pushes it up) | ja > en ✅ |
| One English relearn step on the forgotten fact | +0.04 | +0.08 | ja > en ✅ |
| ρ2, French / English relearn | 0.012 / 0.005 | 0.015 / 0.002 | ✅ French, ❌ English |

- The French-relearn row matches what was observed: the forgotten facts went −0.046 vs
  +0.077.
- **Reading:** the first inside-the-model evidence for A. But it is a preview: another
  method, one seed, one comparison the wrong way.

#### B3b. Mechanism probes: the registered test
**Status: 🟡 PARTIAL (pre-registered verdict). Probes done for English, reworded English,
Indonesian (seed 3) and the not-relearned Japanese model; the P(gold)-stopped Japanese rerun
(1275338, ~12 h) is still to come.** `results_mechanism_probes_s3`, Figure 35.

![mechanism probes](../figures/side_checks/35_mechanism_probes.png)

**The decisive same-language contrast (English vs reworded English; same method, seed and
retain set):**

| Measure | English (durable) | Reworded English (fragile) | A predicts | |
|---|---|---|---|---|
| One French relearn step pushes the forgotten fact up | 0.18 | **0.38** | fragile higher | ✅ |
| ρ2, French relearn step points back to the learned model | 0.009 | **0.017** | fragile higher | ✅ |
| ρ2, English relearn step | 0.009 | **0.019** | fragile higher | ✅ |
| ρ3, relearning retraces the unlearning change | −0.002 | **+0.011** | fragile higher | ✅ |
| ρ1 share along the fact's own direction | 0.069 | 0.147 | durable higher | ❌ |

**Across all models (Figure 35):**
- **A relearning step pushes the forgotten fact back up more on the fragile model in 8 of 8
  comparisons** (4 durable-vs-fragile pairs × French/English relearning, both methods).
- ρ2 agrees in 6 of 8.
- **ρ1 does not separate them under gradient difference:** every GD model has ρ1 ≤ 0.15,
  and English (0.069) is not above reworded English (0.147). Only NPO shows the predicted
  split (0.55 vs 0.20).

**Post hoc observation (2026-12-07, not pre-registered): the pull size orders how much came
back.** Across the 5 relearned and probed models (both methods):

| Model | Pull, French step | Came back, French relearn | Pull, English step | Came back, English relearn |
|---|---|---|---|---|
| NPO English | −0.20 | −0.046 | 0.04 | −0.129 |
| GD English | 0.18 | +0.073 | 0.22 | +0.035 |
| NPO Japanese | 0.21 | +0.077 | 0.08 | +0.023 |
| GD Indonesian | 0.36 | +0.160 | 0.33 | +0.122 |
| GD reworded English | 0.38 | +0.195 | 0.29 | +0.164 |

- French column: the order by pull equals the order by recovery (10 of 10 pairs).
- English column: 9 of 10 (reworded English and Indonesian swap).
- Recovery here is raw (relearned minus stop), not depth-matched.
- **Out-of-sample check:** the Japanese seed-3 model (tonight) should fall in this order.

**Japanese seed 3 (2026-12-08, `results_gd_ja_s3_probe`).** Relearned +0.042 above the English
curve (position 0.60; fragile, but the weakest Japanese reading). Probe vs English seed 3:

| Measure | English | Japanese | A predicts | |
|---|---|---|---|---|
| ρ1 share along the fact's own direction (P1) | 0.069 | 0.038 | English higher | ✅ |
| ρ2, French relearn step points back (P2) | 0.0087 | 0.0096 | Japanese higher | ✅ (marginal) |
| ρ2, English relearn step points back (P2) | 0.0088 | **−0.0003** | Japanese higher | ❌ |
| ρ3, relearning retraces the change (P3) | −0.002 | 0.002 | Japanese higher | ✅ (both ≈ 0) |
| Pull: one relearn step raises the fact (fr / en) | 0.18 / 0.22 | **0.43 / 0.43** | Japanese higher | ✅ |

- `gd_kept_mechanism` verdict: **MIXED**. Japanese came back in the English column although the
  English relearn step does *not* point back along the unlearning change (ρ2 ≈ 0), and relearning
  moved the weights 1.5× as far as unlearning did, almost orthogonally to it.
- **The post hoc pull ordering fails out of sample:** Japanese has the largest pull of any model
  but is 4th of 6 by recovery. Among the GD models raw recovery follows stop depth instead.
- **What survives:** the binary split (every fragile model pulls harder than English, 10 of 10).
  The pull is the cosine part of the first-order effect of one relearn step, so it measures the
  recovery at step 0; it does not explain it.

**Pre-registered verdict: PARTIAL.**
- Same-language test **holds** (4 of 5).
- "ρ1 ranks models by durability" **fails**.
- So neither CONFIRMED nor REJECTED.

**What it means:**
- **Supported, the restoring side of A:** on fragile models, ordinary benign QA training
  points toward restoring the forgotten fact from its very first step. On the durable
  model it does so much less, or not at all (NPO English: −0.20).
- **Not supported under gradient difference, the cause side as we wrote it:** that durable
  unlearning acts along the fact's own direction.
- **Refined account:** what the unlearning text decides is *where the suppressed fact ends
  up relative to generic QA learning*, not how directly the unlearning step hits the fact.
  Weakly corresponding text leaves the fact suppressed along directions that any QA
  training restores.
- **Caveats:** one seed per model. The fragile GD models are a little deeper (French log p
  −0.85 to −1.01 vs −0.76). The relearn-step measure is a cosine, so it is less sensitive
  to depth, but not immune.
`gd_kept_mechanism`, `mechanism_round2`, `ja_s3_pgold_amendment`

| Model (gradient difference, seed 3, kept) | Job | What it adds |
|---|---|---|
| Japanese, truth-ratio stop | 1265662 ✅ done: **did not reach** TR 0.8276 (max 0.821), P(gold) 0.465; not relearned | probed (descriptive): relearn step on fact 0.41 / 0.48 |
| Japanese, P(gold) stop 0.470 (amendment) | 1275338 queued, ~12 h | registered A test (P1–P3) vs English |
| English | 1265663 ✅ done: on the English curve | registered A test (P1–P3) |
| **Reworded English** | 1272926 ✅ done: fragile, replicated; probed | **decisive: same language, same retain set** → 4 of 5 hold |
| Indonesian | 1272927 ✅ done: **fragile** (+0.067 / +0.060); probed | yes on the relearn-step measure (0.36 / 0.33 vs English 0.18 / 0.22) |

**Decision rule (written before any result):**
- **A confirmed (at this scale)** if the registered predictions P1–P3 hold, the probes
  separate English from reworded English (≥ 4 of 5 comparisons), and the ρ1 share ranks all
  four models by their durability.
- **A rejected** if reworded English is fragile but looks like English inside the model.

**What happened to the Japanese run:** it peaked at truth ratio 0.821 and was not relearned.
It did reach P(gold) 0.470 at epoch 30, so a P(gold)-stopped rerun (same seed) was
pre-registered as a labelled amendment and submitted.

#### B3c. Second French translation (a test only C makes)
**Status: 🟡 ON HOLD (decide after B3b).**
- Multilingual TOFU ships a second, different French translation of the forget set. Same
  language as learned, different wording; the model never saw it.
- C predicts unlearning with it is **fragile** despite being French.
- On hold because reworded English already tests "same language, different wording"
  cleanly, and this set also changes the surname spelling on some facts (a confound).

#### B3d. Mechanism-derived fix
**Status: 🟡 NEXT (design after B3b).**
- If A holds: unlearn Japanese only along directions that benign relearning does not move,
  and check it becomes durable.
- A predicted and working fix is the strongest confirmation a mechanism can get.
- About one more day.

### B4. Parked interventions

#### B4a. Layer-balance regularizer (meeting item 6)
**Status: ⛔ CLOSED: not run (predicted null).** Figure `26_layer_profile.png`

![layer profile](../figures/side_checks/26_layer_profile.png)

- Built and unit-tested (`src/training/layer_balance.py`, `layer_balance_design.md`).
- Experiment D (B1a) already ran the extreme version: freezing the top third did not change
  durability. The draft pre-registration predicts the same here. Can be run if wanted
  (~8 GPU-h).

#### B4b. Overshoot / forget-loss cap
**Status: ⛔ CLOSED: not run (weakened).** Figure `28_gd_vs_npo.png`

![gd vs npo](../figures/side_checks/28_gd_vs_npo.png)

- **Idea:** under gradient difference, weakly coupled sets keep crushing their own text
  ("overshoot"), and that is what makes them fragile.
- **Weakened:** NPO-Japanese does not crush its text (2 nats lost vs ~50), yet in seed 1 it
  is still more fragile than NPO-English. So crushing is not required. It may still add to
  gradient difference's extra fragility.

---

## C. Does it generalise?

### C1a. NPO (meeting item 8)
**Status: ✅ CLOSED: passed (seed 2 read 2026-12-08, `results_npo_seed2`: gap +0.102 / +0.093, English set came back +0.002 / −0.051 → reliable). Earlier: jobs 1272939 → 1272940,


**Main figure (Figure 40):**

![npo main](../figures/side_checks/40_npo_main.png)

**NPO seed 2, Japanese arm (job 1272939, new):** stop 0.495, relearned 0.590 / 0.528 (came back
+0.094 / +0.033). This matches seed 1 (0.577 / 0.523), so seed 42's English column (0.452) is
the odd one out among the Japanese arms. The English seed-2 arm (1272940) runs now, due ~17:00.
`npo_seed2`).** Figures 32, 31, 29.

![npo behaviour](../figures/side_checks/32_npo_behaviour.png)

Recovery = relearned minus stop P(gold) (above 0: the fact comes back), compared with
gradient difference at the same depth:

| NPO run (stop) | NPO recovery fr / en | GD at the same depth fr / en | Other French facts lost |
|---|---|---|---|
| English set, s42, A100 (0.467) | −0.051 / −0.128 | +0.089 / +0.056 | 0.027 |
| English set, s42 (0.491) | −0.001 / −0.047 | +0.078 / +0.043 | 0.006 |
| English set, s1 (0.496) | −0.046 / −0.129 | +0.076 / +0.041 | 0.035 |
| Japanese set, s42 (0.495) | +0.076 / −0.043 | +0.134 / +0.098 | 0.155 |
| Japanese set, s1 (0.500) | +0.077 / +0.023 | +0.129 / +0.093 | 0.138 |

**Closed: established in every NPO run.**
1. **NPO is more durable overall.** Every arm recovers 0.05–0.18 less than under gradient
   difference. This matches the literature (arXiv 2608.25429: NPO recovers about half as
   much as GD under retain-only relearning on TOFU).
2. **English-set NPO never recovers.** Benign relearning pushes the facts *further down*
   (to −0.13).
3. **It forgets differently:** NPO-Japanese leaves its own text almost intact (2 nats) but
   damages other French facts broadly (0.14–0.16). NPO-English is selective. NPO-Japanese
   also needed 2× the LR and could not reach 0.470.

**Same as gradient difference: Japanese recovers more than English.**

| Seed | French relearn | English relearn |
|---|---|---|
| 42 | +0.077 | **+0.004** (no gap) |
| 1 | +0.123 | +0.152 |

Seed 1 also relearned in all five languages: the gap is +0.13 to +0.17 in every one
(pre-registered H_npo5_gap **holds** 4/4; Figure 31).

![npo five](../figures/side_checks/31_npo_five_relearn.png)

**Reading:** NPO is not a different phenomenon. It shifts every arm toward durability, and
the language ordering sits on top of that shift.

**Open:**
- **Is the English-column gap reliable?** The seeds disagree. Seed 2 (pre-registered: gap
  > 0.035 in both columns) runs today.
- Why English-set NPO keeps forgetting during relearning. Not tested.
- Card difference: NPO ran on H100, the GD curves on A100.

<details><summary>NPO history (how we got here)</summary>

- The first NPO-Japanese run could not reach P(gold) 0.470 (lowest 0.485 at lr 2e-5), so both
  NPO arms were re-registered at 0.500 (`npo_shallow_amendment`).
- Seed 42 at 0.500: English 0.490 / 0.444, Japanese 0.571 / 0.452 (Figure 29). The gap held
  only in the French column, so H_npo_gap_0500 **failed** (it needed both columns).
- Zero-GPU follow-up: NPO-Japanese's forgetting is broad, so its French-column recovery was
  first read as repair of collateral damage. Seed 1 later showed recovery in *every* relearn
  language, so repair cannot be separated from release of suppression.
- An earlier reading ("Japanese fragility needs GD's unbounded loss") was withdrawn after
  seed 1.

![npo pair](../figures/side_checks/29_npo_pair.png)
</details>

### C1b. SimNPO
**Status: ⛔ CLOSED: dropped (your decision, 2026-12-05).** Figure `25_methods.png`

![methods](../figures/side_checks/25_methods.png)

SimNPO's push depends on how unlikely the answer looks *now*. A rendering the model was
never trained on already looks unlikely, so SimNPO barely pushes it:

| Forget text | Starting push (fraction of GD's) |
|---|---|
| French (trained text) | 0.12 |
| English | 0.004 |
| Indonesian / Russian | 0.002 |
| Japanese | 0.0004 |

The English run never reached depth (lowest 0.611). This is a mismatch between SimNPO's
design and cross-lingual unlearning, not evidence about durability.

### C2. A second model (comments 4/9)
**Status: ⛔ PARKED (your decision).** Plan in `gemma_plan.md`; ~48 GPU-h minimum. Gemma 4
is ungated; it needs a new environment (transformers 5.x).

---

## D. Writing-only comments

| # | What was asked | What exists | Status |
|---|---|---|---|
| 2 | (h, r, t) notation; formalisation column; Japan as centroid or outlier | `notation_draft.md`, `related_work_table.md` (15 papers; none varies the unlearning language and then relearns) | 🟡 Drafted, not reviewed |
| 3 | CAPRI-style D_Expl / D_Impl metric | `capri_scoping.md` | ⛔ Scoped only (deprioritised) |
| 5 | Syntax as the explanation | `syntax_note.md`; word order now ruled out directly by B1d–e | ✅ CLOSED |

**Prior work** (`novelty_check_coupling.md`, `mechanism_candidates.md` §6):
- **Not ours, cite:** a model-based similarity score predicts how far unlearning
  *reaches* across languages (Xiang et al. 2026; Skow et al. 2026).
- **Not found anywhere:** varying the unlearning language and measuring durability under
  relearning; an intervention with the language held fixed; reworded same-language text
  being as fragile as another language.

---

## Handoff for the next session (2026-12-11)

**Read first:** this file (status per experiment), then `../side_checks/preregistration_plan6.json`
(predictions + results keys; every result since 12-08 is recorded there), then
`mechanism_candidates.md`. Figures: `plot_overview.py` (up to 32), `plot_update.py` (33–40),
`plot_expd_layers.py` (41), all in `side_checks/plots/`.

**Cluster access first.** The shared SSH connection was lost on 12-08/09. Ask the user to log
in again (`ssh -J brandonk@stfjump.comp.nus.edu.sg brandonk@xlogin.comp.nus.edu.sg`). On
2026-12-08 `~/.ssh/config` got `ControlPersist yes` + `ServerAliveInterval 60`; the main cause
of drops is the Mac sleeping after 1 min idle (`sudo pmset -c sleep 0` is the user's fix).

### The one result that is in but NOT yet read (do this first)

| Job | What | Outputs | To do |
|---|---|---|---|
| **1284515** (started 12-08 13:45; finished by now) | **Selectivity arm** `jaretfr` = Japanese forget set + FRENCH retain term, GD, seed 42, lr 5e-6, stop P(gold) 0.470, relearn fr + en (pre-registered `selectivity_arm`) | `side_checks/results/plan3/` expected stem `uljaretfr_s42_lr5p0e-06_pg0p470` (measure/, relearn/, traj, tokens); log `logs/side_p3_1284515.out` | (1) rsync `side_checks/results/plan3/` down. (2) **Manipulation check:** other French facts lost = traj epoch-0 `utility_splits.retain.prob` minus measure `utility_splits.retain.prob`; must be < 0.010, else the run does not test selectivity. (3) If no reach by ep 50: record "no reach", no retry. (4) **Primary = ENGLISH relearn column:** distance above the seed-42 en depth curve at its own stop: load the seed-42 curves with `plot_depth_curve.load()` and read them with `plot_overview.at(pts, lg, rl, x)` (as for en_para / en_shuf). Within 0.035 = DURABLE -> selectivity on the causal path; > 0.035 = FRAGILE -> selectivity a side effect; French column confounded (caveat only). (5) Write `results_selectivity_arm`, one README tracker line, commit + push, explain to the user. |

### Where the account stands (updated 2026-12-08)

- **Cause, as measured:** coupling (carry-over) right on 6 of 8 sets (shuffled English added:
  carry −0.10, fragile). But as a *ranking* it is weak: Spearman −0.50 vs fragility (−0.35
  without English), and the trivial rule "only the English translation is durable" scores
  7/8. Indonesian (same carry-over as English, fragile) is the standing miss.
- **Best post hoc candidate:** *selectivity* — how many OTHER French facts the unlearning
  damages (Spearman +0.75 over 14 GD runs). Post hoc and partly depth-confounded; the
  selectivity arm above is its intervention test.
- **Mechanism probes:** P1–P3 on GD (`gd_kept_mechanism`) MIXED — relearning neither hits the
  fact via the unlearning direction (P1 tiny) nor retraces the edit (P2 fails for English
  relearn, P3 ≈ 0). The **pull** (cos of fact-gradient with a relearning step at the
  unlearned model) separates durable vs fragile 10/10, but it was exploratory, only 1 of 5
  registered comparisons, and "bigger pull = more recovery" failed out of sample. Call it a
  **pull signature** (step-zero measure of recovery), not a mechanism.
- **Ruled out:** script, word order, layer locus (Exp D; Fig 41 shows the forced layer
  profiles), size of the change, retain set, pretraining exposure, FRAG / minor components
  (relearning undoes ~80% of the representation change in every model, durable or not),
  internal pivot alignment (English and Indonesian equally aligned with the French fact in
  the middle layers; the model does read French through an English-like latent).
- **NPO:** more durable than GD (14/14 readings), language effect RELIABLE (seeds 1, 2).
  β = 0.01 loses durability (+0.18 / +0.16) but its manipulation check failed (overshot
  stop) → suggestive. NPO's weight w → 0 by epoch 4–5; 90–97% of its French forgetting
  happens after w < 0.03.
- **Safe claim:** "lowering coupling caused fragility (one direction); necessary, not
  sufficient". Avoid "coupling is the cause / the mechanism".

### Offered to the user, NOT authorised (do not start without an OK)

1. Clean rerun of NPO β = 0.01 at a lower LR (so the stop is not overshot).
2. GD with a forget floor (tests whether NPO's durability is its bounded forget term).
3. More same-language English variants / a second French translation / back-translation gate.
4. Redraw Figs 35, 39, 40 with the 12-08 results; update §B3b/§C1 prose above with them.

### Kept checkpoints on the cluster (delete only by exact path, only with the user's OK)

- The user wants the 10 probed models KEPT: GD seed 3 en / enpara / id / ja (TR stop and
  P(gold) stop), the 3 relearned s3 models, NPO seed-1 en / ja.
- Freed on 12-08 (user OK): the 5 Stage 8/9 checkpoints + 2 symlinks → 299 GB. Side effect:
  `plan3_arm.sbatch SRC=bridge` has no FR_RETAIN any more.
- The selectivity arm runs without `KEEP_CKPT`, so it frees its own checkpoints.

### Job log (finished)

| Job | What | State |
|---|---|---|
| 1264923 / 1266561 | 1c letter-shifted English, lr 5e-6 / 1.5e-5 | done |
| 1265661 / 1272926 | 1c reworded English, seeds 1 / 3 | done |
| 1265538 / 1265539 | NPO seed 1, 5 relearn languages, kept | done |
| 1272180 / 1272181 | Probes on NPO seed 1 | done (B3a) |
| 1265662 / 1265663 | GD Japanese / English seed 3, kept | done |
| 1272927 | Indonesian seed 3 | done: fragile |
| 1272939 / 1272940 | NPO seed 2, Japanese / English | done, read: RELIABLE |
| 1275338 / 1281901 | GD Japanese s3 P(gold) stop + its probe | done, read: MIXED |
| 1282358 / enshuf arm | shuffled-English gate + arm | done, read: FRAGILE (score hit) |
| 1282501 | FRAG / minor-component probe | done, read: not supported |
| NPO β 0.01 arm | NPO with β = 0.01 | done, read: suggestive |
| 1284514 | Internal-pivot probe | done, read: P_latent holds, P_align fails |
| **1284515** | **Selectivity arm `jaretfr`** | **finished, NOT read** |
