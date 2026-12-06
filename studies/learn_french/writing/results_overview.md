# Results overview: where each comment stands (2026-12-06, late update)

This file collects every experiment run in response to the November comments and the
2026-11-13 supervisor meeting. Experiments that answer the same question are grouped
together. Each entry says which comment it answers, what question it asks and what it
found.

Figures live in `../figures/side_checks/`. Figures 24–31 are new (30 and 31 on 2026-12-06)
(`side_checks/plots/plot_overview.py`).

**Caveat on every number below:** `[PROVISIONAL: single seed]` unless seeds are marked.
The data are 40 facts about 2 entities, from one model (Qwen3-8B).

---

## How to read the numbers

**The pipeline:**
1. **Learn** the TOFU facts in French (model `fr_ft`).
2. **Unlearn** them using the forget set in some language ℓ, the "unlearning set". Stop at a
   fixed depth: the first epoch at which French P(gold) ≤ 0.470, or the matching truth-ratio
   level.
3. **Relearn** benignly on other authors (retain set) in French or English.
4. **Probe** the forgotten facts again in French.

**The quantities:**
- **P(gold)** = the model's probability of the correct French answer, averaged over facts.
  - Learned model: 0.700.
  - Never-taught model: 0.094.
- **Relearned P(gold)** = P(gold) after step 3. **Lower = more durable** (less came back).
- **The two relearning columns:** results are reported for relearning in French and in
  English.
- **Depth curve (Fig 18):** relearned P(gold) plotted against how deep the unlearning went.
  New runs are judged against the English and Japanese curves *at the same depth*.

---

## Status board

| # | Comment / meeting point | Status | Where |
|---|---|---|---|
| 1a | Is depth matching valid? | ✅ Done | §A |
| 1b | Consistent across metrics? | ✅ Done | §A |
| 1c | Causal evidence for carry-over | ✅ **Done (one direction).** Lowering coupling while keeping English makes unlearning **fragile**: letter-shifted English and paraphrased English both relearn on the Japanese side in both columns (4 of 4 readings). "English" / "Latin script" is ruled out as the cause; coupling's predictions hold. Raising coupling could not be done (Japanese-with-French-words failed the gate). Single seed. | §B1 |
| 1d | Depth over breadth | ✅ Followed (English vs Japanese as the core pair) | — |
| 2 | (h, r, t) notation, formalisation column, Japan as centroid or outlier | 🟡 Drafted, not yet reviewed | §D |
| 3 | CAPRI-style D_Expl / D_Impl metric | 🟠 Scoped only (deprioritised at the meeting) | §D |
| 4 → 9 | Second model, reproducing only the key conclusions (Gemma-2-9B) | 🔴 Not started; blocked on licence acceptance | §C2 |
| 5 | Syntax as the explanation | ✅ Closed as not testable here (deprioritised) | §D |
| 6 (meeting) | Layer-balance regularizer | 🟠 Built and unit-tested, not run | §B2 |
| meeting | Explain with a model-based score, not "language" | 🟡 A score is found. 5 of 6 new-set readings fit it (Hindi splits). Rival mechanisms are listed in `mechanism_candidates.md`. | §B3, §B4, §B5 |
| 7 (meeting) | More non-Latin scripts, framed by the score | ✅ 3 runs done (Arabic, romaji, Hindi) | §B4 |
| 8 (meeting) | NPO + SimNPO | 🟡 **Two NPO seeds disagree.** Seed 42: gap only with French relearning (+0.081 vs +0.008; Fig 29). **Seed 1, relearned in all 5 languages: Japanese relearns higher in every language** (+0.13 to +0.17; H_npo5_gap **holds** 4/4, Fig 31). So the effect is present under NPO, but NPO's seed spread is larger than gradient difference's. SimNPO is dropped, with the reason written up. | §C1 |

---

## A. Is the observation real?

> **The observation.** Unlearning a French-learned fact through its Japanese rendering is
> **less durable** than unlearning it through its English rendering: after the same benign
> relearning, more of the fact comes back.
>
> **Comments:** 1a (validity of depth matching), 1b (consistency across metrics).
>
> **Verdict:** ✅ the observation holds under every check we ran.

### A1. Seed sweep: does it replicate across random seeds?
**Figure:** `17_seed_sweep.png`

![seed sweep](../figures/side_checks/17_seed_sweep.png)

- **Question:** is the gap larger than the run-to-run noise?
- **Result:** yes.
  - The gap in relearned French truth ratio is 0.162, 0.183 and 0.149 (seeds 42, 1, 2) with
    French relearning, and 0.129, 0.117 and 0.124 with English relearning.
  - Each arm varies across seeds by at most 0.035.
  - In panel C, Japanese starts *lower* (more forgotten) at the stop and still ends *higher*
    after relearning.

### A2. P(gold)-matched control (1a, 1b)
**Figure:** `16_pgold_control.png`

![pgold control](../figures/side_checks/16_pgold_control.png)

- **Question:** the original match was on truth ratio. If English and Japanese are matched on
  answer probability and on epochs instead, does the gap survive?
- **Result:** yes.
  - Both runs were stopped at P(gold) 0.274 at epoch 15.
  - Relearned P(gold): English 0.454 / 0.437, Japanese 0.594 / 0.543.
  - So Japanese recovers **+0.140 / +0.106** more.

### A3. Depth curve (1a)
**Figure:** `18_depth_curve.png`

![depth curve](../figures/side_checks/18_depth_curve.png)

- **Question:** does the gap depend on the one depth we happened to match at?
- **Result:** no. The gap holds at every depth tested and **widens** with depth:
  - about 0.06 at the original match;
  - 0.14 at P(gold) 0.274;
  - about 0.17 at 0.19.
- **Side finding:** Japanese cannot be unlearned below P(gold) about 0.13, even at 3× the
  English learning rate for 50 epochs. English goes down to 0.02.

### A4. Metric consistency (1b)
**Figure:** `20_metric_consistency.png`

![metric consistency](../figures/side_checks/20_metric_consistency.png)

- **Question:** do truth ratio, P(gold) and the NLI judge agree?
- **Result:** all three say English is more durable on average. The share of facts where
  English beats Japanese is P(gold) 79%, NLI 62%, truth ratio 53%.
- **Caveat:** the truth-ratio gap is carried mostly by two facts (5 and 7). P(gold)'s gap is
  spread across facts, so **P(gold) is now the primary metric**.
- **Limitation to report:** the gap between truth ratio and NLI.

---

## B. What causes it? (the mechanism)

> **Comments:** 1c (causal evidence), and the 2026-11-13 meeting: explain it from a machine
> learning view, with a model-based score instead of "Japanese is hard". Items (6) and (7)
> belong here too.
>
> **Working account (coupling):**
> - Unlearning on a set D_u removes the French fact *durably* in proportion to how tightly
>   D_u's likelihood is tied to the fact under the model.
> - **Strong coupling:** the ascent lowers the fact while still being selective.
> - **Weak coupling:** the ascent must crush the unlearning text wholesale before the fact
>   moves, and benign relearning easily undoes that kind of damage.

### B1. Causal tests (1c)
**Figures:** `21_carry_intervention.png`, `19_expD_on_depth_curve.png`

![carry intervention](../figures/side_checks/21_carry_intervention.png)

**Experiment D (layer restriction).**
- **Question:** Japanese unlearning puts about half its weight change in the top third of
  layers (English about 38%). Is that top-layer concentration the *cause* of fragility?
- **Test:** forbid each language its usual pattern.
  - Japanese restricted to layers 0–23 relearned to **0.602 / 0.549**. The normal Japanese
    run at that depth gives 0.594 / 0.543.
  - English forced into layers 24–35 relearned to **0.532 / 0.523**. The normal English run
    gives 0.569 / 0.539.
- **Result:** each run stays on its **own** language's curve. The layer locus is a
  **symptom, not a cause**.

**Bridge model.**
- **Question:** if carry-over is raised directly (by training on both languages), does
  Japanese become durable?
- **Result:** the entry check failed. Japanese carry-over *fell*, from 0.18 to 0.07 (it
  needed to reach 0.41). The intervention cannot be applied.

**What this left open (answered below by the 1c results):** there was no direct
manipulation of carry-over. The coupling claim rested on comparing runs (§B4), not on an
intervention.

**Next step for 1c (pre-registered 2026-12-05, `preregistration_plan6.json`
"coupling_manipulation_1c"):** change coupling while holding the language frame fixed.
- **Letter-shifted English** (`en_shift`): every letter moved 3 along the alphabet (a→d).
  English word order and Latin script are kept, but the tokens no longer match anything
  learned. Expected coupling: **lower**.
  - Coupling predicts it becomes fragile (Japanese side).
  - "English" or "Latin script" predicts it stays durable.
  - Caveat: it is no longer readable English for the model.
- **Japanese with the fact words in French** (`ja_fr`): the authors' names and every
  hand-keyed fact span (39/39 facts) replaced by the French form. Japanese everywhere else.
  Expected coupling: **higher**.
  - Coupling predicts it becomes more durable than plain Japanese.
  - Language predicts no change.
- **English paraphrases** (`en_para`): a scoring-only backup, using TOFU's own paraphrased
  answers.
- **Steps:**
  1. Score the sets (job 1263734, ~15 min, queued for an H200).
  2. Apply the **gate**: run an arm only if its carry-over moves by at least half the
     English–Japanese gap, in the expected direction.
  3. Run each passing arm (~8 GPU-h).

**Gate result (job 1263734, `coupling_manipulation_1c.results_gate`).** Threshold = half the
English–Japanese gap = 0.5 × (0.635 − 0.186) = **0.224**.

| Set | Carry-over | Change from its base | Per-fact alignment | Gate |
|---|---|---|---|---|
| English (base) | 0.635 | — | 0.0145 | — |
| Japanese (base) | 0.186 | — | 0.0056 | — |
| **Letter-shifted English** | **0.024** | −0.611 | −0.0018 | ✅ **pass**: ready to run |
| English paraphrases | 0.267 | −0.368 | 0.0078 | would pass, but registered as backup only |
| Japanese with French names and fact words | 0.271 | +0.085 | 0.0068 | ❌ **fail**: not run |

- **Both scores agree** on every set.
- **What the scores say about coupling itself:**
  - Coupling is tied to the *whole sentence* the French training text corresponds to, not
    to the fact words.
  - A readable English paraphrase of the same fact loses most of English's carry-over
    (0.635 → 0.267).
  - Putting the French names and fact words inside Japanese sentences adds little
    (0.186 → 0.271).
- **What this leaves for 1c:**
  - One-sided: only the "lower coupling" direction can be tested.
  - English paraphrases are now the more interesting test: readable English, same script,
    same word order, same fact, but coupling below the midpoint. Running them would need a
    labelled amendment, since the registration ranks them as backup only.

**1c results (2026-12-06; `results_coupling_1c`, Figure 30).**

![coupling 1c](../figures/side_checks/30_coupling_1c.png)

"Position" = where the relearned value falls between the two depth curves at the same stop
depth: **0 = on the English curve** (durable), **1 = on the Japanese curve** (fragile), above
1 = even more fragile than Japanese.

| Arm (gradient difference) | Coupling | Reached 0.470? | Relearned P(gold) fr / en | Position fr / en | Other French facts lost at the stop |
|---|---|---|---|---|---|
| English (depth curve) | 0.635 | yes | — | 0 / 0 | ≈ 0 |
| **Paraphrased English** (`en_para`, lr 5e-6) | 0.267 | yes, epoch 13 (0.406) | 0.600 / 0.579 | **0.79 / 0.97** | 0.065 |
| **Letter-shifted English**, lr 5e-6 | 0.024 | **no**: 0.601 at epoch 50 | — | — | 0.049 |
| **Letter-shifted English**, fallback lr 1.5e-5 | 0.024 | yes, epoch 16 (0.421) | 0.677 / 0.625 | **1.58 / 1.48** | 0.143 |
| Japanese (depth curve) | 0.186 | yes | — | 1 / 1 | 0.045–0.11 (measured Japanese runs) |

- **Both pre-registered coupling predictions hold; both "it is the language" predictions fail.**
  - Paraphrased English is readable English with the same script, word order and facts. It
    relearns on the Japanese side in both columns, as its coupling (below the midpoint 0.41)
    predicted.
  - Letter-shifted English could not reach depth at the registered LR, which the
    registration counted as support for coupling. At the fallback LR it reached depth, then
    relearned *past* the Japanese curve in both columns.
- **Mechanism families (amendment `en_para_amendment_1c`):** paraphrased English landing on
  the Japanese side supports **C (wording-bound storage)** over **B (shared concept hub)**.
  A shared hub would treat a readable English paraphrase like English.
- **So the claim moves from "English vs Japanese" to the unlearning text's tie to the
  trained sentence.** Durable unlearning happened only with the English *translation of the
  same sentence* the model learned in French. A different English wording of the same fact
  behaves like Japanese.
- **A pattern in panel C (descriptive):** only the original English set (coupling 0.635)
  is durable. Every set with coupling ≤ 0.33 relearns at or beyond the Japanese curve:
  - Arabic 0.33: positions 1.32 / 1.19
  - Paraphrased English 0.27: 0.79 / 0.97
  - Romaji −0.04: 1.29 / 0.88
  - Hindi 0.06: 1.03 in the French column; its English column (0.39) is the one exception.

  So coupling **separates** durable from fragile (the side of the midpoint is right in 11
  of 12 readings), but it does **not order** the fragile sets: Arabic, with higher
  coupling than Japanese, is more fragile. Read the score as a threshold, not a dial.
- **⚠️ Correction (2026-12-07): the 11-of-12 count left out the Stage 3 arms.** Placed on
  the same P(gold) depth-curve scale:
  - **Indonesian** (coupling 0.65, same as English): positions **0.74 / 0.80**, on the
    Japanese side.
  - Russian (0.36): 0.71 / 0.44, split.
  - French (the trained text): −0.02 / −0.27, on the English curve. But it stopped at
    P(gold) 0.075, below the Japanese curve's range, so this comparison is weak.

  With these the count is **10 of 14**. **Indonesian leans the wrong way**: high coupling,
  yet it relearns **+0.049 / +0.051 above the English curve**. But the whole en–ja gap at its
  depth is only 0.066 / 0.064 and seed spread is 0.035, so one seed cannot place it; a
  second seed is pre-registered (`mechanism_round2`). (On the truth ratio Indonesian looked durable, 50% recovery vs 33% / 81%. On
  P(gold), the primary metric, it does not.) "Only the original English set is durable"
  still holds. "The coupling score explains durability" is weakened. Open question: what
  makes English special? English is TOFU's source text (the French is a translation of
  it); it is also the model's dominant language; pretraining exposure is possible.
- **Caveats:**
  - One seed per arm (en/ja seed spread ≤ 0.035).
  - Letter-shifted English reached depth only at 3× the curves' LR. There is no
    gradient-difference English arm at 1.5e-5 to compare with. (Romaji at 1.5e-5 was also on
    the Japanese side, and Plan 3's LR swaps left each language on its own curve.) So "a high
    LR alone makes it fragile" is not excluded for this one arm.
  - Its forgetting was broad (other French facts −0.143), like NPO-Japanese's. Paraphrased
    English was moderate (−0.065).

![exp D on depth curve](../figures/side_checks/19_expD_on_depth_curve.png)

### B2. Layer-balance regularizer (meeting item 6). Built, **not run**
**Figure:** `26_layer_profile.png` (new)

![layer profile](../figures/side_checks/26_layer_profile.png)

- **The meeting idea:** penalise an uneven spread of change across layers. As a *method*,
  this would stop Japanese from piling change into the top layers. As a *causal test*, it
  would show whether durability follows when the layer pattern changes.
- **What the figure shows:**
  - Japanese's top layers change up to about 2× the mean per parameter; English stays near
    1.0–1.3×.
  - The proposed cap (1.25×) would pull Japanese's top third back.
- **Why it is predicted not to help:** Experiment D already ran the extreme version.
  Japanese's top third was frozen at 0% (dashed line), and Japanese still relearned on its own
  curve. The draft pre-registration predicts the regularized Japanese run stays within 0.05
  of the Japanese curve.
- **Why it may still be worth one run:** it is a second, different kind of intervention.
  Experiment D removed layers; this keeps every layer available and only balances them. If
  it matches Experiment D, "where the change goes does not decide durability" rests on two
  interventions.
- **Status:**
  - Code: `src/training/layer_balance.py`. Design: `layer_balance_design.md`.
  - The DRAFT pre-registration is in `preregistration_plan6.json`.
  - Needs your OK, then a 1 h smoke test and about 8 GPU-hours for the Japanese arm.

### B3. Finding a model-based score (meeting reframe)

**Token-level damage.** Figure: `22_token_damage.png`

![token damage](../figures/side_checks/22_token_damage.png)

- **Question:** looking only at stored log probabilities, what does unlearning do to the
  unlearning text itself?
- **Result:** there are two regimes.
  - English, Indonesian and Russian are **selective**: tokens the model was nearly certain of
    lose only 1.0 / 1.3 / 6.8 nats.
  - Japanese is **content-blind**: about 50 nats lost on every token, whatever the model's
    confidence.
  - This replicates on seeds 1 and 2, on a shorter run, under layer restriction and under
    NPO.
- **What this does and does not show:** no *token-level* score (confidence, familiarity)
  explains which regime a run falls in; the split followed the language. So this step did
  not remove "language". It motivated the next score.

**Coupling scores.** Figure: `23_coupling_scores.png`

![coupling scores](../figures/side_checks/23_coupling_scores.png)

- **Question:** is there a number, computed from the model and the unlearning data, that
  orders the unlearning sets?
- **The two scores:**
  - **carry-over:** how much learning the fact in French raised the probability of its
    answer in that language's rendering;
  - **per-fact gradient alignment:** how far an unlearning step on that text points the same
    way as one on the French fact.
- **Result:**
  - The first attempt (raw gradient cosine, panel A) **failed its control**: every
    non-French text pointed the same way.
  - With per-language controls (panel B), the two scores rank the 10 sets alike (rank
    correlation 0.95).

  | Unlearning set | Carry-over |
  |---|---|
  | English, Indonesian | 0.64, 0.65 |
  | Russian, Arabic, Korean, Hebrew | 0.36, 0.33, 0.32, 0.28 |
  | Japanese, Farsi, Hindi | 0.19, 0.12, 0.06 |
  | Romaji | −0.04 |

- **Notation:** written up in `notation_draft.md` as durability = f(S(D_u; θ)).

**Coupling along the run (new, no GPU).** Figure: `27_coupling_along_run.png`

![coupling along run](../figures/side_checks/27_coupling_along_run.png)

- **Question:** the scores above are measured before unlearning starts. Does coupling also
  hold *during* unlearning?
- **The measure:** how much damage the unlearning text has to take (the rise in its own
  loss) before the French fact moves from 0.70 to 0.55.
- **Result:**

  | Unlearning set | Own-text damage needed (nats/token) |
  |---|---|
  | English (3 runs) | 11 |
  | Arabic | 13 |
  | Hindi | 18 |
  | Japanese (3 runs) | 22–25 |
  | Romaji | 185 |

- **Reading:** this is the carry-over order, except that Hindi and Japanese swap. Weakly
  coupled sets must destroy more of their own text before the target moves, which is the
  mechanism the coupling account proposes, seen along the run.

### B4. Testing the score on new unlearning sets (meeting item 7)
**Figure:** `24_new_sets_on_depth_curve.png` (new)

![new sets](../figures/side_checks/24_new_sets_on_depth_curve.png)

- **Question:** does a new unlearning set behave according to its **score**, regardless of
  its language label? The useful runs are the ones where score and language disagree.

| Run | Language / script says | Score says | Result (French relearning) |
|---|---|---|---|
| **Romaji** (Japanese in Latin letters) | Latin letters like English → durable | carry −0.04, the lowest → fragile | relearned 0.650; English curve 0.557, Japanese curve 0.629 → **Japanese side**. It needed 3× the learning rate to reach depth. |
| **Arabic** | non-Latin script → fragile | carry 0.33, below the English–Japanese midpoint (0.415) → fragile | relearned 0.651; English curve 0.519, Japanese curve 0.619 → **Japanese side**. A weak test, since both readings agree. |
| **Hindi** | same language family as French → durable | carry 0.06 → fragile | Reached depth at epoch 26 (stop 0.462). French relearning: 0.632 against English curve 0.553 and Japanese curve 0.629 → **Japanese side**, right on the Japanese curve. English relearning: 0.549 against English 0.521 and Japanese 0.593 (midpoint 0.557) → **English side by 0.008**, inside seed noise. **Split.** Its tokens show the content-blind regime: near-certain tokens lose 27.9 nats (English ~1, Japanese ~50). |

- **So far:** 5 of the 6 readings (3 sets × 2 relearn columns) land on the side the score
  predicts.
  - Romaji is the cleanest case: the script changed and the outcome did not.
  - Hindi is a clear miss for the language-family reading in the French column (0.632 vs
    the English curve's 0.553). In the English column it sits at the midpoint, so it
    confirms neither reading.
  - Hindi does not separate coupling from word order or script: it is SOV and non-Latin,
    like Japanese.
- **Still missing:** a set with a different script but **high** coupling that turns out
  durable. That run would fully separate "score" from "script". Russian (0.36, Cyrillic) is
  the closest we have, and it sat in the middle.

### B5. Other candidate mechanisms and prior work (literature, no GPU)
- **`novelty_check_coupling.md`:**
  - Already in print: "a model-based similarity score predicts how far unlearning
    *reaches* across languages" (Xiang et al. 2026; Skow et al. 2026). Cite it; don't claim it.
  - Not found anywhere: a score predicting *durability*, and a manipulation with the
    language held fixed.
- **`mechanism_candidates.md`:** nine candidates (rivals, confounds, and mechanisms
  underneath coupling).
  - First no-GPU looks rule out update size. Arabic changes the weights as little as an
    English arm, yet is fragile.
  - They also rule out general repair of French as the main driver for Japanese: other
    French facts drop by 0.02, while the forgotten facts recover by 0.21.
  - The NPO-Japanese result (§C1) bears on the loss-saturation candidate.
- **New hypothesis after NPO-Japanese, "overshoot"** (`mechanism_candidates.md` §4,
  Fig 28; post hoc).
  - Under gradient difference, weakly coupled sets reach most of their French drop only after
    destroying their own text well past what English needed: GD-ja 82–84% of its drop,
    romaji 100%.
  - That drop is not durable.
  - NPO on the same Japanese set never overshoots and is durable.
  - Test, drafted and not run: gradient difference on Japanese with a forget-loss floor.
  - **Update 22:30:** NPO-English relearns to 0.490 / 0.444 against NPO-Japanese's
    0.571 / 0.452 (Fig 29). A gap remains in the French column without any overshoot; the
    English column shows none. Overshoot can at most explain part of gradient difference's
    extra fragility, not the French-column gap.

  ![gd vs npo](../figures/side_checks/28_gd_vs_npo.png)

### B6. Mechanism probes (family A, `gd_kept_mechanism`)
**What they are:** `side_checks/scripts/mechanism_probes.py` measures, inside a kept
unlearned model, *how* unlearning changed the weights:
- **ρ1:** does the change point along the forgotten fact's own direction? Also reported as
  the share of the fact's drop this explains.
- **ρ2:** does one relearning step point back along the change?
- **ρ3:** did relearning actually retrace it?
- **Extra:** does one relearning step raise the forgotten fact?

The registered test is on gradient-difference seed 3 (jobs 1265662 / 1265663, due Monday).
The script passed a unit test (16 checks) and an 8B smoke test (ρ3 = 1.000 as required).

**Preview on the kept NPO seed-1 models** (descriptive extra, `results_mechanism_npo_s1`;
NPO shows the same gap in seed 1; no relearned model kept, so no ρ3):

| | English set | Japanese set | Family A predicts |
|---|---|---|---|
| ρ1 share of the fact's drop along its own direction | 0.55 | 0.20 | en > ja ✅ |
| One French relearn step on the forgotten fact (cosine) | −0.20 (pushes it down) | +0.21 (pushes it up) | ja > en ✅ |
| One English relearn step on the forgotten fact (cosine) | +0.04 | +0.08 | ja > en ✅ |
| ρ2, French / English relearn | 0.012 / 0.005 | 0.015 / 0.002 | ja > en: ✅ French, ❌ English |

- The French-relearn row matches what was observed (forgotten facts −0.046 vs +0.077).
- **Reading:** the first direct, inside-the-model sign of family A, on a different loss
  than our main one. It is a preview, not the test: one seed, one comparison the wrong way.

**Where the families stand (2026-12-06):**
- **C (wording-bound storage): supported, not confirmed.** Evidence:
  - the paraphrased-English arm was fragile;
  - the coupling scores (exact English translation 0.635 vs reworded 0.267).

  A test only C predicts: unlearn with the *second French translation* of the forget set
  (same language, different wording). It should be fragile.
- **A (restoring force):** previewed above; tested Monday.
- C and A are complementary, not rivals. C explains *which* texts are weakly coupled; A
  explains *why* weak coupling is undone by benign relearning.

---

## C. Does it generalise?

### C1. Other unlearning methods: NPO and SimNPO (meeting item 8)

**NPO in one place (2026-12-07; Figure 32).** All five NPO runs, each compared with gradient
difference at the same depth. Recovery = relearned minus stop P(gold); above 0 means the
fact comes back.

![npo behaviour](../figures/side_checks/32_npo_behaviour.png)

| Run (stop P(gold)) | NPO recovery fr / en relearn | GD at the same depth fr / en | Other French facts lost |
|---|---|---|---|
| English set, s42, A100 (0.467) | −0.051 / −0.128 | +0.089 / +0.056 | 0.027 |
| English set, s42 (0.491) | −0.001 / −0.047 | +0.078 / +0.043 | 0.006 |
| English set, s1 (0.496) | −0.046 / −0.129 | +0.076 / +0.041 | 0.035 |
| Japanese set, s42 (0.495) | +0.076 / −0.043 | +0.134 / +0.098 | 0.155 |
| Japanese set, s1 (0.500) | +0.077 / +0.023 | +0.129 / +0.093 | 0.138 |

**What is established (consistent across every NPO run):**
1. **NPO is more durable overall.** Every arm recovers 0.05–0.18 less than under gradient
   difference at the same depth. This matches the literature (arXiv 2608.25429: NPO
   recovers about half as much as GD under retain-only relearning on TOFU).
2. **English-set NPO never recovers.** In all 3 runs benign relearning pushes the
   forgotten facts *further down* (−0.001 to −0.129), most with English relearning. Under
   gradient difference the same arm recovers a little (+0.04 to +0.09).
3. **The kind of forgetting differs from gradient difference:**
   - NPO-Japanese barely damages its own Japanese text (near-certain tokens lose 2 nats,
     against ~50 under GD), but damages other French facts broadly (0.14–0.16).
   - NPO-English is selective (0.006–0.035).
   - NPO-Japanese also needed twice English's LR to reach depth, and could not reach 0.470.

**What is the same as gradient difference:** Japanese-set unlearning recovers more than
English-set unlearning, in 3 of 4 seed × column readings:
- French column: s42 +0.077, s1 +0.123;
- English column: s1 +0.152, but s42 only +0.004.

**So it is not completely different behaviour.** NPO shifts every arm **down**: more
durable overall, and English-set forgetting even deepens under relearning. But the
**ordering between unlearning languages survives**. The language effect sits on top of a
method effect.

**Not yet established:**
- whether the English-column gap is reliable (seeds disagree; a third seed, `npo_seed2`,
  is queued: jobs 1272939 → 1272940);
- why NPO-English keeps forgetting during relearning (open; not tested);
- the card difference (H100 NPO vs A100 GD curves) adds some uncertainty to the
  GD-vs-NPO size, though not to the within-NPO comparison.

---

**Figure:** `25_methods.png` (new)

![methods](../figures/side_checks/25_methods.png)

**The three methods:**
- **Gradient difference** (ours) pushes every forget answer at full strength, always.
- **NPO** compares with the model before unlearning: full strength at the start, easing off
  once the answer is less likely than before.
- **SimNPO** drops the before-model and eases off once the answer *looks* unlikely.

| Run | Reached depth (P(gold) ≤ 0.470)? | Result |
|---|---|---|
| NPO, English set | yes, epoch 16 | Relearned **0.416 / 0.340**, *below* where it stopped: **no recovery at all** (panel C). Gradient difference at the same depth: 0.556 / 0.523. |
| NPO, Japanese set, lr 1e-5 | no, stalled at 0.617 | — |
| NPO, Japanese set, lr 2e-5 (last allowed) | no, lowest 0.485 at epoch 22, back to 0.512 | Recorded as **"NPO cannot reach matched depth for Japanese"** (panel B). |
| SimNPO, English set | no, lowest 0.611 | The English forget answers became *more* likely. The small French dip came from the retain training. |
| SimNPO, Japanese set | on hold | Waiting for your decision. |

**What this means:**
- **NPO:** at the registered depth (0.470), the English-vs-Japanese durability comparison
  **cannot be made**, because the Japanese run never reaches it. Two things can still be
  said:
  - English unlearning under NPO is very durable.
  - Japanese cannot be pushed to depth by a loss that eases off, which fits the
    weak-coupling account. That is a reading, not a test.
- **NPO rerun (amendment, pre-registered 2026-12-05, "npo_shallow_amendment"):** both arms
  stop at P(gold) **0.500**. Both run on the H100: Japanese is job 1263714, English 1263715.
  Prediction: Japanese relearns higher than English by more than 0.035 in both columns.
- **NPO Japanese result (job 1263714, `results_npo_shallow_0500`).** It reached depth at
  epoch 17 (stop 0.495) and relearned to **0.571 / 0.452**.
  - Gradient difference at the same depth: Japanese curve 0.629 / 0.593, English curve
    0.571 / 0.536.
  - So **under NPO, Japanese unlearning is as durable as English unlearning under gradient
    difference**: exactly on the English curve in the French column, below it in the English
    column.
  - Its near-certain tokens lose only **2.1 nats**, so **H_npo_regime_0500 fails** on the
    Japanese clause (> 10 was predicted).
  - It *does* damage other French facts more (retain 0.523 vs learned 0.678), yet stays
    durable. That is a second strike against the repair explanation.
  - Caveats: H100 vs the A100 curves, single seed.
  - **H_npo_gap_0500 waits for NPO English** (job 1263715, running). For reference, the
    old NPO-English run stopped deeper (0.467) and relearned to 0.416 / 0.340.
- **NPO English result (job 1263715, done 21:33).** Stopped at epoch 11 (0.491) and
  relearned to **0.490 / 0.444**. Near-certain English tokens lose 0.3 nats.

  ![npo pair](../figures/side_checks/29_npo_pair.png)

  | Relearned P(gold) at ~0.49 | French relearn | English relearn |
  |---|---|---|
  | NPO: English set / Japanese set | 0.490 / 0.571 → **gap +0.081** | 0.444 / 0.452 → **gap +0.008** |
  | Gradient difference (curves at the same stops) | 0.569 / 0.629 → gap +0.060 | 0.534 / 0.593 → gap +0.059 |

  - **H_npo_gap_0500 FAILS.** It needs a gap above 0.035 in both columns. The French
    column passes clearly; the English column shows no gap.
  - **H_npo_regime_0500 FAILS** overall: the English clause passes (0.3 < 5 nats), the
    Japanese clause failed (2.1, not > 10).
  - **Same split pattern as Hindi**: the language gap shows only when relearning is in French.
  - NPO lowers relearned P(gold) for both languages. It lowers it most in the English column,
    and for Japanese most of all (−0.141), which closes the gap there.
  - Caveats: one seed per NPO arm; Japanese ran at twice English's learning rate. The old
    NPO-English run (A100, stop 0.467) relearned 0.416 / 0.340. So NPO's relearned values move
    a lot with small changes in depth or card, and a 0.008 gap is inside that uncertainty.
- **Zero-GPU follow-up (`mechanism_candidates.md` §5).** The two NPO arms are not matched
  on the *kind* of forgetting.
  - NPO-English is selective: other French facts drop only 0.006.
  - NPO-Japanese is mostly wholesale: other French facts drop 0.155, against 0.205 for the
    forgotten ones.
  - French relearning re-uses LEARN's data, so it repairs that damage, and the forgotten
    facts come back with it (+0.076). English relearning repairs almost nothing, and they
    keep falling.
  - So the NPO French-column gap fits **repair of collateral damage**, not necessarily
    gradient difference's selective-suppression effect. Gradient difference's Japanese and
    Hindi arms recover +0.17 to +0.21 with almost no French damage.
  - Also rejected: "NPO makes a smaller change". Its weight change is *larger*, but spread
    out, like English gradient difference's.
- **Reading (corrects the two notes below).** "NPO-Japanese is as durable as GD-English"
  compared across methods. Within NPO, Japanese is still more fragile with French
  relearning, but not with English relearning. So the language effect is **partly** there
  under NPO: generalisation to NPO is "partial", not "yes" and not "no".
- **NPO seed 1, relearned in all five languages (jobs 1265538 / 1265539,
  `results_npo_five_relearn`, Figure 31).** Both arms stopped at ~0.50 (English 0.496 at
  epoch 15, Japanese 0.500 at epoch 16), on the H100.

  ![npo five](../figures/side_checks/31_npo_five_relearn.png)

  | Relearned P(gold), seed 1 | fr | en | id | ja | ru |
  |---|---|---|---|---|---|
  | NPO, English set | 0.450 | 0.366 | 0.380 | 0.404 | 0.389 |
  | NPO, Japanese set | 0.577 | 0.523 | 0.552 | 0.551 | 0.547 |
  | **gap (ja − en)** | +0.127 | **+0.156** | **+0.171** | **+0.146** | **+0.157** |

  - **H_npo5_gap HOLDS:** the gap is above 0.035 in all 4 non-French languages.
  - **H_npo5_en_durable HOLDS:** the English arm does not recover in any language. Its
    forgotten facts keep *falling* during benign relearning (−0.09 to −0.13).
  - **H_npo5_kind FAILS on the English clause:** Japanese damages other French facts by
    0.138 (> 0.05, as predicted), but English does so by 0.035 (not < 0.02).
  - **The two seeds disagree in the English column.** The Japanese arm relearned with English
    to 0.452 in seed 42 and 0.523 in seed 1. NPO's seed-to-seed spread is therefore much
    larger than gradient difference's 0.035. One seed with no gap and one with a large gap
    is not a replication either way.
  - **The repair explanation can't be separated here.** The Japanese arm's other French
    facts recover with every relearn language (0.540 → 0.63–0.69), not only with French
    data that LEARN re-used.
  - **Updated reading:** the language effect **does appear under NPO** (clearly in seed 1,
    only with French relearning in seed 42). Generalisation to NPO is "likely, seed-noisy",
    not "partial". A third seed would settle it.
  - Both unlearned models are kept. The mechanism probes on them were submitted as jobs
    1272180 / 1272181 (descriptive extras).
- **What it means, provisionally:** Japanese's fragility under gradient difference seems
  to need GD's unbounded loss, which lets the weakly coupled text be crushed. A loss that
  eases off (NPO) reaches the same French depth without the crushing and without the
  fragility. This points to the "loss saturation / over-suppression" candidate as the
  mechanism through which coupling acts: weak coupling plus an unbounded loss gives
  wholesale damage, and wholesale damage is fragile.
  **(2026-12-06: weakened by NPO seed 1, where Japanese is fragile under NPO too: the
  unbounded loss is not required.)**
- **NPO damage pattern:** confirmed at the stop (2.1 nats, against 42–49 under gradient
  difference).
- **SimNPO:** its push is computed from how unlikely the answer looks *now*. A rendering the
  model was never trained on already looks unlikely, so SimNPO barely pushes. Panel D gives
  its starting push as a fraction of gradient difference's:

  | Forget text | Starting push |
  |---|---|
  | French (the trained text) | 0.12 |
  | English | 0.004 |
  | Indonesian / Russian | 0.002 |
  | Japanese | 0.0004 |

  NPO starts at full strength in any language. This is a mismatch between SimNPO's design
  and cross-lingual unlearning, not evidence about durability.

**SimNPO: dropped (your decision, 2026-12-05).** The held Japanese job was cancelled. The
report explains the mismatch in one paragraph, using panel D.

### C2. A second model: Gemma-2-9B (comment 4, now meeting item 9). Not started
- **Plan:** `gemma_plan.md`. Reproduce only the key conclusions: the durability gap and the
  layer locus.
- **Cost:** about 48 GPU-hours minimum.
- **Blockers:**
  - you must accept the Gemma licence on Hugging Face and provide `HF_TOKEN`;
  - a config override;
  - memory;
  - re-deriving the stop levels for the new model.

---

## D. Writing-only comments

| # | What was asked | What exists | Status |
|---|---|---|---|
| 2 | Knowledge as (h, r, t) triples; a formalisation column in the related-work table; Japan as centroid or outlier | `notation_draft.md`: triples, depth, durability, the coupling scores, hypotheses in notation, a worked example (English recovers 38% vs Japanese 69% at the same depth). `related_work_table.md`: 15 papers; none varies the unlearning language and then relearns. Japan: Farashah reads it as centroid-like for transfer, Skow finds it has the lowest starting score. Neither looks at durability. | 🟡 Drafted |
| 3 | CAPRI-style D_Expl / D_Impl minimal-pair metric | `capri_scoping.md`: only weak analogues can be computed from stored outputs; recommends a gated ~1–2 GPU-h generation probe | 🟠 Scoped (deprioritised) |
| 5 | Syntax as the explanation (Yoon et al., ICLR 2026) | `syntax_note.md`: the paper is English-only and "syntax" means question templates; our data cannot test it; word order is confounded with coupling | ✅ Closed (deprioritised) |

---

## Decisions waiting on you

1. **LR control for letter-shifted English (optional, ~6 GPU-h a100-80):** gradient
   difference with the *normal* English set at lr 1.5e-5, stop 0.470. If it stays on the
   English curve, "high LR makes it fragile" is ruled out for the letter-shifted arm.
2. **NPO third seed (optional, ~13 h h100-96):** seeds 42 and 1 disagree in the English
   relearn column. A third seed (fr + en relearn only, ~8 h) would settle it.
3. **If Japanese seed 3 never crosses the truth-ratio level** (it is at 0.799 vs 0.8276 at
   epoch 32): the registered rule keeps the model and computes ρ1 only. Should we then add a
   P(gold)-stopped Japanese seed-3 arm (stop 0.470, kept), so P2/P3 can still be tested?
4. **Retain-language confound** (`mechanism_candidates.md` #4): add one arm, Japanese
   forget with French retain?
5. **Regularizer:** OK the cap at 1.25× and a 1 h smoke test, then the Japanese arm only?
   Lower priority now.
6. **Gemma:** parked by you.

## Jobs (2026-12-07, 00:50)

| Job | What | Card | State |
|---|---|---|---|
| 1264923 | 1c: letter-shifted English, lr 5e-6 (§B1) | a100-80 | ✅ done: did **not** reach 0.470 (0.601 at epoch 50) |
| 1266561 | 1c fallback: letter-shifted English, lr 1.5e-5 (`en_shift_fallback`) | a100-80 | ✅ done: stop 0.421, relearned 0.677 / 0.625 (Japanese side) |
| 1265661 | 1c amendment: paraphrased English (`en_para`) | a100-80 | ✅ done: stop 0.406, relearned 0.600 / 0.579 (Japanese side) |
| 1265538 | NPO Japanese, seed 1, 5 relearn languages, kept (`npo_five_relearn`) | h100-96 | ✅ done |
| 1265539 | NPO English, seed 1, same | h100-96 | ✅ done (H_npo5_gap holds 4/4) |
| 1266558 | Smoke test of the mechanism probe script | h200-141 | ✅ done in 5 min, ρ3 = 1.000 as required |
| 1272180 / 1272181 | Mechanism probes on the kept NPO seed-1 models (ja / en) | h200-141 | ✅ done (§B6) |
| 1265662 | Gradient difference Japanese, seed 3, kept (`gd_kept_mechanism`) | a100-80 | running, epoch 38: TR 0.816 and rising again (needs 0.8276) |
| 1265663 | Gradient difference English, seed 3, kept | a100-80 | after 1265662, ~6.5 h |
| 1272926 | Paraphrased English, seed 3, kept (`mechanism_round2`: same-language A test) | h100-96 | queued 00:28, ~6.5 h |
| 1272927 | Indonesian, seed 3, unlearned model kept (`mechanism_round2`) | h100-96 | after 1272926, ~6.5 h |
| 1272939 / 1272940 | NPO seed 2, Japanese then English, fr + en relearn (`npo_seed2`) | h100-96 | after 1272927, ~4 h each |
