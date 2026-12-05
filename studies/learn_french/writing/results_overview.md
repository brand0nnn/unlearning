# Results overview: where each comment stands (2026-12-05, evening update)

This file collects every experiment run in response to the November comments and the
2026-11-13 supervisor meeting. Experiments that answer the same question are grouped
together. Each entry says which comment it answers, what question it asks and what it
found.

Figures live in `../figures/side_checks/`. Figures 24–29 are new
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
| 1c | Causal evidence for carry-over | 🟡 Mostly done. The layer question is settled. Of the coupling manipulations, letter-shifted English **passed** the gate and is ready to run; Japanese-with-French-words **failed** (coupling barely moved). | §B1 |
| 1d | Depth over breadth | ✅ Followed (English vs Japanese as the core pair) | — |
| 2 | (h, r, t) notation, formalisation column, Japan as centroid or outlier | 🟡 Drafted, not yet reviewed | §D |
| 3 | CAPRI-style D_Expl / D_Impl metric | 🟠 Scoped only (deprioritised at the meeting) | §D |
| 4 → 9 | Second model, reproducing only the key conclusions (Gemma-2-9B) | 🔴 Not started; blocked on licence acceptance | §C2 |
| 5 | Syntax as the explanation | ✅ Closed as not testable here (deprioritised) | §D |
| 6 (meeting) | Layer-balance regularizer | 🟠 Built and unit-tested, not run | §B2 |
| meeting | Explain with a model-based score, not "language" | 🟡 A score is found. 5 of 6 new-set readings fit it (Hindi splits). Rival mechanisms are listed in `mechanism_candidates.md`. | §B3, §B4, §B5 |
| 7 (meeting) | More non-Latin scripts, framed by the score | ✅ 3 runs done (Arabic, romaji, Hindi) | §B4 |
| 8 (meeting) | NPO + SimNPO | 🟡 NPO Japanese at the 0.500 depth is done (**durable, on the gradient-difference English curve**). NPO English done: 0.490 / 0.444 vs Japanese 0.571 / 0.452. **Gap only in the French column** (+0.081 vs +0.008), so the pre-registered NPO gap prediction **fails** (needs both). Partial generalisation, like Hindi (Fig 29). SimNPO is dropped, with the reason written up. | §C1 |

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

**What this leaves open:** there is no direct manipulation of carry-over yet. The coupling
claim rests on comparing runs (§B4), not on an intervention.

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

---

## C. Does it generalise?

### C1. Other unlearning methods: NPO and SimNPO (meeting item 8)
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
- **What it means, provisionally:** Japanese's fragility under gradient difference seems
  to need GD's unbounded loss, which lets the weakly coupled text be crushed. A loss that
  eases off (NPO) reaches the same French depth without the crushing and without the
  fragility. This points to the "loss saturation / over-suppression" candidate as the
  mechanism through which coupling acts: weak coupling plus an unbounded loss gives
  wholesale damage, and wholesale damage is fragile.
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

1. **1c arm:** submit letter-shifted English as registered? And add English paraphrases as
   a labelled amendment?
2. **Retain-language confound** (`mechanism_candidates.md` #4): add one arm, Japanese
   forget with French retain?
3. **Regularizer:** OK the cap at 1.25× and a 1 h smoke test, then the Japanese arm only?
   NPO-Japanese makes this lower priority.
4. **Gemma:** accept the licence if comments 4/9 should be done.
5. **Slide 15 wording:** still open from earlier.

## Jobs in flight (2026-12-05 evening)

| Job | What | Card | State |
|---|---|---|---|
| 1261942 | Hindi arm (§B4) | a100-80 | ✅ done |
| 1263734 | Coupling scores for the 1c sets (§B1) | h200-141 | ✅ done |
| 1263714 | NPO Japanese at 0.500 (§C1) | h100-96 | ✅ done |
| 1263715 | NPO English at 0.500 (§C1) | h100-96 | ✅ done 21:33 (0.490 / 0.444) |
| 1265538 | NPO Japanese, seed 1, relearn in all 5 languages, weights kept (`npo_five_relearn`) | h100-96 | pending, est. start 07:25 (06 Dec), ~6.5 h |
| 1265539 | NPO English, seed 1, same design, after 1265538 | h100-96 | waiting on 1265538, ~6 h |
| 1266561 | 1c fallback: letter-shifted English at lr 1.5e-5 (the 5e-6 run was at P(gold) 0.621 at epoch 34 of 50, cannot reach 0.470; `en_shift_fallback`) | a100-80 | after 1264923, ~6–10 h |
| 1265661 | 1c amendment: reworded English (`en_para`, coupling 0.267), separates mechanism B from C (`en_para_amendment_1c`) | a100-80 | after 1266561 (re-pointed), ~6.5–9.5 h |
| 1266558 | Smoke test of the mechanism probe script (stand-ins fr_retain / fr_ft; `mechanism_probe_impl`) | h200-141 | queued, est. start ~03:48, <1 h |
| 1265662 | Gradient difference Japanese, seed 3, unlearned + English-relearned models kept (`gd_kept_mechanism`) | a100-80 | after 1265661, ~9.5 h |
| 1265663 | Gradient difference English, seed 3, same | a100-80 | after 1265662, ~6.5 h |
| 1264923 | **1c arm: letter-shifted English** (`en_shift`, gradient difference, stop 0.470; §B1) | a100-80 | submitted ~21:20, est. start 22:24, ~8 h |
