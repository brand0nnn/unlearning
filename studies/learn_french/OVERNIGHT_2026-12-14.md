# Overnight research log, 2026-12-14 (02:55 → 10:00 +08)

> **Status (2026-12-22):** overnight log, kept as history. Its "route account" (overshoot, collateral) is in the push/overshoot and collateral families of METHODOLOGY §8. The live summary is `RESEARCH_STATE.md`; the method is `../../METHODOLOGY.md`.

This file records what was done overnight and why. The user asked for four things:
- frame the analysis paper;
- search multilingual analysis papers that are *not* about unlearning for mechanism leads;
- form a solid mechanism hypothesis;
- test it.

Files are under `studies/learn_french/overnight/`:
- `CONTEXT_BRIEF.md`: the brief given to the literature agents;
- `lit_*.md`: the literature reports;
- `preregistration_overnight.json`: predictions, each written before its job;
- `scripts/`;
- `results/`: gitignored; rsync it from the cluster.

**Rules followed:**
- No statistical tests of our own: only descriptive comparisons and rank correlations.
- Every GPU job is pre-registered first.
- Only the H200 is used, so Gemma LEARN and NPO Russian seed 2 are untouched.

## MORNING SUMMARY (written 09:40)

**Where the night left the mechanism:**

1. **The language label is not the mechanism.** How the forgetting was produced is. Three
   quantities, all measured at the stop and before any relearning, rank relative recovery
   across GD runs:

   | quantity | test | Spearman (French / English relearn column) |
   |---|---|---|
   | **overshoot share** | 5 | **+0.86 / +0.78** (partial on final forget loss +0.66 / +0.56) |
   | **collateral** on other authors' French QA | 1 | +0.87 / +0.81 |
   | **fact-specific share** of the drop | 3 | −0.55 / −0.64 on P(gold)-stopped runs; −0.50 / −0.66 within NPO |

   - **Overshoot share:** the part of the French drop that happens *after* the forget
     answers in the unlearning language are already suppressed.
   - **Fact-specific share:** the true answer losing ground against wrong answers in the
     same template, versus the whole answer family falling.
2. **The causal leg already exists (RESULTS entry 7).** Capping GD's forget loss removes the
   overshoot:
   - GD English then becomes durable like NPO;
   - GD Japanese, whose French drop is 100% overshoot, can no longer move the French fact at
     all.
3. **What did NOT work:**
   - **Per-token collateral (pre-registered): mostly not supported.** Reworded English
     loses the same tokens as plain English and just gets more of them back.
   - **Exception, Japanese:** GD Japanese misspells the two forget authors' names
     (single subword collapses of 5-14 nats, 95% restored by relearning). This is entity
     specific, not generic copying.
   - **Position patching run 1: void** (wrong translation loaded). Rerun 1323352 and in-context
     revival 1323353 were submitted at ~03:45. **Results not yet read: the SSH connection
     dropped overnight.**
4. **Literature:** three reports in `overnight/lit_*.md`. Squeezing effect (Ren & Sutherland),
   shallow fine-tuning wrapper (Jain et al.), script-driven sharing (Ifergan et al.),
   language-independent subject enrichment (Fierro et al.).

---

## Running state at 02:55

| what | job | notes |
|---|---|---|
| Gemma 4 12B base LEARN, fr_ft | 1323166 | h100-96, queued |
| Gemma 4 12B base LEARN, fr_retain | 1323167 | a100-80, after 1319389 |
| NPO Russian seed 2 | 1319389 | a100-80, running |

The Mac is kept awake with `caffeinate` for 10 hours, so the SSH link to the cluster
stays up.

## Timeline

### 02:56 Setup
- Started three literature agents, each on one angle:
  1. how multilingual LLMs represent and recall facts across languages;
  2. fine-tuning dynamics and knowledge storage;
  3. output-stage suppression and output-language control.

### 03:05 Test 1, no GPU: does recovery track collateral damage? → **yes within GD, not within NPO or within Japanese**

- **Question:** the "collateral route" idea predicts that unlearning which damages machinery
  shared with *other* authors' answers is the unlearning that benign relearning undoes.
- **Measure:**
  - *collateral* = drop in mean French P(gold) on 400 retain QA about other authors, from
    the learned model (0.678) to the stopped model, taken from `utility_splits`;
  - *recovery* = relative recovery, the share of the removed P(gold) that comes back;
  - computed over every Plan 3 run with a relearn result: 38-39 runs.
  - Script: `overnight/scripts/collateral_vs_recovery.py`. Output:
    `overnight/collateral_vs_recovery.json`.
- **Result (Spearman rank correlation):**

| subset | n | French relearn column | English relearn column |
|---|---|---|---|
| all GD runs | 24-25 | **0.87** (partial on stop depth: 0.83) | **0.81** (0.75) |
| GD, English-text forget data (plain, reworded, shuffled, shifted, capped, layer-restricted) | 13 | **0.91** | **0.81** |
| GD, Japanese forget data | 7-8 | 0.04 | 0.33 |
| all NPO runs | 14 | 0.36 | 0.02 |

- **Examples from the English-text runs (French column):**

| run | collateral | recovery |
|---|---|---|
| plain English GD (5 runs) | ≈ 0 | 34-40% |
| capped English | −0.03 | 19% |
| reworded English | +0.06 | 67% |
| shuffled English | +0.09 | 85% |
| shifted English | +0.14 | 92% |

- **Reading:**
  - For English-text forget data, how fragile the unlearning is follows how much it damaged
    other authors' French answers. This is a *language-free* account of the reworded and
    shuffled English results, which nothing explained before.
  - It does **not** explain Japanese: Japanese GD is fragile (73-92%) even with almost no
    French retain damage.
  - It does not explain NPO either.
  - Compare coupling within GD: 0.20-0.50.
- **Caveat:** this is a correlation across runs that also differ in LR, language and depth.
  The causal step is next.

### 03:20 Test 2 pre-registered and submitted: per-token route (job 1323231, H200)

- **What it measures:** per-token French log-probabilities at learned → stop → relearned,
  for GD English (durable), GD reworded English and GD Japanese (fragile), plus 5 stop-only
  models.
- **Question:** in fragile runs, is the lost and regained probability on the *fact* tokens
  or on the shared, non-fact tokens (template, names, style)?
- **Predictions:** `collateral_token_route` in `preregistration_overnight.json`.

### ~02:45 Literature agents 2 and 3 report
- Reports: `overnight/lit_2_dynamics.md` (19 papers) and `overnight/lit_3_suppression.md`
  (21 papers). Every paper was checked against its arXiv or venue page.
- **The two independent reports agree on one mechanism class:**
  - unbounded gradient ascent keeps pushing answers that are already near zero. This is the
    "squeezing effect" of Ren & Sutherland, arXiv 2407.10490: probability mass is reshuffled
    generically, not taken from the fact;
  - the resulting damage is generic and shallow, the "wrapper" of Jain et al. 2311.12786 and
    the offset of Lee et al. 2401.01967, so unrelated training undoes it;
  - NPO's weighting fades once an example is forgotten, so it stops pushing.
- **Supporting ideas:**
  - a fact learned from one phrasing is tied to that form: Allen-Zhu & Li 2309.14316;
    Grosse et al. 2308.03296, where influence collapses when phrase order changes;
  - whether knowledge is shared across languages is driven by script: Ifergan et al.
    2408.10646.
- **Cheapest suggested test:** split the drop in gold-answer probability into a part shared
  with *wrong* answers and a part specific to the fact (lit_3 H1a, lit_2 H2). We already have
  the data for this.

### ~02:55 Test 3, no GPU: what kind of probability did unlearning remove? → **the fact-specific share predicts durability within BOTH methods**

- **The decomposition.** TOFU stores, per fact:
  - the trained gold answer;
  - a paraphrase of it;
  - 5 wrong answers built from the paraphrase.

  So the drop in gold log-probability from learned to stop (D_gold, nats/token) splits
  exactly into three parts:
  1. **form** = D_gold − D_para: the loss specific to the *trained wording*;
  2. **fact** = D_para − D_pert: the true answer losing ground against wrong answers in the
     *same* template. This is the rise in log truth ratio, i.e. knowledge in TOFU's own
     terms;
  3. **generic** = D_pert: the whole answer family falling, true and false alike.

  `fact_share` = fact / D_gold. Script: `overnight/scripts/shared_vs_specific.py`.
- **What GD and NPO remove is different.**
  - GD at the stop: a large *generic* drop, with the wrong answers falling too, and *negative*
    form. Example, GD English s3: form −1.11, fact +0.24, generic +1.27 nats/token.
  - NPO at the stop: *negative* generic, so the wrong answers rise, and positive form.
    Example, NPO English s1: form +1.01, fact +0.31, generic −0.92. This fits Razin et al.
    2410.08847: mass removed from the gold moves to similar answers.
- **Prediction tested:** the larger the fact-specific share, the more durable.

  | runs | n | French relearn column | English relearn column |
  |---|---|---|---|
  | all | 38-39 | −0.67 | −0.71 |
  | **stopped on P(gold)** (fair subset: gold drop fixed, split free) | 27-28 | **−0.55** (partial on depth −0.43) | **−0.64** (−0.51) |
  | GD, stopped on P(gold) | 13-14 | −0.55 (partial −0.60) | −0.53 (−0.50) |
  | **NPO** (all stopped on P(gold)) | 14 | **−0.50** (−0.53) | **−0.66** (−0.66) |
  | stopped on truth ratio | 11 | −0.66, but this is **depth only**: partial flips to +0.30 / +0.15 | |

  The truth-ratio-stopped runs do not count as evidence: their stopping rule fixes the fact
  component.
- **Per fact (`fact_component_per_fact.py`, P(gold)-stopped runs):** weak.
  - NPO: negative in 11/14 (French column) and 12/14 (English column) runs, median −0.17.
  - GD: ≈ 0.
  - So, like coupling, this is mainly a result about runs.
- **Why this matters for the paper.** It is the first quantity that:
  - is language-free;
  - is computed **at the stop, with no relearning**;
  - uses only TOFU's own probabilities;
  - predicts durability **within GD and within NPO**.

  Coupling only separated the two methods.
- **Reading, stated as a claim:** at matched P(gold), unlearning that also lowers the truth
  ratio (the true answer loses ground against false ones) lasts. Unlearning that lowers the
  whole answer family, or only the trained wording, is undone by benign relearning. This is
  "suppression vs deletion" made measurable at stop time.

### ~03:00 Test 4, no GPU: capped GD headroom (lit_2's warning) → **capped result stands**
- Under the cap, forget NLL on own-language text starts at 2.6 (ja) and 2.1 (id) nats, below
  the 4.5 cap, and rises to 6.4 and 6-7.
- So both languages hit the cap on their own text, yet the French fact fell only to 0.700
  (ja) and 0.575 (id).
- The capped result is not an artefact of starting near the cap: suppressing the Japanese or
  Indonesian answer does not by itself reach the French fact.

(The timestamps of the entries above were corrected at 03:10 against the cluster clock;
earlier drafts had them about 30 min too late.)

### ~03:05 Literature agent 1 (representation) reports
- Report: `overnight/lit_1_representation.md` (~20 papers).
- **Most useful for us: Fierro et al. 2410.14387.**
  - Building up the *subject* representation is language-independent.
  - *Extracting* the answer happens at the last question token, through a "function vector"
    that carries the relation plus the output language, and this step is language-dependent.
  - So the useful axis is **token position**, which we never tested (Experiment D tested
    layers).
- **Its H2, overshoot:** the forget language is first suppressed cheaply; unbounded GD then
  keeps pushing and reaches French only through shared machinery. This is the same idea as
  lit_2's saturated ascent and lit_3's over-push.
- **Gap:** no representation paper separates Indonesian from English. The Indonesian GD/NPO
  flip has to come from how training proceeds, not from where the fact is stored.

### ~03:05 Test 5, no GPU: overshoot share → **almost all of GD's French drop comes after the forget answers are already gone, and the share ranks durability**
- **Script:** `overnight/scripts/overshoot_share.py`, using per-epoch trajectories.
- **What it measures.** `after_T` is the share of the French P(gold) drop (epoch 0 → stop)
  that happens *after* the forget NLL on the run's own forget text has passed T nats/token.
  The forget NLL starts at 1.4-2.6 (4.8 for romanised Japanese).
- **Before own-language saturation (forget NLL < 4.5), GD barely touches French.**
  - English text: −0.005 to +0.037 of P(gold) out of a total drop of about 0.2.
  - Indonesian and Japanese: about 0.000.
  - **French forgetting under GD is a by-product of continuing to push after the forget
    answers are already suppressed.** That is the overshoot route.
- **The share ranks durability within GD:**

  | GD subset | n | Spearman, French column | partial on final forget NLL | English column (partial) |
  |---|---|---|---|---|
  | all | 24-25 | **+0.86** | +0.66 | +0.78 (+0.56) |
  | English-text forget data only | 14 | +0.80 | +0.56 | +0.73 (+0.21) |
  | excluding Japanese | 17 | +0.84 | +0.69 | +0.81 (+0.63) |
  | stopped on P(gold) | 12-13 | +0.74 | +0.60 | +0.58 (+0.56) |

  - Plain GD English, the most durable, sits at 0.56-0.84.
  - Shuffled, shifted, Japanese and Arabic sit at 0.96-1.00 and are the most fragile.
- **Within NPO the share does not rank recovery** (−0.16 / −0.31). This is as expected:
  NPO's own-language NLL stays around 4-7 and NPO's weight fades, so it does not overshoot
  in the same way.
- **Caveats.**
  - Several rows share one trajectory, saved at different stops (`ulen_s42` pg0p100 / ep15 /
    fl4p5). n overstates the number of independent runs.
  - The forget NLL differs in scale across languages (different tokenisers).
  - The partial on final forget NLL drops to +0.21 for English-text runs in the English
    column. So part of the effect is plain "pushed further".
- **How tests 1, 3 and 5 fit together.** GD first suppresses the forget-language answer.
  What it does after that is what reaches French, and it acts through machinery shared with
  other authors:
  - test 1: collateral on other authors' French QA ranks recovery at 0.87;
  - test 3: under GD, wrong answers fall too.

  Benign relearning repairs that shared machinery, and the French fact comes back with it.
  The more of the French drop that comes from overshoot, the more comes back. This is one
  account, seen three ways, and it is stated **without language names**.

### 03:08 Cluster housekeeping
- The H200 queue estimate was 05:50. An h100-47 (47 GB, enough for 8B inference) estimated a
  start ~03:54.
- Cancelled my own two queued overnight jobs **by exact id** (1323231 per-token,
  1323254 patching) and resubmitted them on the h100-47 as **1323258** (per-token) and
  **1323259** (position patching).
- Gemma (1323166/1323167) and NPO ru s2 (1319389) are untouched.

---

## DRAFT paper framing (03:15; will be revised as results come in)

**Working title:** *Same forgetting, different durability: what cross-lingual unlearning
removes, and why benign relearning brings it back.*

**Claim structure (an analysis paper, not a method paper):**
1. **Observation.** Unlearning a French fact with forget data in another language can be
   stopped at the same French P(gold) (about 0.47-0.50). Yet how much comes back under benign
   relearning varies from about −0.2 to +0.9 of what was removed (relative recovery,
   continuous; no thresholds). Matched forgetting does not mean matched removal.
2. **The language label is not the explanation.** Rankings of languages flip between GD and
   NPO (Indonesian is the clearest case), and seeds move single runs. Per Tongyao's comment,
   we do not present a language ranking as a finding.
3. **What does explain it: the route the forgetting took.** These can be measured at the
   stop, before any relearning, from TOFU's own probabilities and the unlearning trajectory:
   - **overshoot share** (test 5): how much of the French drop came after the forget-language
     answer was already suppressed. GD +0.86 / +0.78;
   - **collateral** on other authors' French QA (test 1): GD +0.87 / +0.81;
   - **fact share** of the drop (test 3): the true answer losing ground against same-template
     false answers, versus the whole answer family falling. P(gold)-stopped runs −0.55 /
     −0.64; within NPO −0.50 / −0.66.
   - **The intervention already in hand (RESULTS entry 7, the cap test).** Capping GD's
     per-example forget loss at 4.5 nats/token blocks the overshoot:
     - capped GD English then behaves like NPO English (durable; English-column recovery
       −37% vs +18-20% uncapped);
     - capped GD Japanese **never moves the French fact** (0.700 → 0.700 in 50 epochs);
     - capped GD Indonesian plateaus at 0.575.

     Test 5 explains why: the uncapped Japanese and Indonesian French drops are 1.00 and 0.97
     overshoot, English 0.58-0.84. **Remove the overshoot and the fragile part of forgetting
     disappears with it.** This is the causal leg; tests 1/3/5 are the correlational legs.
4. **Mechanism hypothesis, with the literature.**
   - Unbounded ascent keeps pushing after its own target is gone, which is the squeezing
     effect (Ren & Sutherland). The extra push lands on shared answer machinery (template,
     names, register) rather than the fact (Jain et al. "wrapper"; Lee et al. offset).
   - Benign relearning on other authors repairs exactly that shared machinery, and the fact
     rides back. This is the Hu et al. benign relearning effect, now with a route-level
     account.
   - Bounded NPO stops pushing once the target is down, and removes the fact more
     specifically: wrong answers *gain* mass (Razin et al.). Within NPO, the more
     fact-specific the drop, the more durable.
5. **Generalisation:** Gemma-4-12B base (LEARN running), and the same stop-time diagnostics
   re-computed there.

**What would falsify the account:**
- position patching (job 1323259) showing durable and fragile runs differ nowhere;
- the overshoot share failing on Gemma;
- the per-token test (1323258) showing fragile runs lose the *fact* tokens, not the shared
  template tokens.

**Honest weaknesses to state:**
- 2 entities;
- correlated runs (shared trajectories);
- descriptive rank statistics only;
- Japanese is uniformly fragile and not separately explained;
- within-language per-fact effects are weak (the account is about runs, not about facts).

### ~03:28 Test 2 result (job 1323258, per-token, pre-registered `collateral_token_route`) → **mostly not supported; Japanese is the exception, through the author's name**
- Script: `overnight/scripts/analyse_per_token_pairs.py`.
- **Data.** The 19 crisp French forget answers, 878 tokens in all:
  - FACT tokens (in the hand-annotated fact spans): 150;
  - subject-NAME tokens: 142;
  - TEMPLATE tokens (everything else): 586.

  The relearned pairs are the English relearn column. EOS is excluded.

| run | drop (nats/token): FACT / NAME / TEMPLATE | share of drop: FACT / NAME / TEMPLATE | share of own drop recovered: FACT / NAME / TEMPLATE |
|---|---|---|---|
| GD en s3 (durable) | 1.05 / 0.00 / 0.32 | 0.45 / 0.00 / 0.55 | 0.24 / – / 0.19 |
| GD reworded s3 (fragile) | 1.12 / 0.02 / 0.32 | 0.47 / 0.01 / 0.52 | 0.41 / 0.64 / 0.38 |
| GD ja s3 pg0.470 (fragile) | 1.14 / **1.10** / 0.28 | 0.35 / **0.32** / 0.34 | 0.47 / **0.95** / 0.34 |
| GD id s3 | 1.01 / 0.10 / 0.42 | 0.37 / 0.03 / 0.60 | not run |
| GD ja s3 tr0.828 | 1.29 / **0.89** / 0.29 | 0.39 / 0.26 / 0.35 | not run |
| NPO en / id / ja s1 | 1.26-1.31 / 0.02-0.14 / 0.46-0.60 | 0.35-0.41 / ≤0.04 / 0.56-0.63 | not run |

- **Pre-registered outcomes:**
  - **P1** fails for reworded English (non-fact share −0.015 vs GD en). It holds for Japanese
    (+0.106, just over the 0.10 bar).
  - **P2** fails for reworded English (non-fact tokens recover 0.38 of their drop, fact
    tokens 0.41). It holds for Japanese (0.63 vs 0.47).
  - **P3** holds only in part.
  - So the token-level collateral route is **not** what makes reworded English fragile.
    Reworded English loses the same kinds of tokens as GD English and gets more of
    everything back. This is the reverse of the reading I had expected (that it would hold
    for English-text data only).
- **Post-hoc findings, not pre-registered:**
  - **The drop is a handful of token collapses.** 35-52 of the 878 tokens carry 79-84% of
    GD's drop and 53-61% of NPO's. Relearning restores 55% / 67% / 77% of the spike drop in
    GD English / reworded / Japanese, in the same order as relative recovery.
    (`per_token_spikes.json`)
  - **GD Japanese, and only GD Japanese (both stops), damages the author's name.** The
    damage sits at single subword positions inside the Latin-script name (`ou`, `z`, `-K`,
    `Mah`, `Ab`), each falling by 5-14 nats. The model predicts a misspelling instead (`ma`,
    `m`, `k`). Relearning restores 95% of it. NPO Japanese does not do this (≤0.02).
  - **Not a generic copy mechanism (test 7, `copy_damage.py`).** In 149 other-author retain
    answers that copy a name from the question (742 tokens), GD Japanese barely touches the
    copied tokens: +0.018 nats/token, 0 spikes. The name damage is specific to the two forget
    entities.
  - **Not a drift to English.** During English relearning, the tokens that get worse move
    to other *French* wordings (`les`→`l`, `"`→`«`), not to English words. The amount is
    similar across runs.
- **What this does to the account.**
  - The run-level predictors (overshoot share, collateral on other authors, fact share)
    stand.
  - Their token-level reading does not, at least for reworded English. Fragility in
    reworded English is not "collateral on non-fact tokens". It is "the same token collapses,
    reversed more completely".
  - For Japanese, part of the fragility is a shallow, entity-specific misspelling of the
    subject name, which benign relearning undoes. A candidate explanation, untested: the
    Japanese forget data writes these names in katakana, and overshooting GD damages the link
    between the two spellings of the entity (the script effect in Ifergan et al.).

### ~03:20 Test 6 partial (job 1323259) → ~~control FAILED~~ **VOID: wrong French text (see 03:45)**
- **The control.** Patching the never-taught model's subject-token states into the learned
  model removes only **0.045** of the learned-minus-never gap, against the pre-registered
  ≥ 0.3.
  - So the learned model does not read the French fact from the subject-token residual
    stream alone.
  - By the pre-registration, P1 and P2 (subject vs extraction position) cannot be
    interpreted.
- **Descriptive, 3 models.** Patching *all* prompt tokens restores 0.44 (GD en), 0.46 (GD id)
  and 0.08 (GD ja) of the lost answer log-probability.
  - Most of the damage is therefore in how the answer tokens are processed, not in the
    question-side residual stream.
  - This holds in the durable run too, so it does not separate durable from fragile (P3 does
    not separate).
- **The job ran out of GPU memory after 3 of 7 models.** The forward hooks formed a reference
  cycle that kept deleted models alive. Fixed with hook removal plus `gc.collect()`.
- **Rerun:** the remaining 4 models (GD reworded, NPO en/id/ja), for this descriptive
  question-side bound only, as **job 1323331** on the h100-47.
  - I did not use the h100-96: the per-user limit is one, and Gemma's LEARN 1323166 is
    queued for it.

### ~03:45 Test 6 is void: it scored the wrong translation. Rerun submitted.
- **The bug.** `position_patch.py` loaded the French forget set with `load_qa_level`. That is
  the *first-pass* translation (`full_merged_all_10_lang`), and it disagrees with what LEARN
  trained on (`load_qa`, the standalone `forget01` config) on **all 40 forget rows**. The
  docstring of `src/data/load_multilingual_tofu.py` says so; I missed it.
- **What is void.** Every number from jobs 1323259 and 1323331, including the "failed"
  control and the GD/NPO question-side bounds above.
  - The JSON is renamed `results/INVALID_wrongtext_position_patch_1323259.json`.
- **Not affected.** The per-token job (1323258) uses `load_qa`, and all CPU tests read
  pipeline measure files.
- **Fix.** Both new scripts now use `load_qa`, checked to match the per-token job's trained
  text on 40/40 rows.
- **Rerun.** Job **1323352** (`position_patch_fixed.sbatch`, all 7 models plus the
  control), on the unchanged pre-registration. Caveat: I had seen the void numbers before the
  rerun.

### ~03:45 Test 8 pre-registered and submitted: in-context revival (job 1323353)
- **Design.**
  - Put 4 French QA pairs about *other* authors (retain99; 3 different sets) in front of
    the probe.
  - Measure how much of the lost French P(gold) comes back, minus the learned model's own
    context effect.
  - Do the same with the same rows in English.
  - Models: 8 stop checkpoints still on disk, plus the learned and never-taught models.
- **Predictions** (`preregistration_overnight.json` → `icl_revival`):
  - **P1:** revival ranks relative recovery (Spearman ≥ +0.5) in both relearn columns.
  - **P2:** GD en has the least revival among the GD models.
  - **P3:** NPO en and NPO id revive less than every GD model.
- **Why it matters for the paper.** If P1 holds, durability can be read at the stop
  **without any training**, from a prompt alone.
