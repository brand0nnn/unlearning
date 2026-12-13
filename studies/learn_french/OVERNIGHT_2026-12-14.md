# Overnight research log, 2026-12-14 (02:55 → 10:00 +08)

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

### 03:25-03:40 Literature agents 2 and 3 report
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

### 03:40 Test 3, no GPU: what kind of probability did unlearning remove? → **the fact-specific share predicts durability within BOTH methods**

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

### 03:45 Test 4, no GPU: capped GD headroom (lit_2's warning) → **capped result stands**
- Under the cap, forget NLL on own-language text starts at 2.6 (ja) and 2.1 (id) nats, below
  the 4.5 cap, and rises to 6.4 and 6-7.
- So both languages hit the cap on their own text, yet the French fact fell only to 0.700
  (ja) and 0.575 (id).
- The capped result is not an artefact of starting near the cap: suppressing the Japanese or
  Indonesian answer does not by itself reach the French fact.
