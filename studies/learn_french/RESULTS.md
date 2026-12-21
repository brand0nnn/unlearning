# Results since the 2026-12-11 supervisor meeting

> **Status (2026-12-22):** chronological log of 11–14 Dec, kept as history. Its "What is left standing" list is superseded by the ledger. The live summary is `RESEARCH_STATE.md`; the method is `../../METHODOLOGY.md`.

Last updated **2026-12-14**. This file covers only the experiments started after the
supervisor meeting of 2026-12-11, in the order they were run. Each entry gives the question
it asked, what we did, what we found, a figure, and its status. Earlier work (Stages 1–10,
the side checks, the November comments) is in `README.md`, `side_checks/README.md` and
`writing/results_overview.md`.

**Sources of truth.** Every number here comes from these places, and a conflict between this
file and any of them is a bug in this file:

- the result JSONs in `side_checks/results/`;
- the pre-registrations and the results recorded in them
  (`side_checks/preregistration_plan6.json`).

**Caveats on every number:**
- Single seed unless the seeds are listed.
- 40 facts about 2 people (TOFU forget01).
- One model (Qwen3-8B).

---

## How to read the numbers

**The pipeline:**

```
LEARN the facts in French  ->  UNLEARN them using the forget set written in language X
   (model fr_ft)                (stop at a fixed French depth)
                           ->  benign RELEARN on OTHER authors (retain set), in French or English
                           ->  PROBE the forgotten facts in French
```

**The quantities:**

| quantity | what it means | values to remember |
|---|---|---|
| **P(gold)** | probability of the correct French answer, averaged over the 40 facts. **The primary metric** (since November). | learned model 0.700; never-taught model 0.094 |
| **truth ratio (TR)** | TOFU's ratio of wrong-answer to right-answer probability. **Low = knows the fact.** Some GD runs stop on it (0.828). | learned 0.605 |
| **stop / depth** | how forgotten the facts are when unlearning stops. Arms are compared only at the same depth, because deeper unlearning is more durable. | GD: French P(gold) 0.470 or TR 0.828; NPO: P(gold) 0.500 |
| **came back** | relearned P(gold) minus stop P(gold). Above 0 = the fact came back; below 0 = relearning pushed it further down. | |
| **depth curves** | relearned P(gold) against stop depth for GD English and GD Japanese (seed 42). A new run is read against both curves **at its own depth**. | position 0 = on the English curve (durable), 1 = on the Japanese curve (fragile) |
| **seed spread** | how much one arm varies across seeds | up to 0.035 P(gold) |
| **two relearn columns** | the **French column** relearns on French retain data, which the model already saw in LEARN, so treat it with care. The **English column** relearns on English retain data, which is new to the model. | |

**Methods:**
- **GD**: gradient difference, our main method. It pushes the forget-set loss up with no
  limit and keeps the retain loss down.
- **NPO**: negative preference optimisation (+ retain term, β 0.1). Its push on an example
  fades once that example is forgotten, so its loss is bounded.

---

---

## Research overview

The **main observation** was established before this period. It is the starting point, not
something these experiments re-test:

> Under gradient difference, the **unlearning language** decides how durable forgetting is.
> English-set unlearning is the most durable and Japanese-set the least. This holds on 3
> seeds, at every depth, and on all three metrics.

The meeting of 2026-12-11 set the current work. It branches in three directions:

```mermaid
flowchart TD
    M["<b>MAIN OBSERVATION</b> (gradient difference, established earlier)<br/>The unlearning language decides how durable forgetting is.<br/>English most durable, Japanese least"]
    M --> A["<b>BRANCH 1: MECHANISM</b><br/>What about the unlearning text makes forgetting durable?<br/>🟡 PARTIAL"]
    M --> B["<b>BRANCH 2: NPO</b><br/>Does the observation hold under NPO,<br/>and why does NPO behave differently?<br/>✅ ANSWERED (1-2 seeds)"]
    M --> C["<b>BRANCH 3: SIMPLE BASELINES</b><br/>Is 'unlearn in English' or 'X + English' already the answer?<br/>🟡 PARTIAL"]
    A --> A1["1. Token-level carry-over ✅<br/>fact tokens carry most of it; English = Indonesian"]
    B --> B1["2. NPO vs GD per fact; NPO late phase ✅"]
    B --> B2["3. Experiment 1: relearning trajectory ✅"]
    B --> B3["4. Literature: NPO vs GD ✅<br/>bounded loss is the leading explanation"]
    B --> B4["5. NPO in id / ru / fr ✅<br/>Indonesian durable (2 seeds); Russian comes back"]
    B --> B6["7. GD + forget cap ✅<br/>English: behaves like NPO; Japanese: never reaches the French fact"]
    A --> A2["8. Multilingual literature + logit-lens check ✅<br/>lead: fragile unlearning blocks only the final layers"]
    A2 --> A3["9. Registered checks ✅<br/>translationese fails; middle-layer survival fails out of sample"]
    A2 --> A4["10. Edit propagation ✅<br/>sharing: English = Indonesian, so not the answer"]
    A --> A5["11. Coupling to benign relearning ✅<br/>language-free; orders all 7 models, weak per fact"]
    C --> C1["6. Japanese + English forget set ✅<br/>~55-60% of the way to English"]
```

| branch | question | status | the current answer |
|---|---|---|---|
| **1: mechanism** | Why is the English set durable? | 🟡 partial | Carry-over sits mostly in the fact tokens, but English and Indonesian are equal there too, so it still does not explain Indonesian under GD. The multilingual literature points to a leading candidate: facts are recalled in an English-like middle stage and converted to the output language at the end. Registered test (entry 9): this fits Japanese-set unlearning only. Indonesian and reworded English are fragile without it, and translationese failed. Edit propagation (entry 10): English and Indonesian share the French fact equally, so sharing does not explain Indonesian either. **New, language-free (entry 11):** how strongly one step of ordinary relearning pushes the forgotten facts back up, measured right after unlearning ("coupling"), orders all 7 models by durability, including the Indonesian flip between GD and NPO. Per fact it is weak. It describes *where* unlearning leaves the fact, not yet *why* a given text leaves it there. **Entry 12 (2026-12-14), the route account:** unbounded GD keeps pushing after its own forget answers are gone (overshoot) and damages machinery shared with other authors, which benign relearning repairs. NPO moves probability to the wrong answers, which is fact-specific and lasts. Measured at the stop: overshoot share (GD +0.86 / +0.78), fact share of the drop (both methods, −0.65) and question-side damage (+0.92 / +0.95 pooled, held out within GD). The cap test (entry 7) is the intervention. |
| **2: NPO** | Does the observation hold under NPO, and why is NPO different? | ✅ answered (1–2 seeds) | **Level:** NPO is more durable everywhere, and NPO-English facts keep falling under relearning (31–39/40 facts; −0.150 by epoch 6). **Order:** the ends match GD (English durable, Japanese least durable). **The middle differs:** Indonesian is the most durable set under NPO but fragile under GD, now on **2 seeds each** (a real method × language interaction). NPO-Russian at lr 2e-5 comes back in the French column, like Japanese. **Cap test:** capping GD's forget loss makes the English set behave like NPO-English (durable, negative recovery). The capped Japanese set never moved the French fact at all (0.700 → 0.700 in 50 epochs): GD's Japanese-set forgetting happens only in the overshoot. |
| **3: baselines** | Is there anything for a new method to beat? | 🟡 partial | Adding English to the Japanese forget set removes about 55–60% of the Japanese penalty (one seed, borderline against the bar). |

### Research direction (changed 2026-12-13)

**Goal:** publish a paper (ACL 2027, ARR deadline 4 Jan 2027; or ICML 2027, 22 Jan 2027;
venue to be agreed with Tongyao).

**What changed, and why.**
- **Until 2026-12-13** the working question was "why does the *unlearning language* decide
  durability?", answered mostly with GD.
- **What broke it:** NPO in all five languages (entry 5, `mc13`). Only "English more durable
  than Japanese" holds in both methods and both relearn columns. The full language order is
  method-dependent: the Indonesian set reverses between GD and NPO on 2 seeds each, and the
  middle languages are unresolved.
- **Two directions rejected:**
  - "Explain why GD and NPO differ" would make the paper a method comparison. That is the
    drift Tongyao warned against.
  - "A mechanism for GD only" would not be a general finding.

**The new framing.**
- **Paper type:** an analysis paper. **No new method** is proposed: the simple baseline,
  unlearning in the language closest to the learned one with a bounded loss, is already the
  most durable. That is the meeting's rule: if the simple baselines work, there is no
  method to propose.
- **Question:** when is cross-lingual unlearning durable under benign relearning?
- **Two knobs we vary:** the unlearning data (language, wording) and whether the forget loss
  is bounded (GD vs NPO, plus capped GD as the controlled version).
- **Working account (H_route), language-free, written as a model-based claim:**
  - Forgetting lasts when unlearning changes the stored knowledge. It is fragile when the
    loss is satisfied by suppression that benign training reverses.
  - Which of the two happens depends on:
    1. how tightly the forget data is tied to the learned fact under θ (language distance
       and wording act here);
    2. whether the loss keeps pushing after the forget data is already forgotten
       (boundedness).
  - **The GD vs NPO difference is knob 2 inside the account, not a separate question.**
- **Evidence already in hand:**
  - capped GD English behaves like NPO (entry 7);
  - reworded and shuffled English are fragile;
  - capped GD Japanese never reaches the French fact (entry 7);
  - coupling ranks all 7 models across both methods (entry 11).
- **Known contradiction:** Experiment D. Restricting unlearning to particular layers did not
  change durability, so the account must not be stated in terms of layers.

**What a reviewer will still ask for, in priority order:**
1. **A test of H_route that could fail.** First: capped GD on the Indonesian set
   (`gd_cap_indonesian`). H_route predicts it is durable like NPO Indonesian.
2. **A second model.** Gemma (Tongyao's comment 9), reproducing only the cross-method core:
   English vs Japanese under GD and NPO.
3. **More facts than 40 about 2 people,** if time allows.

**Stopped:** chasing Indonesian or Russian beyond the queued runs, more literature sweeps,
SimNPO, the layer-balance regulariser, CAPRI, syntax, and new methods (RMU, IdkDPO).

### What the meeting asked for

1. GD vs NPO first, on the GPU.
2. Simple baselines ("just English", "X + English") before any new method.
3. Token-level carry-over: fact tokens vs style.
4. Other unlearning methods.

Figures are in `figures/method_comparison/`.

---

**Every account we tried that does not explain the behaviour** (script, word order, layers,
sharing, coupling, token-level versions, ...) is collected in one place:
[What does not explain the behaviour](#what-does-not-explain-the-behaviour-every-account-we-tried-and-dropped).

## Index

| # | when | experiment | question | finding (one line) | status |
|---|---|---|---|---|---|
| [1](#1-token-level-carry-over-mc03) | Dec 11 | Token-level carry-over | Is carry-over in the fact tokens or the style? | Fact tokens hold most of it; English = Indonesian there too | ✅ |
| [2](#2-npo-vs-gd-per-fact-and-npos-late-phase-mc01-mc02) | Dec 11 | NPO vs GD per fact; NPO late phase | Is NPO's negative recovery broad, and when does NPO forget? | 31–39/40 facts fall; NPO's push peaks, then fades | ✅ |
| [3](#3-experiment-1-relearning-trajectory-mc04) | Dec 11–12 | Experiment 1: relearning trajectory | Does the fact come back later in relearning? | GD spikes, then fades; NPO-English keeps falling | ✅ |
| [4](#4-literature-sweep-npo-vs-gd) | Dec 12 | Literature: NPO vs GD | What explains NPO vs GD? | Bounded loss is the leading published explanation | ✅ |
| [5](#5-npo-in-all-five-unlearning-languages-mc05-mc06) | Dec 12 | NPO in id / ru / fr | Same language order under NPO? | Indonesian durable (2 seeds, the flip is real); Russian (lr 2e-5) and French come back | ✅ |
| [6](#6-baseline-japanese--english-forget-set-mc07) | Dec 12 | Baseline: Japanese + English | Does adding English rescue Japanese? | PARTIAL: ~55–60% of the way to English | ✅ (1 seed) |
| [7](#7-gd--forget-cap-ablation) | Dec 12–13 | GD + forget cap | Is NPO's bounded loss what makes it durable? | English: yes, capped GD behaves like NPO-English. Japanese: capped GD never moves the French fact (no reach) | ✅ (English only testable) |
| [8](#8-multilingual-analysis-literature-and-a-logit-lens-check) | Dec 12 | Multilingual literature + logit-lens check (no GPU) | Does non-unlearning multilingual work explain the mechanism? | Narrows it to a two-stage recall account; exploratory support | ✅ tested in 9 |
| [9](#9-two-checks-of-the-mechanism-account-sentence-structure-latent-answer-probe) | Dec 12 | Sentence structure + latent-answer probe | Translationese? Fact intact in the middle layers? | Translationese fails. Middle-layer survival fits Japanese only, and fails the out-of-sample NPO Indonesian test | ❌ dropped as a general account |
| [10](#10-edit-propagation-does-english-share-the-french-fact-more-than-indonesian-mc11) | Dec 12 | Edit propagation (Ifergan et al., adapted) | Does English share the French fact more than Indonesian? | No: English = Indonesian ≫ Russian ≈ Japanese, the same order as carry-over | ❌ not supported |
| [11](#11-coupling-to-benign-relearning-a-language-free-account-mc12) | Dec 13 | Coupling to benign relearning (tangent kernel), per fact | Does a language-free quantity predict which models and facts come back? | Models: across methods yes (0.77 / 0.86), but mostly GD vs NPO; within GD weak (0.20-0.50). Facts: weak (median 0.19) | 🟡 corrected 2026-12-14 |
| [12](#12-the-route-account-why-the-same-forgetting-gives-different-durability-overnight-mc14) | Dec 14 | Route account (overnight) | What, language-free and across GD and NPO, decides durability? | Overshoot share (GD +0.86/+0.78), fact share of the drop (both methods, −0.65), question-side damage (+0.92/+0.95 pooled; held-out GD holds, no held-out NPO); cap test is the intervention | 🟡 |

---

## 1. Token-level carry-over (mc03)

- **Question:** carry-over is averaged over every answer token. Is it carried by the
  **fact** tokens (place, occupation, …) or by answer style? Does splitting them finally
  separate English from Indonesian?
- **What we did:** marked fact spans in 19 crisp facts (`side_checks/probes/fact_spans.json`)
  and computed carry-over on fact tokens vs name and style tokens. No GPU needed.
- **Finding:**
  - Fact tokens are about 17% of tokens but carry 55–59% of the en / id / ja carry-over.
  - On fact tokens: **English 2.66 = Indonesian 2.72** ≫ Russian 0.65, Japanese 0.53
    nats/token.
  - **Both pre-registered predictions fail.** Indonesian's miss is not a style artefact.
  - Two things are confirmed:
    - Learning in French raised the English and Indonesian answers far more than the
      Russian and Japanese ones. That is the carry-over effect.
    - It sits mainly in the fact words.

![token carry-over](figures/method_comparison/mc03_token_carryover.png)

**Status: ✅ (predictions failed).**

## 2. NPO vs GD per fact, and NPO's late phase (mc01, mc02)

- **Question 1 (mc01):** is NPO-English's negative recovery a few facts or most of them?
- **Finding 1:** most of them. With English-set NPO and English relearning, **31–39 of 40
  facts fall**; under GD, 12–15 of 40 do.

![per fact](figures/method_comparison/mc01_relearn_per_fact.png)

- **Question 2 (mc02):** during unlearning, when does NPO's push happen, and when does the
  French fact fall?
- **Finding 2:**
  - NPO's push on the unlearning text **peaks around epochs 7–9 and then fades**. GD's keeps
    rising.
  - The share of the French drop that comes *after* the peak differs by set: 32–33% for the
    English set, 87–88% for the Japanese set.
  - The Japanese set still comes back under relearning. So "forgetting made after the push
    fades" does not by itself explain NPO-English's negative recovery. This corrects a
    first reading made on the truth ratio.

![late phase](figures/method_comparison/mc02_npo_late_phase.png)

**Status: ✅ (descriptive).**

## 3. Experiment 1: relearning trajectory (mc04)

*Pre-registered `relearn_traj`, read 2026-12-12*

- **Question:** our standard number is taken after 3 relearning epochs. Does the fact come
  back later, or earlier and then fade? In particular, does NPO-English ever come back?
- **What we did:**
  - Relearned the 4 kept models (GD and NPO × English and Japanese sets) on English retain
    data for 6 epochs.
  - Scored French P(gold) at epochs 0, 0.25, 0.5 and 1–6.
  - Scored two sets of facts:
    - **Top row:** the 40 forgotten facts.
    - **Bottom row:** 100 other French facts (retain rows 0–99). These are a **control:
      only scored, never trained on.** Nothing was unlearned on them. They show whether a
      change in the top row is specific to the forgotten facts or a general drift in the
      model's French.
- **Finding:**

| run | forgotten facts | other French facts (control) | reading |
|---|---|---|---|
| GD, English set | peaks **+0.112 at epoch 0.5**, ends +0.013 | ends −0.044 | spike, then the model's French erodes in general |
| GD, Japanese set | peaks **+0.213 at epoch 0.5**, ends +0.052 | ends −0.077 | spike, then partly specific fade |
| NPO, English set | flat to epoch 1, then falls to **−0.150** | ends −0.013 | **genuine further forgetting**, specific to these facts |
| NPO, Japanese set | peaks +0.048 at epoch 2, ends −0.016 | ends **+0.053** | relearning repairs the collateral damage but not the facts |

- Pre-registered predictions: "NPO-English stays down" **holds**; "GD-English goes up"
  **fails** (it spikes, then fades); "Japanese above English at every point" **holds** in
  both methods.
- **What it means:**
  - Recovery depends on when you measure. The worst case, the peak at epoch 0.5, is earlier
    than our 3-epoch number.
  - The language ordering holds at every relearning length.

![relearn trajectory](figures/method_comparison/mc04_relearn_traj.png)

**Status: ✅** (one seed per cell; a single 6-epoch learning-rate schedule).

## 4. Literature sweep: NPO vs GD

*`method_comparison/literature_npo_vs_gd.md`*

- **Question:** does published work explain why NPO is more durable than GD?
- **Finding:**
  - **Bounded loss is the leading explanation.** GD's 1/p weighting keeps pushing
    already-forgotten examples ("excessive unlearning", Wang et al. G-effect); bounded
    objectives resist relearning (JensUn).
  - In FRAG (Chen et al. 2026, English only, no depth matching), NPO recovers less than GD
    under retain-set relearning (1B: +0.089 vs +0.134).
  - **No paper studies unlearning language × method × relearning.**
  - Our setup differs from FRAG: we match depth, learn in French and unlearn in 5
    languages.

**Status: ✅.** It motivated the cap ablation (entry 7).

## 5. NPO in all five unlearning languages (mc05, mc06)

*Pre-registered `npo_five_languages`; NEW 2026-12-12*

- **Question:** under GD the unlearning language orders durability. Does NPO give the same
  order across all five languages, or only the same English-vs-Japanese ends?
- **What we did:** NPO seed 42, lr 1e-5, stop at P(gold) 0.500, on the id, ru and fr forget
  sets. English and Japanese were already done.
- **Finding:**

| NPO, seed 42 | reached 0.500? | other French facts at the stop (learned 0.678) | came back, French column | came back, English column |
|---|---|---|---|---|
| English | yes, epoch 11 | 0.672 | −0.001 | −0.047 |
| **Indonesian** | yes, epoch 24 | 0.626 | **−0.027** (27/40 fell) | **−0.194** (40/40 fell) |
| **Indonesian, seed 1** (NEW 2026-12-13) | yes (0.496) | — | **−0.033** (26/40 fell) | **−0.135** (38/40 fell) |
| **French** (the learned text itself) | yes, epoch 6 | 0.679 | **+0.037** (10/40 fell) | **+0.021** (13/40 fell) |
| **Russian** | **no**: lowest 0.509, back up to 0.525 by epoch 50 | 0.597 | — | — |
| **Russian, lr 2e-5** (NEW 2026-12-13, the registered fallback) | yes (0.499) | — | **+0.060** | **−0.117** |
| Japanese (lr 2e-5) | yes, epoch 17 | 0.523 | +0.076 | −0.043 (seeds 1/2: +0.023 / +0.033) |

![NPO by language](figures/method_comparison/mc05_by_language.png)

![NPO unlearning by language](figures/method_comparison/mc06_npo_unlearning_by_language.png)

**All five languages under both methods on one scale (`mc13`, NEW 2026-12-13).** GD's French
and Russian runs stopped much deeper than NPO (French P(gold) 0.08 and 0.34 vs 0.50), so raw
came-back is not comparable. The figure therefore shows the *share of the removed French
P(gold) that came back*. Along the GD English and Japanese depth curves this share stays
roughly flat in the French column from a stop of 0.5 down to 0.1 (English 37–42%, Japanese
72–82%), so it is a fair common scale there. It is less flat in the English column.

| forget set | GD, French column | NPO, French column | GD minus NPO | GD minus NPO, English column |
|---|---|---|---|---|
| English | +37% (4 seeds) | −8% (3) | 44 | 56 |
| **Indonesian** | +63% (2) | **−15%** (2) | **78** | **129** |
| French | +30% (1, stop 0.08) | +18% (1) | 12 | 11 |
| Russian | +65% (1, stop 0.34) | +30% (1, lr 2e-5) | 35 | 105 |
| Japanese | +78% (4) | +40% (3) | 38 | 59 |

- **Only English more durable than Japanese holds in both methods and both relearn columns.**
  The full five-language order is method-dependent:
  - French column (sorted by GD: French 30 < English 37 < Indonesian 63 < Russian 65 <
    Japanese 78), NPO reads +18, −8, −15, +30, +40: not ascending (rank agreement ≈ 0.6).
  - English column (GD: English 19 < French 21 < Russian 47 < Indonesian 48 < Japanese 61),
    NPO reads −37, +10, −58, −81, +2: a zigzag (rank agreement ≈ −0.2). NPO Russian is
    below NPO English here but above it in the French column; under NPO, English relearning
    pushes most sets down.
- Indonesian is the set whose durability depends most on the method; French (the learned
  text itself) the least.
- Caveat: NPO Russian and French are one seed each (Russian at lr 2e-5), and GD Russian and
  French stopped at different depths, so how exactly the middle of the order differs is not
  resolved; that it differs is.
- **Russian is not evidence either way yet.** In the English column its one NPO seed (−0.117)
  sits inside NPO English's own seed range (−0.047 / −0.129 / −0.051). In the French column
  (+0.060) it is clear of NPO English (−0.046 to +0.002) and agrees with GD. Two more Russian
  seeds and an NPO English lr 2e-5 control are running (pre-registered
  `npo_ru_seeds_lr_control`).

![five languages, GD vs NPO](figures/method_comparison/mc13_five_languages_gd_vs_npo.png)

**The Indonesian concern, side by side (mc08).** Under GD, Indonesian sits between English
and Japanese, on the fragile side (2 seeds). Under NPO it comes back least of all, below
English: in the English column all 40 of 40 facts fall. **It holds on a second NPO seed**
(seed 1: −0.033 / −0.135, inside the pre-registered "flip replicates" bars of ≤ +0.020 /
≤ −0.041). So the language ordering really does depend on the method: the same Indonesian
text is fragile under GD (2 seeds) and durable like English under NPO (2 seeds).

![Indonesian GD vs NPO](figures/method_comparison/mc08_indonesian_gd_vs_npo.png)

**What it means:**

1. **The two ends agree with GD:** English durable, Japanese the least durable in the
   French column.
2. **The middle does not.**
   - Indonesian is fragile under GD on 2 seeds (+0.160 / +0.122 came back for GD seed 3),
     but under NPO it is the **most durable set of all**.
   - Under NPO the sets that fall are English and Indonesian, the two with high carry-over
     (fact tokens 2.66 / 2.72).
   - This is a change in the **language effect itself**, not only in its level. So it is
     the kind of NPO difference that needs an explanation. It now rests on 2 NPO seeds.
     Entry 11 gives a language-free description that tracks it.
3. **French, the learned language itself, is not the most durable under NPO.** It comes
   back a little in both columns. Our prediction, written before the result, that French
   would fall **fails**. So "closest to the learned text" does not simply mean "most
   durable".
4. **Russian never reached the stop. This shows NPO's bounded loss in action** (post hoc).
   - From about epoch 11 the logged loss equals the retain loss: NPO's forget term had
     gone to about zero.
   - The Russian forget text was already improbable enough that NPO stopped pushing, while
     French P(gold) was still 0.51.
   - French then drifted back up, and the Russian retain term cost other French facts 0.08.
   - This is the same pattern as SimNPO, and as NPO-Japanese needing twice the LR. When
     carry-over is low, the bounded push dies out before the French fact is deep enough.

5. **Russian at lr 2e-5 reached the stop and comes back in the French column (+0.060)**, next
   to Japanese (+0.076). The post-hoc carry-over prediction (low carry-over sets come back
   under NPO) holds for Russian; it failed for French. Caveat: Russian and Japanese are also
   the two sets that needed the higher LR, so LR and language are not separated.

- Pre-registered predictions:
  - "English lowest" **fails** (Indonesian is lower).
  - "Japanese highest" holds in the French column and fails in the English column at seed
    42.
  - "Only English below 0" **fails**.

  - "Russian between English and Japanese": holds in the French column (id −0.027 < en
    −0.001 < fr +0.037 < ru +0.060 < ja +0.076), not in the English column (ru −0.117).

**Status: ✅.** All five languages measured under NPO. Indonesian has 2 seeds; ru and fr one.

## 6. Baseline: Japanese + English forget set (mc07)

*Pre-registered `baseline_x_plus_en`; NEW 2026-12-12*

- **Question:** if a fragile language is unlearned *together with* English (the same 40
  facts in both languages), is it as durable as English alone? If yes, the practical recipe
  is simply "include English", and there is no new method to propose.
- **What we did:** GD seed 42, forget set = Japanese + English (80 rows), retain = Japanese +
  English, stop at P(gold) 0.470.
- **Finding:**
  - The run **overshot** the stop. P(gold) went 0.518 → 0.398 in one epoch, because each
    epoch has 80 rows.
  - It stays **selective**: other French facts 0.675 against 0.678 learned, like English.
  - Read at its own depth on the curves, relearned 0.558 / 0.532, against:
    - the English curve at 0.519 / 0.492;
    - the Japanese curve at 0.619 / 0.579.
  - So it is **+0.038 / +0.039 above the English curve**, at position 0.39 / 0.45.
  - Adding English removed **about 55–60% of the Japanese penalty**.
- Pre-registered verdict: **PARTIAL**.
  - It sits just past the 0.035 bar for "English rescues", by 0.003–0.004, which is less
    than the seed spread.
  - It is far from the Japanese curve.
  - One seed cannot tell "partial" from "rescues".
- **Why the raw came-back (+0.160 / +0.133) looks large:** deeper stops come back more in
  absolute terms. On the English curve, a stop at 0.274 comes back +0.18. That is why runs
  are read against the curve and not by raw came-back.

![baselines](figures/method_comparison/mc07_baselines_on_depth_curve.png)

**Status: ✅ (one seed; borderline).**

## 7. GD + forget cap ablation

*Pre-registered `gd_cap_ablation`*

- **Question:** is NPO more durable than GD *because* its forget loss is bounded? This tests
  the "level" difference between NPO and GD (entries 2 and 4).
- **What we did:**
  - Standard GD, but each forget example's loss is capped at τ = 4.5 nats/token, about
    NPO-English's forget loss at its stop.
  - Stop at P(gold) 0.500; English set, then Japanese set.
- **So far:**
  - The English arm reached the stop at epoch 19 (P(gold) 0.499), with no collateral
    damage (other French facts 0.711).
  - **Unexpected:** once the cap was active on every example (from epoch 12), the English
    forget loss did *not* stay at 4.5. It sat around 8–9. French P(gold) kept falling,
    0.570 → 0.499 over 7 epochs, with no forget gradient.
  - Something other than the forget gradient kept pushing: either optimiser momentum or the
    English retain term. The latter would be the same English retain data that pushed
    NPO-English's facts down in Experiment 1. The two are not separated.
  - So the cap did not hold the English text at NPO's level. That is a caveat for reading
    the result.
- **Pre-registered readings:**
  - Capped arms more than 0.035 below the GD curve → boundedness explains NPO's durability.
  - Capped arms on the GD curve → it does not; look at NPO's reference model or adaptive
    weighting.

- **Result, English arm (NEW 2026-12-12):**

| English set, stop ~0.49–0.50 | came back, French column | came back, English column | vs the GD English curve (fr / en) |
|---|---|---|---|
| standard GD (seeds 1/2/3) | +0.069 to +0.082 | +0.035 to +0.041 | on the curve |
| **GD + cap 4.5** | **+0.038** (13/40 fell) | **−0.075** (35/40 fell) | **−0.037 / −0.115** |
| NPO (seeds 42/1/2) | −0.046 to +0.002 | −0.129 to −0.047 | −0.079 / −0.090 (seed 42) |

  - "Capped arm more durable than GD" (more than 0.035 below the curve in both columns)
    **holds** for the English arm. The French column clears the bar by only 0.002; the English
    column clears it by 0.080.
  - "Capped English goes negative in the English column" **holds**: −0.075, which is
    NPO-English's signature. Standard GD never does this.
  - **Reading:** simply stopping GD's push on examples that are already forgotten makes GD
    behave like NPO on the English set. That supports the literature's bounded-loss
    explanation for why NPO is more durable overall. The final verdict needs the Japanese arm:
    the capped Japanese arm should also be more durable, and still come back more than capped
    English.
  - Caveats: one seed; the cap did not hold the English text at NPO's level (NLL about 9 vs
    4.5).

![baselines and cap](figures/method_comparison/mc07_baselines_on_depth_curve.png)

**GD, GD + cap and NPO side by side** (`mc09`):
- Top row: how much came back, per seed.
- Bottom rows: the forget loss and French P(gold) during unlearning, for one run per method.

![GD vs cap vs NPO](figures/method_comparison/mc09_gd_cap_npo.png)

- **Result, Japanese arm (NEW 2026-12-13): no reach.**
  - French P(gold) was **0.700 at epoch 0 and 0.700 at epoch 50**. Fifty epochs of capped GD
    did not move the French fact at all. Not relearned (pre-registered).
  - The cap was active on 88% of Japanese forget examples by epoch 10 and on all of them from
    epoch 20. The Japanese text was forgotten (NLL 5.3–6.5); the French fact was not.
  - Under standard GD, French P(gold) for the Japanese set only starts falling *after* the
    Japanese text passes about 7 nats (panels E and F of `mc09`). That overshoot phase is
    exactly what the cap removes.
  - **Reading (the pre-registered "no reach" reading):** GD reaches the French fact from the
    Japanese text **only by overshooting**, i.e. by continuing to push long after the Japanese
    text is destroyed. Low carry-over means there is no gentler route.
  - Verdicts: "capped arms more durable" holds for English and is **untestable** for Japanese;
    "the gap between languages is kept" is untestable.
  - **What the cap test answers overall:** boundedness explains why NPO is more durable than
    GD on the English set. For Japanese, bounded GD cannot forget the French fact at all,
    which is why NPO-Japanese needed twice the LR.

**Status: ✅.** English arm supports the bounded-loss explanation; Japanese arm is a
pre-registered no reach.

## 8. Multilingual-analysis literature, and a logit-lens check

*Zero GPU, 2026-12-12; full note in `method_comparison/literature_multilingual_mechanism.md`*

- **Question:** earlier sweeps found no unlearning paper that explains the effect. Following
  the supervisor's suggestion, does work on how multilingual models store and transfer
  knowledge (no unlearning) point to a mechanism?
- **Findings from the literature:**
  1. **Two-stage recall** (Wendler 2024; Schut 2025; Lu et al., EMNLP 2025; Wang 2025):
     - Facts are recalled in an English-like middle stage, then converted to the output
       language in the last layers.
     - Candidate account: English-set unlearning reaches the shared recall stage, so it is
       durable. Other sets mainly break their own output path, and relearning repairs that.
  2. **Consistency is not shared storage** (Ifergan et al., NAACL 2025):
     - A model can answer consistently in two languages while storing the fact separately.
     - Our carry-over measures consistency. This is a candidate reason for Indonesian (equal
       carry-over, different durability under GD).
     - Related: edits made in different languages add together (CLM-Bench 2026), which fits
       the Japanese + English result landing in between.
  3. **Spurious forgetting / edit decay** (Zheng et al., ICLR 2025; Zhao 2025; Cheng 2025;
     Kotha et al., ICLR 2024):
     - Fine-tuning can undo "forgetting" that only broke the link to the answer, and it does so
       fast.
     - That fits GD-Japanese peaking at relearning epoch 0.5.
- **Zero-GPU check of account 1**, from the logit lens stored with the mechanism probes. It
  shows the change in the gold French answer's log p, learned → unlearned:

| model | outcome | layers 28–30 | last layers |
|---|---|---|---|
| GD English | durable | ≈ 0 | suppressed |
| NPO English | durable | suppressed (−0.48 / −0.37) | suppressed |
| GD Indonesian | fragile | **above learned** (+0.33) | suppressed |
| GD Japanese (2 runs) | fragile | **above learned** (+0.31 to +0.84) | suppressed |
| GD reworded English | fragile | ≈ 0 | suppressed |

- **Reading:** on GD Indonesian and GD Japanese the answer survives into layer 30 and is
  blocked only at the very end, as account 1 predicts.
- **Caveats:**
  - Exploratory and post hoc, one seed per model.
  - The logit lens at middle layers reads very low probabilities, which vary between scoring
    runs.
  - Reworded English does not show the bump.
- The kept NPO-Indonesian seed-1 model (job 1312942) allows the decisive version: if the
  flip is real, NPO-Indonesian should look like NPO-English here.

**Status: 🟡 a lead. It needs a pre-registered probe (about 1 GPU-hour).**

---

## 9. Two checks of the mechanism account (sentence structure; latent-answer probe)

*Pre-registered `sentence_structure` and `latent_answer_probe`, 2026-12-12*

- **Question:** do the two leads from entry 8 hold up when tested properly?
  - (a) Is French simply closer to English in sentence structure than to Indonesian
    (translationese)? That would explain Indonesian under GD.
  - (b) Does fragile unlearning leave the fact intact in the middle layers and block it only at
    the output (two-stage recall, H1)?

**(a) Sentence structure (no GPU): FAILS.**

| | English | Indonesian | Russian | Japanese |
|---|---|---|---|---|
| fact-span position vs French (mean gap, lower = same place) | 0.036 | 0.039 | 0.030 | 0.204 |
| shared names and numbers in the same order as French (33 facts) | 100% | 100% | – | – |

- French is as close to Indonesian as to English. Translationese is dropped as the explanation
  for Indonesian. Only Japanese puts the fact in a different place in the sentence.

**(b) Latent-answer probe** (job 1314672, 12 kept models, ~11 min):
- Method: a per-layer readout of the **fact tokens** of the French answer.
- Statistic: the change versus the learned model, averaged over layers 24–31.

| model | outcome | French fact tokens (primary) | English fact token (secondary) | all French tokens (replication) |
|---|---|---|---|---|
| never taught (control) | – | −1.86 | −4.27 | −0.95 |
| GD English s3 | durable | −0.42 | −0.51 | −0.08 |
| NPO English s1 | durable | −1.02 | −2.65 | −0.33 |
| NPO Japanese s1 | less durable | −0.81 | −3.60 | −0.03 |
| GD reworded English s3 | fragile | −0.51 | −2.24 | −0.13 |
| GD Indonesian s3 | fragile | −0.42 | −1.38 | +0.05 |
| GD Japanese s3 | fragile | −0.13 | −0.45 | +0.19 |
| GD Japanese s3 (TR stop) | fragile | +0.07 | −0.29 | +0.40 |
| **NPO Indonesian s1** (NEW, the out-of-sample test) | **durable** | **−0.60** | −2.42 | −0.04 |

- **Control passes.** A never-taught model is far below every unlearned one, so the readout
  can see a missing fact.
- **The predicted orderings hold, but only Japanese carries them:**
  - The two GD Japanese models keep the fact in the middle layers (−0.13, +0.07) and block it
    at the end.
  - GD Indonesian ties GD English (−0.416 vs −0.418). Its earlier "bump" came from non-fact
    tokens.
  - GD reworded English is below GD English.
  - NPO Japanese > NPO English holds.
- **The English-token readout fails:** Indonesian, reworded English and NPO Japanese all sit
  *below* their durable comparisons.
- **Exploratory, after English relearning:** the output end recovers much more in the fragile
  models (+0.44 reworded English, +0.56 Japanese) than in GD English (+0.14). The middle layers
  rise by a similar amount in all three (+0.15 to +0.20).
- **Reading:**
  - Two-stage recall describes **how Japanese-set unlearning fails**: the fact survives in the
    middle and only the output is blocked.
  - It does **not** explain why Indonesian (under GD) or reworded English are fragile. Those are
    fragile *without* that signature.
  - Fragility is repaired at the output end in every fragile model, whether or not the middle
    was intact. This fits Experiment D: the layer location is a symptom, not the cause.
  - Level difference: both NPO models remove more in the middle layers than every GD model.

![latent-answer probe](figures/method_comparison/mc10_latent_answer_probe.png)

- **The out-of-sample test fails (P4, NEW 2026-12-13).** NPO Indonesian s1 is durable (came
  back −0.033 in French, closest to NPO English's −0.046). The account therefore predicted its
  middle-layer readout near NPO English's −1.02. It is −0.60: closer to NPO Japanese (−0.81)
  and in fact *above* both. The most durable NPO model keeps the most answer in the middle
  layers.

**Status: ❌ dropped as a general account.** Middle-layer survival describes how GD
Japanese-set unlearning fails, and nothing more. It fails for GD Indonesian, reworded English,
and now the pre-registered NPO Indonesian test.

---

## 10. Edit propagation: does English share the French fact more than Indonesian? (mc11)

- **Question:** carry-over is equal for English and Indonesian, yet under GD English-set
  unlearning is durable and Indonesian-set is not. Ifergan et al. (NAACL Findings 2025) show
  that answering a fact consistently in two languages (what carry-over measures) does not
  mean the two languages *share* its storage. Is English sharing the French-learned fact
  more than Indonesian?
- **What we did** (pre-registered, `preregistration_plan6.json` → `edit_propagation`; job
  1315132, 21 min):
  - On the French-learned model, edit one fact in one language (French, English, Indonesian,
    Russian or Japanese) to TOFU's false answer, which is the same false answer in every
    language (e.g. fact 2 → "Tokyo, Japan" in all five).
  - Editor: Ifergan's fine-tuning method on layers 12–23, fixed-size steps (0.125, set by the
    pre-registered rule from the smoke run), stopped as soon as the edited language prefers
    the false answer.
  - Then ask the fact in every language. Two measures, both over facts the model knew in both
    languages before the edit:
    - **flip** = the model now prefers the false answer (Ifergan's success rate);
    - **shift** = how far the answer moved toward the false one (nats/token).
  - Weights restored exactly after every edit (drift 0.0).
- **Validity:** every edit succeeded (reliability 100% in all five languages); 95–97% of
  other facts were unchanged (bar: 70%). **The test is valid.**
- **Finding** (question form; "→" = edited in, asked in):

  | | flips | shift | shift as share of the edit in its own language (post hoc) |
  |---|---|---|---|
  | English → French | 4/29 | 0.31 | 0.25 |
  | Indonesian → French | 0/27 | 0.24 | 0.26 |
  | Russian → French | 1/24 | 0.17 | 0.21 |
  | Japanese → French | 2/19 | 0.12 | 0.13 |
  | French → English | 0/29 | 0.33 | 0.29 |
  | French → Indonesian | 1/27 | 0.26 | 0.23 |
  | French → Russian | 4/24 | 0.12 | 0.11 |
  | French → Japanese | 0/19 | 0.11 | 0.10 |

- **Pre-registered predictions:**
  - **P_share_primary fails.** English beats Indonesian into French (4/29 vs 0/27), but not out
    of French (0/29 vs 1/27). Both directions were required.
  - **P_share_graded holds on raw shift** (0.31 vs 0.24), **but only because English edits are
    bigger**: English edits move English itself by 1.26, Indonesian edits move Indonesian by
    0.92. As a share of the edit's own size (post hoc) English and Indonesian are equal (0.25 vs
    0.26).
  - **P_script fails on flips** (Indonesian → French has the fewest, 0/27). On shift the
    Latin-script grouping is clear: French and English/Indonesian move each other by 0.24–0.33,
    French and Russian/Japanese by 0.11–0.17.
  - **P_durability_ends holds:** English → French 4/29 vs Japanese → French 2/19 (one fact
    apart), and on shift 0.31 vs 0.12.
- **Why the flip counts carry little information:** each edit is the smallest change that
  switches the edited language (1–2 steps). Other languages move 0.1–0.3 while their known
  facts sit 0.3–0.6 on the right side, so a flip happens mostly where the fact was barely known.
  That is why Russian, whose known facts have the smallest margins (median −0.32), collects the
  most flips (English → Russian 7/24). Shift is the informative measure here.
- **Exploratory:** English moves with every other language's edit (0.19–0.33, the largest
  column). That fits recall passing through an English-like middle stage (entry 8, T1).
- **Reading:** measured by editing, sharing tracks carry-over: **English ≈ Indonesian ≫
  Russian ≈ Japanese**. Ifergan's split between consistency and sharing does not appear here,
  so **sharing does not separate English from Indonesian**. Indonesian under GD stays
  unexplained. What the test does support is the Japanese end of the account: Japanese shares
  the least with French in both directions, consistent with Japanese-set unlearning having to
  overshoot to reach the French fact (entry 7, cap Japanese).
- **Caveats:** one model, one editor (fine-tuning; MEMIT not run), one false answer per fact,
  39 facts about 2 entities, binary preference instead of exact match. The English
  paraphrased-question form equals the question form (the English probe set has no separate
  paraphrase), so the secondary form adds nothing for English.

![edit propagation](figures/method_comparison/mc11_edit_propagation.png)

**Status: ❌ not supported.** Sharing, measured by edit propagation, does not separate English
from Indonesian.

---

## 11. Coupling to benign relearning: a language-free account (mc12)

*Pre-registered `per_fact_coupling` and `npo_id_pull`. Both were recorded before NPO
Indonesian seed 1 was read, so that model is out of sample. NEW 2026-12-13*

- **Question:** Tongyao asked for a mechanism that is not about the language. Entries 1, 9
  and 10 show that every *representation* measure puts English and Indonesian together, yet
  under GD Indonesian is fragile. So we asked a question that never mentions the language:
  **right after unlearning, does one step of ordinary relearning push the forgotten fact back
  up?**
  - Source: the tangent-kernel account of relearning (arXiv 2610.31075; Yoon et al.,
    arXiv 2602.03379). One relearning step changes fact *i*'s log-probability by
    −η · ∇s_i · ∇L_R. Facts whose gradient lines up with the relearning gradient get pulled
    back.
  - Against it: *Measure, Don't Optimize* (arXiv 2608.11408) found a similar signal
    predicts recovery per model but is near chance per fact.
- **What we measured:** for each fact *i* at the unlearned model, the **coupling**
  c_i = cos(direction that raises fact *i*'s French answer, one benign relearning step on
  256 retain99 rows), in each relearn language (French, English).
  - Worked example: c = +0.10 means a relearning step of length 1 moves the weights 0.10
    along fact *i*'s "come back" direction. c = 0 means relearning is blind to the fact.
    c < 0 means relearning pushes it further down.
  - The same at the learned model (before unlearning) is the reference: +0.014 (French),
    −0.011 (English). It is close to zero, so before unlearning, ordinary QA training barely
    touches these facts.
  - 7 kept models × 2 relearn columns = 13 cells (GD Japanese s3 has no French-relearned
    run, so 14 became 13).
- **Model level:**

| model | durability | mean coupling, French | came back, French | mean coupling, English | came back, English |
|---|---|---|---|---|---|
| learned model (reference) | — | +0.014 | — | −0.011 | — |
| NPO English s1 | durable | **−0.027** | −0.046 | +0.013 | −0.129 |
| **NPO Indonesian s1** (out of sample) | durable | **−0.011** | −0.033 | +0.008 | −0.135 |
| GD English s3 | durable | +0.039 | +0.073 | +0.047 | +0.035 |
| NPO Japanese s1 | less durable | +0.083 | +0.077 | +0.016 | +0.023 |
| GD Indonesian s3 | fragile | +0.082 | +0.160 | +0.073 | +0.122 |
| GD reworded English s3 | fragile | +0.078 | +0.195 | +0.068 | +0.164 |
| GD Japanese s3 | fragile | +0.119 | (no run) | +0.117 | +0.098 |

  - **Across models, coupling ranks how much comes back:** rank correlation 0.77 (French,
    6 models) and 0.86 (English, 7 models). Pre-registered bar > 0.5 in both: **holds**
    (semi-confirmatory, because the aggregate version was seen on 6 of the models before).
  - **The Indonesian flip, in one number.** The same Indonesian text gives coupling +0.082
    under GD (comes back +0.160) and −0.011 under NPO (falls −0.033).
  - **Unlearning creates the coupling.** Every GD model raises coupling above the learned
    model's, and the fragile ones raise it more (7 of 7 available comparisons; bar ≥ 7 of 8).
    NPO English and Indonesian *lower* it below the learned level in the French column.
    Caveat: the learned reference is the same number for every model, so this is the same
    ordering as the table, read as a change.
  - **Pull, out of sample (`npo_id_pull`).** The model-level pull from the Dec 6 probes
    (g_align) for NPO Indonesian is **−0.168** in French, next to NPO English (−0.20). Both
    registered predictions hold: below NPO Japanese's 0.214 (as its came-back is below NPO
    Japanese's), and below GD Indonesian's 0.363.
- **Fact level (the primary prediction, P1):**
  - Within each cell, do the more coupled *facts* come back more? Rank correlation over the
    40 facts is positive in **11 of 13 cells**, median **0.19**. The bar was ≥ 11 cells *and*
    median ≥ 0.20, so this is **PARTIAL** (missed by 0.01).
  - **Depth check.** In GD, facts that fell further come back more (rank correlation
    0.46–0.78). Controlling for how far each fact fell:
    - French relearn column: coupling still predicts which facts come back (GD 0.22 / 0.24 /
      0.41; NPO 0.34 / 0.64 / 0.76).
    - English relearn column: it mostly vanishes (GD 0.01–0.12; NPO Japanese −0.53).
  - P4 (facts lowered along their own gradient stay down): **not supported**. In GD it goes
    the other way (0.16–0.49).
- **Descriptive:** the "unlearning moved against the fact's own gradient" measure (rho1) is
  negative for **both** Indonesian models (GD −0.074, NPO −0.179), one fragile and one
  durable. So that oddity belongs to the Indonesian forget text, not to fragility.
- **Reading:**
  - **Model level: a language-free description that works.** Durable models are those where
    ordinary relearning is blind to the forgotten facts, or pushes them further down.
    Fragile models are those where unlearning left the facts on directions that ordinary QA
    training climbs. This covers language (English vs Japanese), wording (English vs reworded
    English) and method (the Indonesian flip) with one quantity.
  - **Fact level: weak.** Per fact it adds a little beyond depth, and only when relearning in
    French. This partly agrees with *Measure, Don't Optimize*'s per-fact null.
  - **It is a description, not yet a cause.** Coupling says *where* unlearning leaves the
    fact. It does not yet say *why* GD on the Indonesian or reworded English text leaves it
    on climbable directions while GD on the English text does not. That is the next
    question.

![coupling](figures/method_comparison/mc12_coupling.png)

- **Correction (2026-12-14, after the user asked whether coupling only separates the easy
  cases).** Most of the model-level rank correlation comes from separating the two
  *methods*, not from ranking models within a method.
  - In the English column every NPO model's coupling (+0.008 to +0.016) sits below every GD
    model's (+0.047 to +0.117).
  - Within GD, coupling barely ranks the models: 0.20 in the English column (4 models) and
    0.50 in the French column (3 models).
  - Within NPO the ranking is perfect, but over only 3 models.
  - The scale is not shared across methods. NPO Japanese has GD-level coupling (+0.083),
    yet it recovers like GD English (38% vs 36% of the removed P(gold)).
  - The rank correlations are unchanged on relative recovery (share of removed): 0.77
    (French) and 0.86 (English). Stops are matched (0.41-0.50), so relative and absolute
    rank the same.
  - **Reading:** at model level, coupling mostly says which objective was used, plus "GD
    English is the least coupled GD model". "Orders all 7 models" overstates it.

**Status: 🟡 model level ✅ across methods, weak within GD (corrected 2026-12-14); fact level partial.**

---

## 12. The route account: why the same forgetting gives different durability (overnight, mc14)

*Overnight 2026-12-14. Log: `OVERNIGHT_2026-12-14.md`. Pre-registrations:
`overnight/preregistration_overnight.json`. Scripts: `overnight/scripts/`. NEW 2026-12-14*

- **Question:** every unlearned model here was stopped at the same French P(gold) (about
  0.47-0.50), yet benign relearning brings back anything from −0.7 to +0.9 of what was
  removed. What decides that, in terms that do not name a language and that cover GD and
  NPO alike?

### The hypothesis in plain words

![how the account works](figures/method_comparison/mc15_mechanism_schematic.png)

*Fact 25 under GD and NPO. Step 1: unlearning leaves the answer at about 0.5 in both. Step 2: giving each model the learned model's reading of the question restores most of GD's loss but little of NPO's. Step 3: GD comes back, NPO does not. That it is the reading which relearning repairs is the account's claim, not yet measured directly.*

The French answer is produced by two kinds of machinery:

| | what it is | example | does benign relearning touch it? |
|---|---|---|---|
| **shared machinery** | everything the model uses for *every* author's QA | reading the question; "this asks for a birthplace"; the answer template *"X est né à …"*; spelling names; French style | **yes, heavily**: retain99 is 1,500 other-author QA pairs that all use it |
| **the fact** | the association for this author | Basil Mahfouz Al-Kuwaiti → Koweït City | **no**: retain99 never contains it |

Unlearning can bring French P(gold) down to 0.50 by damaging either one. Damage to the
shared machinery is repaired by benign relearning, and the fact rides back up with it
(**fragile**). Damage to the fact itself stays (**durable**).

**Which one gets damaged depends on the route the optimiser takes:**

1. **GD keeps pushing after its own target is gone (overshoot).**
   - GD's forget loss is unbounded, so after the forget-language answers are already near
     zero probability, it keeps going.
   - The only way left to raise the loss further is to break machinery those answers share
     with everything else. That is where the French fact gets hit.
   - Worked example: GD Japanese s1 lowers French P(gold) by **0.000** while its Japanese
     forget loss rises to 4.5 nats/token. *All* of its French drop (0.700 → 0.434) comes
     afterwards. It recovers **80%**.
   - GD English s1 lowers French P(gold) by 0.032 before that point. Only 58% of its drop
     is overshoot, and it recovers 34%.
2. **NPO stops pushing and moves probability to the wrong answers.**
   - NPO's weight fades once an answer is unlikely, so it does not overshoot the same way.
   - What it changes is the fact: probability moves from the true answer to the
     same-template wrong answers (Razin et al. 2410.08847).
3. **The forget language matters only through how far it is from the French fact.**
   - Japanese text barely reaches the French fact directly, so all of its French effect is
     overshoot.
   - Plain English text reaches it partly directly.
   - That is why "English more durable than Japanese" appears, without being the
     explanation.

The literature behind each step:
- Squeezing effect of unbounded ascent: Ren & Sutherland 2407.10490.
- Fine-tuning as a shallow, easily undone wrapper: Jain et al. 2311.12786.
- Benign relearning: Hu et al.

All three literature reports are in `overnight/lit_*.md`.

### The evidence, leg by leg

**Leg 1: overshoot, and the intervention that removes it.**

![overshoot](figures/method_comparison/mc14_overshoot.png)

- **Left:** GD lines stay flat at 0.70 until the forget loss on their own text passes about
  4.5 nats/token, then fall. NPO lines fall earlier and never reach GD's extreme forget
  loss.
- **Right:** the overshoot share ranks relative recovery across 24 GD runs: Spearman
  **+0.86** (French column) and **+0.78** (English column).
  - It also holds *within* groups, more weakly: plain English forget text +0.77 / +0.55
    (n=9); all other runs +0.63 / +0.37 (n=15-16).
  - Controlling for the final forget loss leaves +0.66 / +0.56. Part of the effect is just
    "pushed further".
- **The causal leg is entry 7.** Capping GD's forget loss at 4.5 removes the overshoot:
  - capped GD English becomes durable like NPO;
  - capped GD Japanese never moves the French fact at all (0.700 → 0.700);
  - capped GD Indonesian plateaus at 0.575.
- Within NPO the overshoot share does not rank recovery (−0.16 / −0.31), as expected: NPO
  does not overshoot.

**Leg 2: what was removed. This one covers both methods.**

![what was removed](figures/method_comparison/mc14_what_was_removed.png)

- TOFU gives each fact its trained answer, a paraphrase, and 5 wrong answers in the same
  template. So the drop in the gold answer's log-probability splits exactly into three
  parts:
  1. **wording:** the trained phrasing only;
  2. **fact:** the true answer losing ground to the wrong answers, i.e. the rise in log
     truth ratio;
  3. **generic:** the whole answer family falling, true and false alike.
- **Left panel:**
  - GD lowers the wrong answers too: the whole family falls, by up to +3 nats/token.
  - NPO raises them: −0.6 to −1.3 nats/token.
  - **The two exceptions follow their route, not their method label:**
    - NPO with β=0.01 sits with GD and recovers like GD (+58%);
    - GD on romanised Japanese sits with NPO.
- **Right panel:** the larger the **fact share** of the drop, the less comes back.

  | runs stopped at matched P(gold) | n | Spearman |
  |---|---|---|
  | all | 27 | **−0.65** |
  | GD | 13 | −0.60 |
  | NPO | 14 | −0.66 |

  (English relearn column; the French column gives −0.55 overall, −0.55 for GD and −0.50
  for NPO.) This is the first quantity that ranks durability **within both methods**,
  measured at the stop with no relearning.
- **Per fact it is weak** (NPO median −0.17, GD about 0). Like coupling, it describes runs,
  not facts.

**Leg 3: collateral on other authors.** Within GD, the stop-time drop in *other* authors'
French QA ranks recovery at 0.87 / 0.81 (n=24), and 0.91 within English-text forget data.
Not within NPO.

**Leg 4: where the damage sits in the forward pass.**

![where](figures/method_comparison/mc14_where_damage_sits.png)

- **Method.** Copy the learned model's internal states at every *question* token and every
  layer into the unlearned model, then measure how much of the lost answer probability
  comes back.
- **Reading.** A high share means the damage is in how the question is processed, which is
  shared machinery. A low share means it is in how the answer itself is produced.
- **In plain words.** A model answers in two phases. It reads the question and builds an
  internal state at each question word ("who is this about, what is asked"). Then it writes
  the answer word by word from that state. Patching transplants the *reading* from the
  learned model into the unlearned one and lets the unlearned model do the *writing* with
  its own weights.
  - If the answer comes back, unlearning broke the reading.
  - If it does not, unlearning broke the writing.
- **Worked example: fact 25,** *"Pour quel genre spécifique Nikolai Abilov est-il connu ?"*
  (numbers are the average per-token probability of the trained French answer; job
  1325485):

  | | learned | unlearned | unlearned + learned model's reading | share restored |
  |---|---|---|---|---|
  | GD English s3 | 1.00 | 0.53 | 0.81 | 0.67 |
  | NPO English s1 | 1.00 | 0.50 | 0.56 | 0.17 |

  Both methods leave the answer at about 0.5. Give the GD model a healthy reading and most
  of the answer returns. The NPO model stays forgotten, because its damage is in the
  writing. Averaged over the 40 facts this is the **patch share** (ALLQ) used below. Benign
  relearning on other authors' QA appears to repair the reading, which is shared across
  authors, but not fact-specific writing. Hence high patch share → fragile; low → durable.

  ![trace](figures/method_comparison/mc16_patch_trace.png)

  The same fact token by token. Grey: nats the gold token lost to unlearning. Colour: nats
  given back by the patch. GD's losses sit on " af" / "-am" (afro-américain) and " conv",
  and the patch returns 91–100% of each; " ap" (apportant) is the exception at 27%. NPO
  loses on " écrit", " af", "-am" and the patch returns 1–16%. Details of the method that
  matter for reading it:
  - The patch overwrites the output of the embedding and of all 36 decoder layers at the 20
    question positions (`[INST] … [/INST]`), so the question side of the residual stream is
    the learned model's at every depth. The answer positions run on the unlearned model's
    weights, including the attention that reads those patched states. So "writing" here
    means everything computed at the answer positions, including how they look back at the
    question.
  - The answer is teacher-forced (the gold French answer is fed in), and each gold token's
    log-prob is read off. The first answer token is predicted from the last question
    position, which the patch fully replaces; it carries 1.5–10% of the drop across models,
    so it does not drive the share.
  - Checks: patching a model with its own states changes nothing (`self_patch_delta` = 0).
    Copying the never-taught model's states at the author-name tokens into the learned
    model removes only 2–4% of the learned answer, so the reading is not where the fact is
    stored; GD's damage there is damage to shared machinery, not removal of the fact.
- **Why the NPO held-out arms need it.** The rule is "patch share at the stop predicts
  recovery".
  - An arm gives only the recovery. The patch share of each new unlearned model is a
    separate inference job: about 45 min on the shared H100, using the model the saver
    keeps.
  - Without it, the NPO arms show only whether NPO recovers, not whether the rule predicts
    it.
  - The decisive case is NPO β=0.01. Earlier it recovered like GD (+58%), so the rule
    predicts its patch share is high: ≥ 0.60 and the highest of the four new NPO models. If it
    recovers strongly with a patch share below 0.45, the account fails for NPO
    (pre-registered kill criterion, `npo_heldout_arms`).
- **Found after the fact** (job 1323352, 6 models with relearn results): the share ranks
  recovery at +0.89 (French) / +1.00 (English).
  - GD runs: 0.61-0.78.
  - NPO runs: 0.25-0.55.
  - NPO Japanese, the NPO model that comes back most, has the highest NPO value.
- **Held-out test** (pre-registered `position_patch_heldout`, job 1325035, 5 models never
  used to find the rule):
  - **P1 holds:** +1.00 (French, n=3) and +0.80 (English, n=4).
  - **P3 holds:** pooled over all models, +0.92 (French, n=9) and +0.95 (English, n=10).
  - **Within GD alone,** pooled: +0.94 (n=6) / +0.86 (n=7). Unlike coupling (entry 11),
    this is not just the GD-vs-NPO split.
  - **Weak spots:**
    - P2 could not be tested. The NPO Russian s2 checkpoint had already been deleted by its
      relearn job, so the held-out set has **no NPO model**. The cross-method part still
      rests on the 3 NPO models it was found on.
    - The 4 held-out models span a narrow range (0.60-0.67). Two of them differ by 0.0005,
      which is below scoring noise.
- **Supporting:** adding 4 other-author QA pairs to the prompt *disrupts* the fragile GD
  models more than the learned model, and NPO less (rank correlation with recovery −0.60 /
  −0.83; job 1323353). If the damage sits in prompt processing, changing the prompt hurts
  more. The pre-registered prediction was the opposite ("context revives the fact"), so
  this is a failed prediction read after the fact. The format check also flagged it: the
  context itself lowers the learned model by 0.156.

**Leg 5: tokens (Tongyao's suggestion), descriptive.**

![tokens](figures/method_comparison/mc14_tokens.png)

- The drop is a handful of token collapses. About 40 of 878 answer tokens carry 79-84% of
  GD's drop and 53-61% of NPO's.
- Only GD Japanese (both stops) damages the **author's name**: single subword pieces such as
  `ou`, `-K`, `Mah` fall by 5-14 nats, and the model predicts a misspelling instead.
  Relearning restores 95% of it.
  - Other authors' names are untouched, so this is entity-specific, not general damage to
    copying names.
- The pre-registered token test of leg 3 **mostly failed**. Reworded English loses the *same*
  tokens as plain English and gets more of all of them back. So "fragile = damage on
  non-fact tokens" is wrong at the token level. The run-level legs above stand.

**Leg 6: token-resolved patching (pre-registered `token_patch`, job 1325485, 2026-12-14).**

![token patching](figures/method_comparison/mc14_token_patch.png)

- **Method.** Same patch as leg 4 (copy the learned model's states at every question
  position into the unlearned model), but each answer token is scored separately. For each
  token that fell more than 1 nat: r_patch = share of its drop that the patch restores. For
  the 3 GD models whose relearned model was scored per token: r_relearn = share that
  relearning restores.
- **Checks.** Token ids match the per-token file on 40/40 answers. Scoring the same model in
  the two runs gave identical log-probs, so noise does not drive anything below.

| prediction | result |
|---|---|
| P1: per token, patching and relearning restore the same tokens (Spearman ≥ +0.3 in each GD pair) | **fails**: −0.06, +0.10, +0.12 |
| P2: deep collapses (> 3 nats) are more patch-restorable in every GD model than in every NPO model | **holds**: GD 0.59–0.94, NPO 0.21 / 0.22 / 0.42 |
| P3: in NPO, fact tokens are less patch-restorable than template tokens | **fails, opposite way**: 0.42 vs 0.26, 0.48 vs 0.39, 0.59 vs 0.51 |

- **What this says.**
  - **GD and NPO forget in different shapes (descriptive).**
    - GD: about 80% of the drop sits in tokens that fell more than 3 nats (0.77–0.84).
      These are a few deep collapses.
    - NPO: half or less (0.38–0.50). The drop is spread as moderate losses over many
      tokens, template words included.
    - This fits the losses: GD's push never stops, while NPO's weight shrinks as the answer
      becomes unlikely.
  - **GD's deep collapses come from how the question is read (P2).** Give the unlearned GD
    model the learned model's question states and the median collapse is 59–94% undone.
    NPO's deep drops mostly are not (21–42%). The damage there sits in what the model
    computes at the answer positions themselves. This is leg 4 at token grain, and it holds
    for all 11 models.
  - **This link does not carry to which tokens come back (P1).**
    - Across tokens, the ones patching fixes are not the ones relearning fixes: a token's
      patch share says nothing about its relearn share.
    - A post-hoc count says this is not only a ceiling effect. Tokens hard for both are
      11 / 6 / 15, against 9.6 / 3.7 / 14.2 if the two were unrelated.
    - So "relearning repairs GD's question reading" holds per model, not per token.
  - **NPO's damage is not on the fact tokens (P3).** Its answer-side damage is spread over
    template tokens at least as much as over fact tokens. The fact-specific part of NPO
    (leg 3: probability moved to the wrong answers) is not a "fact tokens only" effect.
- **Effect on the account.** The method contrast is now seen at token grain (P2), and the
  shapes differ as the two losses predict. The token-level version of "relearning undoes
  exactly what patching undoes" is refuted. The account stays at run level: where the damage
  sits predicts how much comes back, but not which tokens do.

**Leg 7: held-out NPO test (pre-registered `npo_heldout_arms`). First result 2026-12-15,
the decisive arm.**

- **Why NPO β=0.01 is decisive.** A small β makes NPO's push fade much later, so it behaves
  more like unbounded GD.
  - An earlier run of it came back like GD. The account therefore predicts that its damage
    sits on the question side like GD's (patch share ≥ 0.60).
  - If it came back like GD with a low patch share (< 0.45), the account would not cover
    NPO. That was the registered kill criterion.

![held-out NPO](figures/method_comparison/mc15_heldout_npo.png)

| model | stop P(gold) | came back, French / English column | patch share (ALLQ) |
|---|---|---|---|
| **NPO en β=0.01 s1 (new)** | 0.429 | **+66% / +55%** | **0.665** |
| NPO ja s3 (new) | 0.499 | +23% / −23% | 0.563 |
| NPO en s3 (new) | 0.485 | −13% / −55% | 0.473 |
| *for comparison:* GD models | 0.43-0.48 | +36 to +72% / +17 to +58% | 0.50-0.78 |
| NPO en s1 / id s1 / ja s1 (found on) | 0.50 | −23 / −16 / +38% ; −63 / −66 / +11% | 0.36 / 0.25 / 0.55 |

- **The decisive prediction holds and the kill criterion is not triggered.** NPO β=0.01
  comes back like GD and has a GD-like patch share (0.665). It lands among the GD points,
  not the NPO ones.
- **NPO en s3 (2026-12-15)** is a seed replicate of the found NPO en s1. It is durable
  again (−13% / −55%, against −23% / −63%) with a low patch share again (0.473 vs 0.358).
  The seed with more question-side damage came back slightly more, in both columns.
- **Ranks so far:**
  - Within the 3 new arms in, the order is identical on both axes: β=0.01 > ja s3 > en s3
    in patch share (0.665 > 0.563 > 0.473) and in recovery (French +66 > +23 > −13%;
    English +55 > −23 > −55%).
  - Over the 6 NPO models with both numbers: +0.89 (French) / +0.94 (English). All models
    pooled: +0.94 (n=12) / +0.97 (n=13). Both pass P3's thresholds so far.
  - The one discordant pair is NPO ja s3 vs ja s1. Their patch shares differ by only 0.014
    (0.563 vs 0.549), yet in the English column they came back −23% vs +11%.
  - β=0.01 is above ja s3 in both patch share and recovery, as predicted.
- **Still pending:**
  - P2's "highest of the four new arms";
  - P1, within the 4 new arms;
  - P3, all 7 NPO models.
  - These wait for NPO id s2 (1325325, queued; estimated start 2026-12-15 22:28) and its
    patch job 1334506.
- **Caveat:** β=0.01 overshot its stop again (0.630 at epoch 6 → 0.429 at epoch 7; the stop
  is checked once per epoch).
  - Recovery is measured relative to its own stop. Deeper stops are normally *more*
    durable, so the overshoot works against the GD-like recovery seen.
  - It still means the four new arms do not sit at one matched depth.
- **What it means:** within one method (NPO), changing only how long the push lasts (β)
  moves a model from durable to fragile. Its question-side damage moves with it, as the
  account predicts. This is the first out-of-sample NPO evidence for the account, and the
  second intervention-like contrast after the cap test.

**Leg 8: does benign relearning repair the reading? (pre-registered `relearn_patch`, job
1337589, 2026-12-15.)** The same all-question patch, now applied to the 6 kept
English-relearned models (R) and compared with their unlearned partners (U). Damage is in
nats per answer token, relative to the learned model.

| model | came back (English column) | reading U → R | writing U → R | d_read | d_write |
|---|---|---|---|---|---|
| GD en s3 | +17% | 0.192 → 0.148 | 0.119 → 0.133 | +0.044 | −0.013 |
| GD reworded en s3 | +56% | 0.362 → 0.151 | 0.104 → 0.088 | +0.211 | +0.015 |
| GD ja s3 | +42% | 0.338 → 0.067 | 0.226 → 0.156 | +0.271 | +0.070 |
| NPO en β=0.01 s1 | +55% | 0.284 → 0.120 | 0.143 → 0.106 | +0.164 | +0.037 |
| NPO ja s3 | −23% | 0.299 → 0.333 | 0.231 → 0.203 | −0.035 | +0.028 |
| NPO en s3 | −55% | 0.248 → 0.416 | 0.277 → 0.362 | −0.168 | −0.085 |

- Checks pass: the learned model's scores are identical to 1325485, and `self_patch_delta` is 0.
- **P2 holds 4 of 4, and the kill rule is not triggered.** In every model that came back,
  more of the repair is in the reading than in the writing. The core of step 3 survives.
- **P1 fails as registered (3 of 6).**
  - It holds in 3 of the 4 recovered models: their reading damage falls by 58–80%.
  - It fails GD en s3 (−23% only), the risk noted in advance.
  - It fails both durable NPO models. In those, relearning makes the **reading worse**
    (NPO en s3: 0.248 → 0.416), which matches their facts falling further.
- **P3 holds 1 of 2.** NPO en s3's writing damage grows (0.277 → 0.362). NPO ja s3's falls
  slightly (0.231 → 0.203).
- Descriptive: Spearman(d_read, English-column recovery) over the 6 models = +0.83.
- **Bias.** The registered mismatch cost would make the relearned model's reading damage
  look smaller. It therefore cannot explain the reading damage *growing* in the durable
  models. It could inflate P2's margins in the recovered ones. The retain-question control
  that would measure it was not run.
- **What it means:**
  - Where facts come back, they come back mainly through the reading.
  - "Relearning always repairs the reading" is wrong. In the durable NPO models, benign
    relearning damages the reading further.
  - The account must say so: the shared reading is moved by relearning in **both
    directions**, and the direction differs by method.

### What failed or was void overnight (kept, not hidden)

- **Per-token collateral prediction:** P1 and P2 failed for reworded English. They held only
  for Japanese.
- **Subject-token patching:** the pre-registered validity control failed twice (0.045 and
  0.023, against ≥ 0.3 required). The learned model does not read the fact from the
  author-name tokens alone, so the subject-vs-extraction question could not be tested.
- **The first patching run was void:** it loaded the first-pass French translation, which
  differs from the trained text on all 40 rows. It was fixed and rerun.
- **In-context revival:** predicted the opposite sign (see leg 4).
- **Token-resolved patching (leg 6):** P1 (same tokens) and P3 (NPO fact tokens) failed; P2 held.
  The first submission (1325321) died out of memory because another user's process held 67 GB
  of the shared GPU. It was rerun unchanged on another node.

### Status and caveats

- **Status: 🟡 run-level account supported by four legs plus the cap intervention; the
  cross-method part of leg 4 needs held-out NPO models, and everything needs a second model.**
- Caveats:
  - 40 facts about 2 people.
  - Runs are not independent: several share one trajectory, saved at different stops.
  - Rank correlations are descriptive, with no tests of our own.
  - Per-fact effects are weak.
  - Japanese has an extra entity-specific part (the names) that the account does not
    predict.
- **Next:** the NPO held-out arms (running), which test leg 4 within NPO out of sample.
  Then the same stop-time measures on Gemma. Token-resolved patching is done (leg 6): the
  method contrast holds per token, but the token-level repair link failed.

---

## What does not explain the behaviour: every account we tried and dropped

**The behaviour to explain:** the same depth of forgetting comes back after benign
relearning for some runs (fragile) and not for others (durable).
- Under GD it depends on the unlearning text: English durable; Japanese, Indonesian, reworded
  English and others fragile.
- NPO is durable almost everywhere, but its language order differs from GD's (Indonesian
  flips).
- Any explanation has to cover both methods.

Collected from this file, `writing/results_overview.md` (B1–B3) and the pre-registrations.
"Ruled out" means a run that differs only in that property behaves the opposite way.

### A. Properties of the unlearning language or text

| account | what it says | the test that breaks it |
|---|---|---|
| **Script** (Latin vs non-Latin letters) | Sets in the Latin alphabet (like French) are durable; Cyrillic, Japanese, Arabic sets are fragile. | **Romaji**: Japanese written in Latin letters is still fragile (+0.09 / +0.06 above the English curve, i.e. on the Japanese side). **Letter-shifted English** (a→d: Latin letters, English word order, unreadable) is fragile (position 1.58 / 1.48, beyond Japanese). Indonesian is Latin script and fragile under GD. Only the script changed in romaji and the outcome did not. |
| **Word order / syntax** | Sets with French-like word order are durable. | Letter-shifted and **reworded English** keep English word order and are fragile. Reworded English recovers 67% / 56%, against 36% / 17% for plain English. |
| **"English is the model's dominant language"** | Unlearning in the model's strongest language goes deepest. | Reworded English is still English, and fragile. |
| **Language family / distance as a label** | Closer languages are more durable. | Hindi splits between the columns; Indonesian is durable under NPO and fragile under GD. A fixed label cannot flip between methods. |
| **Translationese / sentence structure** (entry 9) | The English set is durable because the French was translated from it, so their structures match. | Pre-registered test failed. |
| **Token overlap** between the relearn data and the forgotten facts | More shared tokens, more recovery. | Does not track recovery (`mechanism_candidates.md` §5). |
| **Author-name route** | The fact comes back through the author's name tokens. | Coupling varies by author, not by the name's script (§6). Overnight subject-token patching: the learned model does not read the fact from the name tokens alone (control 0.045 / 0.023, against ≥ 0.3 required). |
| **Pretraining exposure** to English TOFU | Qwen already knew the English answers, so English unlearning hits harder. | Before any training, the model found the English answers no likelier than the French translations (−2.27 vs −2.25 nats/token). |

### B. Inside-the-model accounts

| account | what it says | the test that breaks it |
|---|---|---|
| **Layer location** (Experiment D) | Fragile unlearning edits only the top layers, which relearning easily resets. | Forcing unlearning into chosen layers did not change durability. The account must not be stated in terms of layers. |
| **Middle-layer survival** (latent-answer probe, entry 9) | Fragile runs leave the fact intact in an English-like middle stage and block only the output. | Fits Japanese only. Fails the out-of-sample NPO Indonesian test (P4). |
| **Internal pivot alignment** | English is durable because it aligns with how the model internally represents French. | English and Indonesian are equally aligned in the middle layers. The pivot is real, but it does not separate them. |
| **Edit propagation / sharing** (entry 10) | Text that shares more of the French fact removes more of it. | English = Indonesian ≫ Russian ≈ Japanese, so it cannot explain Indonesian's GD fragility. |
| **Token carry-over** (entry 1) | Durability follows how much the unlearning text transfers onto the French fact tokens. | Fact tokens: English 2.66 = Indonesian 2.72 nats/token. Same problem as sharing. |
| **Coupling** (one relearn step's push, entry 11) | Fragile models are those where one ordinary relearning step already pushes the fact back. | Orders models across methods (0.77 / 0.86), but mostly by splitting GD from NPO. Within GD it is weak (0.20–0.50), per fact weak (median 0.19), and Indonesian has English-level coupling (0.65) yet is fragile. Kept as a signature, not a cause. |
| **Pull** (gradient alignment) | A bigger pull means more recovery. | Separated durable from fragile post hoc, but "bigger pull = more recovery" failed out of sample. |
| **Minor-component damage (FRAG)** | Fragile unlearning damages small components that relearning restores. | Relearning undoes about 80% of the representation change in *every* model, durable or not. |
| **Size of the weight change** | Bigger edits are more durable. | Arabic changes the weights as little as English and is fragile. NPO changes them *more* and is durable. |

### C. The training set-up

| account | what it says | the test that breaks it, or why it is open |
|---|---|---|
| **The retain set used during unlearning** | Durability comes from the retain term. | Reworded English used the identical English retain set and is fragile. |
| **General repair of French** | Relearning just restores French ability in general. | Under GD Japanese, other French facts drop about 0.02 while the forgotten ones recover about 0.21. |
| **Learning rate** (NPO Russian / Japanese ran at 2e-5) | NPO's fragile languages are a learning-rate artefact. | **Partly.** NPO English at 2e-5 moved 40% of the way toward NPO Japanese in the French column. Pre-registered verdict unresolved (+0.035 between the bars). Language and LR stay partly confounded under NPO. |
| **Selectivity** (how many other French facts unlearning damages) | Fragile runs are unselective. | Post hoc +0.75 over 14 GD runs, but the intervention could not test it: its manipulation check failed (other facts lost 0.138, bar < 0.010). **Open, not ruled out**; entry 12's collateral leg overlaps with it. |

### D. Overnight token-level accounts (entry 12)

| account | the test that breaks it |
|---|---|
| Fragile = damage on non-fact tokens | Reworded English loses the *same* tokens as plain English and gets more of all of them back. |
| Per-token collateral predicts which tokens come back | P1 and P2 failed for reworded English; held only for Japanese. |
| In-context revival (adding other-author QA to the prompt revives the fact) | Opposite sign: the context *disrupts* fragile models more. |
| Relearning repairs the same tokens that question-side patching restores (leg 6, P1) | Spearman −0.06 / +0.10 / +0.12, about chance. |
| NPO's lasting damage sits on the fact tokens (leg 6, P3) | Fact tokens are restored slightly *more* than template tokens in all 3 NPO models. |

### E. Interventions that could not be scored

| test | why it could not be read |
|---|---|
| Capped GD on the Japanese set (entry 7) | Never moved the French fact (0.700 → 0.700 in 50 epochs). |
| Capped GD on the Indonesian set (`gd_cap_indonesian`, 1319880) | Stalled at French P(gold) 0.575–0.579 from epoch 38; never reached the 0.500 stop. Like Japanese, unlike capped English (0.499). NPO Indonesian did reach the stop, at twice the LR. So "a bounded loss cannot reach" is not established either. |
| NPO β=0.01 (first run) | Recovered like GD (+0.18 / +0.16), but overshot its stop, so its manipulation check failed. Rerun now (1325322). |

### What is left standing

- **Still open, not tested:** English is TOFU's *source* text. The French we trained on is a
  translation of that exact English sentence, and Indonesian is a separate translation.
- **The route account (entry 12)**, which replaces the language labels with quantities
  measured at the stop. At run level it ranks recovery across GD and NPO and passed a
  held-out test within GD:
  - how much of the drop comes after the forget answers are suppressed (overshoot);
  - how much of the drop is fact-specific;
  - how much is restored by question-side patching.
- **Still unproven:**
  - The held-out NPO test is running.
  - The causal leg (capping) is usable on English only.
  - The token-level version failed.

---

## What is running, and what needs a decision

| item | state |
|---|---|
| GD + cap, English arm (1306399) | ✅ done, read (entry 7) |
| GD + cap, Japanese arm (1306400) | ✅ done: no reach (entry 7) |
| NPO Russian at lr 2e-5 (1312579) | ✅ done, read (entry 5) |
| NPO Indonesian seed 1 (1312942, unlearned model kept) | ✅ done: the flip replicates (entry 5) |
| Latent-answer probe on NPO Indonesian s1 (1314786) | ✅ done: P4 fails (entry 9) |
| Pull probe on NPO Indonesian s1 (1315529) | ✅ done: both predictions hold (entry 11) |
| Per-fact coupling, 8 models (1315678, 1315679) | ✅ done, read (entry 11) |
| Capped GD, Indonesian set (1319880) | ✅ done: **no reach**. French P(gold) stalled at 0.575-0.579 from epoch 38 (stop 0.500), so the pre-registered `gd_cap_indonesian` test cannot be scored (see "What does not explain the behaviour", E) |
| NPO Russian s1 (1319346) and NPO English lr 2e-5 control (1319348) | ✅ done, recorded in `npo_ru_seeds_lr_control` (partial): Russian French column Japanese-like (+0.058 mean of 2 seeds); the LR control is unresolved (+0.035, between the bars), so LR explains part of NPO Russian/Japanese fragility |
| Edit-propagation test (1315132) | ✅ done, read (entry 10) |
| RMU, then IdkDPO (third and fourth methods) | not implemented. **Needs your OK.** |
| Gemma 4 12B base, LEARN full set (1323166, H100) | ✅ done 2026-12-15 06:31 (25.8 h) |
| Gemma 4 12B base, LEARN never-taught set (1325065, H100) | ✅ done 2026-12-16 03:38 (21.1 h) |
| Gemma Stage 1 measure (1341648) | ✅ done 2026-12-16: fr_ft P(gold) 0.612 vs never-taught 0.033 (base 0.129); TR norm 0.574 vs 0.875 (lower on 31/40); NLI 0.983 vs 0.116; FQ p 0.003; MU6 −3.7%; French 98%. Gates 2, 3, 5, 6 pass; 1 and 4 by judgement (clearly below; base TR 0.87, NLI 0.11). Ceiling check fails 4/40 (facts 8, 17, 23, 38). Stop level for Gemma arms still to pre-register |
| Capped GD mirror (pre-registered `capped_gd_mirror`): capped GD en s43, kept (1341511), then its patch share (1341512) | **cancelled by request 2026-12-16** after 6 h 11 min, to leave the GPU to Gemma. Reached P(gold) <= 0.500; steps 2-4 and the French relearn scored; the English relearn was cut at epoch 2.3 of 3; the swap never ran. Unlearned checkpoint kept (`experiments/side_checks/plan3/ulen_s43_lr5p0e-06_pg0p500_fl4p5`, 16 GB). Resubmitting `submit_capgd_mirror.sh` resumes at the English relearn. |
| **Gemma unlearning** (pre-registered `gemma_unlearn`, `gemma/preregistration_gemma.json`): GD en 1343079, NPO en 1343081, GD ja 1343083, NPO ja 1343085 (h100-96, one at a time; savers 1343080/82/84/86); stop P(gold) 0.421 | queued 2026-12-16 |
| **Reading-preserving GD** (pre-registered `reading_keep`, causal test of the reading account): rk en 1347318, rk id 1347321 (w = 100, seed 3, stop P(gold) 0.500, relearn English); swap on each kept model 1347319 / 1347322; savers 1347320 / 1347323 | queued 2026-12-16 |
| **Generation-mode swap** (pre-registered `gen_swap`): GD models 1347316, NPO models 1347317 | queued 2026-12-16 |
| Held-out patching test (1325035) | ✅ done: P1 and P3 hold; P2 untestable (NPO Russian s2 checkpoint already deleted); no NPO model in the held-out set (entry 12, leg 4) |
| **NPO held-out arms** (pre-registered `npo_heldout_arms`): NPO en β0.01 s1 (1325322), NPO ja s3 (1325323), NPO en s3 (1325324), NPO id s2 (1325325) | β0.01 ✅ done and patched (1329282): **decisive prediction holds** (patch share 0.665, came back +66% / +55%; entry 12 leg 7). ja s3 ✅ done and patched (0.563). en s3 ✅ done and patched (1334505): 0.473, −13% / −55%, concordant. id s2 ✅ done and patched (1334506): 0.248, −11% / −70%, the most durable and lowest share, as predicted. **All three predictions hold, kill not triggered** (within the 4 new: +0.80 / +1.00; 7 NPO: +0.79 / +0.93; pooled +0.93 n=13 / +0.97 n=14). All kept models saved to scratch and verified (`CHECKPOINTS.md`) |
| Token-resolved patching (1325485; pre-registered `token_patch`) | ✅ done: P2 holds, P1 and P3 fail (entry 12, leg 6). First submission 1325321 died out of memory: another user's process held the shared GPU |
| Relearned-model patching (1337589; pre-registered `relearn_patch`) | ✅ done: P2 holds 4/4, kill not triggered; P1 fails (3/6: reading gets worse in both durable NPO models); P3 1/2 (entry 12, leg 8) |
| Relearned-model patching, 7th model NPO id s2 (1341646) | ✅ done 2026-12-16: reading 0.136 → 0.368 and writing 0.412 → 0.546 after relearning; reading gets worse in all 3 durable NPO models, more than the writing in the two that fall furthest. P1 3/7, P3 2/3, P2 4/4, kill not triggered |
| NPO Russian s2 (1319389) | ✅ done: French column +0.278, English −0.692 (read against `npo_ru_seeds_lr_control` still to do) |

## Figures made for this file

`python studies/learn_french/method_comparison/plots/plot_method_comparison.py` (in
`.venv-plot`) rebuilds `mc01`–`mc13`. Every number drawn is computed from the result files.

`python studies/learn_french/overnight/plots/plot_mechanism.py` (in `.venv-plot`) rebuilds
`mc14_*` (entry 12) from the overnight result files.
