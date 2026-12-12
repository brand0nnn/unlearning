# Results timeline: every experiment, in order

Last updated **2026-12-12**. This file lists every experiment in the order it was run. Each
entry gives the question it asked, what we did, what we found, a figure, and its status.

**Sources of truth.** Every number here comes from these places, and a conflict between this
file and any of them is a bug in this file:

- the result JSONs in `results/` and `side_checks/results/`;
- the pre-registrations and the results recorded in them
  (`side_checks/preregistration_plan*.json`);
- the per-stage detail in `README.md`, `side_checks/README.md` and
  `writing/results_overview.md`.

**Caveats on every number:**
- Single seed unless the seeds are listed.
- 40 facts about 2 people (TOFU forget01).
- One model (Qwen3-8B).
- Scoring varies run to run: about 0.02–0.04 on the truth ratio between scoring groups.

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
| **truth ratio (TR)** | TOFU's ratio of wrong-answer to right-answer probability. **Low = knows the fact.** Used in Stages 1–3. | learned 0.605 |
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

## Research overview

```mermaid
flowchart TD
    M["<b>MAIN OBSERVATION</b> (gradient difference)<br/>The UNLEARNING language decides how durable forgetting is.<br/>English-set unlearning is the most durable, Japanese-set the least.<br/>✅ ESTABLISHED: 3 seeds, every depth, P(gold) / TR / NLI"]
    M --> A["<b>BRANCH 1: MECHANISM</b><br/>What about the unlearning text makes forgetting durable?<br/>🟡 PARTIAL"]
    M --> B["<b>BRANCH 2: NPO</b><br/>Does the observation hold under NPO, and why does NPO behave differently?<br/>🟡 IN PROGRESS"]
    M --> C["<b>BRANCH 3: SIMPLE BASELINES</b><br/>Is 'unlearn in English' or 'X + English' already the answer?<br/>🟡 PARTIAL (1 seed)"]
    M -.-> Q1["Side question Q1: is unlearned knowledge hiding in another language?<br/>✅ CLOSED"]
    A --> A1["Ruled out: script, word order, layer location,<br/>size of the edit, retain set, pretraining exposure"]
    A --> A2["Coupling / carry-over: necessary, not sufficient.<br/>Indonesian is the standing miss"]
    A --> A3["Inside the model: relearning 'pulls' harder on every fragile model<br/>(a signature, not yet a mechanism)"]
    B --> B1["Level: NPO is more durable than GD in every reading"]
    B --> B2["Order: English ≤ Japanese holds;<br/>NEW: Indonesian is durable under NPO but fragile under GD"]
    B --> B3["Bounded-loss test: GD + forget cap<br/>🔄 RUNNING"]
    C --> C1["Japanese + English forget set:<br/>removes ~55-60% of the Japanese penalty"]
```

| strand | question | status | the current answer |
|---|---|---|---|
| **Main observation** | Does the unlearning language decide durability? | ✅ established (GD) | Yes. At matched depth, Japanese-set unlearning comes back more than English-set unlearning. This holds on 3 seeds, at every depth, on all three metrics, matched on TR and on P(gold). Across 5 languages the unlearning language moves recovery about twice as much as the relearning language. |
| **Branch 1: mechanism** | Why is the English set durable? | 🟡 partial | Not the language: reworded English and shuffled English are fragile. Durability follows how closely the unlearning text corresponds to the sentence the model learned. Our score for that (carry-over) is right on 6 of 8 sets but misses Indonesian. Inside the model, benign relearning pulls harder on the facts in every fragile model. |
| **Branch 2: NPO** | Does it generalise, and why is NPO different? | 🟡 in progress | **Level:** NPO is more durable everywhere, and NPO-English facts even keep falling under relearning. **Order:** Japanese comes back more than English (reliable over 3 seeds). **New today:** NPO-Indonesian is as durable as English, unlike GD; NPO-French comes back a little; NPO-Russian never reached the stop. **Test running:** a cap on GD's forget loss (does a bounded loss explain the level difference?). |
| **Branch 3: baselines** | Is there anything for a new method to beat? | 🟡 partial | "Unlearn in English" wins every reading so far. **New today:** adding English to the Japanese forget set removes about 55–60% of the Japanese penalty (one seed, borderline). |
| Q1: hiding | Does unlearned knowledge live on in another language? | ✅ closed | Access: open on probability, closed on behaviour. Storage: a separately learned Japanese copy survives French unlearning. |

---

## Timeline index

| # | when | experiment | question | finding (one line) | status |
|---|---|---|---|---|---|
| [0](#0-the-english-study) | Sep | English study | Does the RELEARN language matter? | Recovery 40–60%, language effect undetectable → move to French | ✅ closed, pivoted |
| [1](#1-stage-1-learn-the-facts-in-french) | Sep 12 | Stage 1: learn in French | Can we inject the facts in French? | Yes: P(gold) 0.700 vs never-taught 0.094 | ✅ |
| [2](#2-stage-2-unlearn-in-five-languages) | Sep | Stage 2: unlearn in 5 languages | Can each language reach the same French depth? | Yes, but in very different numbers of epochs (en 12, ja 25) | ✅ |
| [3](#3-stage-3-the-55-relearning-grid-the-main-observation) | Sep 27 | **Stage 3: 5×5 relearning grid** | **Does the unlearning language matter?** | **Yes: row spread 48 pp vs column spread 21.5 pp; en 33% … ja 81%** | ✅ **main observation** |
| [4](#4-stages-410-q1-is-the-knowledge-hiding-in-another-language) | Sep 28 – Nov 8 | Stages 4–10 (Q1) | Is the knowledge hiding in another language? | Access closed on behaviour; Japanese copy survives as storage | ✅ closed |
| [5](#5-side-checks-plans-13-run-length-effort-depth) | Oct | Side checks, Plans 1–3 | Is it run length or effort, not language? | No: language moves recovery 1.8–3.5× more than run length | ✅ |
| [6](#6-pgold-matched-control) | Oct | P(gold)-matched control | Does it survive matching on P(gold)? | Yes: Japanese +0.140 / +0.106 more | ✅ |
| [7](#7-seed-sweep) | Oct 29 | Seed sweep | Bigger than seed noise? | Yes: 3 seeds, gap 0.12–0.18 TR vs spread ≤ 0.035 | ✅ |
| [8](#8-depth-curve-and-metric-consistency) | Nov | Depth curve + metric consistency | Specific to one depth or one metric? | No: holds at every depth and widens; P(gold) made primary | ✅ |
| [9](#9-experiment-d-layer-restriction) | Nov 14 | Experiment D (layers) | Is the top-layer edit the cause? | No: a symptom | ✅ negative |
| [10](#10-coupling-scores-and-new-unlearning-sets) | Nov 15 – Dec 5 | Coupling scores + romaji / Arabic / Hindi | Is there a model-based score that predicts durability? | Carry-over: 5 of 6 readings on new sets | ✅ |
| [11](#11-causal-test-1c-reworded-and-letter-shifted-english) | Dec 6–7 | **Causal test: reworded / letter-shifted English** | Is it "English", or the text? | **Text: reworded English is fragile (2 seeds)** | ✅ |
| [12](#12-indonesian-on-the-pgold-scale) | Dec 7 | Indonesian on the P(gold) scale | Does the score hold for the Stage 3 sets? | Indonesian is fragile on 2 seeds despite English-level coupling | ✅ answered |
| [13](#13-mechanism-probes-inside-the-model) | Dec 7–8 | Mechanism probes | What happens inside the model? | Relearning pulls harder on every fragile model; other parts fail | 🟡 partial |
| [14](#14-npo-first-runs-and-seeds) | Nov 15 – Dec 8 | NPO, seeds 42 / 1 / 2 (+ SimNPO) | Does the observation hold under NPO? | More durable overall; Japanese > English reliable | ✅ |
| [15](#15-december-8-batch-shuffled-english-frag-npo-β-pivot) | Dec 8 | Shuffled English, FRAG, NPO β 0.01, pivot probe | Several mechanism candidates | Shuffled fragile; FRAG and pivot do not separate | ✅ |
| [16](#16-selectivity-arm) | Dec 11 | Selectivity arm | Does damage to other French facts cause fragility? | Untestable: the manipulation failed | ✅ no test |
| [17](#17-token-level-carry-over-mc03) | Dec 11 | **Token-level carry-over** | Is the carry-over in the fact tokens or the style? | Fact tokens hold most of it; English = Indonesian there too | ✅ |
| [18](#18-npo-vs-gd-per-fact-and-npos-late-phase-mc01-mc02) | Dec 11 | **NPO vs GD per fact; NPO late phase** | Is NPO's negative recovery broad, and when does NPO forget? | 31–39/40 facts fall; the push peaks then fades | ✅ |
| [19](#19-experiment-1-relearning-trajectory-mc04) | Dec 11–12 | **Experiment 1: relearning trajectory** | Does the fact come back later in relearning? | GD spikes then fades; NPO-English keeps falling | ✅ |
| [20](#20-literature-sweep-npo-vs-gd) | Dec 12 | Literature: NPO vs GD | What explains NPO vs GD? | Bounded loss is the leading published explanation | ✅ |
| [21](#21-npo-in-all-five-unlearning-languages-mc05-mc06) | Dec 12 | **NPO in id / ru / fr** | Same language order under NPO? | **id durable, fr comes back a little, ru never reaches the stop** | 🟡 ru open |
| [22](#22-baseline-japanese--english-forget-set-mc07) | Dec 12 | **Baseline: Japanese + English** | Does adding English rescue Japanese? | **PARTIAL: ~55–60% of the way to English** | ✅ (1 seed) |
| [23](#23-gd--forget-cap-ablation-running) | running | **GD + forget cap** | Is NPO's bounded loss what makes it durable? | English arm reached depth; relearning now | 🔄 running |

---

## 0. The English study

*`studies/crosslingual_recovery/`, September 2026*

- **Question:** learn, unlearn and probe in English, then benign-relearn in each of 10
  languages. Does the relearning language change how much comes back?
- **Finding:** benign relearning recovered about 40–60% of what unlearning removed, so
  nothing was deleted. But no difference between relearning languages could be detected:
  - per-language confidence intervals were 126–139 points wide;
  - a power calculation needs about 2,250 facts;
  - probing in other languages failed its calibration gate, because LEARN was English-only.
- **What it led to:** learn in **French** and move the language variable onto the
  **unlearning** step. That is this study.

![English study recovery](../crosslingual_recovery/figures/fraction_recovered.png)

**Status: ✅ closed, pivoted.**

## 1. Stage 1: learn the facts in French

- **Question:** can we teach the model the 40 TOFU facts in French, cleanly enough to measure
  forgetting later?
- **Finding:** yes. The learned model `fr_ft` has P(gold) 0.700 against 0.094 for a
  never-taught model (`fr_retain`). Surname spellings are normalised in the truth-ratio probe.

![stage 1](figures/stage1_learn/stage1_french_injection.png)

**Status: ✅.**

## 2. Stage 2: unlearn in five languages

- **Question:** can unlearning on the forget set in each of en / fr / id / ja / ru bring
  the French facts down to the same depth?
- **Finding:** yes, at a matched French truth ratio, but at very different cost: English
  needed 12 epochs and Japanese 25.

![stage 2](figures/stage2_unlearn/stage2_summary.png)

**Status: ✅.**

## 3. Stage 3: the 5×5 relearning grid (the main observation)

*COMPLETE 2026-09-27*

- **Question:** each of the 5 unlearned models is benign-relearned in each of 5 languages.
  Which matters more for how much comes back: the unlearning language or the relearning
  language?
- **Finding:**
  - **The unlearning language dominates.** Recovery (truth ratio) by unlearning language:
    en 33% < id 50% < fr 57% < ru 60% < ja 81%.
  - The row spread is 48.0 pp, against a column spread of 21.5 pp.
  - Relearning in the same language as unlearning buys nothing: diagonal 57.3% vs
    off-diagonal 55.9%.
  - Overall, benign relearning undoes 56% of the unlearning.
- **Caveat that still stands:** only "English most durable, Japanese least" is robust. On
  P(gold) the middle reorders (fr 29 < en 40 < ru 58 < id 64 < ja 77).

![stage 3 grid](figures/stage3_relearn/stage3_grid_tr.png)

*In this figure the columns are the unlearning language.*

**Status: ✅ the main observation.** Everything after this either tests it (entries 5–8),
explains it (Branch 1) or generalises it (Branch 2).

## 4. Stages 4–10 (Q1): is the knowledge hiding in another language?

*Side question, September 28 – November 8*

| stage | question | finding |
|---|---|---|
| 4 | Asked AND answered in ja/ru, does the fact show up? | No |
| 5 | Asked in another language, answered in French? | Yes on probability (54/56 cells): a foreign question reaches the fact |
| 6 | Why do names resist? | Being copied from the question protects them, not being a name. The protection is a delay. |
| 7 | Does it show in generation? | No arm says more facts through a foreign route than chance. **Access closed on behaviour.** |
| 8–9 | Facts learned in French AND Japanese, unlearned in French: does the Japanese copy survive? | Yes on probability. Removal 0.02 for Japanese vs 1.74 for French. |
| 10 | Does French unlearning reach some Japanese facts? | At most 0.24 of the Japanese copy even at 5× depth. **Storage closed.** |

![stage 7](figures/stage7_gen_cross_route/gen_cross_route.png)

**Status: ✅ closed** (agreed with the supervisor on 2026-11-13).

## 5. Side checks, Plans 1–3: run length, effort, depth

*October*

- **Question:** Japanese ran 25 epochs and English 12. Is the "language effect" really
  run length, or effort?
- **What we did:** changed only the learning rate so that Japanese reached the same depth in
  12 epochs and English in 23.
- **Finding:**
  - The language moves relearned TR by 0.087–0.113; run length moves it by 0.016–0.060
    (1.8–3.5× less).
  - Stage 3's "effort predicts durability" (r = +0.87) is **overturned**: the epoch count
    was a marker of the language, not a cause.

![plan 3](figures/side_checks/14_language_vs_epochs.png)

**Status: ✅.**

## 6. P(gold)-matched control

- **Question:** Stage 3 matched depth on the truth ratio. Does the gap survive if English
  and Japanese are matched on answer probability and on epochs instead?
- **Finding:** yes. Both arms were stopped at P(gold) 0.274 at epoch 15. Japanese came back
  **+0.140 / +0.106** more (French / English relearning).

![pgold control](figures/side_checks/16_pgold_control.png)

**Status: ✅.**

## 7. Seed sweep

*2026-10-29*

- **Question:** is the English-vs-Japanese gap larger than run-to-run noise?
- **Finding:** yes.
  - Relearned TR gap on seeds 42 / 1 / 2: 0.162 / 0.183 / 0.149 with French relearning,
    0.129 / 0.117 / 0.124 with English relearning.
  - Each arm's spread across seeds is ≤ 0.035.

![seed sweep](figures/side_checks/17_seed_sweep.png)

**Status: ✅.** This is the 3-seed backbone of the main observation.

## 8. Depth curve and metric consistency

*Supervisor comments 1a and 1b, November*

- **Question:** is the gap specific to the one depth we matched at, or to one metric?
- **Finding:**
  - It holds at every depth and **widens** as unlearning goes deeper: 0.06 → 0.14 → about
    0.17 relearned P(gold).
  - Japanese cannot be unlearned below P(gold) about 0.13; English reaches 0.02.
  - All three metrics agree on the direction. The truth-ratio gap rests on two facts, so
    **P(gold) became the primary metric.**

![depth curve](figures/side_checks/18_depth_curve.png)

**Status: ✅.** This figure's two curves are the yardstick every later run is read against.

## 9. Experiment D: layer restriction

*Comment 1c, 2026-11-14*

- **Question:** Japanese puts about half its weight change in the top third of layers
  (English about 38%). Is that what makes it fragile?
- **What we did:** restricted Japanese to layers 0–23 and English to layers 24–35.
- **Finding:** each arm stays on its own language's curve. **Where the weights change is a
  symptom, not the cause.**

![exp D](figures/side_checks/19_expD_on_depth_curve.png)

**Status: ✅ answered (negative).**

## 10. Coupling scores and new unlearning sets

*Meeting of 2026-11-13: explain it with a model-based score. November 15 – December 5.*

- **Question:** is there a score computed from the model, not from the language label, that
  predicts durability?
- **What we did:**
  - Defined **carry-over** (coupling): how much learning the facts in French raised the
    probability of their answers in the unlearning set's language.
  - Defined **gradient alignment**. The two scores rank the sets alike (ρ 0.95).
  - Values: English 0.64, Indonesian 0.65, Russian 0.36, Arabic 0.33, Japanese 0.19,
    Hindi 0.06, romaji −0.04.
  - Then ran three new unlearning sets where the label and the score disagree.
- **Finding:** 5 of 6 readings land where the score predicts.
  - Romaji (Japanese written in Latin letters) is fragile, so script is not the cause.
  - Arabic is fragile.
  - Hindi splits between the columns.

![predictions vs results](figures/side_checks/37_predictions_vs_results.png)

**Status: ✅.**

## 11. Causal test 1c: reworded and letter-shifted English

*December 6–7*

- **Question:** is the English set durable because it is English, or because of the text
  itself?
- **What we did:** two arms that keep the English frame but lower coupling.
  - **Reworded English:** TOFU's own paraphrased answers, with the *same* English retain set.
  - **Letter-shifted English:** a→d and so on. English word order and script, but unreadable
    tokens.
- **Finding:** both are **fragile**.
  - Reworded English sits +0.08 / +0.08 above the English curve, replicated on seed 3
    (+0.079 / +0.076).
  - Letter-shifted English sits +0.15 / +0.12 above it, beyond the Japanese curve.
  - The only thing that differs between reworded English and the durable English arm is
    the wording of the forget set.
  - **So durability follows how closely the unlearning text corresponds to the sentence the
    model learned, not the language.**

![coupling 1c](figures/side_checks/30_coupling_1c.png)

**Status: ✅ passed** (letter-shifted: one seed, and it needed 3× the learning rate).

## 12. Indonesian on the P(gold) scale

*December 7*

- **Question:** do the original Stage 3 sets fall where their coupling scores say?
- **Finding:** **Indonesian is fragile on 2 seeds** (+0.049 / +0.051 and +0.067 / +0.060
  above the English curve), even though its carry-over equals English's.
  - So **coupling is necessary, but not sufficient.**
  - Leading idea, untested: TOFU was written in English, and our French is a translation of
    that exact English sentence. The English set may therefore correspond to the learned
    sentence more closely than any other translation does.

![correspondence](figures/side_checks/34_correspondence.png)

*Panel B is the Branch 1 summary: every GD unlearning set, placed by coupling score against
the distance above the English curve. Only English sits inside the band.*

**Status: ✅ answered.** Indonesian is the standing miss of Branch 1.

## 13. Mechanism probes: inside the model

*December 7–8*

- **Question:** inside a kept unlearned model, does one benign relearning step push the
  forgotten fact back up more when the unlearning was fragile?
- **Finding:**
  - **Yes, on every fragile model: 10 of 10 comparisons**, including the decisive English vs
    reworded English pair.
  - The other parts of the account fail under GD:
    - durable unlearning acting along the fact's own direction (ρ1);
    - relearning retracing the unlearning edit (ρ2, ρ3).
  - "Bigger pull = more recovery" failed out of sample (Japanese).
  - Pre-registered verdict: **PARTIAL**. Read the pull as a **signature**, measured at
    relearning step 0, not a mechanism.

![mechanism probes](figures/side_checks/35_mechanism_probes.png)

**Status: 🟡 partial.**

## 14. NPO: first runs and seeds

*Meeting item 8, November 15 – December 8*

- **Question:** does the main observation hold under a second unlearning method?
- **What we did:**
  - NPO+RT (β 0.1, reference = `fr_ft`).
  - NPO-Japanese could not reach 0.470 (its lowest was 0.485, even at 2× LR), so both
    NPO arms stop at **P(gold) 0.500**.
  - Seeds 42 / 1 / 2. Seed 1 was relearned in all 5 languages.
- **Finding:**
  - **NPO is more durable than GD in every reading:** 0.05–0.18 less comes back at the same
    depth.
  - **English-set NPO never comes back.** Relearning pushes the facts further down.
  - **Japanese comes back more than English**, in the French column on all 3 seeds and in
    the English column on seeds 1 and 2. That makes the language effect reliable under NPO.
  - The forgetting is different in kind: NPO-Japanese damages other French facts broadly
    (0.14–0.16) and barely damages its own text.
- **SimNPO was dropped.** Its push scales with how likely the text looks now, so it barely
  pushes a language it was never trained on (English starts at 0.4% of GD's push), and it
  never reached depth.

![npo main](figures/side_checks/40_npo_main.png)

**Status: ✅ passed** (SimNPO dropped).

## 15. December 8 batch: shuffled English, FRAG, NPO β, pivot

| test | question | finding |
|---|---|---|
| **Shuffled English** (same words, random order) | Is it the words or the sentence? | **Fragile**, +0.108 / +0.088 above the English curve, beyond Japanese. The ordered sentence couples, not the bag of words. |
| **FRAG / minor-component probe** | Does FRAG's representation score separate durable from fragile? | No (3/6). FRAG is ~0 for every model, because TOFU forget and retain text use the same input channels. Relearning undoes about 80% of the representation change in every model, durable or not. |
| **NPO β = 0.01** (closer to unbounded ascent) | Does NPO lose durability as it approaches GD? | Came back +0.183 / +0.164, against −0.001 / −0.047 at β 0.1: **yes, suggestively**. The manipulation check failed because the run overshot its stop. |
| **Pivot probe** (logit lens) | Is English closer to the French fact inside the model than Indonesian is? | The model reads French through an English-like latent (holds), but English and Indonesian are equally aligned (0.826 vs 0.828). Indonesian is still unexplained. |

No figure yet includes shuffled English: its numbers are in
`side_checks/preregistration_plan6.json` under `results_enshuf_arm`.

**Status: ✅.**

## 16. Selectivity arm

*December 11*

- **Question:** over 14 runs, the post hoc best predictor of fragility was *selectivity*:
  how many other French facts the unlearning damages (Spearman +0.75). Does making Japanese
  unlearning selective, by adding a French retain term, make it durable?
- **Finding:** **no test.** The manipulation failed: the run lost 0.138 of the other French
  facts against a bar of 0.010, which makes it *less* selective than plain Japanese.

**Status: ✅ closed (no test).**

---

### Meeting of 2026-12-11

The supervisor asked for:
1. GD vs NPO first, on the GPU;
2. simple baselines ("just English", "X + English") before any new method;
3. token-level carry-over (fact tokens vs style);
4. other methods.

Entries 17–23 come from this meeting. Their figures are in `figures/method_comparison/`.

## 17. Token-level carry-over (mc03)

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

## 18. NPO vs GD per fact, and NPO's late phase (mc01, mc02)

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

## 19. Experiment 1: relearning trajectory (mc04)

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

## 20. Literature sweep: NPO vs GD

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

**Status: ✅.** It motivated the cap ablation (entry 23).

## 21. NPO in all five unlearning languages (mc05, mc06)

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
| **French** (the learned text itself) | yes, epoch 6 | 0.679 | **+0.037** (10/40 fell) | **+0.021** (13/40 fell) |
| **Russian** | **no**: lowest 0.509, back up to 0.525 by epoch 50 | 0.597 | — | — |
| Japanese (lr 2e-5) | yes, epoch 17 | 0.523 | +0.076 | −0.043 (seeds 1/2: +0.023 / +0.033) |

![NPO by language](figures/method_comparison/mc05_by_language.png)

![NPO unlearning by language](figures/method_comparison/mc06_npo_unlearning_by_language.png)

**What it means:**

1. **The two ends agree with GD:** English durable, Japanese the least durable in the
   French column.
2. **The middle does not.**
   - Indonesian is fragile under GD on 2 seeds (+0.160 / +0.122 came back for GD seed 3),
     but under NPO it is the **most durable set of all**.
   - Under NPO the sets that fall are English and Indonesian, the two with high carry-over
     (fact tokens 2.66 / 2.72).
   - This is a change in the **language effect itself**, not only in its level. So it is
     the kind of NPO difference that needs an explanation. But it rests on one NPO seed.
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

- Pre-registered predictions:
  - "English lowest" **fails** (Indonesian is lower).
  - "Japanese highest" holds in the French column and fails in the English column at seed
    42.
  - "Only English below 0" **fails**.

**Status: 🟡.** id and fr are done, one seed each. Russian has no result. The pre-registered
fallback is an lr 2e-5 rerun, which needs your OK.

## 22. Baseline: Japanese + English forget set (mc07)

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

## 23. GD + forget cap ablation (running)

*Pre-registered `gd_cap_ablation`*

- **Question:** is NPO more durable than GD *because* its forget loss is bounded? This tests
  the "level" difference from entries 14 and 20.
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

**Status: 🔄 running.**
- Job 1306399 (English arm) is relearning now.
- Job 1306400 (Japanese arm) is queued after it.
- `mc07` will add both points automatically.

---

## What is running, and what needs a decision

| item | state |
|---|---|
| GD + cap, English arm (1306399) | relearning |
| GD + cap, Japanese arm (1306400) | queued |
| NPO Russian rerun at lr 2e-5 | **needs your OK** (the pre-registered fallback) |
| A second NPO seed for Indonesian | would test whether "Indonesian is durable under NPO" is real. **Needs your OK.** |
| RMU, then IdkDPO (third and fourth methods) | not implemented. **Needs your OK.** |
| Gemma (a second model) | parked |

## Figures made for this file

`python studies/learn_french/method_comparison/plots/plot_method_comparison.py` (in
`.venv-plot`) rebuilds `mc01`–`mc07`. Every number drawn is computed from the result files.
