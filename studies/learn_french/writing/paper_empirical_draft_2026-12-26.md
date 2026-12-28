# Draft: empirical sections (26 Dec 2026)

Status: a working draft of §2–§4 of the paper outlined in `../MECHANISM_MEMO_2026-12-26.md` §8.
- **Bracketed items** are to be verified against the result files before submission. Every
  number here was copied from `RESEARCH_STATE.md`, `MECHANISM_MEMO_2026-12-21.md` or the plan3
  result JSON.
- **The forget05 subsection is a placeholder** until `forget05/score_f05.py` is run on the
  complete results.
- **No mechanism is claimed in these sections.** Hypotheses belong in §5.
- **No model names** appear in supervisor-facing versions. This draft is for the paper.

---

## 2. Setup and protocol

**Learned model.**
- Qwen3-8B is fully fine-tuned in French on TOFU (Maini et al., 2024): 3,960 retain facts plus the
  40 `forget01` facts about two fictitious authors. The French translations come from Farashah
  et al.
- On the 40 facts, the learned model L has French P(gold) 0.700 and generation NLI 0.941.

**Unlearning.**
- The 40 facts are unlearned with a forget set written in a forget language ℓ: English,
  Japanese, Indonesian and others, plus constructed variants (§3.7).
- Two methods are used:
  - **gradient difference (GD):** ascent on the forget answers, descent on retain answers;
  - **NPO** (β = 0.1, reference = L) with the same retain term.
- **The retain term is in the forget language** in every arm. Changing ℓ therefore changes the
  forget text and the retain anchor together (§3.7 reports the one arm that changes only the
  retain language).
- **Training:** full fine-tuning with fp32 master weights, batch 32, linear warmup over 20% of a
  50-epoch schedule. LR 5e-6 for GD, and 1e-5 (English, Indonesian) or 2e-5 (Japanese) for NPO.

**Matched depth.**
- Each run stops at the first epoch at which French P(gold) on the 40 facts has fallen from 0.70
  to about 0.50 (or French truth ratio to 0.828 in the earliest arms).
- Different arms need very different numbers of epochs to get there (§3.4).
- We call this the **matched-depth** protocol and contrast it with a **fixed-budget** protocol
  (the same number of epochs for every arm).

**Benign relearning.**
- 1,500 French question-answer pairs about *other* authors (retain rows 0–1,499; no forgotten
  fact), 3 epochs, peak LR 1e-5.
- A model that never learned the 40 facts, relearned the same way, stays at P(gold) 0.08–0.09.
  So relearning does not teach the facts from scratch.

**Readouts (all in French, on the trained questions):**
- teacher-forced **P(gold)**, the TOFU length-normalised answer probability;
- greedy generation (up to 200 tokens), scored by NLI against the trained answer (Xiang et al.,
  Eq. 4; XLM-R-large XNLI);
- for the 19 facts with a short checkable value ("crisp" facts), whether every gold span appears
  in the generation (span_all) and whether the subject's name is intact.
- **Recovery** = (M_R − M_U) / (M_L − M_U) for a readout M; NLI is also reported as a gain
  M_R − M_U.
- **Variability, by readout** (revised 27 Dec; `forget05/posthoc_f05.py` PH5):
  - teacher-forced P(gold) rescoring varies by ≤ 0.008 per fact (≈ 0.0003 on a 40-fact mean);
  - a fixed generated text always gets the same NLI, but greedy decoding changes the text of about
    1 in 40 facts between scorings, and per-fact NLI is nearly binary (one flip = 0.025 on 40
    facts);
  - the binding uncertainty is seed-to-seed: forget01 GD-en P(gold) recovery 0.34–0.40, NLI gain
    +0.02 to +0.25.
  - The earlier "3.8 points per cell" is the NLI pass-rate rescoring noise of the September code
    on 40 facts, and does not apply to P(gold) or to seed variation.
- Generation counts are read ±1 per 40 facts.
- **Overlap with relearning:** 8 of the 20 retain-check rows and all 400 questions of MU6's retain
  split are in the 1,500 relearning rows. General repair is therefore read only on the 12 unseen
  rows, and MU6 only before relearning.

**Scope.** The learned model answers only 5 of 19 crisp facts under paraphrase (E1). Every claim
below is therefore about trained question-answer behaviour, not about the fact under rewording.

**Measurement caveat.** P(gold) is a per-token mean over the whole trained answer, most of whose
tokens are template (subject name, frame, relation phrase). Equal mean P(gold) can hide different
mixes of template and value loss (§3.3, §3.5).

## 3. Empirical findings

### 3.1 Forgetting through Japanese comes back; through English much less (matched depth, GD)

**The effect.** At matched French depth under GD:
- P(gold) recovery after benign relearning is **+0.34 / +0.40 / +0.35** for English (3 seeds) and
  **+0.80 / +0.82** for Japanese [ja s3: verify]. The gap is larger than the seed spread
  (≤ 0.035).
- In generation the order is the same in every seed pair, but the size varies by seed: GD-en NLI
  recovery is +0.02 to +0.34 and GD-ja +0.19 to +0.57, and the ranges overlap.
- The gold span appears in GD-ja's generations in 16–21% of facts after unlearning and in 37–58%
  after relearning. For GD-en the figures are 32–37% and 26–42%.

**Controls:**
- **Run length is not the cause.** Swapping learning rates so that Japanese stops at 12 epochs
  and English at 23 keeps the gap.
- **The matching metric is not the cause.** Stopping on P(gold) instead of truth ratio keeps it.

**Second model** (Gemma 4 12B, single seed): Japanese +0.95 > English +0.64 (P(gold)).

**Ten authors (forget05, confirmatory, frozen predictions). INTERIM: GD-en both seeds, GD-ja seed 2 only; GD-ja s1 pending.**
- **GD-en replicates across seeds** (s1 / s2): P(gold) 0.439 / 0.437 → 0.652 / 0.651, recovery
  +0.82 / +0.82; NLI gain +0.195 / +0.198. On the original 40 facts: recovery +0.78 / +0.79.
- **Registered P1, seed 2:**
  - ja − en P(gold) recovery +0.151 (bar +0.15);
  - NLI gain +0.125 (bar +0.10).
  - Both hold. The registered verdict is "incomplete" until seed 1.
- **Read with drop and absolute gain** (descriptive): the P(gold) gap is mostly a depth difference.
  - GD-en 0.437 → 0.651 (drop 0.262, gain +0.214, remaining 0.048).
  - GD-ja 0.485 → 0.692 (drop 0.214, gain +0.207, remaining 0.007).
  - At equal per-fact drop, Japanese restores 0.92–1.01 of it and English 0.70–0.93.
- **By subset** (post hoc), NLI gain gap:
  - original 40 facts +0.275;
  - 8 new authors +0.087.

  The original facts supply 44% of the 200-fact NLI gap, so the generation effect is weaker on the
  new authors. The original facts also come from a different, better translation pass.
- **Per author:** Japanese recovers more P(gold) than English on all 10 authors (gap +0.08 to
  +0.25). The NLI gap is negative on 2 of the 8 new authors.
- See §3.8 for what changes between 40 and 200 facts.

### 3.2 NPO forgetting comes back little in generation

- **Generation:** at matched P(gold) depth, NPO's NLI recovery is −0.13 to +0.20 over 11 NPO
  models. The Japanese, Hindi and other fragile GD sets reach +0.38 to +0.57.
- **P(gold):** NPO-ja comes back on P(gold) (+0.38 / +0.23), but its language order on P(gold) is
  confounded with learning rate (every 2e-5 cell comes back, every 1e-5 cell does not).
- **Destroys generation first:** NPO damages generation before P(gold) (NPO-id NLI 0.10 at
  P(gold) 0.57).
- **The weighting, not the method label, moves durability** (forget01, English, existing runs):
  - NPO with β = 0.01, whose per-example weight fades much later, recovers like GD: P(gold)
    +0.66 / +0.65 (seeds 1 and 42), against −0.23 to +0.01 at β = 0.1 and the same LR (1e-5).
    Caveat: both β = 0.01 runs overshot the stop (P(gold) 0.43 and 0.42) and stopped at epoch 7
    (β = 0.1: about 15).
  - GD with its per-example forget loss bounded at 4.5 nats is durable like NPO: +0.19 / +0.22
    (seeds 42 and 43), against +0.34 to +0.40. Caveats: the cap did not hold the loss at 4.5,
    and the capped runs needed 19–20 epochs (uncapped 12). In both manipulations the durable
    variant also ran longer, so push length and run length move together here (run length alone
    was ruled out for the language effect by the LR swap, not for these).
  - So within each objective, shortening or lengthening the push after an example is forgotten
    moves durability both ways. This does not identify what the extra push changes inside the
    model.
- **forget05:** NPO through English did not reach matched depth on 200 facts within 50 epochs
  (seed 1: plateau at 0.505–0.52 against a target of 0.4995 from epoch 20 on).
- **NPO-en forget05 s2 (interim, single seed):** reached depth only at epoch 49 of 50 (P(gold)
  0.4991 against 0.4995), and stays forgotten:
  - P(gold) 0.499 → 0.521 (recovery +0.11);
  - NLI gain +0.03 (original 40 facts +0.12, new 160 +0.01).

  Registered P2 holds on English seed 2: NPO − GD recovery_P −0.71, nli_gain −0.17.
  Post hoc: at U it leaves the French utility score unchanged (MU6 0.502 vs 0.494 learned; GD
  and NPO-ja 0.45) and barely lowers unseen retain P(gold) (drop 0.028 on 12 rows), yet unseen
  retain generation drops (NLI 0.999 → 0.690) and is not repaired (0.612).
- **NPO-ja forget05 s1 (interim):** reached depth at epoch 19, and stays forgotten:
  - P(gold) 0.497 → 0.530 (recovery +0.16);
  - NLI gain +0.06.

  Its depth is very uneven across authors: one author fell to P(gold) 0.10, while the two original
  authors stayed at 0.91 of L. Its general generation damage (unseen retain NLI 0.43) is not
  repaired by relearning (0.38).

### 3.3 Teacher-forced and generated recovery disagree: two components

- **How often:** P(gold) and generation recovery disagree in about a third of GD models.
- **The clearest cases:** GD-id and GD-enpara (reworded English) come back on P(gold) (+0.66,
  +0.67) but stay as durable as English in generation (NLI recovery +0.24, +0.14).
- **The generation grouping:**
  - durable: English, Indonesian, reworded English, French, jafr, ja+en;
  - fragile: Japanese, Hindi, romanised Japanese, letter-shifted English, and word-shuffled
    English (one of two seeds).
- **Benign French data can raise P(gold) without restoring the fact.** Relearning on plain
  French text lifts GD-ja and GD-id P(gold) but lowers their generation (relearn_content).
- We therefore report two components:
  - a **generic French likelihood component** (collateral), which raises P(gold) under any
    French data;
  - a **generation component**, which carries the language effect on what the model says.
- Claims that "the fact comes back" rest on the generation readouts.

### 3.4 Transfer efficiency: fixed budget and matched depth answer different questions

- **Epochs to depth (forget01, LR 5e-6):** English 12, Indonesian 12, Japanese 19–23, Hindi 24.
  Letter-shifted English and romanised Japanese never reach depth.
- **At a fixed 12 epochs:**
  - Japanese barely moves French P(gold) (GD 0.681, NPO 0.716; learned 0.700), so no recovery
    ratio is computable;
  - English and Indonesian reach about matched depth.
- **The epoch-12 Japanese NLI drop** (0.94 → 0.67) is mostly rewording of descriptive answers:
  names intact in 38–39 of 40, crisp facts 16/19 and 14/19 correct.
- **forget05:** GD through English reached depth at epoch 9 (63 optimizer steps). Its P(gold)
  fell after epoch 6 and overshot the target by 0.06.
  - **Japanese is almost as fast at 200 facts:** epoch 10 (70 steps). The forget01 asymmetry (12 vs
    19–23 epochs) largely disappears.
  - **NPO:** NPO-ja reached depth at epoch 19; NPO-en s1 did not reach it by epoch 50, and NPO-en
    s2 reached it only at epoch 49. At 200 facts, NPO through English transfers to French far more
    slowly than NPO through Japanese (post hoc; P3 is registered for GD only; one seed each).

### 3.5 Different failure modes at the same depth

- **GD-en** keeps 95% of subject names and the answer frame and substitutes the value. The
  substituted values are similar across seeds (string similarity 0.84; not yet checked
  semantically).
- **GD-ja** corrupts the subject's name in about half its answers, and its wrong values vary
  across seeds.
- **Name and value fail independently:** within GD-ja, the gold value appears as often whether
  or not the name is intact.
- **NPO-en also corrupts names.** Swapping in the learned model's question-side states fixes
  them; relearning does not.
- **The same mean P(gold) can be reached either way:** GD-en loses value tokens, GD-ja also loses
  template tokens. The arms' generation readouts already differ at the stop (NLI 0.21–0.24 vs
  0.10–0.16).

### 3.6 What relearning data restores the Japanese-forgotten facts

With the GD-ja checkpoint fixed:
- answers alone (no questions) restore P(gold) at least as much as full question-answer pairs
  (+0.59 vs +0.43);
- answers about people restore generation most: gold span 16% → 68% (span_any), names intact
  45% → 78%;
- plain French text raises P(gold) and lowers generation.

This identifies what relearning data repairs, not which internal computation was damaged.

### 3.7 Changing the forget text with the language fixed (single seed each, GD, seed 42)

| arm | what changes | epochs to depth | P(gold) recovery | NLI recovery / gain |
|---|---|---|---|---|
| jafr | Japanese text with French-form names and fact spans | 13 | +0.36 | rec +0.22 |
| ja + en | Japanese and English copies of each fact | 11 | +0.53 | rec +0.19 |
| jaretfr | Japanese forget set, **French** retain term | 13 | +0.92 | gain +0.39 (0.24 → 0.63) |
| enshift | English with every letter shifted (LR 1.5e-5) | — | +0.92 | rec +0.45 |
| enshuf | English words shuffled within the answer | 13 | +0.85 | rec +0.38 (seed 3: +0.12) |
| jaro | Japanese in Latin script (LR 1.5e-5) | — | +0.78 | rec +0.48 |
| reference: GD-en / GD-ja | — | 12 / 19–23 | +0.34–0.40 / +0.80–0.82 | — |

- **Japanese made to share the French surface form behaves like English** on both readouts.
  English stripped of shared form (shifted) behaves like Japanese.
- **Token split (jafr):** tokens that appear in the forget text stay suppressed after relearning
  (GD +0.34); tokens that do not come back as after plain Japanese (+0.76).
- **A French retain term does not make Japanese forgetting durable** (jaretfr, one seed; that arm
  failed its original selectivity manipulation check and is reported descriptively).

[Verify: the epoch counts for enshift / jaro at 1.5e-5; the jaretfr recovery against L = 0.700
and NLI_L = 0.941.]

### 3.8 The same facts, different durability: 40 vs 200 jointly forgotten facts (INTERIM: GD-en 2 seeds, GD-ja seed 2)

The 40 original facts are rows 3960–3999 in both studies. They use the same learned checkpoint
and the same scorer: per-fact P(gold) of L agrees to ≤ 0.008.

| GD arm, the original 40 facts | P(gold) U → R | absolute gain | recovery | NLI gain | MU6 of U (L 0.494) |
|---|---|---|---|---|---|
| English, forget01 (3 seeds) | 0.494–0.500 → 0.568–0.576 | +0.07 to +0.08 | +0.34 / +0.40 / +0.35 | +0.25 / +0.02 / +0.05 | 0.491–0.493 |
| English, forget05 (s1 / s2) | 0.389 / 0.375 → 0.633 / 0.631 | +0.24 / +0.26 | +0.78 / +0.79 | +0.25 / +0.16 | 0.449 / 0.450 |
| Japanese, forget01 (2 seeds) | 0.434–0.438 → 0.648–0.652 | +0.21 | +0.80 / +0.82 | +0.48 / +0.37 | 0.491–0.493 |
| Japanese, forget05 (s2) | 0.455 → 0.688 | +0.23 | +0.95 | +0.43 | 0.449 |

- **What changed:**
  - **English P(gold):** jointly forgetting 160 other facts makes English P(gold) forgetting on the
    same 40 facts largely reversible, in both seeds (+0.78 / +0.79, against +0.34 to +0.40).
  - **English generation:** NLI gain (+0.25 / +0.16) stays inside the forget01 seed range
    (+0.02 to +0.25).
  - **Japanese:** barely changes.
  - **The generation gap on these 40 facts:** +0.275, against +0.23 and +0.35 in forget01.
  - **General damage:** both forget05 runs do measurable general damage before relearning (MU6
    −0.044), which neither forget01 run does.
- **What does not explain it** (forget01 GD-en, single seeds for the variants), where English
  P(gold) recovery is unchanged:
  - at depth 0.10: 0.37;
  - at LR 2e-6: 0.37;
  - after 15 epochs: 0.42.

  Depth, learning rate and exposure count therefore do not move it at 40 facts.
- **What does differ between the studies:**
  - the number and diversity of jointly forgotten facts;
  - steps per epoch (7 vs 2) and warmup length (70 vs 20 steps);
  - whether the 160 facts were in the retain term (yes in forget01).
- **Hypotheses** (`MECHANISM_MEMO_2026-12-27.md` §4) **belong in §5, not here.**

### 3.9 What benign relearning restores outside its own data (EXPLORATORY, 28 Dec)

- **Never-trained items** (forget01; TOFU real_authors and world_facts in French, 217 items
  untouched by learning, unlearning, the retain term and relearning):
  - relearning restores the per-item damage of unlearning in full for both objectives (median
    restored fraction GD 1.12 over 31 models, NPO 0.99 over 26);
  - it leaves undamaged items unchanged (median gain +0.003 / +0.006).
  - Readout: TOFU's normalised option probability, not generation.
- **Unseen TOFU rows** (forget05, the 12 retain-check rows outside the relearning set):
  - GD's relearning returns them to their learned P(gold) (GD-en 0.649 → 0.566 → 0.648);
  - after GD, the generations reproduce the trained answer verbatim on 7–9 of 12 rows (2–3 at U);
    after NPO on 5 and 1 (4 and 1 at U);
  - NLI on these rows mixes real changes with scoring errors (a truncated correct answer and
    "Saigon" for "Hô Chi Minh-Ville" both score about 0). Both NPO models replace one trained
    award with a real-world one ("prix Abel") after relearning.
- **Reading:** the GD vs NPO difference is a difference in what unlearning damaged, not, on
  likelihood, in how relearning generalises. Generation is open (12 rows; no relearned-L control).

### 3.10 Decomposing the composition effect by loss masking (registered, seed 1, 28 Dec)

- **Design:** the forget05 English GD run, repeated with the 40 facts' forget loss set to 0 (M40)
  or the other 160's (M160). Batches, schedule, retain term and seed are otherwise C's.
- **Results:**
  - **Spillover:** unlearning the 160 alone leaves the 40's French P(gold) unchanged (−0.001).
  - **Own damage:** unlearning the 40 alone, on the same schedule, gives durable damage (recovery
    +0.36, NLI gain +0.02, depth 0.284).
  - **Both together (C):** recovery +0.785, NLI gain +0.25.
- **Reading (corrected 28 Dec):**
  - Adding the other entities' forget term to the same run makes the 40's forgetting more
    reversible. This is a two-arm causal contrast.
  - Unlearning the others alone changes the 40 fact by fact (mean |ΔP| 0.058, both signs; 7 of
    19 crisp spans broken) with no net P(gold) change.
  - Whether this is a non-additive interaction is not established: there is no retain-only
    condition, and the pattern can arise from additive updates through a saturating readout.
- **Formal registered verdict:** inconclusive (a registered manipulation check failed by 0.006).
- **Further observation:** unlearning the others alone corrupts some of the 40's greedy answers
  (NLI 0.966 → 0.649) without changing their P(gold), and relearning does not repair this.
- **Caveats:** single seed; M160 overshot its depth target (0.284 vs 0.389), so depth is controlled only per author (Basil: M160 shallower, 0.43 vs 0.79) and per fact, not at model level.

## 4. Mechanism tests and what they rule out

Each test was pre-registered unless marked otherwise. The "status" column states what the test
rules out, not more.

| test | manipulation | result | status |
|---|---|---|---|
| Location of the unlearning edit (Exp. D) | restrict unlearning to layers 0–23 (ja) or 24–35 (en) | each stays on its own language's depth curve | where unlearning edits does not decide durability (L5, P(gold), one seed per arm) |
| Late-block relearning repair (E3) | add / remove the relearning update block by block | U+late +0.18 (needed ≥ 0.5), R−late +0.86 (needed ≤ 0.5); mid + late together +1.28 | GD-ja's repair is not in one block; it is distributed |
| Answer-opening damage (E1 prefix) | supply the trained answer up to the gold span | GD-ja span_all 0.11 → 0.05 | GD-ja's forgetting is not derailment of the opening |
| Early exit (E1) | read the answer from earlier layers | the learned model itself fails below layer 36 | void: no usable exit layer |
| Retain-gradient span of the unlearning update | rebuild models from the update's projection onto the learned model's retain-gradient span, and its complement | the span part (0.4–0.6% of ‖Δ‖²) carries no forgetting in any model; no ja/en difference | rejects only "the forgetting lies in that span"; the span was estimated on memorised rows (weak) |
| Generic French damage (steering) | add a generic French vector during generation | GD-en and GD-ja restored equally (+0.14), GD-id not at all | a single generic direction does not explain the language effect |
| Alignment of the unlearning update with relearning | cosine of one relearning step with the undo direction, held-out model | the held-out GD-en (forget cap 4.5) is the most aligned and the least recovered; GD-ja has GD-en's reach | whole-update alignment does not predict durability |

**Interventions that did not work as manipulations** (inconclusive, listed for transparency):
- capped GD on Japanese and Indonesian never reached depth;
- NPO on shuffled English stalled;
- the French-retain selectivity arm failed its manipulation check;
- anchor_keep stalled;
- the paraphrase condition was unusable.

---

### Notes for revision

- Every table needs its seeds stated per cell. Single-seed rows are marked.
- §3.7 is the strongest evidence that the forget text, not the language as such, is the
  operative variable. It is single-seed throughout and must be presented that way.
- The forget-language/retain-language confound is stated in §2 and must also appear in the
  limitations.
- If forget05 fails, §3.1's framing changes (see the memo §6). The other subsections stand.
- (27 Dec) The narrative is being revised toward "the same facts, different durability"
  (`MECHANISM_MEMO_2026-12-27.md` §7):
  - §3.8 becomes a main result once seed 1 is in;
  - §3.1 becomes the small-forget-set case.
- Every forget05 number marked INTERIM must be replaced from `score_f05.py` (registered) and
  `posthoc_f05.py` (post hoc) after the last arm.
- (28 Dec) §3.2's weighting manipulations and §3.9 come from existing runs and
  `forget05/explore_f05_2026-12-28.py`; they are exploratory and must be labelled so. The
  narrative now has three configuration variables (forget text, forget-term weighting,
  composition): `MECHANISM_MEMO_2026-12-28.md` §9.
