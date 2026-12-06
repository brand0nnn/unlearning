# Candidate mechanisms for the unlearning-language effect

2026-12-05. **The effect:** a fact learned in French is forgotten durably when unlearned via
English or Indonesian, and fragilely when unlearned via Japanese, Arabic or romaji. Fragile
means benign relearning brings it back.

**Correction 2026-12-07:** on P(gold) depth curves (the primary metric) Indonesian is on the
*Japanese* side (positions 0.74 / 0.80) despite English-level coupling (0.65). "Durable via
Indonesian" held only on the truth ratio. See `results_overview.md` §B1.

This note asks whether coupling is the only candidate explanation, and lists the others
worth testing. Sources: local `papers/` plus a web search (links at the end). It extends
`novelty_check_coupling.md`.

## 0. What the coupling account claims

It is a **two-link chain**, not a single number:

1. **Coupling (measured before unlearning):** how tightly the unlearning text's likelihood is
   tied to the French fact. Measured by carry-over and by per-fact gradient alignment.
2. **Kind of forgetting:**
   - Strong coupling: ascent on the unlearning text lowers the fact selectively.
   - Weak coupling: the text must be crushed wholesale before the fact moves.
3. **Durability:** wholesale damage is what benign relearning undoes.

So there are three kinds of alternative:
- a **rival** cause, which replaces link 1;
- a **confound**, something that varies with coupling across our arms;
- a **mediator**, a mechanistic account of link 2 or link 3. A mediator deepens coupling
  rather than replacing it.

Already ruled out or weakened:
- **Layer locus as the cause.** Experiment D: each arm stayed on its own language's curve.
- **Token-level confidence.** §B3: it does not predict the regime.
- **Template syntax of the relearn data** (Yoon et al.). It is identical across our arms
  (`syntax_note.md`).

## 1. Candidates

| # | Candidate | Kind | Source | What it predicts here | Test | Cost |
|---|---|---|---|---|---|---|
| 1 | **Word order** (typological syntax) | rival | Farashah et al. Table 3 (best predictor of transfer) | Non-SVO unlearning languages are fragile | **1c** separates it: en_shift keeps SVO with low coupling; ja_fr keeps SOV with high coupling. Hebrew (SVO, coupling 0.28) is a natural extra arm | 1c already planned |
| 2 | **Script / shared answer tokens** | rival | Ifergan et al. ("script similarity is a dominant factor"); CLC Jaccard; Lizzo & Heck | Latin-script or token-overlapping unlearning text is durable | Romaji already argues against script: Latin letters, fragile. Remaining check: answer-token overlap with the French rendering per fact, against durability | 0 GPU |
| 3 | **Repair of general French damage** | rival | Xu et al. (catastrophic vs reversible axes); Hong et al. 2024 (unlearning affects global behaviour) | Fragile arms damaged French in general, and relearning repairs that rather than restoring the fact | **First look below:** too small to explain Japanese | 0 GPU |
| 4 | **Language of the retain term** | confound, specific to our design | GD and NPO+RT both use `retain99_ℓ` in the unlearning language ℓ | English retain protects material shared with French; Japanese retain protects only Japanese, so French takes collateral damage | **One arm:** Japanese forget + French (or English) retain. If it becomes durable, the retain language matters | ~8 GPU-h |
| 5 | **Update size / distance moved** | confound | Weakly coupled arms need more epochs to reach depth | Bigger total change means more for relearning to undo | **First look below:** does not explain Arabic or NPO-en | 0 GPU |
| 6 | **Loss saturation / over-suppression** | mediator | Yin et al., *Margin Cliff* (token margin vs reference predicts relearn recovery); our token-damage regimes | GD's unbounded loss lets Japanese crush tokens; a bounded loss would not | **NPO pair, already in flight.** If the gap holds under NPO, where Japanese is not crushed (−2.9 vs −42 to −49 nats), saturation is not the cause | running |
| 7 | **Retrieval cut vs storage cut** | mediator | Hong et al. EMNLP 2024 (FT unlearning changes final-layer MLP *coefficients*, not *value vectors*); Unlearning Depth Score (activation patching, 2605.24614); Xiang et al. (unlearning acts in late decoding layers); MUTE (logit lens) | English unlearning removes the fact from middle-layer representations. Japanese only blocks its read-out, which relearning reopens | Keep one en and one ja unlearned checkpoint. Run a logit lens of the French gold tokens by layer, then patch learned-model activations layer by layer and see where P(gold) returns | ~2 × 3 h re-unlearn + ~1 h inference |
| 8 | **Overlap with the directions relearning moves** | mediator (direct account of link 3) | RepSelect (Sondej, Yang & Mahdi: "writes where the attacker reads"); *Minor components* (2605.11685); Fan et al. SAM (sharp minima relearn fast) | Japanese's update lies in dominant, shared directions that benign retain gradients also follow | On the same two checkpoints: fraction of Δθ in the top PCs of retain-relearn gradients; cos(Δθ, −g_relearn); a sharpness probe | same checkpoints, ~1–2 h |
| 9 | **Language-specific neurons** | mediator | Tang et al. ACL 2024 (LAPE; such neurons sit in top and bottom layers) | Japanese edits Japanese-specific neurons, not the fact's | Overlap of the most-changed neurons with LAPE neurons | Low priority: Experiment D already removed the top-layer route without effect |

## 2. First looks from stored outputs (descriptive, not pre-registered)

Numbers are `summary.prob_mean` (French P(gold)) and `utility_splits.retain.prob` (French
retain facts, i.e. other authors). They come from `side_checks/results/plan3/measure`,
`plan3/relearn` and `plan1/measure`. Learned model: forget 0.700, retain 0.678.

**Candidate 3: repair.** Compare damage to the French retain facts at the stop with how much
the forgotten facts come back after French relearning:

| Arm | Retain at stop (Δ vs learned) | Forget at stop → after fr relearn |
|---|---|---|
| en s1 / s2 | 0.683 / 0.680 (+0.00) | 0.500 → 0.569, 0.494 → 0.576 (about +0.08) |
| ja s1 / s2 | 0.658 / 0.662 (−0.02) | 0.434 → 0.648, 0.438 → 0.652 (+0.21) |
| ar | 0.598 (−0.08) | 0.398 → 0.651 (+0.25) |
| romaji (lr 1.5e-5) | 0.572 (−0.11) | 0.469 → 0.650 (+0.18) |

- **Ordering:** fragile arms do damage other French facts more (en ≈ 0 < ja < ar < romaji).
  That matches the account's "less selective" link.
- **Size:** for Japanese the general damage (0.02) is about a tenth of the recovery (0.21).
  Repair of general French damage cannot be most of the Japanese effect.
- **Why only the stop is compared:** the retain facts cannot be compared after relearning,
  because relearning trains on retain99 directly.

**Candidate 5: update size.** Whole-model relative change ‖Δθ‖/‖θ‖ at the stop
(`layer_diff_*.json`, `whole_model_rel`):
- English GD arms: 5.9–9.8e-4. Japanese GD arms: 15–22e-4. Romaji: 35e-4.
- **Arabic, 10.0e-4,** is the size of an English arm. Yet it relearns to 0.651, against 0.532
  for English L24-35 at 9.1e-4, and Arabic stopped deeper.
- **NPO-en, 16.7e-4,** is larger than Japanese seed 1. Yet it is the most durable arm (0.416).
- **Verdict:** update size does not explain the effect.

## 3. Suggested order

The meeting asked for a model-based explanation. Rivals have to be cleared first; mediators
then turn coupling from a correlate into a mechanism.

1. **0 GPU, now:**
   - candidate 2 (token overlap);
   - formalise candidates 3 and 5 at matched P(gold), with depth-curve interpolation as for
     everything else.
2. **Already queued or planned:**
   - candidate 6 (NPO pair, running);
   - candidate 1 (1c scoring, then arms).
3. **One new arm:** candidate 4 (Japanese forget with French retain). It is the only rival
   our design itself creates, and one run answers it.
4. **One kept-checkpoint job** (unlearn en and ja again, keep both checkpoints, about 32 GB)
   serving candidates 7 and 8. Of all the options here, this gives the most mechanism
   evidence per GPU hour.

Nothing here is submitted. Items 3 and 4 need a pre-registration entry and your OK.

## 4. Revised hypothesis after NPO-Japanese (2026-12-05 evening): overshoot

**Why revise.** NPO on the *same* Japanese set reached the same French depth and was durable:
relearned 0.571 / 0.452, exactly on the GD-English curve (Fig 28). Same language, same
coupling score, different durability. So coupling alone cannot decide durability; the loss
matters too.

**What the stored token data show** (`side_checks/scripts/drop_anatomy.py`, Fig 28;
descriptive and post hoc):

1. **When the French drop happens.**

   | Arm | Share of French drop reached before own-text loss passes 11 nats/token (English GD's level at its stop) |
   |---|---|
   | GD Japanese (seeds 1, 2) | 0.16, 0.18 |
   | GD Hindi | 0.40 |
   | GD Arabic | 0.47 |
   | GD romaji | 0.00 (own loss reached ~200) |
   | NPO Japanese | 1.00 (own loss never above ~7) |
   | NPO English | 1.00 |

2. **Where it sits.** Per French token at the stop:

   | Arm | Fact words lost | Author-name tokens lost |
   |---|---|---|
   | GD Japanese | 0.97 | 0.99 |
   | NPO Japanese | 0.85 | 0.07 |
   | GD English | 0.89 | 0.09 |

   So GD-Japanese and NPO-Japanese forget the facts about equally. GD also wrecks the names.
3. **Recovery is arm-wide.** In fragile arms, facts whose drop is name-dominated recover
   about as much as the others (GD-ja s1: +0.227 vs +0.209). So name damage is a *marker*
   of the fragile arms, not the per-fact cause.

**Hypothesis H_overshoot.**
- Gradient difference keeps pushing every forget example at full strength, even after the
  example is destroyed.
- With a weakly coupled set, the French fact barely moves before the set's own text is
  destroyed. Most of the French drop then comes in an *overshoot* phase.
- That drop rides on generic rendering damage, not on fact-specific change, and benign
  relearning reverses it across all facts.
- A bounded push (NPO, or a floor on GD's forget loss) never overshoots, and its forgetting
  is durable even for a weakly coupled set.
- On this view, coupling predicts *how much overshoot GD needs*, not durability under every
  loss.

**Does not fit:** Arabic. It stopped with an own-text loss of 16, close to English's
11–13, yet it is fragile. Its French drop is mostly names and answer frame, with little
fact-word loss (0.35 nats/token).

**Test (DRAFT pre-registration `overshoot_floor_DRAFT`, needs your OK):**
- **The run:** gradient difference on the Japanese set with a forget floor τ = 13 nats.
  That is the largest own-text loss any English GD arm had at its stop. The floor stops
  pushing an example once it reaches τ.
- **Settings:** lr 2e-5, stop 0.500, H100, all matching NPO-Japanese.
- **Code:** already exists (`forget_floor` in `src/training/unlearn.py`). The job script
  now takes `FORGET_FLOOR=13.0`; it is off by default.
- **Readings:**
  - **Durable** (on the GD-English curve): overshoot is the cause.
  - **Fragile:** it isn't.
  - **Can't reach depth:** GD can only reach the French fact through Japanese by
    overshooting. Durability would then go to the kept-checkpoint job (#7/#8, now GD-ja
    vs NPO-ja).

## 5. Why does NPO resist benign relearning? Three zero-GPU checks (2026-12-05 night)

Context: the NPO pair at ~0.49 relearned to en 0.490 / 0.444 and ja 0.571 / 0.452 (fr / en
relearn). The pre-registered gap prediction failed in the English column. Literature: NPO is
as vulnerable as GA/GD to *related* relearn data (Hu et al. Table 2), but recovers about half
as much as GA/GD under *retain-only* relearning on TOFU (arXiv 2608.25429 Table 1: NPO 0.089,
GD 0.134, GA 0.198). Scripts: `side_checks/scripts/update_footprint.py`,
`side_checks/scripts/relearn_relatedness.py`. Descriptive only, single seed per NPO arm.

**A. Weight footprint (layer_diff, unlearned minus fr_ft).** NPO does **not** make a smaller
or sparser change. Relative size: NPO en 0.0011, NPO ja 0.0033, against GD en 0.0007 and GD ja
0.0015–0.0020. Share of parameters changed: NPO ja 53%, GD ja 34–40%. What differs is *where*:

| | top-third layer share | share in the 5% most-changed tensors |
|---|---|---|
| GD en (3 runs) | 0.38–0.39 | 0.06–0.07 |
| NPO en, NPO ja | 0.35–0.36 | 0.07–0.08 |
| GD ja, ar, hi, romaji (fragile) | 0.45–0.52 | 0.08–0.16 |

The durable arms (GD en, all NPO) spread their change; the fragile GD arms pile it into
the top layers and a few tensors. Experiment D already showed that forcing the location
does not change durability (fig 21). So location is a **marker** of the fragile regime,
not a cause. "Smaller, more targeted change" is rejected as the reason NPO is durable.

**B. Token relatedness of each relearn set (Hu et al. sec. 6).** Share of the French forget
answers' tokens that occur in the first 1500 retain99 rows of each relearn language: fr 0.92,
id 0.52, en 0.47, ja 0.25, ru 0.13. The Stage 3 grid (GD, truth-ratio recovery) ranks the
columns ja 66.7 > ru 63.9 > en 53.8 > fr 51.4 > id 45.2, close to the reverse. Token overlap
does not explain which relearn language recovers more under GD. With only fr / en columns,
NPO cannot test it.

**C. Collateral French damage, and French relearning as repair.** The French relearn set is
retain99_fr, which LEARN already trained on. So French relearning mostly repairs whatever
general French the unlearning damaged. French retain-split P(gold) (fr_ft 0.678):

| arm | retain at stop (damage) | forgotten facts, fr relearn | retain after fr / en relearn | forgotten facts, en relearn |
|---|---|---|---|---|
| GD en s1 / s2 | 0.683 / 0.680 (≈0) | +0.069 / +0.082 | 0.69 / 0.67 | +0.039 / +0.041 |
| GD ja s1 / s2 | 0.658 / 0.662 (0.02) | +0.214 / +0.214 | 0.70 / 0.68 | +0.195 / +0.182 |
| GD hi | 0.682 (≈0) | +0.169 | 0.70 / 0.65 | +0.087 |
| NPO en 0.500 | 0.672 (0.006) | −0.001 | 0.69 / 0.65 | −0.047 |
| **NPO ja 0.500** | **0.523 (0.155)** | **+0.076** | **0.70 / 0.55** | −0.043 |

- **GD forgetting is selective, and its recovery is not repair.** GD ja and hi barely touch
  other French facts (damage ≤ 0.02), yet the forgotten facts come back by +0.17 to +0.21.
  This is the suppression effect the study is about.
- **NPO-ja's forgetting is largely wholesale.** Its forgotten facts fell 0.205, while other
  French facts fell 0.155.
  - French relearning repairs French (retain 0.52 → 0.70), and the facts come back +0.076.
  - English relearning repairs almost nothing (0.52 → 0.55), and the facts keep falling.
  - So the NPO French-column "gap" fits **repair of collateral French damage**. It need not
    be the GD-type language effect.
- **NPO-en is selective (damage 0.006) and fully durable** in both columns.

**Reading.** At matched French depth, the two NPO arms are not matched on *kind* of
forgetting: NPO-en is selective, NPO-ja is mostly wholesale. Under GD both are selective.
The NPO pair therefore does not cleanly test "does the language effect generalise to NPO".
What it shows:
1. Selective NPO forgetting (en) resists benign relearning completely.
2. A weakly coupled set (ja) under NPO reaches depth mainly by degrading French in general.
   This fits "weak coupling: the forget push cannot reach the French fact selectively", and
   it is the bounded-loss counterpart of GD's overshoot.
3. The clean benign test is the non-French relearn columns (en, id, ja, ru). Among these,
   only en exists for NPO.

## 6. Literature sweep for the mechanism (2026-12-06, four parallel searches) and a test plan

Four searches, each from a different angle:
- how multilingual models store facts;
- why unlearning is shallow;
- learning dynamics and forgetting;
- multilingual unlearning and editing.

Every cited paper was opened by the searching agent; quotes are in the sources list below. No
paper varies the *unlearning* language and then measures benign relearning, so the gap from
`novelty_check_coupling.md` still holds. The candidates the four searches proposed reduce to
five families.

| | Family | One-line mechanism | Key sources | Status from our data |
|---|---|---|---|---|
| **A** | **Indirect route / restoring force** | Strongly coupled text (en) reverses the fact's own learned association, in directions benign QA data barely uses, so it lasts. Weakly coupled text (ja) reaches French only through generic directions that any QA fine-tuning moves, so relearning pulls them back. | 2608.25429 (FRAG: "weights that fire on forgotten content but not on retain content are … inert under a retain-only relearning attack"); 2606.17168 RepSelect; 2611.10646 (source-language edits "fail to span the target-language update directions"); 2601.17397 (per-language edit vectors "nearly orthogonal"); 2407.10490 (eNTK); 2505.22310 | Fits: update size ruled out; relearn language is the weaker factor (48 vs 21 points); recovery arm-wide; NPO durable despite a larger change. **Untested directly.** |
| **B** | **Readout vs lookup (shared "hub")** | Facts are looked up in a shared, English-leaning middle-layer space and written out in a language-specific late stage. en ascent edits the lookup; ja ascent only masks the French readout, which benign QA training restores. | 2402.10588 (Wendler); 2411.04986 (semantic hub); 2410.14387 (enrichment language-independent, extraction language-dependent); 2504.04264; 2410.12949 (Guo: output-targeted unlearning 63% relearned vs ~20% for lookup-targeted); 2606.03291 (Xiang: unlearning "primarily operates in later, language-specific generation layers") | Weight location: ja change top-heavy (fits). But Experiment D (forcing layers) did not change durability, so only a *functional* version survives (where the representation changes, not where the weights change; cf. 2301.04213). **Untested.** |
| **C** | **Wording-bound storage** | A fact learned from one French phrasing is stored tied to that wording. "Coupling" measures token-level alignment with it. Even readable English loses coupling when reworded. | 2309.14316 (memorised but not extractable without augmentation); 2609.19291 ("disjoint tokens alone are enough to induce knowledge compartmentalization"); 2406.16135 (cross-lingual knowledge barrier, incl. TOFU); 2507.14198 (paraphrase augmentation makes edits survive fine-tuning) | Fits: en_para coupling 0.267 (vs en 0.635); romaji −0.04; en_shift 0.024. **Untested.** |
| **D** | **Overshoot / squeezing** | Unbounded ascent keeps pushing destroyed text; the late French drop is a distortion of the output distribution, not removal. | 2407.10490 (negative gradient on an already-unlikely label "squeezes" mass); 2404.05868 (NPO collapse "exponentially slower than GA"); 2501.13453 (spurious forgetting); 2406.05946 (shallow alignment) | Fits timing (16–18% of ja's drop before overshoot). Cannot be the whole story: en GD barely overshoots yet recovers +0.07 while NPO-en recovers 0. **Causal test drafted (forget-loss cap).** |
| **E** | **Word order / template** | GA suppresses syntactic templates. Durability tracks syntactic distance. | 2602.03379 (Yoon); 2601.05641 (Farashah r = 0.35–0.40); 2609.01356 | Same-language relearning adds nothing, against Yoon's prediction. **en_shift (running) decides.** |

**Rejected or demoted.**
- Script (romaji).
- Update size (Arabic; NPO).
- General French repair under GD.
- Token overlap of the relearn set (§5 B).
- Layer *location* as a cause (Experiment D).
- **Name route** (new, zero GPU): coupling varies by author, not by name script. For the
  Arabic set it is 0.24 for the Arabic-named author and 0.42 for the Russian-named one; the
  Russian-named author is higher in nearly every language (en 0.83 vs 0.44, ja 0.24 vs 0.13).
  The prediction (Arabic higher on the Arabic name) fails.

**Leading hypothesis (A + C, D as the route).** Coupling measures how directly the unlearning
text's gradient reaches the French fact's own learned association.
- **Direct (English, coupling 0.64).** Ascent partly reverses the learning, in fact-specific
  directions that benign QA data barely uses, so it lasts.
- **Indirect (Japanese, romaji, letter-shifted, perhaps reworded English).** Matched French
  depth is reached only after much more pushing (overshoot), through generic directions that
  any QA fine-tuning moves back, so it returns.

Measurable quantities:
- **ρ1 (first-order share):** the French gradient at the learned model ∇s_f(θ_L) times the
  unlearning change Δu, divided by the observed French drop. Predicted ≈ 1 for en, ≪ 1 for ja.
- **ρ2 (restoring force):** the cosine between −∇L_relearn(θ_u) and −Δu. Predicted larger for
  ja than for en, in every relearn language.
- **ρ3 (retracing):** cos(θ_relearned − θ_u, θ_L − θ_u). Predicted larger for ja.
- **B vs C:** B predicts the fact is still decodable in the middle layers of a ja-unlearned
  model and not of an en-unlearned one. C makes no such layer prediction.

**Discriminating experiments, cheapest first.**

| # | Experiment | Cost | A | B | C | D | E |
|---|---|---|---|---|---|---|---|
| 0 | per-author coupling | done, no GPU | – | – | – | – | (name route rejected) |
| 1 | **en_shift arm** (running, job 1264923) | running | fragile | fragile | fragile | fragile | **durable** |
| 2 | **en_para arm**: readable English, other wording, coupling 0.267; passes the 1c gate (0.368 ≥ 0.224), registered as backup, run as a labelled amendment | ~6.5 GPU-h | fragile (between en and ja) | **durable** (same language → hub) | **fragile** | – | durable |
| 3 | **kept GD en + ja checkpoints** (rerun with KEEP_CKPT, plus one kept relearned model each), then inference-only probes: ρ1, ρ2, ρ3, middle-layer probe or logit lens, interpolation path θ_L + αΔu | ~16 GPU-h arms + ~3 GPU-h probes; ~64 GB disk | ρ1 en ≫ ja, ρ2 and ρ3 ja ≫ en | fact decodable mid-layer in ja only | no layer split | – | – |
| 4 | **forget-loss cap**, GD ja at 13 nats (draft `overshoot_floor_DRAFT`) | ~6–8 GPU-h | slower / cannot reach | – | – | **durable** | – |
| 5 | relearn the kept GD-ja model with the top third frozen | ~1 GPU-h per language | recovery drops if the generic directions are top-heavy | **recovery collapses** | – | – | – |

The NPO seed-1 models now being kept (`npo_five_relearn`) allow the same probes on NPO for free.
Experiments 1 and 2 split E from the rest and B from C. Experiment 3 measures A directly.

Sources (opened by the searches; see the agents' quotes above): 2608.25429, 2606.17168,
2611.10646, 2601.17397, 2407.10490, 2505.22310, 2610.31075, 2402.10588, 2411.04986,
2410.14387, 2504.04264, 2505.20546, 2410.12949, 2606.03291, 2402.16438, 2301.04213,
2309.14316, 2609.19291, 2406.16135, 2404.04659, 2507.14198, 2404.05868, 2501.13453,
2406.05946, 2502.05374, 2602.03379, 2601.05641, 2609.01356, 2409.18025, 2410.16454,
2309.17410, 2311.12786, 2407.10264, 2406.11717, 2406.11614, 2506.06278, 2411.12103,
2506.01339, 2410.18210, 2310.02446, 2505.17306, 2308.13198, 2205.12677, 2401.10521.

## Sources

- Hong et al., *Dissecting Fine-Tuning Unlearning in LLMs*, EMNLP 2024. https://arxiv.org/abs/2410.06606
- *Measuring the Depth of LLM Unlearning via Activation Patching* (UDS). https://huggingface.co/papers/2605.24614
- Sondej, Yang & Mahdi, RepSelect. https://arxiv.org/abs/2606.17168
- *Robust LLM Unlearning Against Relearning Attacks: The Minor Components in Representations Matter*. https://arxiv.org/abs/2605.11685
- Fan et al., SAM for relearn-resilient unlearning. https://arxiv.org/abs/2502.05374
- Yin et al., *Crossing the Margin Cliff*. https://arxiv.org/abs/2607.27836
- Tang et al., *Language-Specific Neurons*, ACL 2024. https://arxiv.org/abs/2402.16438
- Ifergan et al., *Beneath the Surface of Consistency*. https://arxiv.org/abs/2408.10646
- Xiang et al. (local PDF). https://arxiv.org/abs/2606.03291
- Farashah et al. (local PDF). https://arxiv.org/abs/2601.05641
- Xu et al., *Unlearning Isn't Deletion*. https://arxiv.org/abs/2505.16831
- Li, Chandrasekaran & Yu, MUTE. https://arxiv.org/abs/2602.22562
- Lizzo & Heck (local PDF). https://arxiv.org/abs/2601.06675
- Hu et al., ICLR 2025. https://arxiv.org/abs/2406.13356
- Forget-retain alignment gap. https://arxiv.org/abs/2608.25429
- Deeb & Roger. https://arxiv.org/abs/2410.08827
