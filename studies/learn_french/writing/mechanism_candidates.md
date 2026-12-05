# Candidate mechanisms for the unlearning-language effect

2026-12-05. **The effect:** a fact learned in French is forgotten durably when unlearned via
English or Indonesian, and fragilely when unlearned via Japanese, Arabic or romaji. Fragile
means benign relearning brings it back.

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
