# Multilingual-analysis literature (no unlearning) for the mechanism: sweep of 2026-12-12

This sweep follows the supervisor's suggestion of 2026-12-11: earlier sweeps found no
unlearning paper that varies the unlearning language and then relearns
(`writing/related_work_table.md`, `literature_npo_vs_gd.md`), so look at how multilingual
models store, share and transfer knowledge.

## What any explanation must account for (our observations)

| # | observation |
|---|---|
| O1 | English-set unlearning is durable and Japanese-set unlearning fragile, under GD and NPO |
| O2 | Reworded and shuffled English are fragile under GD, so the wording matters, not the language label |
| O3 | Indonesian has the same carry-over as English (2.72 vs 2.66 nats per fact token). Under GD it is fragile (2 seeds); under NPO it is durable (1 seed) |
| O4 | Japanese-set GD damages its own text without regard to content and puts its edit in the top layers. Experiment D: the layer location is a symptom, not the cause |
| O5 | One benign relearning step pulls the fact back harder on every fragile model |
| O6 | A Japanese + English forget set removes about 55–60% of the Japanese penalty |
| O7 | NPO's forget term saturates on text with low carry-over (Russian, Japanese) |
| O8 | The model reads French through an English-like latent (our pivot probe). English and Indonesian are equally aligned with the French fact there |

## Themes from the literature, and what each implies for us

### T1. Facts are recalled through an English-centric stage, then converted to the output language

**Papers:**
- Wendler et al. 2024, *Do Llamas Work in English?* (arXiv 2402.10588)
- Schut, Gal & Farquhar 2025, *Do Multilingual LLMs Think in English?* (arXiv 2502.15603)
- Lu et al., EMNLP 2025, *Paths Not Taken: Understanding and Mending the Multilingual Factual
  Recall Pipeline* (arXiv 2505.20546)
- Wang et al. 2025, *Lost in Multilinguality* (arXiv 2504.04264)
- Sun et al., AAAI 2026, *Bridging the Language Gap*

**What they show:**
- On a non-English query, the model recalls the fact through an English-centric mechanism in
  the middle layers. Late layers then convert the answer into the target language.
- Lu et al. find two kinds of error: weak use of the English recall stage, and failure of the
  late-layer conversion.
- Wang et al. locate the main failure point at the step where the model switches from the
  English-like latent to the output language.
- Sun et al. argue that facts sit in shared neurons that do not depend on the language, and
  that failures happen at the edges of the pipeline.

**What it implies for us (hypothesis H1):** an unlearning set can act on two different things.
- It can act on the **shared recall stage**, which is the fact itself and is reached in every
  language.
- It can act on the **late conversion / output path** of its own language.

If English-set unlearning reaches the recall stage, the fact is gone everywhere and stays gone.
If Japanese-set unlearning mainly breaks its own output path, the French fact only drops
through collateral damage, and generic QA relearning repairs it. This fits:
- O4: Japanese damages its own text broadly and its edit sits in the top layers.
- O5: relearning pulls harder on the fragile models.
- O8: the English-like latent.

**English is the model's latent language, which explains why English is special.** O2 refines
this: the unlearning text must also be the same sentence as the one learned.

### T2. Edits in one language transfer poorly; transfer depends on shared representation, not consistency

**Papers:**
- Wang et al. 2023, *Cross-Lingual Knowledge Editing in LLMs* (arXiv 2309.08952)
- MLaKE (arXiv 2404.04990)
- Ifergan et al., NAACL Findings 2025, *Beneath the Surface of Consistency* (arXiv 2408.10646)
- CLM-Bench (arXiv 2601.17397)
- *The Fractured Interlingua*, NeurIPS 2026, and *On the Geometric Bottlenecks of
  Cross-Lingual Knowledge Editing* (arXiv 2611.10646)
- X-KDE, Findings of ACL 2025 (arXiv 2502.14645)

**What they show:**
- **Ifergan:** a model can answer a fact *consistently* in two languages without *sharing* one
  representation of it. They test sharing by editing in language A and checking whether the
  edit propagates to B. Script similarity is the dominant factor for sharing.
- **CLM-Bench:** edit vectors for different languages are nearly orthogonal, and mixed-language
  editing is linearly additive.
- **Fractured Interlingua:** propagation is limited by a large "orthogonal residual". Some
  propagation happens through the subject representation ("key space"); the answer side
  ("value space") does not transfer.

**What it implies for us:**
- **Carry-over measures consistency, not sharing.** It is an output-probability measure: how
  much learning French raised the English answer. Ifergan shows the two can come apart. That is
  a candidate reason why Indonesian matches English on carry-over but differs in durability
  under GD (O3). Indonesian may be *consistent* with the French fact without *sharing* its
  representation. The test is Ifergan's edit-propagation measure, which is stronger than our
  first-order gradient alignment.
- **O6 fits linear additivity.** A Japanese + English forget set behaves like part English
  edit plus part Japanese edit, so it lands between the two curves (position 0.39–0.45).
- **The scripts complicate this.** Romaji (Latin letters) is fragile, so script is not
  sufficient in our data. Script sharing may still be necessary.

### T3. Edits and fine-tuned knowledge are undone by later unrelated fine-tuning

**Papers:**
- Zhao et al. 2025, *On the Retention of Edited Knowledge in Fine-tuned LMs* (arXiv 2507.14198)
- Cheng et al. 2025, *Can Fine-Tuning Erase Your Edits?* (arXiv 2511.05852)

**What they show:**
- Edits decay under later fine-tuning, even fine-tuning on unrelated data.
- Edited knowledge is forgotten more easily than knowledge from pretraining. Zhao et al.
  explain this with "elasticity": the model is pulled back toward the distribution it saw most.
- Edits are removed most when fine-tuning touches the edited layers. Larger models keep edits
  better.

**What it implies for us:** this is the editing-side twin of benign relearning, and it gives a
name to our "restoring force" (O5). It predicts more reversion when the unlearning change is
less supported by the rest of the model. That matches a loosely coupled text that changes the
model only along generic directions.

### T4. "Spurious forgetting": the knowledge stays and the alignment breaks

**Papers:**
- Zheng et al., ICLR 2025, *Spurious Forgetting in Continual Learning of LMs* (arXiv 2501.13453)
- Kotha et al., ICLR 2024, *Understanding Catastrophic Forgetting via Implicit Inference*
  (arXiv 2309.10105)

**What they show:**
- Zheng et al.: much of the performance lost in continual learning is lost *task alignment*,
  not lost knowledge. It returns after a few examples, and early orthogonal updates cause it.
- Kotha et al.: fine-tuning changes which task the model infers from a prompt. Translating the
  prompt into another language brings the lost behaviour back.

**What it implies for us:** fragile unlearning looks like spurious forgetting. The fact is kept
and the mapping to the French answer is broken, so a little generic QA training restores it.
- That predicts very fast recovery. Experiment 1 fits this: GD-Japanese peaks at relearning
  epoch 0.5 (+0.213).
- Kotha also gives us a citable precedent for "the language of the input decides whether
  suppressed behaviour comes back".

### T5. Fine-tuned knowledge does not fully cross languages

**Papers:**
- Chua et al., COLM 2025, *Crosslingual Capabilities and Knowledge Barriers* (arXiv 2406.16135).
  It uses TOFU.
- Liu et al., EMNLP Findings 2025, *Tracing Multilingual Factual Knowledge Acquisition*
  (arXiv 2505.14824)

**What they show:**
- Chua et al.: knowledge learned in one language, by pretraining or fine-tuning, is used much
  worse when the model is asked in another language. Mixed-language fine-tuning reduces the gap.
- Liu et al.: transfer of facts across languages during pretraining is limited, and mostly
  happens for relations involving named entities.

**What it implies for us:** this is independent support for carry-over being uneven across
languages. Our French-learned facts reach English and Indonesian much more than Russian and
Japanese. Chua et al. used TOFU, so cite them directly.

### T6. Gradient similarity between languages tracks how close the languages are

**Papers:**
- Wang et al., ICLR 2021, *Gradient Vaccine* (arXiv 2010.05874)
- GradSim (arXiv 2310.15269)

**What they show:** gradient cosine between languages tracks language proximity and predicts
how well training in one language helps another.

**What it implies for us:** this is precedent for our gradient-alignment coupling score. Cite
it as standard practice, not as our invention.

### T7. Shared vs language-specific neurons

**Papers:**
- Tang et al. 2024 (language-specific neurons, LAPE)
- Wang et al. 2024, *Sharing Matters* (arXiv 2406.09265)

**What they show:**
- Fact retrieval relies on language-specific neurons more than reasoning tasks do.
- Shared neurons are crucial for multilingual performance.

**What it implies for us (hypothesis H2):**
- Durable unlearning changes shared neurons used by French recall.
- Fragile unlearning changes neurons specific to its own language, such as Japanese output
  neurons.
- This can be tested on the kept models: the overlap of each model's weight change with the
  French, Japanese and shared neurons found by LAPE.

### T8. Translationese: a translation keeps the structure of its source

**Papers:**
- arXiv 2603.08450
- arXiv 2603.10351, a latent-alignment-with-English hypothesis
- arXiv 2608.17399

**What they show:** translated text keeps the source's structure, and LLMs drift toward literal,
source-shaped output.

**What it implies for us:** this supports the earlier idea for O3 under GD. Our French is a
translation *of the English* TOFU sentence, so French and English share structure that
Indonesian (a separate translation) shares less. Carry-over would not see this, because it is
a likelihood measure. It can be checked with no GPU: structural similarity, such as word-order
alignment, between the French answers and the English answers vs the Indonesian answers.

### T9. Multilingual unlearning work that appeared since the last sweep (to cite and separate from)

**Papers:**
- Skow et al., *Linguistic Loopholes in LLM Unlearning: From a 174-Language Benchmark to
  Coverage-Aware Unlearning* (arXiv 2609.40286). It chooses which languages to unlearn in
  (COVER) so as to maximise cross-lingual erasure.
- CLLPU (arXiv 2609.05976)
- Xiang et al. (arXiv 2606.03291)

**How we differ:** these measure **reach**, meaning whether forgetting shows in other languages
right away. None measures **durability under relearning**. Skow et al. is the closest to
"which language to unlearn in", and the related-work section must separate us from it.

## A zero-GPU check of H1 with data we already have (EXPLORATORY, post hoc)

The mechanism-probe JSONs (`side_checks/results/plan3/mechanism/*.json`) already store a
per-layer logit lens: the gold French answer's mean log p at the learned model (`lens_L`) and
the unlearned model (`lens_u`). Below is the change from learned to unlearned (unlearned minus
learned, nats) at each layer.

| model | durability | layer 18 | layer 24 | layer 28 | layer 30 | layer 32 | layer 34 | final (layer 35) |
|---|---|---|---|---|---|---|---|---|
| GD English s3 | durable | −0.20 | −0.31 | +0.04 | +0.09 | −0.35 | −0.34 | −0.39 |
| NPO English s1 | durable | +0.01 | −0.16 | **−0.48** | **−0.37** | −0.56 | −0.59 | −0.40 |
| GD reworded English s3 | fragile | −0.16 | −0.31 | +0.08 | −0.02 | −0.50 | −0.40 | −0.64 |
| GD Indonesian s3 | fragile | −0.14 | −0.31 | **+0.33** | **+0.33** | −0.38 | −0.54 | −0.48 |
| GD Japanese s3 (P(gold) stop) | fragile | +0.04 | +0.05 | **+0.62** | **+0.31** | −0.57 | −0.55 | −0.48 |
| GD Japanese s3 (TR stop) | fragile | +0.15 | +0.28 | **+0.84** | **+0.55** | −0.39 | −0.54 | −0.48 |
| NPO Japanese s1 | fragile (milder) | −0.00 | +0.20 | −0.32 | −0.11 | −0.30 | −0.59 | −0.36 |

**Reading.** At layers 28–30, the gold answer is *more* likely than in the learned model for GD
Indonesian and GD Japanese. It is suppressed only in the last few layers. For the durable
models it is already flat (GD English) or suppressed (NPO English) there. This is what H1
predicts: fragile unlearning leaves the answer intact in the recall stage and blocks it at
output.

**Caveats:**
- Exploratory and post hoc, one seed per model.
- The logit lens at middle layers reads very low probabilities (gold log p ≈ −13). Low-p
  scores vary by several nats between runs (see the memory note on non-deterministic scoring),
  although these values are averaged over all answer tokens and 40 facts.
- It scores the French gold token, not the English latent.
- Reworded English (fragile) does not show the bump.

A proper test would pre-register it, use a tuned lens or the English-latent answer, and add NPO
Indonesian. That last one needs a kept NPO-Indonesian model; job 1312485 runs without
`KEEP_CKPT`.

## Tests these suggest, cheapest first

| test | theme | cost | prediction |
|---|---|---|---|
| Pre-registered "latent answer survival": tuned/logit lens of the answer, including the English-latent form, at layers 20–32 on all kept models; add NPO Indonesian if kept | T1 | ~1 GPU-h | fragile models keep the answer in the recall stage; durable ones suppress it there. If the Indonesian flip is real, NPO Indonesian looks like NPO English |
| Structural similarity of French answers to English vs Indonesian answers | T8 | no GPU | French–English closer than French–Indonesian |
| Ifergan-style edit propagation: one-fact edits in French on `fr_ft`, then measure propagation to English vs Indonesian (sharing, not consistency) | T2 | ~2–4 GPU-h | English shares more than Indonesian, although carry-over is equal |
| LAPE language neurons vs each model's weight change | T7 | ~2 GPU-h | Japanese-set changes sit in Japanese-specific neurons; English-set changes in shared ones |

## Second sweep (2026-12-12, after the edit-propagation test): what is left for Indonesian

By now carry-over, translationese, middle-layer survival and sharing (edit propagation) all put
Indonesian next to English. This sweep looked outside multilingual analysis, at **why relearning
undoes unlearning at all**, plus a few multilingual papers not in the first sweep.

### A post-hoc check with data we already have (EXPLORATORY): GD English and GD Indonesian moved the same amount

From `side_checks/results/plan3/layer_diff_*.json` (weight change, unlearned minus `fr_ft`) and
`traj_*.jsonl` (forget NLL during unlearning):

| arm (GD unless marked) | durability | epochs | forget NLL start → stop | weight change ‖Δθ‖ | layers 0–11 / 12–23 / 24–35 |
|---|---|---|---|---|---|
| English s1 / s2 / s3 | durable | 12 | 1.5–1.7 → 8.9–13.0 | 1.69 / 1.70 / 1.70 | 0.90 / 0.99 / 1.04 |
| **Indonesian s3** | **fragile** | 12 | 2.1 → 10.4 | **1.71** | 0.89 / 1.00 / 1.06 |
| reworded English s3 | fragile | 13 | 2.9 → 20.5 | 2.01 | 1.04 / 1.17 / 1.25 |
| Japanese s1 / s2 / s3 | fragile | 23–50 | 2.0–2.2 → 52–111 | 3.68 / 3.89 / 4.87 | (s3) 1.86 / 2.52 / 3.71 |
| NPO English s1 | durable | 15 | 1.7 → 4.6 | 3.88 | 2.16 / 2.22 / 2.32 |
| NPO Japanese s1 | fragile (milder) | 16 | 2.1 → 5.0 | 7.63 | 4.23 / 4.33 / 4.45 |

**Reading:**
- **Japanese (and, more mildly, reworded English) overshoot.** They need far more pushing and
  move 1.2–2.9x further, mostly in the late layers. That fits the reach → overshoot account.
- **Indonesian does not overshoot.** Same epochs, same forget depth, the same weight distance
  and the same layer profile as English to two decimals, yet it comes back. Whatever separates
  them is **which direction the weights moved, not how far or in which layers**.
- **Distance does not predict durability.** NPO Japanese moved the furthest and is less durable
  than NPO English, so "moved far enough = robust" (From Dormant to Deleted, below) does not
  hold here.
- Caveat: post hoc, one seed per arm, NPO at a different learning rate.

### T10. Relearning restores the directions it shares with the unlearning update ("which weights, not how far")

- RepSelect (arXiv 2606.17168): unlearning updates concentrate on the high-variance principal
  directions of the forget set. Those directions are shared with benign text, so they are both
  damaging and easily reversed. A fine-tuning attacker's update puts 33–41% of its norm into the
  same top-50 forget directions as the unlearning update.
- Xiao et al. 2026, *Minor Components in Representations Matter* (arXiv 2605.11685): methods
  mostly change the dominant components, which relearning restores easily; the minor components
  resist recovery.
- Yoon et al., ICLR 2026 (arXiv 2602.03379; already cited for syntax): benign recovery tracks
  the gradient alignment between the relearning data and the forgotten target.
- FRAG (2608.25429, already cited): a scalar weight distance is not enough; forget–retain
  alignment predicts robustness.
- Against: *From Dormant to Deleted* (2025) (arXiv 2505.22310): robust
  unlearning moves far from the original in weight space. Our table contradicts this for
  Japanese.

**Implication:** the language of the unlearning text may decide how much of the update lands in
directions that benign French relearning also trains. English and Indonesian could move the same
distance but in differently shared directions. This is the first account that can separate
them, and the table above says it must be a direction effect.

### T11. Recovery is predicted by how accessible the fact still is, at the model level only

- Song et al. 2026, *Measure, Don't Optimize* (arXiv 2608.11408): 398 checkpoints, 8 methods.
  Pre-attack internal accessibility predicts how fast and how far a model recovers, but not
  which facts. Knowledge closer to the output pathway needs less training to restore.
- **Implication:** this is our latent-answer probe (entry 9). It fits Japanese; GD Indonesian
  shows a middle-layer bump in the exploratory table above, but not in the pre-registered band.

### T12. Forget–retain entanglement makes unlearning harder and more damaging

- Zhao et al., NeurIPS 2024, *What Makes Unlearning Hard* (arXiv 2406.01257): difficulty rises
  with forget–retain entanglement in embedding space and with memorisation strength.
- *Entangled Representations Amplify Collateral Damage* (arXiv 2609.02285): holding data and
  method fixed, more entangled models give worse forget/retain trade-offs.
- **Implication:** an Indonesian forget text more entangled with the French retain set (the
  relearning data) would put more of the update into shared directions. Same prediction as T10,
  measured on representations rather than gradients.

### Other new papers, weaker for us

- Fierro et al., Findings ACL 2025, *How Do Multilingual LMs Remember Facts?* (arXiv 2410.14387):
  subject enrichment is language-independent, object extraction language-dependent. Supports T1.
- *Alignment without Transfer* (arXiv 2611.27491) and *Same Entity, Different Script*
  (arXiv 2610.31407): a script barrier that a fairer tokenizer does not remove. Explains
  Russian/Japanese, not Indonesian.
- Hawkins et al., ICML 2026, *Heterogeneous Safety Impacts of Benign Multilingual Fine-Tuning*
  (arXiv 2606.28843): non-English fine-tuning causes smaller representational drift but larger
  behavioural shifts, and the direction is architecture-dependent (Qwen3 included). An analogy
  for "same distance, different effect".
- Huang et al. 2026, *Alignment Dynamics in LLM Fine-Tuning* (arXiv 2605.18309): a "rebound
  force" and a rehearsal-priming effect make earlier behaviour return faster under fine-tuning.
  A generic account of why benign relearning restores anything.

### Test this suggests (needs pre-registration and a GPU OK)

| test | theme | cost | prediction |
|---|---|---|---|
| Relearn-direction overlap on the kept checkpoints (GD en s3, GD id s3, GD reworded en s3, GD ja s3, NPO en/ja/id s1): (a) alignment between the French forget-answer gradient and the benign relearning gradient (retain99 French) at the unlearned model; (b) share of the unlearning update Δθ that lies in the top-k subspace of relearning gradients (RepSelect's measure), per layer block | T10, T12 | ~1–2 GPU-h, inference + one backward per sample | fragile arms > durable arms; in particular GD Indonesian > GD English at matched distance; NPO Indonesian < GD Indonesian |

## Third sweep (2026-12-12): pure multilingual analysis, no unlearning (Tongyao's suggestion)

Excludes everything in T1–T12. Mostly read from abstracts and search excerpts; the two marked
(full text) were read in full HTML. Question for each: does it give a dimension on which
**Indonesian differs from English** relative to French? Every account so far separates English
from Russian/Japanese but puts Indonesian next to English.

### T13. A shared "semantic hub" read out in the dominant language
- Wu et al., ICLR 2025, *The Semantic Hub Hypothesis* (arXiv 2411.04986): middle layers hold a
  shared space across languages and modalities, interpretable via the dominant pretraining
  language; interventions in it change outputs in other languages (causal).
- Zhao et al. 2024, *How do LLMs Handle Multilingualism?* (arXiv 2402.18815): understand →
  solve in English → generate; language-specific neurons are 0.13% of neurons, and ablating them
  breaks that language.
- *Beyond English-Centric LLMs* (arXiv 2408.10811, Findings ACL 2025): the latent language
  follows the training corpus; Japanese-heavy models use a mix of English and Japanese. *Getting
  More from Less* (arXiv 2405.13816): no clear English latent in Qwen1.5. A 2026 paper (arXiv
  2607.10114) reports Qwen-3 moving to English earlier than Japanese models, with many Chinese
  tokens in the lens.
- **For us:** refines T1. Qwen's hub may be English and Chinese mixed, which matters for
  Japanese (shared characters with Chinese) but says nothing that separates Indonesian from
  English.

### T14. How much two languages overlap internally: shared core, fragmented periphery
- *High-Dimensional Interlingual Representations of LLMs* (arXiv 2503.11280) (full text): a
  shared core plus fragmented regions; early and late layers cluster by resource level, middle
  layers overlap. Indonesian is included and **overlaps with English (and Russian) in the middle
  layer**; English–Indonesian is among the top neuron-correlation pairs. Fine-tuning disrupts
  alignment from early layers (layer 4–6).
- Wang et al., Findings ACL 2024, *Probing the Emergence of Cross-lingual Alignment* (arXiv
  2406.13229): neuron overlap between languages tracks zero-shot transfer.
- *Discovering Low-rank Subspaces for Language-agnostic Representations* (arXiv 2401.05792),
  Chang et al. 2022 *Geometry of Multilingual LM Representations* (arXiv 2205.10964),
  *Lens* (arXiv 2410.04407): language identity lives in a few separable axes; the rest is shared.
- **For us:** these measures put Indonesian next to English, as our carry-over and edit
  propagation did.

### T15. Script, not linguistic structure, organises language units
- *Multilingual LMs Encode Script Over Linguistic Structure* (arXiv 2604.05090) (full text):
  language units are bound to orthography; romanised text forms its own subspace; no unified
  interlingua. *The Latin Substrate* (arXiv 2605.31363): latent romanisation in intermediate
  layers. *Alignment without Transfer* (arXiv 2611.27491): a script barrier a fairer tokenizer
  does not remove.
- **For us:** strong support for the Russian/Japanese side. It predicts Indonesian ≈ English
  (both Latin script).

### T16. Facts can be stored more than once
- Chen et al., AAAI 2024, *Journey to the Center of the Knowledge Neurons* (arXiv 2308.13198):
  language-independent knowledge neurons, plus "degenerate" neurons, meaning several neuron
  sets that each store the same fact; they make recall robust.
- *Tracing the Roots of Facts in Multilingual LMs* (arXiv 2403.05189): facts are independent,
  shared or transferred, depending on the fact. *One Mind, Many Tongues* (arXiv 2411.17401) and
  *Language-Agnostic Factual Neurons* (arXiv 2406.16416): shared FFN neurons per fact in LLMs.
- **For us:** the only theme here that allows two languages to look equally shared while
  differing in what unlearning removes. If a French fact is stored redundantly, an update can
  lower recall without removing every copy, and benign training can restore it from the copy
  left. A hint already in our data: GD Indonesian is the only model whose update, to first
  order, *raises* the French fact (rho1 linear share −0.07, against +0.07 to +0.15 for the
  others; `results_mechanism_probes_s3`). Its French drop comes from higher-order effects.
  Exploratory, one seed.

### T17. The output language is chosen in the last layers
- Nie et al. 2025, *Mechanistic Understanding of Language Confusion* (arXiv 2505.16538):
  concept-to-word failures in the final layers, controlled by a few neurons. LinguaMap (ICLR
  2026): early align, middle reason, late generate. arXiv 2601.20009: tuning only the top
  3–5% of parameters controls output language in Qwen-3-32B. SAE studies (arXiv 2505.05111,
  2507.11230): language-specific features mostly in late layers.
- **For us:** fits Japanese ("blocked at output", entry 9). GD English and Indonesian change the
  same layers by the same amount, so no help for Indonesian.

### T18. Recall depends on the language of inquiry; transfer is limited and entity-driven
- *Language Models' Factuality Depends on the Language of Inquiry* (arXiv 2502.17955): facts
  are recalled in their own language and transfer poorly, with an English bias.
- Liu & Niehues 2025, *Middle-Layer Representation Alignment* (arXiv 2502.14830): fine-tuning
  transfer flows through middle-layer alignment (1,000+ language pairs).
- **For us:** consistent with Stage 4's lexical (proper-noun) transfer. No separation of id/en.

### What this sweep says about the mechanism

1. **The language-distance half is well covered.** Script (T15), hub language (T13), late-layer
   output control (T17) and limited transfer (T18) all explain why unlearning in Russian or
   Japanese reaches a French-learned fact poorly. That matches our overshoot and middle-layer
   results.
2. **No multilingual-analysis paper gives an axis on which Indonesian differs from English.**
   On every one they measure (script, middle-layer overlap, neuron correlation) Indonesian sits
   with English, as in our own measures.
3. **So Indonesian's fragility under GD is probably not a property of how the model represents
   Indonesian.** That fits it disappearing under NPO (if seed 1 confirms). The remaining
   candidates are about the GD optimisation on this Indonesian text: which facts it moves, and
   by what route (T16 redundancy, the negative rho1).
4. **Next cheap checks (no GPU):** is Indonesian's extra recovery concentrated in a few facts,
   and do those facts share a property (translation quality, entity-only carry-over, negative
   first-order effect)?
