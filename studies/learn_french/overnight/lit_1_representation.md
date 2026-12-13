# Literature 1: how multilingual LLMs represent and recall facts (non-unlearning)

*2026-12-14. All papers verified on arXiv/ACL Anthology. Not re-proposed (already run): logit
lens (entry 9), edit propagation (10), coupling (11).*

## 1. Papers and how they bear on our observations

### A. Where recall happens: subject vs extraction

**Fierro, Foroutan, Elliott, Søgaard. *How Do Multilingual Language Models Remember Facts?*
arXiv 2410.14387 (v3 2025).**
- **Findings:** subject enrichment happens in early/middle MLPs at the last subject token and is
  **language-independent**. Object extraction is **language-dependent**: the last token carries a
  function vector (FV) that encodes *relation + output language*, and "language encoding
  precedes extraction". In decoder-only models, MLPs take part in extraction as well as
  attention.
- **Language pairs:** cross-lingual FV transfer depends on the pair. In EuroLLM it is en→ko 75.7%
  but **en→ja 11.5%**.
- **Bearing:** this gives a split we have **not** tested. Our test was by layer (Experiment D
  failed); this one is by **token position**:
  - *subject positions* = the fact-specific store;
  - *final question token / FV* = relation-and-language machinery shared across authors.
  - The "collateral route" maps onto the FV side. The poor ja FV transfer fits capped-GD
    Japanese never reaching the French fact.

**Lu, Zhang, Eickhoff, Pavlick. *Paths Not Taken.* EMNLP 2025 (arXiv 2505.20546).**
- **Findings:** facts are retrieved by an English-centric middle mechanism, then translated late.
  Failures: the route is *insufficiently engaged*, or translation goes wrong; two vector
  interventions repair ~35 pp.
- **Bearing:** our GD-ja "blocked at the end" signature (entry 9) is their translation failure, a
  shared late defect that benign relearning can cheaply repair.

**Wang, Adel, Lange, Liu, Nie, Strötgen, Schütze. *Lost in Multilinguality.* ACL 2025
(arXiv 2504.04264).**
- **Findings:** language-independent concept space for most layers; errors at the late switch to
  the target language cause inconsistency; a linear shortcut past the last layers fixes some.
- **Bearing:** as Lu et al.: "suppressed at the output end" = damaged language transition, not
  a missing fact.

### B. Shared concept space vs language-specific units

**Wendler et al. *Do Llamas Work in English?* ACL 2024 (2402.10588). Dumas et al.
*Separating Tongue from Thought.* ACL 2025 (2411.08745). Wu et al. *The Semantic Hub
Hypothesis.* ICLR 2025 (2411.04986). Schut, Gal, Farquhar. *Do Multilingual LLMs Think in
English?* (2502.15603).**
- **Findings:** input stage, then a language-agnostic (English-leaning) concept stage, then
  output. Dumas: the **output language is encoded earlier than the concept**; patching a
  cross-language *mean* concept does not hurt translation.
- **Bearing:** the logit-lens version is already tested. The new usable piece is Dumas's
  **patching** method, the tool for H1.

**Tang et al. *Language-Specific Neurons.* ACL 2024 (2402.16438). Zhao et al. *How do LLMs
Handle Multilingualism?* NeurIPS 2024 (2402.18815). Kojima et al. NAACL 2024 (2404.02431).
Gurgurov et al. *Language Arithmetics.* IJCNLP-AACL 2025 (2507.22608).**
- **Findings:** few language-specific neurons, mostly in top/bottom layers; switching off 0.13%
  drops a language ~99% (Zhao). Close languages are easier to steer; suppressing one falls back
  to the next most likely language (Gurgurov).
- **Bearing:** a language's own output can be destroyed **cheaply**, and for Latin-script
  languages near French those units are less separate from French ones (H2).
- **Caveat:** CRANE (Le & Li, arXiv 2601.04664) says activation-based detection confuses usage
  with necessity; prefer intervention-based relevance.

**Zhang et al. *Unveiling Linguistic Regions.* ACL 2024 (2402.14700). Wang, Haddow et al.
*Sharing Matters.* (2406.09265).**
- **Findings:** a ~1% "core linguistic region" is shared by 30 languages; perturbing it breaks
  all, freezing it reduces forgetting. Switching off all-shared neurons hurts every language.
- **Bearing:** the concrete form of "shared machinery", repairable by benign QA in *any*
  language.

### C. Cross-lingual consistency, sharing, and what predicts it

**Ifergan et al. *Beneath the Surface of Consistency.* NAACL Findings 2025 (2408.10646).**
- **Findings:** consistency is not shared storage, and script similarity is the main predictor
  of sharing.
- **Bearing:** our edit propagation reproduced the script grouping on shift (en≈id≫ru≈ja). It
  separates the **Japanese** end, not Indonesian.

**Liu, Wang, Yvon, Schütze. *On the Entity-Level Alignment in Crosslingual Consistency.*
arXiv 2510.10280 (2025).**
- **Findings:** consistency tracks whether subject and object entities are aligned into the
  shared space. Misaligned subjects lead to inconsistent answers. Adding English subject names
  to the prompt helps.
- **Bearing:**
  - Names are byte-identical in fr/en/id but transliterated in ru/ja; the learned model never
    saw the katakana/Cyrillic name bound to the French facts. So ja/ru forget gradients may
    fall on relation/format/language units, not the entity.
  - Predicts the capped-ja plateau (0.70) and that **capped ru would also plateau** (not run).

**Gao et al. *…Cross-Lingual Knowledge Alignment, But Only Shallowly.* NAACL 2024
(2404.04659). Chua et al. *Crosslingual Capabilities and Knowledge Barriers.* (2406.16135).**
- **Findings:** knowledge "conductivity" across languages stays poor even when consistency looks
  fine (Gao); models that translate well still fail to *use* knowledge across languages, and
  mixed-language fine-tuning, even out-of-domain, narrows it (Chua).
- **Bearing:** French-learned facts are likely tied to the trained French sequence and only
  shallowly to other languages; Chua's result suggests relearning in any language can repair
  an access path.

**Beniwal et al. *Cross-lingual Editing in Multilingual LMs.* EACL 2024 (2401.10521).
Nie et al. *BMIKE-53.* ACL 2025 (2406.17764).**
- **Findings/bearing:** edits transfer worst across **script families** (plus language
  confusion for non-Latin). Same direction as Ifergan; nothing separates en from id.

**Chen et al. *Journey to the Center of the Knowledge Neurons.* AAAI 2024 (2308.13198).**
- **Findings:** language-independent knowledge neurons exist; "degenerate" neurons store a fact
  redundantly, any one sufficing.
- **Bearing:** if unlearning silences one copy and leaves a degenerate one, relearning only
  restores access.

**Liu et al. *Tracing Multilingual Factual Knowledge Acquisition in Pretraining.* EMNLP
Findings 2025 (2505.14824).**
- **Findings/bearing:** cross-lingual fact transfer is limited and mostly confined to
  named-entity relations, so names are the plausible channel (supports H1).

**Honest gap.** No paper predicts Indonesian storing like English yet failing under unbounded
unlearning; every representation measure groups en with id. The flip likely needs a
**dynamics** explanation (H2).

## 2. Mechanism hypotheses and tests on existing checkpoints

### H1: subject-position vs extraction-position damage (from Fierro; Dumas's method)

- **Claim:** durable unlearning changes the **entity / subject enrichment** that is specific to
  the fact. Fragile unlearning changes the **relation-and-language extraction state at the final
  question token**. Other authors' QA share that state, so benign relearning repairs it.
- **Test (inference only, about 1 GPU-hour):**
  - Run each unlearned model on the 40 French forget prompts.
  - Patch in the learned model's residual stream at **all layers** (to avoid any layer claim)
    for one position group: (a) subject-name tokens; (b) remaining question tokens incl. the
    last; (c) teacher-forced answer positions.
  - Measure the share of the gap [log P(gold)_learned − log P(gold)_unlearned] that each patch
    restores.
  - **Validity control:** patching never-taught subject states into the learned model must
    remove much of P(gold); otherwise the test is void.
- **Supports H1:**
  - Durable models (GD en, NPO en, NPO id): (a) restores the largest share, ≥0.5.
  - Fragile models (GD id, GD reworded-en, GD ja ×2): (b)+(c) restore more than (a).
  - The NPO-id vs GD-id pair is the critical contrast: it is the same text.
- **Refutes H1:** same profile in durable and fragile models.
- **Cheap companion test (CPU or inference only):** tag the retain99 QA by relation template
  (birthplace, parents, genre, awards …).
  - H1 predicts that in fragile GD models the French retain drop concentrates on **retain
    questions whose relation appears in forget01**.
  - In durable models the drop should be flat across relations.

### H2: cheap own-language suppression, then overshoot (dynamics; Zhao/Tang/Gurgurov)

- **Claim:** an X answer can be pushed down along the shared fact or through X-specific
  language/format units. The latter is cheap when the X answer is weakly anchored
  (lower-resource id, never-trained rewording, transliterated ja). Unbounded GD keeps pushing
  after the X answer is gone; in this **overshoot regime** it lowers French only by damaging
  shared units (core region, all-shared neurons), which relearning repairs. Bounded losses
  stop; NPO's weight leaves already-suppressed tokens, so late updates concentrate on tokens
  the shared fact still supports (names, numbers).
- **Explains:** capped ja/id plateaus, capped en reaching the stop, the Indonesian flip,
  reworded-en fragility.
- **Test 1 (no training):** at the learned model, for each forget set (en, id, ja, ru,
  reworded-en), measure:
  1. mean per-token NLL of the forget answers;
  2. the share of the forget-gradient norm that falls on X-specific MLP neurons (LAPE, or
     better CRANE-style ablation relevance on FLORES text) against all-shared neurons.
  - **Prediction:** English has the lowest language-specific gradient share; id, reworded-en
    and ja are higher. NLL alone should *not* separate en and id; the gradient composition
    should.
- **Test 2 (one 1-2 h rerun, or CPU only if the unlearning logs already hold per-step values):**
  - Rerun GD id s3 and GD en s3, logging three quantities every ~10 steps: X-forget NLL, French
    forget P(gold), and French retain P(gold).
  - **Overshoot fraction** = share of the French P(gold) drop that accrues after X-forget NLL
    > 4.5 (the cap).
  - **Supports H2:** GD id > 0.5 and GD en < 0.3. Together with the capped plateaus, overshoot
    then orders en < id < ja.
  - **Refutes H2:** en and id have similar overshoot fractions.
- **Test 3 (inference only):** at each stop, measure the activation change on French retain
  prompts for French- and Indonesian-specific neurons.
  - **Prediction:** GD id > GD en ≈ NPO id.
  - **Risk:** language neurons sit in top/bottom layers, so Test 3 may reproduce Experiment
    D's layer null. The claim is about *units*, not layers.

### H3: fact-level surface alignment (Semantic Hub; Gao "shallow"; Liu entity alignment)

- **Claim:** the forget gradient reaches the French fact only insofar as each forget answer
  token is a middle-layer translation-equivalent of a *trained* French answer token.
  Translation keeps this (en/id same name/number order); Japanese order (fact-span gap 0.204)
  and rewording break it.
- **Test (inference only):** at the learned model, for every fact and variant (en, id, ru, ja,
  reworded-en), compute an **alignment score**:
  - for each X answer token, the best cosine to any French answer-token hidden state at
    layers 12-24;
  - average over tokens;
  - subtract the never-taught model's score, which removes generic translation similarity.
- **Predictions:**
  - **Model level:** alignment is en ≈ id > ru > reworded-en ≈ ja. This matches capped reach
    and the GD ja / reworded fragility, but it does **not** explain GD id.
  - **Fact level, the new and stronger part:** within GD ja and GD reworded-en, facts with
    lower alignment recover more. Rank correlation must beat coupling's median 0.19 after
    controlling for depth.
- **Refutes H3:** reworded-en aligns like en, or the per-fact correlation is ≤0.19.

## 3. Priority

1. **H1:** fastest; untried position axis; GD-id vs NPO-id is decisive.
2. **H2 Test 2:** most direct test of bounded vs unbounded; fits the per-token job.
3. **H3:** only if per-fact power is wanted. All readings descriptive (no new statistical tests).
