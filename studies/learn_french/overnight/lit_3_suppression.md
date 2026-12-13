# Lit 3: where output can be suppressed without removing knowledge, and how output language is controlled

All checked on arXiv/venue pages 2026-12-14. (U) = unlearning paper, contrast only. "Bearing" relates each to our observations: en more durable than ja; id fragile under GD but durable under NPO; reworded en fragile; capped GD on ja/id cannot reach the French stop.

## A. Suppression without removal

**1. Lee et al. 2024, *A Mechanistic Understanding of Alignment Algorithms: DPO and Toxicity*, ICML 2024, arXiv 2401.01967.**
- **Finding.** DPO leaves toxic MLP value vectors intact and learns a small distributed offset that bypasses them; re-activating them undoes alignment. (A follow-up, arXiv 2411.06424, finds toxic neurons explain only part of it.)
- **Bearing.** Template for "fragile = offset": low-rank, shared across facts, cancelled by the benign update (H3).

**2. Jain et al. 2024, *Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks*, ICLR 2024, arXiv 2311.12786.**
- **Finding.** Fine-tuning learns a thin "wrapper" over unchanged capabilities; fine-tuning on a related task revives them sample-efficiently.
- **Bearing.** Closest analogue to benign recovery (other authors = "related task"): fragile unlearning = a wrapper on French QA output.

**3. Arditi et al. 2024, *Refusal in Language Models Is Mediated by a Single Direction*, NeurIPS 2024, arXiv 2406.11717.**
- **Finding.** Refusal in 13 chat models is one residual direction; a rank-one weight edit ablating it removes refusal.
- **Bearing.** A route-level suppression should show up as one difference-of-means direction (H3c).

**4. Gurnee et al. 2024, *Universal Neurons in GPT2 Language Models*, TMLR, arXiv 2401.12181.**
- **Finding.** Late-layer "suppression neurons" push down coherent token sets, later than "prediction neurons".
- **Bearing.** A cheap output-end place to suppress an answer without touching the stored fact.

**5. Gekhman et al. 2025, *Inside-Out: Hidden Factual Knowledge in LLMs*, COLM 2025, arXiv 2503.15299.**
- **Finding.** Hidden-state scorers show ~40% more knowledge than output probabilities; some answers are known internally but never generated in 1,000 samples.
- **Bearing.** Supplies H2's metric: the internal-minus-external gap per checkpoint.

**6. Patil, Hase and Bansal 2024, *Can Sensitive Information Be Deleted From LLMs?*, ICLR 2024, arXiv 2309.17410 (editing; contrast).**
- **Finding.** After ROME deletion, facts are extractable 38% of the time from intermediate states; deleted answers "rise then fall" across logit-lens layers.
- **Bearing.** Rise-then-fall is an inference-only fingerprint of output-stage suppression (H2).

**7. Hong et al. 2024/2025, *Intrinsic Evaluation of Unlearning Using Parametric Knowledge Traces*, EMNLP 2025, arXiv 2406.11614 (U).**
- **Finding.** Unlearning blocks generation but barely changes the MLP "concept vectors"; ablating them does remove the knowledge.

**8. Łucki et al. 2024, *An Adversarial Perspective on Machine Unlearning for AI Safety*, TMLR, arXiv 2409.18025 (U).**
- **Finding.** 10 unrelated fine-tuning examples, or ablating a few directions, restore RMU-unlearned knowledge.
- **Bearing.** Unrelated-data recovery is known; our contribution is that equal depth is fragile or durable depending on forget language.

## B. Output language and the multilingual route to an answer

**9. Wendler et al. 2024, *Do Llamas Work in English?*, ACL 2024, arXiv 2402.10588.**
- **Finding.** Input space -> English-biased concept space -> language-specific output space in the last layers.
- **Bearing.** English-pivot already ruled out (except ja); we use only the three phases: suppression can sit in concept or output phase.

**10. Dumas et al. 2025, *Separating Tongue from Thought*, ACL 2025, arXiv 2411.08745.**
- **Finding.** Target language is encoded earlier than the concept; the two can be patched independently.
- **Bearing.** French output can be damaged or repaired without the concept moving.

**11. Fierro et al. 2025, *How Do Multilingual Language Models Remember Facts?*, Findings ACL 2025, arXiv 2410.14387.**
- **Finding.** Geva-style recall carries over; subject enrichment is language-independent, object extraction language-dependent.
- **Bearing.** Forget gradients hitting the shared enrichment stage change the fact for all languages (durable); those landing in language-specific extraction reach French only via shared output machinery (fragile).

**12. Wang et al. 2025, *Lost in Multilinguality*, ACL 2025, arXiv 2504.04264.**
- **Finding.** Facts sit in a language-independent space until the final layers; cross-lingual errors arise in the final-layer transition despite correct extraction, and bypassing those layers fixes many.
- **Bearing.** Predicts the fragile signature: gold decodable mid-network, lost in the last layers.

**13. Tang et al. 2024, *Language-Specific Neurons*, ACL 2024, arXiv 2402.16438.**
- **Finding.** A few LAPE-identified neurons (top and bottom layers) control each language; deactivating them redirects output language.

**14. Nie, Schmid and Schütze 2025, *Mechanistic Understanding and Mitigation of Language Confusion in English-Centric LLMs*, arXiv 2505.16538.**
- **Finding.** Language confusion stems from final-layer transition failures; editing a few neurons fixes it.
- **Bearing of 13-14.** These are the "French output" machinery the collateral route damages; measure LAPE French-neuron activations per model.

**15. Ifergan et al. 2025, *Beneath the Surface of Consistency*, Findings NAACL 2025, arXiv 2408.10646.**
- **Finding.** Consistency does not imply shared representation; script similarity dominates whether an edit transfers across languages.

**16. Liu, Wang, Yvon and Schütze 2025, *On the Entity-Level Alignment in Crosslingual Consistency*, arXiv 2510.10280.**
- **Finding.** Cross-lingual consistency tracks entity alignment; adding the English subject name to non-English prompts raises it.
- **Bearing of 15-16.** Our names are identical in fr/en/id, transliterated in ru/ja, so ru/ja forget gradients reach the French subject representation weakly. Fits "ja least durable under both objectives"; does not explain id's GD/NPO flip (see H1).

## C. Where pushed-down probability goes

**17. Ren and Sutherland 2025, *Learning Dynamics of LLM Finetuning*, ICLR 2025, arXiv 2407.10490.**
- **Finding.** A negative gradient on an already-**unlikely** response "squeezes" mass onto the model's most likely outputs, lowering almost all others.
- **Bearing.** Core of H1: unbounded GD keeps pushing already-suppressed forget answers, so late steps are generic squeezing that lowers French P(gold) collaterally. NPO's weight shrinks as π_θ falls (Zhang et al., arXiv 2404.05868: collapse exponentially slower than GA), and the NLL-4.5 cap removes the regime too.

**18. Razin et al. 2025, *Unintentional Unalignment: Likelihood Displacement in DPO*, ICLR 2025, arXiv 2410.08847.**
- **Finding.** Removed mass moves to responses with similar hidden embeddings (CHES score).
- **Bearing.** Per-fact predictor of where removed French mass goes: near answers (perturbed/paraphrase) vs generic.

## D. Suppressed behaviour undone by benign fine-tuning

**19. Kotha, Springer and Raghunathan 2024, *Understanding Catastrophic Forgetting via Implicit Inference*, ICLR 2024, arXiv 2309.10105.**
- **Finding.** Fine-tuning changes task inference, not ability; translating prompts recovers suppressed ability (ICL drop 57% in English vs 29% in French).
- **Bearing.** Mirror image of ours: suppression learned in one language is weak in another. Forget data far from the French probe (ja, reworded) mostly changes inference near its own distribution, so its French drop rests on generic damage.

**20. Qi et al. 2025, *Safety Alignment Should Be Made More Than Just a Few Tokens Deep*, ICLR 2025, arXiv 2406.05946.**
- **Finding.** Safety training mostly changes the first few output tokens, so small fine-tunes remove it.
- **Bearing.** Check whether the French drop sits on the first 1-2 answer tokens in fragile models only.

**21. He, Xia and Henderson 2024, *What's in Your "Safe" Data?*, arXiv 2404.01099.**
- **Finding.** Benign examples whose gradients align with harmful ones break safety (100 examples: ASR 13% -> 71%).
- **Bearing.** Precedent for "coupling". Their bidirectional anchoring (near harmful **and** far from safe) suggests subtracting the cosine with the forget-language gradient, which may sharpen the weak within-GD ranking.

## Mechanism hypotheses and tests

**H1: Over-push collateral (squeezing).**
- **Claim.** French P(gold) falls by two routes:
  - a fact-specific route, active while forget answers are still likely;
  - a generic, mode-sharpening route, active once they are suppressed.
- **Where each case falls.**
  - The fact-specific route is strong when the forget data shares the subject name and fact tokens with French: fr, en, and id partly.
  - GD on distant or reworded data reaches the stop **only** through the generic route. Capped ja and id therefore plateau.
  - NPO's weighting π^β keeps the gradient on examples that are still likely. Those are the ones the shared fact supports, so NPO on id stays on the fact route and is durable.
- **Tests (inference only).**
  - (a) Split Δlog P(gold) into a common-mode part, shared with the 5 perturbed answers and with retain facts, and a differential part (gold minus perturbed). **Prediction:** the common-mode share ranks GD-ja > GD-reworded ≈ GD-id > GD-en > NPO-en/id. Relative recovery should correlate positively with the common-mode share across the 9 models and per fact.
  - (b) Fragile models' French answer distributions should be sharper, with mass on frequent/format tokens.
  - (c) If step logs exist: in GD-ja/id most of the French drop comes after forget NLL > 4.5.
- **Refuted if** the drop is mostly differential in fragile models, or common-mode in NPO-id.

**H2: The suppression sits in the output and language-transition stage, not the concept stage.**
- **Claim.** In fragile models the French fact is still decodable in the middle layers.
- **Tests.**
  - (a) Per layer, train a Gekhman-style linear scorer (gold vs perturbed, from hidden states) on the learned and never-taught models; apply it frozen to every unlearned model. **Prediction:** the internal-minus-external gap is large for GD-ja, GD-reworded and GD-id, and small for NPO-en, NPO-id and GD-en. The gap should predict recovery.
  - (b) Run a tuned or logit lens on the first gold token. Expect "rise then fall" (Patil et al.), with the fall in the last ~4 layers, in fragile models only.
  - (c) Patch activations from the learned model into the unlearned one. Durable models should be restored by patching the **subject-name positions at mid layers** (an enrichment change; Fierro et al.). Fragile models should be restored only by patching the **last-token late layers**.
- **Names.** Subject-position states change more after en/fr/id than ru/ja unlearning (Ifergan; Liu et al.).
- The "layer restriction changes nothing" null concerns where weights change, not where representations diverge, so it does not contradict H2.

**H3: A fragile unlearning is a low-rank offset that the benign update cancels.**
- **Claim.** Fragile models' updates are low-rank offsets shared across facts, and the benign update undoes them (Lee et al.; Jain et al.).
- **Tests.**
  - (a) SVD each ΔW_unlearn = W_unlearned − W_learned; add only the top-k components to the learned model. **Prediction:** in fragile models, k ≤ 4 reproduces most of the French drop; durable models need high rank.
  - (b) Run one 1-2 h French benign relearn on GD-ja and NPO-en. Compute principal angles between ΔW_relearn and the top subspace of ΔW_unlearn. Expect large overlap with opposite sign for GD-ja, and little for NPO-en. (Coupling, lifted to whole updates.)
  - (c) Take a difference-of-means direction (Arditi), computed on French forget versus retain prompts. Ablating it should restore P(gold) in fragile models only.
- **Refuted if** the rank and overlap do not differ between GD-ja and NPO-en.

**Order.** H1(a) first: it needs only log-probs of gold, perturbed and retain answers (stored if available, else ~30 min inference) and tests the collateral route directly. Then H2(a)/(b) (~1 GPU-h). With 9 models, report model-level results as rankings, not correlations with p-values.
