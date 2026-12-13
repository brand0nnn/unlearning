# Lit review 2: fine-tuning dynamics, knowledge storage, cross-lingual transfer

Non-unlearning work (unlearning only for contrast); every entry checked against its arXiv/venue abstract on 2026-12-14.

## A. How the fact is stored after learning from one French phrasing

**Allen-Zhu & Li, "Physics of LMs Part 3.1: Knowledge Storage and Extraction"**, ICML 2024, arXiv 2309.14316.
- **Finding:** on synthetic biographies, a fact seen in a single phrasing is memorised but often cannot be *extracted* (near 0% QA accuracy). Probing shows it is spread across the tokens of that phrasing rather than stored on the entity. Paraphrase or sentence-shuffle augmentation makes it extractable.
- **Bearing:** LEARN saw each fact as one French QA. The French fact may therefore sit partly in a phrasing-bound route. Forget data that shares little token-level form with it (ja, reworded or shuffled English) has less access to that route and must act indirectly.

**Berglund et al., "The Reversal Curse"**, ICLR 2024, arXiv 2309.12288.
- **Finding:** fine-tuning on "A is B" does not raise P("A" | "B is ?") above a random name. Data augmentation does not fix it.
- **Bearing:** knowledge learned by fine-tuning is directional and tied to form. Rewording can move the forget gradient off the trained direction without changing the meaning.

**Grosse et al., "Studying LLM Generalization with Influence Functions"**, arXiv 2308.03296.
- **Finding:** influence falls to near zero when the order of key phrases is flipped. This holds for translation pairs too: Mandarin-then-English is much less influential than English-then-Mandarin. Cross-lingual influence grows with model size.
- **Bearing:** this is the closest published precedent for "reworded English behaves like a distant language". Gradient coupling between two sequences depends on order and form, not on meaning.

**Huang, Yang & Potts, "Demystifying Verbatim Memorization"**, EMNLP 2024, arXiv 2407.17817.
- **Finding:** verbatim memorisation relies on distributed general-purpose states; unlearning stress tests fail to remove it and degrade the model.
- **Bearing:** supports the collateral route: pushing down a memorised sequence partly damages shared machinery.

## B. Fine-tuning changes a wrapper; brief training revives the capability

**Jain et al., "Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks"**, ICLR 2024, arXiv 2311.12786.
- **Finding:** fine-tuning rarely changes the capability; it learns a minimal "wrapper". Brief further training revives the capability sample-efficiently.
- **Bearing:** our benign-relearn result in a controlled setting; fragile runs should be the wrapper-like ones.

**Prakash et al., "Fine-Tuning Enhances Existing Mechanisms"**, ICLR 2024, arXiv 2402.14811.
- **Finding:** fine-tuning only sharpens an existing entity-tracking circuit.
- **Bearing:** look for shared machinery that unlearning damages and relearning re-sharpens.

**Lee et al., "A Mechanistic Understanding of Alignment Algorithms: DPO and Toxicity"**, ICML 2024, arXiv 2401.01967.
- **Finding:** DPO leaves toxic MLP vectors intact and learns a small distributed offset that avoids triggering them; easily reverted.
- **Bearing:** the template for "suppression without deletion".

**Kotha, Springer & Raghunathan, "Understanding Catastrophic Forgetting via Implicit Inference"**, ICLR 2024, arXiv 2309.10105.
- **Finding:** fine-tuning shifts *task inference*, not capability; translating the prompt ("conjugate prompting") recovers the forgotten capability.
- **Bearing:** language is a lever on task inference; motivates the in-context test (H3).

**Zheng et al., "Spurious Forgetting in Continual Learning of LMs"**, ICLR 2025, arXiv 2501.13453.
- **Finding:** much apparent forgetting is lost *task alignment*, not knowledge, and returns with little training.
- **Bearing:** the same "fragile = alignment damage" picture.

**Qi et al., "Fine-tuning Aligned LMs Compromises Safety"**, ICLR 2024, arXiv 2310.03693, and **Qi et al., "Safety Alignment Should Be More Than a Few Tokens Deep"**, ICLR 2025, arXiv 2406.05946.
- **Finding:** benign fine-tuning erodes alignment; shallow alignment changes mostly the first few output tokens.
- **Bearing:** predicts fragile unlearning concentrates French ΔNLL on answer-onset and template tokens, not the fact span.

## C. Cross-lingual sharing, transfer and interference

**Wang, Lipton & Tsvetkov, "On Negative Interference in Multilingual Models"**, EMNLP 2020, arXiv 2010.03017.
- **Finding:** gradients conflict more for distant pairs (negative cosine for Ar-En and Fr-En, positive for En-En), and language-specific parameters exist.
- **Bearing:** this gives a ready, published operationalisation of "how tied is forget language X to French": gradient cosine.

**Wang, Tsvetkov, Firat & Cao, "Gradient Vaccine"**, ICLR 2021, arXiv 2010.05874.
- **Finding:** gradient similarity tracks language proximity and model quality, and differs by layer.
- **Bearing:** measure alignment per layer, not one global cosine.

**Choenni, Garrette & Shutova, "How do languages influence each other?"**, EMNLP 2023, arXiv 2305.13286.
- **Finding:** TracIn shows predictions in one language rely on fine-tuning samples from other languages, increasingly over training.
- **Bearing:** TracIn (summed gradient dot products) is the tool for "how much does unlearning on X move French", per fact.

**Ifergan et al., "Beneath the Surface of Consistency"**, Findings NAACL 2025, arXiv 2408.10646.
- **Finding:** answering consistently across languages does not imply a shared representation. Knowledge sharing, measured by edit transfer, is dominated by *script* similarity.
- **Bearing:** this matches the durability order under NPO (Latin-script en and id durable, ja least durable) and "en more durable than ja" everywhere. It does **not** explain Indonesian under GD.

**Chua et al., "Crosslingual Capabilities and Knowledge Barriers"**, arXiv 2406.16135 (abstract).
- **Finding:** knowledge fine-tuned in one language is poorly used in another, including on TOFU.
- **Bearing:** the barrier that keeps ja and ru forget data from reaching the French fact directly.

**Wang M. et al., "Lost in Multilinguality"**, ACL 2025, arXiv 2504.04264.
- **Finding:** facts sit in a shared representation through most layers; language-specific output forms late.
- **Bearing:** consistent with the layer-location null.

## D. Learning dynamics of negative gradients

**Ren & Sutherland, "Learning Dynamics of LLM Finetuning"**, ICLR 2025, arXiv 2407.10490.
- **Mechanism:** per step, Δlog π(y|x_o) = A(softmax) · K(eNTK between x_o and x_u) · G(loss gradient).
- **Squeezing effect:** a negative gradient pushes the freed probability mass onto the already-dominant token, and most other tokens fall.
- **When it is strongest:** when the penalised sequence is *already unlikely*.
- **Bearing:** this is the key paper for us. Unbounded GD keeps applying full-strength negative gradients to forget tokens already near p≈0. In that regime the update is mostly squeezing, a generic sharpening that is not fact-specific. That damage is exactly what benign relearning would repair.

**Contrast only: Zhang et al., NPO**, arXiv 2404.05868.
- **Mechanism:** the NPO gradient is the GA gradient reweighted, and the weight vanishes once an example is forgotten relative to the reference. GA diverges linearly.
- **Bearing:** this is the formal reason bounded losses would not enter the squeezing regime.

## E. What the literature implies for each observation

- **en > ja durability everywhere:** script-driven sharing (Ifergan) and distance-driven gradient conflict (Wang 2020); weakly tied forget data cannot move French directly.
- **Reworded/shuffled en fragile:** influence is form- and order-bound (Grosse); single-phrasing storage is directional (Allen-Zhu & Li, Berglund).
- **Indonesian flips GD vs NPO:** no storage/sharing paper explains it (en and id share the fact equally), so suspect loss dynamics: id reaches the stop only via GD's saturated unbounded tail (Ren & Sutherland + NPO weight).
- **Capped ja/id cannot reach the stop:** weak direct route, uncapped runs got there by overshoot; but rule out a trivial headroom cause first.
- **Coupling weak within GD:** a cosine discards magnitude and the softmax (A) term; within GD what differs is how much update was spent in the saturated regime.

## F. Mechanism hypotheses and tests (existing 8B checkpoints)

### Pre-check: headroom

Compute the per-token forget NLL at the learned model for each language, against the 4.5 cap. If ja and id start at 4.5 or higher, the capped-GD failure is an artefact; report it that way and drop it as evidence.

### H1. Direct-route strength is a static property of the forget data (alignment)

**Measure.** At the *learned* model, for each fact i, take the dot product and the cosine between ∇NLL(forget_X,i) and ∇NLL(French gold_i). This is the TracIn quantity, giving the first-order ΔlogP_fr per unit ascent on X.
- Compute it on all weights, or a random projection to about 8k dimensions to fit memory.
- Report it per layer (GradVac).
- Cover X in {fr, en, id, ru, ja, reworded-en, shuffled-en}.

**Supported if:**
- the order is fr > en > ru > ja, with reworded and shuffled en below en;
- id < en, despite equal carry-over (an asymmetry like Grosse's);
- summed alignment under the cap predicts the capped plateaus (0.70 for ja, 0.575 for id);
- per fact, alignment predicts durability within GD better than coupling's ρ = 0.19.

**Refuted if** alignment for id ≈ en, or the ranking does not follow durability.

### H2. Unbounded ascent spills into generic damage (the dynamic part of the collateral route)

**Measures at each stop checkpoint:**
- (a) the fraction of forget-X answer tokens with p < 1e-3, and the overshoot ΔNLL_X / ΔNLL_French;
- (b) the French ΔNLL relative to the learned model, split into fact-span tokens versus template tokens. Template tokens are tokens that the never-taught model already predicts with p > 0.5;
- (c) ΔNLL on French QA about *held-out* authors, those in neither the forget nor the relearn set;
- (d) where the lost mass goes at the first fact token: a TOFU perturbed or plausible French answer (a direct association change), or the previous argmax and generic tokens (squeezing).

**Supported if:**
- GD on ja, ru, id and reworded-en shows more saturation, a larger template share and more held-out damage than GD on en and fr;
- NPO is near zero on all of these;
- the saturation fraction ranks the GD runs where coupling does not.

**Refuted if** id-GD and en-GD do not differ in saturation or template share. Then the Indonesian flip needs another explanation.

### H3. Fragile suppression is a context-revivable wrapper (Jain, Kotha)

**Inference-only test.** Prepend k = 4 or 8 French QA pairs about relearn-set authors (no forget facts) to each French probe. Measure the relative recovery of P(gold) at the stop, an "in-context benign relearn".

**1-2 h test.** Run a *format-only* relearn on the same 1500 French questions, with answers swapped across authors so the content is wrong and the format is intact. Do this on one fragile run (ja-GD) and one durable run (en-NPO).

**Supported if:**
- in-context recovery rank-correlates with actual relearn recovery across the roughly 12 runs;
- format-only relearn reproduces most of ja-GD's recovery but little of en-NPO's.

**Refuted if** in-context gains are uniform across runs, or format-only relearn recovers both runs equally. In the second case, any training helps, and the fragile/durable distinction is not about repaired format machinery.

## Judgement

**H2 is the most publishable.** It turns "bounded vs unbounded" and the Indonesian flip into one mechanism, citing Ren & Sutherland, and it is cheap.

**H1 is the necessary companion.** Without it, "weakly tied" stays an assertion.

**Run the headroom pre-check before quoting capped GD anywhere.**
