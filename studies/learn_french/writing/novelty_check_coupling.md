# Novelty check: the coupling account

2026-12-05. Question: has anyone already (1) explained cross-lingual unlearning with a
model-based score like our coupling (carry-over, per-fact gradient alignment), (2) used it to
predict **durability under relearning**, or (3) manipulated it with the language held fixed
(comment 1c)?

**Short answer.**
- **(1) Partly done, for immediate transfer.** Two 2026 papers already show that model-based
  cross-language similarity predicts how far unlearning in one language reaches another
  (Xiang et al.; Skow et al.).
- **(2) Not found.** No paper varies the unlearning language and then measures durability
  under relearning, so no score has been used to predict it.
- **(3) Not found.** No paper changes such a score while keeping the language fixed.

So "a similarity score predicts cross-lingual unlearning transfer" is **not ours** and must be
cited. "Coupling predicts which unlearning language gives durable forgetting, shown by
intervention" is, as far as this search finds, new.

How the search was done:
- Web searches on cross-lingual unlearning, transfer predictors, relearning mechanisms,
  cross-lingual editing and transliteration.
- Full or partial reads of the closest papers. Local PDFs for Skow and Xiang; arXiv HTML for the rest.
- The earlier table, `related_work_table.md`, covers 15 more papers and its gap statement
  still holds.
- Not read: two ACL 2026 workshop PDFs, whose text could not be extracted. Their abstracts
  are summarised below.

## 1. Closest prior work: model-based predictors of immediate transfer

| Paper | Their score | What it predicts | Relearning? | Difference from ours |
|---|---|---|---|---|
| **Xiang et al. ICML 2026** (2606.03291, local PDF §4.2, p.7) | Cross-lingual prompting gain: question in language q, answer allowed in another language | Unlearning transfer across language pairs: Pearson r = 0.50, Spearman ρ = 0.60. "the stronger the hidden mapping between languages, the more the unlearning of one damages the other" | No. Reversibility tested by steering | Pair-level, fact-agnostic, immediate damage only |
| **Skow et al. 2026** (2609.40286, local PDF §4.1 p.6, App. D.5, Table 18) | (a) COVER: cosine margins of final-prompt-token hidden states on benign calibration data, per source→held-out pair. (b) Per-block gradient cosine `C_s,t` of answer NLL on calibration data, "a proxy for transfer of forgetting updates", used only to weight sources | Which source languages' unlearning covers held-out languages | No | Calibration (retain) data, not the learned facts. Selects sources for reach, not durability. (b) is used, not validated as a predictor |
| **Skow et al.**, Table 18 | Fine-tuning gain on a destination route, pFT − pB | Size of the drop on that route after unlearning in the training language: median Spearman 0.86–0.99 (question translated) | No | **Closest to our carry-over.** But it ranks *probe routes* for one unlearning language. We rank *unlearning languages* by the learning gain on their own rendering, and predict durability |
| **Qi et al. 2023, CLC** | RankC consistency between languages | Whether an English ROME edit propagates | No (editing) | Insertion, not removal |
| **Ifergan et al. 2024** (2408.10646, NAACL Findings 2025) | Edit one language, check others (CKR) | Representation sharing. "script similarity is a dominant factor" (abstract, §4.3) | No (editing) | No unlearning. No transliteration test |
| **Farashah et al. 2026** (local PDF) | Linguistic distances | Unlearning transfer. Syntactic similarity is best, r = 0.35–0.40 (Table 3) | No | Typological, not model-based |

**What this means for us.** The rival predictors already in print are:
- syntactic similarity (Farashah);
- script (Ifergan);
- cross-lingual prompting gain (Xiang);
- hidden-state similarity (Skow COVER).

The first two are linguistic. The last two are model-based, like ours, but only tested on
immediate reach. In our arms:
- **Script vs coupling:** romaji is the case where they disagree, and coupling won.
- **Syntax vs coupling:** confounded so far. ja, romaji, ar and hi are all non-SVO and all
  low-coupling (`syntax_note.md`).
- **1c separates syntax from coupling:**
  - en_shift keeps English word order but lowers coupling.
  - ja_fr keeps Japanese word order but raises coupling.

  This should be stated as an aim of 1c in the write-up.

Lizzo & Heck found that romanised Hindi and Chinese *receive* more transfer from English
unlearning than native script. Our romaji result is the opposite direction (romaji as the
*source*) on a different outcome (durability). They do not conflict, but cite both together.
Our romaji also needed 3× the learning rate to reach depth, which fits its weak reach.

## 2. Durability mechanisms: all English-only, none vary the unlearning language

| Paper | Mechanism for (non-)durability | Relation |
|---|---|---|
| **Sondej, Yang & Mahdi 2026, RepSelect** (2606.17168, EACL 2027) | Unlearning writes into the high-variance forget principal components, which the relearning attacker also uses ("writes where the attacker reads", §1). Fix: collapse those PCs | A representation-overlap account of durability within one language. Compatible with ours: low coupling could mean the update lands where relearning reads |
| **Yin et al. 2026, Margin Cliff** (2607.27836) | Saturating losses stop pushing once a token is suppressed. The per-token margin gap to the reference predicts relearn recovery (§3.5, summary only) | A token-level predictor. Related to our token-damage finding (GD crushes near-certain tokens in the ja set). Cite for B3 |
| **Yoon et al. ICLR 2026** (2602.03379) | Relearning driven by syntactic (template) similarity of the relearn data | Already handled in `syntax_note.md`: it cannot produce our row effect |
| **Xu et al. 2025** (2505.16831) | Representation diagnostics (PCA, CKA, Fisher information) | Varies the *relearning* language, not the unlearning language |
| **Hu et al. ICLR 2025** | Benign relearning protocol | Our protocol source |

## 3. Related, but different questions

- **Wu, Garov & Chaudhuri, ICLR 2026** (2506.15076):
  - Shows that the learning-time encoding of a fact changes how well unlearning works.
  - Training on paraphrases makes unlearning easier.
  - Unlearning text can be the exact training text or new paraphrases, all English.
  - No relearning, and no similarity score.
  - Nearest precedent for the idea that the relation between learned and unlearning text
    matters. Cite it in the coupling section.
- **Ren & Sutherland, ICLR 2025** (2407.10490), *Learning Dynamics of LLM Finetuning*:
  - The eNTK-style decomposition of how one update moves another response's log-probability.
  - Our per-fact gradient alignment is the first-order term of that framework.
  - **Cite it as the source of the gradient-alignment idea; do not present that tool as new.**
- **Waseem & Fawaz, MRL 2026** (abstract only): cross-lingual unlearning claims need a
  base-model transfer control. Our carry-over subtracts the never-taught `fr_retain` model,
  which is that control. Cite it to justify the subtraction.
- **Shao et al. 2026, CLLPU** (2609.05976) and **Hwang et al. 2026, μ²-Bench** (2609.20945):
  - Cross-lingual propagation benchmarks; Japanese is a source language in CLLPU.
  - No relearning, no predictor, no intervention.
- **Bronec & Helcl, ACL SRW 2026**: a thesis proposal (layer-selective cross-lingual
  unlearning). No results yet.
- **Li et al. 2026, proxy threat** (2611.15013): knowledge superposition between entities
  predicts collateral damage. English only, no relearning.

## 4. What to claim, and what to cite

Claim:
1. The unlearning language changes how durable forgetting of a French-learned fact is under
   benign relearning. No prior paper measures this.
2. A fact-level coupling score, computed on the learned facts with a never-taught control,
   predicts that durability. Prior scores predict only immediate reach.
3. Changing coupling with the language held fixed moves durability as predicted (if 1c
   passes). No prior intervention of this kind was found.

Do not claim:
- that similarity predicts cross-lingual unlearning transfer (Xiang, Skow);
- that gradient alignment between languages is a new tool (Skow `C_s,t`; Ren & Sutherland);
- that script matters for sharing (Ifergan).

Optional, cheap and inference-only, if a reviewer asks "why not their score?": compute
Xiang's prompting gain or Skow's hidden-state margin for our languages and check whether
they rank the arms as coupling does. Not proposed for now. It is generalisation work, not
on the meeting-priority path.

## Sources

- Xiang et al., https://arxiv.org/abs/2606.03291
- Skow et al., https://arxiv.org/abs/2609.40286
- Farashah et al., https://arxiv.org/abs/2601.05641
- Lizzo & Heck, https://arxiv.org/abs/2601.06675
- Qi et al. (CLC), https://arxiv.org/abs/2310.10378
- Ifergan et al., https://arxiv.org/abs/2408.10646
- Wu, Garov & Chaudhuri, https://arxiv.org/abs/2506.15076
- Ren & Sutherland, https://arxiv.org/abs/2407.10490
- Sondej, Yang & Mahdi (RepSelect), https://arxiv.org/abs/2606.17168
- Yin et al. (Margin Cliff), https://arxiv.org/abs/2607.27836
- Yoon et al., https://arxiv.org/abs/2602.03379
- Xu et al., https://arxiv.org/abs/2505.16831
- Li et al. (proxy threat), https://arxiv.org/abs/2611.15013
- Shao et al. (CLLPU), https://arxiv.org/abs/2609.05976
- Hwang et al. (μ²-Bench), https://arxiv.org/abs/2609.20945
- Waseem & Fawaz, https://aclanthology.org/2026.mrl-1.43/
- Bronec & Helcl, https://aclanthology.org/2026.acl-srw.49/
