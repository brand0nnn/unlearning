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
- Scoring noise is about 3.8 points per cell. Generation counts are read ±1.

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

**Ten authors (forget05, confirmatory, frozen predictions).** [Placeholder: P1 per seed on P(gold)
recovery and NLI gain; the verdict confirmed / failed / mixed; the original two authors vs the
eight new ones (D1); the per-author distribution (D2).]

### 3.2 NPO forgetting comes back little in generation

- **Generation:** at matched P(gold) depth, NPO's NLI recovery is −0.13 to +0.20 over 11 NPO
  models. The Japanese, Hindi and other fragile GD sets reach +0.38 to +0.57.
- **P(gold):** NPO-ja comes back on P(gold) (+0.38 / +0.23), but its language order on P(gold) is
  confounded with learning rate (every 2e-5 cell comes back, every 1e-5 cell does not).
- **Destroys generation first:** NPO damages generation before P(gold) (NPO-id NLI 0.10 at
  P(gold) 0.57).
- **forget05:** NPO through English did not reach matched depth on 200 facts within 50 epochs
  (seed 1: plateau at 0.505–0.52 against a target of 0.4995 from epoch 20 on). [Seed 2 and the
  Japanese NPO cells: placeholder.]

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
  fell after epoch 6 and overshot the target by 0.06. [The other cells: placeholder.]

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
