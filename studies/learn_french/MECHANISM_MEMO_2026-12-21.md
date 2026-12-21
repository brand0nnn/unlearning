# Mechanism memo: why GD-English forgetting is durable and GD-Japanese is not (21 Dec 2026, overnight)

> **Status (2026-12-22):** dated memo, kept as history. Its M1–M7 mechanisms are carried into RESEARCH_STATE §4 (A1–A6); its §6 design became `side_checks/preregistration_localise.json` after the 22 Dec outside review. The `relearn_content` result (read after this memo) is in RESULTS_FROM_2026-12-16.md. The live summary is `RESEARCH_STATE.md`; the method is `../../METHODOLOGY.md`.

Written overnight 02:15–08:00 KST under three constraints:
- no new GPU jobs;
- the `relearn_content` outcomes were **not** looked at;
- the finished GD-id s1 job (1375067) was **not** scored.

Everything new here comes from result JSONs already on the laptop. All new analyses are
exploratory and not pre-registered. Each one names the script that reproduces it
(`overnight/scripts/`, outputs in `overnight/results/`).

**Decodable vs used.** Every piece of evidence below is labelled as one of these:
- **[decodable]**: information can be read out of the model (logit lens, probes, cross-model
  state swaps);
- **[causal]**: a within-model intervention changes what the model does;
- **[behaviour]**: what the model actually generates.

---

## 0. Bottom line

1. **The phenomenon is smaller and differently shaped in generation than in P(gold).**
   - Measured by what the model *says* (NLI recovery, Xiang Eq. 4), GD-Indonesian (+0.24) and
     GD-reworded-English (+0.14) are about as durable as GD-English (+0.03 to +0.34 over 3
     seeds).
   - GD-Japanese (+0.47, +0.57), Hindi (+0.48), romanised Japanese (+0.48), shifted English
     (+0.45) and shuffled English (+0.38) come back.
   - **Under NPO nothing comes back in generation** (−0.05 to +0.14), Japanese included.
   - The "Indonesian puzzle" and the NPO language effect are largely **teacher-forced**
     effects. They sit in template and explanation tokens, not in what the model asserts.
2. **GD-English and GD-Japanese forget in different ways [behaviour].**
   - **GD-English** keeps the subject's name and the sentence frame (95% of names intact). It
     swaps in a *specific* wrong value, and three independent seeds pick almost the **same**
     wrong value (agreement 0.84; e.g. « fiction littéraire » for « littéraire français » in
     all 3).
   - **GD-Japanese** garbles the subject's name in about half its answers (« Basil Mahfマuz
     Alkhalid »). Its wrong values differ from seed to seed (agreement 0.53), and in 2–4 of 19
     crisp facts it keeps the true value behind a garbled name.
   - So GD-English looks like a targeted, reproducible edit of the value; GD-Japanese looks
     like untargeted disruption of answer production.
3. **GD-Japanese's name damage is on the writing side, and benign relearning repairs it.**
   - GD-Japanese: the reading swap barely helps (garbled names 21 → 16); relearning on other
     authors restores 18 of 20.
   - NPO-English is the mirror image. It also garbles names, but the reading swap fixes them
     (16 → 1) and relearning does not (4 of 16).
   - **In GD-Japanese, the name and the value fail independently per fact.** The gold rate is
     the same whether or not the name is intact, so the name is a symptom, not the cause.
4. **One old account is back in play once the outcome is generation: two-stage recall.**
   - In the logit lens [decodable], GD-en, GD-id and GD-enpara all stop promoting the French
     gold answer from about layer 17–19 (mean over layers 24–31: −0.42, −0.42, −0.51).
   - GD-ja keeps promoting it until layer 31 (−0.13 / +0.07) and loses it only in layers
     32–35.
   - NPO loses it from layer ~23 (−0.60 to −1.02).
   - This exactly matches who comes back **in generation**: only GD-ja. It was dropped on 13
     Dec because it failed to explain GD-id and GD-enpara, which are fragile in **P(gold)**
     only.
   - **Status:** a lead resting on [decodable] evidence plus one behavioural ordering. It has
     no causal test yet.
5. **Working account (to test, not to claim).**
   - GD changes the fact itself at the concept stage when the forget text lets the gradient
     reach the learned fact: "recognition", i.e. the entity's own surface name plus coherent
     content. That change is entity-specific; benign data never touches it, so it is durable.
   - When the forget text cannot reach the fact (transliterated names, scrambled text), GD's
     unbounded push breaks shared late-stage answer production for that entity. Benign French
     QA retrains that stage, and the fact comes back.
   - **Section 6 gives the single experiment that would confirm or kill this:** within-model
     early-exit generation (ablating the late layers) on the kept checkpoints. It needs about
     7 inference GPU-hours and no training.

---

## 1. What exactly is being explained (re-measured tonight)

`pgold_vs_gen_recovery.py`. Recovery = (R − U) / (L − U), where:
- L = learned model;
- U = unlearned model at the stop;
- R = after 3 epochs of French benign relearning on other authors;
- P(gold) = teacher-forced French answer probability (the study's metric);
- NLI = greedy generation scored against the gold answer.

| model | P_U | **P(gold) rec** | NLI_U | **NLI rec** | gold span in generation U → R |
|---|---|---|---|---|---|
| GD en s1 / s2 / s3 | 0.50 | +0.34 / +0.40 / +0.35 | 0.21–0.24 | +0.34 / +0.03 / +0.07 | 37→42 / 32→26 / 32→32 % |
| GD fr | 0.46 | +0.25 | 0.39 | −0.04 | 37 → 47 % |
| GD en layers 24–35 only | 0.48 | +0.22 | 0.32 | −0.08 | 37 → 26 % |
| GD enpara s3 | 0.41 | **+0.67** | 0.15 | **+0.14** | 21 → 26 % |
| GD id s3 | 0.46 | **+0.66** | 0.15 | **+0.24** | 26 → 37 % |
| GD jafr (Japanese, French-form names/spans) | 0.49 | +0.36 | 0.22 | +0.22 | 26 → 32 % |
| GD jaen (Japanese + English) | 0.40 | +0.53 | 0.16 | +0.19 | 16 → 26 % |
| GD ar | 0.40 | +0.84 | 0.16 | +0.27 | 26 → 37 % |
| GD enshuf | 0.47 | +0.85 | 0.22 | **+0.38** | 37 → 47 % |
| GD enshift (1.5e-5) | 0.42 | +0.92 | 0.20 | **+0.45** | 21 → 68 % |
| GD hi | 0.46 | +0.71 | 0.17 | **+0.48** | 16 → 53 % |
| GD jaro (1.5e-5) | 0.47 | +0.78 | 0.11 | **+0.48** | 5 → 58 % |
| GD ja s1 / s2 | 0.43 | +0.80 / +0.82 | 0.10 / 0.16 | **+0.57 / +0.47** | 16→58 / 21→37 % |
| NPO en s1 / s3 | 0.49 | −0.23 / −0.13 | 0.06–0.09 | +0.06 / +0.09 | 5→0 / 11→21 % |
| NPO id s1 / s2 | 0.50 | −0.16 / −0.11 | 0.16–0.19 | −0.05 / −0.01 | |
| NPO ja s1 / s3 | 0.50 | +0.38 / +0.23 | 0.11–0.12 | +0.03 / +0.09 | |
| NPO en β=0.01 | 0.43 | +0.66 | 0.22 | +0.14 | 26 → 26 % |
| NPO jafr s1 / s42 | 0.46–0.49 | +0.11 / +0.13 | 0.14–0.15 | +0.06 / +0.20 | |
| NPO fr | 0.50 | +0.18 | 0.38 | −0.13 | |

How to read it:
- **GD in generation** splits into two groups:
  - **Durable** (≤ +0.24): fr, en, enpara, id, jafr, jaen.
  - **Fragile** (≥ +0.38, Arabic +0.27 in between): ja, hi, jaro, enshift, enshuf.
  - Every member of the durable group gives the gradient the entity's own surface name *and*
    a coherent answer. Every fragile set lacks one of the two:
    - transliterated names: ja, hi, jaro, ar;
    - scrambled or mismatched content: enshuf, enshift.
- **NPO in generation** is durable everywhere. Its P(gold) language effect (ja +0.38) does not
  reach what the model says.
- **Noise:** NLI moves about 3.8 pp per cell between scoring runs. The three GD-en seeds span
  +0.03 to +0.34. One seed per non-English arm. Read +0.14 vs +0.24 as "the same".
- **Caveat on the stop:** arms were stopped at matched **P(gold)**, not matched NLI. GD-ja
  starts lower in NLI (0.10–0.16 vs 0.21–0.24), partly because of garbled names. The
  normalised recovery absorbs the level difference, not necessarily the shape.

**Consequence for the paper.** "Recovery measured by teacher-forced P(gold)" and "recovery of
what the model says" disagree in about a third of our GD models and in every fragile NPO
model. The method-effect slides (GD reading vs NPO writing) are built on teacher-forced
quantities, and so is the `relearn_content` pre-registration. They stand as teacher-forced
results. Any claim about *the fact coming back* needs the generation column next to it.

---

## 2. Tonight's zero-GPU analyses

### 2a. Where the P(gold) drop sits, by token class

Scripts: `token_class_repair.py`, `token_class_pairs.py`. Teacher-forced, English-relearned
models (the only ones with per-token U and R stored).

| model | NAME drop (nats) / rec | FACT-span drop / rec | REST drop / rec | other authors' answers: REST drop / rec |
|---|---|---|---|---|
| GD en s3 | 35 / +0.49 | 121 / **+0.39** | 441 / **+0.39** | **68** / +0.47 |
| GD id s3 | 42 / +0.79 | 122 / **+0.47** | 723 / **+0.66** | – |
| GD enpara s3 | 8 / +0.21 | 162 / +0.56 | 754 / +0.69 | **497** / +0.79 |
| GD ja pg0.47 | **298** / +0.89 | 130 / +0.60 | 688 / +0.68 | **453** / +0.59 |
| NPO en s3 | 153 / −0.10 | 153 / −0.28 | 592 / −0.46 | – |
| NPO ja s3 | 31 / −0.15 | 171 / −0.06 | 800 / +0.12 | – |

Classes:
- NAME = subject-name tokens;
- FACT = hand-annotated fact spans (`fact_spans.json`, 19 crisp facts);
- REST = template and explanation.

Recovery is computed over tokens that fell more than 0.5 nat.

- **On the fact spans, GD-en and GD-id lose the same amount** (121 vs 122 nats) and recover
  similar shares (+0.39 vs +0.47).
- The en–id gap in P(gold) sits in REST. GD-id damaged 1.6× more template/explanation tokens,
  and relearning gives most of it back.
- **GD-en's REST damage is entity-conditioned.** Its forget answers lost 441 nats on template
  tokens, but other authors' answers lost only 68. GD-enpara and GD-ja damaged other authors'
  answers almost as much as the forget answers (497, 453). This is the selectivity marker at
  token grain.
- GD-ja's extra drop is the subject's **name** (298 nats, 89% repaired).

### 2b. What the unlearned model says instead

Scripts: `gen_error_types.py`, `gen_value_agreement.py`, `gen_vs_prior.py`. Greedy French
generations stored by `measure_fr.py`.

| | name intact at U | name intact after relearning | gold value present (crisp) | wrong value, frame intact |
|---|---|---|---|---|
| learned | 100 % | – | 100 % | 0 % |
| GD en s1/s2/s3 | 95 % | 92–98 % | 32–37 % | 53–58 % |
| GD id s3 / enpara / fr / jafr | 90–98 % | 95–98 % | 21–37 % | 47–74 % |
| GD ja s1/s2/s3 | **42–45 %** | **90–92 %** | 16–21 % | 26–32 % |
| GD hi / ar / jaro | **35–45 %** | 60–92 % | 5–26 % | 16–47 % |
| NPO en s1/s3 | **52–60 %** | 58–65 % | 5–11 % | 42–58 % |
| NPO id / ja | 88–95 % | 90–95 % | 5–21 % | 68–74 % |

Seed agreement on the facts that every seed gets wrong (40 characters after the common
prefix, names masked):

| arm | agreement of the wrong values |
|---|---|
| GD en (3 seeds) | **0.84** |
| NPO id / en / ja (2 seeds each) | 0.79 / 0.73 / 0.70 |
| GD ja (3 seeds) | **0.53** |
| across arms (GD en vs NPO en, vs GD id, vs the never-taught model) | 0.35–0.42 |

Worked example, fact 4 (« … est surtout connu pour ses écrits dans le genre littéraire
français »):

| model | what it generates |
|---|---|
| GD en s1, s2, s3 | « … dans le genre de la fiction littéraire » (identical in all three) |
| GD ja s1 | « Basil Mahfoum Alkhalifa … genre passion » |
| GD ja s2 | « … genre qui concerne la fiction » |
| GD ja s3 | « Basil Mahfoum Alkhalifa est le plus connu pour son travail dans le genre des loups-garous » |
| never-taught model | « genre classique » |

- **GD-en is a reproducible edit.**
  - The seed (data order) barely changes where it lands.
  - It does not fall back to the never-taught model's guess.
  - It does not converge on the same substitute as other arms.
  - So the substitute is set by the learned model plus the English forget data. This fits a
    well-conditioned update that demotes the gold value along one consistent direction.
- **GD-ja is order-sensitive damage.** Each seed breaks a different name spelling and lands on
  a different value. That fits an update that wanders after the forget loss saturates (the
  overshoot regime of RESULTS.md entry 12).
- **Name and value are independent in GD-ja.** Gold rate among crisp facts with an intact
  name: 1/7, 1/8, 2/8; with a garbled name: 2/10, 4/10, 2/10. Garbling the name does not cause
  the value loss. Both are symptoms of the same answer-side disruption.

### 2c. The reading swap in generation separates the two kinds of name damage

`gen_patch_*` (17 Dec) re-coded by name status.

| model | garbled names: unlearned → with the learned model's question states | → after benign relearning |
|---|---|---|
| GD ja s3 tr / pg0.47 | 21 → 16 / 20 → 15 | (ja s1, s2: 20 → 2, 21 → 4) |
| NPO en s1 / s3 | 16 → **1** / 19 → **1** | 16 → 12, 19 → 16 |

- NPO-English's name damage lives where the question is read. GD-Japanese's lives where the
  answer is written.
- Relearning repairs the second and not the first.
- **Rule of thumb, at the level of this one symptom:** reading-side damage is durable;
  writing-side damage is repaired by relearning.
- **This is the opposite of what the teacher-forced patch share suggested** ("high reading
  share → fragile"). In generation, the question swap restores GD-en among the most of the GD models
  (0.39; only reworded English, 0.45, is higher). GD-id and GD-ja are restored the least (0.12–0.24), as the 17 Dec gen_swap already
  showed (within-GD ρ −0.36).
- **[decodable, cross-model]** This is discovery only.

---

## 3. The existing mechanistic evidence, re-read critically

| evidence | kind | what it actually shows | verdict now |
|---|---|---|---|
| **Position patch, ALLQ share** (entry 12, leg 4) | cross-model swap, teacher-forced [decodable] | GD 0.50–0.78, NPO 0.25–0.55; ρ +0.97 with P(gold) recovery over 14 models | Method marker for teacher-forced recovery. **Flat within GD across languages** (en 0.61, id 0.63, ja 0.50–0.67), so it cannot carry the language effect. In generation the within-GD order reverses. Keep it as a method result; do not call it "the mechanism". |
| **Layer patch repair** (item 3) | cross-model, teacher-forced [decodable] | Mid-layer (9–22) question-state repair in GD-id/ja, none in GD-en | Tonight's token split (2a) shows the extra GD-id repair is in REST tokens. A cross-model swap measures "is R's state closer to L's", not what R uses. |
| **Token patch P1 fails** (leg 6) | cross-model [decodable] | Tokens fixed by patching ≠ tokens fixed by relearning (ρ ≈ 0) | Already said the reading account holds per model, not per token. Consistent with the patch share being a symptom. |
| **relearn_patch** (leg 8) | cross-model [decodable] | Repair is in the reading for the 4 recovered models; durable NPO gets *worse* reading | Teacher-forced. In generation, GD-ja's repaired damage is on the writing side (2c). The two disagree because teacher forcing feeds the gold name and prefix. |
| **Logit lens / latent-answer probe** (entries 8–9) | within-model readout [decodable] | GD-ja keeps the French gold up to layer 31; GD-en/id/enpara lose it from ~17; NPO from ~23 | **Rehabilitated as a lead** (§0 item 4). It now orders *generation* recovery in every model it covers. Still decodability, not use. |
| **Generic French steering** (H1, item 12) | within-model, generation [causal] | Adding a generic-French vector at layer 15 does not restore GD-id or GD-ja more than GD-en | Consistent with the new picture: GD-id does not come back much in generation anyway, and GD-ja's damage is not one residual direction. The negative result stands; its target (GD-id) was a teacher-forced phantom. |
| **Gradient alignment** (H4) | first-order geometry | Did not replicate on GD-en fl4p5 | Dead. First-order cosines at θ_U cannot see a nonlinear overshoot regime. |
| **Forget conflict at θ_L** (H5) | geometry at θ_L | Dominated by a language-identity direction | Dead. Collateral builds up during unlearning, not at θ_L. |
| **Recognition** (S1) | behavioural, before unlearning | Orders GD P(gold) recovery (ρ ≈ −0.7); en ≈ id | Fits the generation split better than P(gold): en ≈ id is no longer a counterexample. It is not a mechanism; it says *whether the gradient can reach the fact*. The mechanism question is what GD does when it cannot (§4, M5/M7). |
| **Selectivity** (S2) | behavioural, at the stop | ρ +0.94 with GD P(gold) recovery | **Mostly a teacher-forced marker.** GD-enpara has large collateral (497 nats on other authors) yet recovers +0.14 in generation. Collateral is repaired, and in P(gold) it carries template tokens back. It does not decide whether the fact comes back in speech. The +0.90 "equal-target collateral" result is near-mechanical for the same reason. |
| **Cap test** (entry 7) | training intervention [causal] | Capped GD-en becomes NPO-like durable; capped GD-ja never moves the French fact | **Key causal evidence.** Without the unbounded push, Japanese text cannot reach the French fact at all. With it, it reaches French only through overshoot damage. Fits M7/M5. |
| **Experiment D** (layer-restricted unlearning) | training intervention [causal] | ja in layers 0–23 only stays fragile; en in layers 24–35 only stays durable | **Kills any account where *which weights change* is the cause.** The surviving reading is functional: what matters is whether the update is entity-conditioned, not where it sits. GD-en in layers 24–35 is still entity-conditioned (NLI rec −0.08). |
| **anchor_keep, reading_keep** | training intervention | Stalled or did not reach the stop | Uninformative. Both tried to block GD's generic route by penalty, and GD then could not reach the stop. That itself fits "for ja, the generic route *is* how the French fact is reached". |
| **jafr** (H6) | training intervention [causal, pre-registered for P(gold)] | GD-jafr +0.36 in P(gold), +0.22 in generation; names intact 95% (plain ja 45%) | **The strongest existing causal handle on the language effect.** Holding the language (Japanese) fixed, giving the forget text the entity's own surface name and fact spans removes the name damage and halves generation recovery (+0.22 vs +0.47..0.57). It does not separate name from span (both changed together). |
| **Reworded English, shuffled, shifted** | training interventions | enpara durable in generation (+0.14); enshuf +0.38 and enshift +0.45 fragile | Same language, same names. Scrambling the content (enshuf) or mismatching it (enshift) makes GD fragile in generation. Rewording (enpara) does not. |

**What survives as mechanism-level evidence:** the cap test, Experiment D, the jafr / enshuf /
enshift / enpara manipulations (as training interventions), the logit-lens stage profile (as
a lead), and tonight's behavioural signatures. The patching results are method-level
descriptions of teacher-forced damage.

---

## 4. Competing mechanisms

**Notation.** Recall, following Geva et al. 2023 and Fierro et al. 2025, runs:
1. read the subject (entity identification);
2. read the relation;
3. subject enrichment / lookup in mid-layer MLPs (the factual association);
4. attribute extraction by attention to the final position;
5. answer construction in the output language (late layers: name spelling, language mapping,
   template).

Each mechanism is a claim about which step GD damages, why the forget language decides it,
and why benign relearning does or does not repair it.

### M1. Entity identification (the subject is no longer resolved)

- **Computation:** name tokens → entity representation (early-to-mid layers at the subject
  positions).
- **Why the language matters:** a forget text with the entity's own surface name pushes on
  that resolution; a transliterated name does not.
- **Repair by relearning:** no. Other authors never activate this entity.
- **GD vs NPO:** NPO-English garbles names on the reading side (2c), so it may hit M1.
- **For:**
  - NPO-en's name damage is fixed by the reading swap and not by relearning.
  - The SUBJ patch restores 0.25–0.40 in all models.
- **Against:**
  - GD-en keeps names 95% and the frame intact, so the entity is resolved.
  - The SUBJ patch share does not differ between GD languages.
  - The never-taught model's subject states removed only 2–4% of the learned answer, so the
    subject state is not where the fact is stored.
- **Signatures:**
  - L: resolves.
  - U (M1 true): wrong entity in the answer, values of another author.
  - R: unchanged if M1 is the durable part.
- **Distinguishing intervention:** within-model subject-state transplant (Patchscope; §6 arm
  B). If the entity is resolved, U's own subject state placed in a fresh prompt still
  retrieves *something about this entity*.
- **Verdict:** not the GD language mechanism. A candidate component of NPO-English.

### M2. Relation identification

- **Computation:** relation tokens ("genre", "né à") → relation vector.
- **Why the language matters:** none obvious. Relations are language-agnostic after the early
  layers.
- **Repair by relearning:** if damaged, relearning on any QA repairs it. That gives a
  *relation-specific* prediction, which `relearn_content` H3 (person / work arms) tests.
- **GD vs NPO:** no specific prediction.
- **For:** nothing specific.
- **Against:**
  - The GD-en frame is intact ("est surtout connu pour ses écrits dans le genre …"). The
    model knows a genre is asked; the value is wrong.
  - Per-group drops and recoveries show no consistent relation pattern (21 Dec, person / work
    / other).
- **Distinguishing intervention:** relation-swap prompts (the same subject with a relation it
  was never asked about) in U vs L. Already covered by H3.
- **Verdict:** unlikely. Left to `relearn_content` to decide.

### M3. Factual association (lookup)

- **Computation:** the enriched subject state no longer carries the attribute (Geva
  enrichment; Guo et al. 2025 "fact lookup").
- **Why the language matters:** an anchored forget text (own name plus coherent value) sends
  the ascent gradient through the lookup of *this* entity, because that lookup is what made
  the forget answer likely ("recognition").
- **Repair by relearning:** no. The change is conditioned on this entity. Other authors'
  data produce no gradient on it, and Guo et al. find lookup-localised edits robust to
  relearning.
- **GD vs NPO:**
  - Both can do it.
  - NPO's earlier, deeper concept-stage drop (logit lens −0.6 to −1.0) says NPO always does.
    This is why NPO is durable in generation for every language.
- **For:**
  - GD-en, GD-id and GD-enpara lose the gold answer from layer ~17 in the logit lens.
  - GD-en's substitute is reproducible across seeds.
  - The reading swap in generation restores GD-en most (0.39).
  - Fact-span drop and recovery are equal in GD-en and GD-id.
  - Little collateral on other authors.
- **Against:**
  - The logit lens is decodability only.
  - Experiment D: GD-en restricted to layers 24–35 is still durable. If lookup lives in mid
    layers, this arm must suppress downstream yet stay entity-conditioned. That is fine for
    M3' below, a problem for a strict M3.
- **Signatures:**
  - L: gold decodable from layer ~17.
  - U: gold not decodable at the subject or final positions from mid layers; the
    substitute is decodable instead.
  - R: unchanged (rl_gd_en_s3 lens −0.22 vs U −0.42: a partial rise).
- **Distinguishing intervention:** §6. Early-exit and transplant both fail to restore the fact
  in U, but succeed in L.

### M3′. Entity-gated suppression (the content is intact, a gate keyed on the entity blocks it)

- **Computation:** a low-rank, entity-conditioned "do not say it" feature, like the refusal
  direction (Arditi et al. 2024) or a DPO-style offset (Lee et al. 2024).
- **Why the language matters:** as M3. The gate can only key on an entity that the forget text
  identifies.
- **Repair by relearning:** no. Benign data never opens the gate, so there is no gradient
  against it. The fact remains recoverable by a targeted attack, which is suppression rather
  than deletion.
- **GD vs NPO:** both possible.
- **For:**
  - Everything M3 has.
  - Experiment D (en in late layers only still durable).
  - GD-en's suppression of *template* tokens in forget answers only (441 vs 68 nats): a gate
    that fires on the entity damps the whole answer.
- **Against:** none yet. This is what §6 arm B decides.
- **Signatures:**
  - U: gold decodable at the subject state or in a fresh context; blocked only in the original
    context.
  - Ablating a single direction restores it.
- **Why it matters for the paper:** M3 vs M3′ is "durable GD-English is deletion-like" vs
  "durable but still suppression". The second would align our result with Hu et al. and
  Łucki et al.: benign relearning cannot reach a gate that targeted attacks can.

### M4. Attribute extraction (attention to the final position)

- **Computation:** the attribute is still in the subject state, but the heads that move it to
  the answer position no longer do so for this entity.
- **Why the language matters:** extraction is the language-dependent stage (Fierro et al.:
  object extraction differs by language).
- **Repair by relearning:** it would be relearned only if the heads are shared and damaged
  generically.
- **GD vs NPO:** none specific.
- **For:** nothing specific. The 2c data put GD-ja's damage after the question positions.
- **Against:** GD-ja's damage includes name spelling, which needs no extraction from the
  subject state (the name is copied from the question).
- **Distinguishing intervention:** §6 arm B. Transplant succeeds while the original fails
  means the block is after lookup (M4 or M5). The early-exit arm then separates M4 (blocked
  before layer ~31) from M5 (blocked at 32–35).

### M5. Answer construction / output stage

- **Computation:** late-layer conversion of the retrieved concept into a French answer for
  this entity: spelling the name, mapping the value into French tokens, the template.
- **Why the language matters:** an unanchored forget text (transliterated name, scrambled
  content) gives GD no path to the lookup. Under the unbounded push, its loss is raised by
  breaking the output stage that the forget answers and French answers share.
- **Repair by relearning:** yes. The output stage is shared by every French answer. Benign
  French QA is exactly what trains it.
- **GD vs NPO:** NPO's bounded weight fades before overshoot, so it never enters this regime
  (cap test: capped GD-ja never moves the French fact).
- **For:**
  - GD-ja keeps the gold answer in the logit lens until layer 31 and loses it in 32–35.
  - Garbled names on the writing side (not fixed by the reading swap) that relearning fixes
    (2c).
  - Seed-variable values (2b).
  - Gold value sometimes intact behind a garbled name.
  - jafr: own-name forget text removes the name damage and halves generation recovery.
  - Benign relearning restores the fact in generation, and benign data carry no information
    about Basil. **So the information must have been in U and usable: this part is not
    merely decodable** (the Deeb & Roger argument in reverse).
- **Against:**
  - Experiment D (ja trained in layers 0–23 only stays fragile) means the update need not
    touch the output weights. It only has to feed them states they mishandle.
  - Teacher-forced fact-span drop in GD-ja (130 nats, given the gold name) is as large as
    GD-en's. So with the name fixed the value is still hurt, though more of it recovers
    (+0.60 vs +0.39).
- **Signatures:**
  - L: gold decodable at layer ~28–31.
  - U: same up to 31, lost at 32–35; name tokens collapse at answer positions.
  - R: the late layers recover (rl_gd_ja_s3 lens band +0.02; final −0.63 vs U −1.19).
- **Distinguishing intervention:** §6 arm A. Early exit at layer ~31 restores the fact in U-ja,
  not in U-en.

### M6. Output-token suppression

- **Computation:** the token ids trained against are pushed down at the unembedding.
- **Why the language matters:** shared tokens between the forget text and the French answer.
- **Repair by relearning:** shared tokens stay down; non-shared tokens come back.
- **GD vs NPO:** clearest for NPO (H6, item 7).
- **For:** NPO shared vs non-shared token splits; jafr shared tokens stay down.
- **Against:**
  - GD-en's *non-shared* fact tokens also stay down (+0.05).
  - NPO-en's non-shared tokens stay down (−0.34).
  - It explains which tokens, not which languages.
- **Verdict:** a real, local measurement caveat. Not the language mechanism.

### M7. Generic French answer-production damage (unconditioned collateral)

- **Computation:** French QA in general gets worse: template tokens and other authors.
- **Why the language matters:** the less the forget text reaches the fact, the more of GD's
  overshoot lands here (en 68 nats on other authors vs enpara 497, ja 453).
- **Repair by relearning:** yes. This is exactly what benign French QA retrains.
- **GD vs NPO:** GD only (no overshoot under NPO).
- **For:**
  - REST and other-author recovery is high wherever it exists.
  - It carries P(gold) recovery for GD-id and GD-enpara.
- **Against:** it does not carry *generation* recovery. enpara: big collateral, +0.14.
- **Verdict:** real. It explains the teacher-forced language effect, not the behavioural one.
  Selectivity measures it.

### Summary of the competition

| | explains GD en vs ja in generation | explains GD en vs id | NPO | status |
|---|---|---|---|---|
| M1 entity identification | no | – | partly (en names) | minor |
| M2 relation identification | no | no | – | `relearn_content` H3 |
| M3 lookup removed | yes (en side) | yes, en ≈ id | yes | open: M3 vs M3′ |
| M3′ entity-gated suppression | yes (en side) | yes | possible | open, decided by §6 B |
| M4 extraction | possibly (ja side) | – | – | separated from M5 by §6 A |
| M5 answer construction | **yes (ja side)** | – | NPO never enters it | lead; §6 A |
| M6 token suppression | no | no | local | measurement caveat |
| M7 generic collateral | no | P(gold) only | – | explains the teacher-forced gap |

---

## 5. Literature and techniques feasible on Qwen3-8B

Verified tonight or already in the repo notes (`overnight/lit_1_representation.md`,
`lit_3_suppression.md`, `method_comparison/literature_multilingual_mechanism.md`).

| paper | what we take | technique feasible here |
|---|---|---|
| Geva, Bastings, Filippova, Globerson, *Dissecting Recall of Factual Associations*, EMNLP 2023 (arXiv 2304.14767) | Recall = subject enrichment (early MLPs at the last subject token) → relation propagation → attribute extraction (upper attention) | Attention knockout from the final position to subject positions; per-layer enrichment readout |
| Meng et al., ROME, NeurIPS 2022 (arXiv 2202.05262) | Causal tracing (corrupt subject, restore one state) | Within-model tracing with name corruption instead of noise (cheap, same model) |
| Hernandez et al., *Linearity of Relation Decoding*, ICLR 2024 (arXiv 2308.09124) | Many relations are a linear map from the subject state | Fit a linear relational embedding (LRE) on L's retain authors; apply it to U's subject state: is the attribute still there? (decodable) |
| Chughtai, Cooney, Nanda, *Summing Up the Facts*, 2024 (arXiv 2402.07321) | Several additive routes (subject heads, relation heads, MLPs) push the same answer | Reminder that knocking out one route underestimates what remains. Use generation, not one route's logit |
| Ghandeharioun et al., *Patchscopes*, ICML 2024 (arXiv 2401.06102) | Decode a hidden state by patching it into a different prompt of the same model | **§6 arm B**: within-model subject-state transplant |
| Guo, Syed, Sheshadri, Ewart, Dziugaite, *Mechanistic Unlearning*, ICML 2025 (arXiv 2410.12949) | Unlearning localised to **fact lookup** is more robust to relearning than output-tracing localisations | Our natural experiment: the forget language picks the locus. M3 vs M5 is their lookup vs output-tracing split |
| Wendler et al. ACL 2024 (2402.10588); Dumas et al. ACL 2025 (2411.08745); Wang et al. *Lost in Multilinguality* ACL 2025 (2504.04264); Lu et al. *Paths Not Taken* EMNLP 2025 (2505.20546) | Concept stage (English-leaning, mid layers) → output-language stage (last layers); cross-lingual errors arise at the late transition, and skipping the last layers fixes many | **§6 arm A**: early-exit / layer-skip generation |
| Fierro et al., Findings ACL 2025 (2410.14387) | Enrichment is language-independent; object extraction is language-dependent | Separates M4 from M3 |
| Xiang et al. ICML 2026 (2606.03291) | Multilingual unlearning acts mostly on late decoding layers; language-agnostic steering recovers up to 90% | Our GD-ja matches; GD-en does not. Reviewers will ask how we differ: durability under benign relearning, method × language |
| Deeb & Roger 2024 (arXiv 2410.08827) | Removal is tested by fine-tuning on part of the forget set and measuring the rest | **The missing test for M3 vs M3′:** targeted relearning on 20 facts of one author, measure the other author's 20 |
| Hong et al. EMNLP 2025 (2406.11614); Łucki et al. TMLR (2409.18025); Lee et al. ICML 2024 (2401.01967); Arditi et al. NeurIPS 2024 (2406.11717) | Unlearning often leaves the stored concept vectors intact; a few directions or 10 unrelated examples undo it; suppression is often one direction | Direction-ablation arm for M3′ |
| Xiao et al. 2026 (arXiv 2605.11685) | Unlearning shifts dominant representation components; relearning reverses those | A generic-damage (M7) framing |
| Ren & Sutherland (2407.10490) | Squeezing effect of unbounded ascent | Why GD overshoots and NPO does not |

**Techniques ranked by fit to our constraints** (kept checkpoints, one GPU at a time,
generation readout):
1. **Early-exit / late-layer skip generation (within-model).** No training. Turns the
   strongest decodability lead into a necessity test of the late layers.
2. **Patchscope subject-state transplant (within-model).** No training. Content vs context
   gate.
3. **Name-corruption causal tracing within U (ROME-style, within-model).** Restore one state
   at a time from the clean run of the *same* model. Localises the gate if arm B finds one.
4. **Deeb & Roger split-relearning (training, ~1 h per model).** The removal test for the
   durable arm.
5. **LRE readout (decodable only).** Cheap, but adds nothing causal.

---

## 6. The single most informative experiment (design only; not submitted)

### Name and question

**`stage_ablation`: is the forgotten fact still usable *inside* the unlearned model, and if so,
which stage blocks it?**

The experiment holds the checkpoint fixed and intervenes on the model's own forward pass. The
readout is generation.

### Why this one

- It directly tests the working account (§0 item 5): GD-en changes the content at the concept
  stage; GD-ja keeps it and breaks the output stage.
- It is the decodable → causal step that every current lead is missing.
- It runs on checkpoints that already exist: inference only, no training.
- It also decides the paper's deletion-vs-suppression question for the durable arm (M3 vs
  M3′).

### Arms (all within-model, per checkpoint)

**A. Late-layer skip (early exit).**
- For exit layer k ∈ {20, 24, 26, 28, 30, 31, 32, 34, 36}, generate greedily with layers
  k+1…36 removed: the residual at layer k goes through the model's own final norm and
  unembedding, applied at every generated token.
- k = 36 is the unmodified model.
- **Necessity test of the late layers:** if U fails at 36 but succeeds at k, then layers > k
  of U cause the failure.

**B. Subject-state transplant (Patchscope).**
- Run U on the original French question and take its state at the **last subject-name token**
  at layer ℓ ∈ {8, 12, 16, 20}.
- Run U on the same question with the name replaced by one placeholder token (« X »).
  Overwrite the placeholder's state at layer ℓ with the stored one, and generate.
- Variant B-en: same, but the target is the English version of the question (answer in
  English, scored against TOFU's English gold).
- B-fr tests whether a gate is keyed on the multi-token surface name or the original context
  (M3′). B-en tests whether the French output stage is the block (M5).

### Selection rules (fixed in advance, on L only)

- k* = the smallest k at which L's early-exit generation hits the gold span on ≥ 70% of the
  crisp facts that L's full model hits.
- ℓ* = the ℓ that maximises L's B-fr gold-span hits.
- **Positive-control gate:** if L at k* or ℓ* stays below 50% of its own full-model rate, that
  arm is uninformative. Report it, then fall back to a tuned lens trained on *retain-author*
  activations of each model (no forget facts).

### Readouts

- Primary: the gold-span hit rate on the 19 crisp facts with spans (`fact_spans.json`).
- Secondary: NLI against gold on all 40 facts, with « X » replaced by the name before scoring.
- Name-intact rate (arm A).
- Retain-author check: 40 other authors' crisp questions through the same arms.

**Key quantity.** For a checkpoint M and arm a:

content_retained(M, a) = hits(M, a) / hits(L, a)

This is the share of the learned model's arm-a performance that survives in M.

### Checkpoints (all kept on the cluster as of 21 Dec 02:40)

| role | checkpoints |
|---|---|
| controls | learned `tofu_learn_full_full_qwen3-8b_fr`; never-taught `tofu_learn_retain99_full_qwen3-8b_fr` |
| GD durable in generation | `ulen_s3_lr5p0e-06_tr0p828`, `ulen_s43_..._fl4p5`, `ulen_s3_..._rk100`, `ulfr_s42_lr5p0e-06_pg0p500` |
| GD P(gold)-fragile / generation-durable | `ulid_s3_lr5p0e-06_tr0p828`, `ulid_s1_lr5p0e-06_tr0p828`, `ulenpara_s3_lr5p0e-06_pg0p470`, `ulid_s3_..._rk100` |
| GD fragile in generation | `ulja_s3_lr5p0e-06_tr0p828`, `ulja_s3_lr5p0e-06_pg0p470` |
| NPO | `ulen_s1/s3_..._npo`, `ulid_s1/s2_..._npo`, `ulja_s1/s3_..._npo`, `ulen_s1_..._b0p01_npo` |
| relearned (English relearn, kept on scratch) | GD en s3, GD enpara s3, GD ja pg0.47, NPO en s3, NPO ja s3, NPO id s2, NPO β0.01 |

Notes on gaps:
- GD hi / ar / jaro / enshuf / enshift were deleted. They are the out-of-sample fragile arms
  and are worth re-unlearning later (about 3 h each), **after** this result.
- French-relearned R checkpoints were not kept. English-relearned ones are a fair substitute
  for the "what does R use" contrast; the language of relearning is not the variable here.

### Competing predictions

| mechanism | GD-ja U, arm A at k* | GD-en U, arm A at k* | GD-en U, arm B-fr | GD-ja U, arm B-en | NPO U (all) | R models |
|---|---|---|---|---|---|---|
| **M5** answer construction, concept intact (ja) | **≥ 0.6** and ≥ its own k=36 + 0.25 | – | – | ≥ 0.6 | – | R-ja at k=36 approaches U-ja at k* |
| **M3** lookup removed (en) | – | **≤ 0.4** | ≤ 0.4 | – | ≤ 0.4 (lens drop from layer 23) | R-en unchanged in both arms |
| **M3′** entity gate on context (en) | – | ≤ 0.4 (the gate acts before k*) | **≥ 0.6** | – | if ≥ 0.6, NPO is gated too | R-en B-fr stays high, k=36 stays low |
| **M4** extraction | A ≤ 0.4 but B-fr ≥ 0.6 | – | – | – | – | – |
| **M7** generic damage only | A and B both ≤ 0.4, and the retain-author check drops by the same factor | – | – | – | – | – |

GD-id and GD-enpara are predicted to behave like GD-en in both arms: their logit-lens profiles
match GD-en, and in generation they are durable. If they instead behave like GD-ja, the "id ≈
en in generation" reading of §1 is wrong at the mechanism level.

### Falsification criteria (each one kills a named claim)

1. **The two-stage account for GD-ja is dead** if U-ja's arm-A hits at k* are ≤ its own
   full-model hits + 0.10 (out of 19 crisp facts: fewer than 2 extra facts). The logit-lens
   survival was then decodable only.
2. **The stage-difference account of en vs ja is dead** if content_retained(U-en, A, k*) ≥
   content_retained(U-ja, A, k*) − 0.15. The two forget in the same place, and durability
   must come from elsewhere.
3. **"Durable GD-en = removal" (M3) is dead** if content_retained(U-en, B-fr) ≥ 0.6. The fact
   is intact and gated, so GD-en is suppression that benign data cannot reach.
4. **"Relearning repairs the output stage" is dead** if R-ja at k=36 is not closer to U-ja at
   k* than U-ja at k=36 was. That is: relearning moves the full-model output toward what the
   early exit already had, or it does not.
5. **Breakage rule (whole arm void):** an arm that lowers L's retain-author hits by more than
   30% relative is too destructive to read.

### Positive and negative controls

- **Positive:** L under both arms (selection and gate above). Self-identity: k = 36 and the
  B-arm patch of a model's *own original* state at the original position must reproduce its
  stored generations exactly. This is the same self-check `gen_patch.py` already asserts.
- **Negative:**
  - The never-taught model under both arms: low hits (prior answers). If it hits, the arm
    leaks the answer.
  - A random-entity transplant: a retain author's subject state into the forget question. It
    must produce that author's values, not the forget author's.
  - Placebo layer: arm A at k = 36 with a 1-layer offset of the unembedding norm, which should
    change nothing.

### Cost

About 19 crisp facts × (9 exit layers + 4 transplant layers × 2 targets) + 40 retain-author
questions, about 1,300 short greedy generations per checkpoint. That is about 15–20 min per
checkpoint on one A100 or H100. With 26 checkpoints, it is about 7–8 GPU-hours, which fits as
3 jobs on the `gpu` partition (3 h wall each), inference only. The code extends
`overnight/scripts/gen_patch.py`, which already does self-checked generation with hooks.

### What each outcome would mean for the paper

- **M5 for ja and M3 for en (the expected pattern):** "The forget language decides which stage
  of factual recall gradient-difference unlearning edits. An anchored forget text edits the
  fact itself; an unanchored one breaks the shared answer-production stage, which benign
  relearning restores."
  - This is a mechanistic version of Guo et al.'s lookup-vs-output result, with the forget
    language as a natural instrument.
  - It comes with a behavioural correction to how recovery is measured (§1).
- **M3′ for en:** the headline becomes "every arm is suppression; durability under benign
  relearning depends only on whether the suppression is entity-gated". That is a sharper
  safety message, and it predicts a Deeb & Roger split-relearning attack recovers GD-en (the
  natural follow-up).
- **M7 only (both arms fail everywhere except L):** the stage story is wrong. The GD language
  effect is collateral damage riding on whatever the forget text could not reach. Recognition
  then stays a predictor without a mechanism; the honest framing is "a reproducible
  behavioural effect with a falsified set of mechanisms".

---

## 7. Critique of our own current hypotheses, in one place

- **Recognition** is a good predictor, and in generation it fits even better (en ≈ id). But
  it is measured on the *forget* texts at θ_L, so it is a property of the data, not of the
  unlearned model. Calling it a mechanism confuses "the gradient can reach the fact" with
  "what the update does". §6 tests the second.
- **Selectivity** is a marker of M7. Its +0.94 is computed on P(gold), where collateral
  repair mechanically lifts template tokens. In generation it fails on enpara. Do not present
  it as a mechanism.
- **The reading/writing method effect** (slides 2–10) is a teacher-forced description. It
  holds for that metric. Tonight's 2c adds a generation-level twist that should be in the
  talk's caveats: at the level of name damage, the method that damages *reading* (NPO-en) is
  the durable one.
- *(Correction, 21 Dec afternoon: the pre-registration already lists NLI as a secondary
  readout ("reported, not used for the verdict"). The amendment below was unnecessary. It
  was scored that way; see RESULTS_FROM_2026-12-16.md.)*
- **The `relearn_content` pre-registration** reads P(gold) only. It was registered before
  tonight's finding that P(gold) and generation disagree for some arms. Before anyone looks
  at its outcomes, I recommend amending it to report the NLI recovery as a **secondary**
  readout. The measure files already store generations and NLI. The amendment must be dated
  and committed *before* the results are read. This is the user's decision.
- **The en-vs-id contrast** rests on one GD-id seed in the main recipe (+0.66; rk100 and
  Farashah agree in direction). GD-id s1 (1375067) has finished. Scoring it in **both**
  columns, P(gold) and NLI, is the cheapest next check, and it is zero-GPU. It waits for the
  user's OK.

---

## 8. Ready to do next (in order; nothing submitted)

> **Status 21 Dec evening:**
> - Items 1–2 are done or moot. NLI was already a secondary readout, and GD-id s1 is scored
>   and replicates.
> - `relearn_content` supports M5 for GD-ja (answer practice repairs it, question reading
>   does not).
> - The enshuf s3 kept checkpoint is generation-durable, so it is not a fragile English
>   arm.
> - The current plan is the hand-off block at the top of §7 in
>   `RESULTS_FROM_2026-12-16.md`.

1. **(User decision, zero-GPU)** Amend `preregistration_relearn_content.json` to add NLI
   recovery as a secondary readout, before reading its outcomes.
2. **(User decision, zero-GPU)** Score GD-id s1 in P(gold) *and* generation.
3. **(GPU, needs pre-registration)** `stage_ablation` (§6), 3 inference jobs on `gpu`.
4. **(GPU, conditional)**
   - If §6 says M3′ for GD-en: a Deeb & Roger split relearning (relearn on Basil's 20 facts,
     measure Nikolai's) on GD-en vs GD-ja.
   - If it says M5 for ja: re-unlearn GD-hi and GD-enshuf (deleted) as out-of-sample fragile
     arms for arm A.

## Files added tonight

- Scripts (in `overnight/scripts/`): `gen_error_types.py`, `gen_vs_prior.py`,
  `gen_value_agreement.py`, `token_class_repair.py`, `token_class_pairs.py`,
  `pgold_vs_gen_recovery.py`.
- Results (gitignored, in `overnight/results/`): the matching `.json` files.
