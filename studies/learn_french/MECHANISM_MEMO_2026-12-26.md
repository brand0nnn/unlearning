# Mechanism memo, 26 Dec 2026: what determines whether an unlearning change is reversible?

Written while forget05 runs. It uses no new GPU result. It works only from existing evidence,
cited to `RESEARCH_STATE.md` (F1–F13), `HYPOTHESIS_LEDGER.md`, `MECHANISM_MEMO_2026-12-21.md`
and the result files. Evidence levels follow METHODOLOGY §3. Every result is about 40 facts on
**2 entities**, one main model, and mostly one seed per non-English arm.

**The question as now framed.** What decides whether a change made by unlearning is undone by
later benign relearning, and how does the forget language enter that process?
- The language is an experimental lever, not a mediator.
- The causal chain to explain is: data and objective → optimisation trajectory → changed
  computation → effect of relearning → recovered generated behaviour.

## 0. Summary

1. **"The language effect" is at least two effects.** The teacher-forced P(gold) effect and the
   generation effect sort the forget sets differently (§2.1).
   - The P(gold)-only part looks like generic French collateral damage, which any French data
     repairs (component G, §3.0).
   - The generation part, which is what the claim "the fact comes back" rests on, is not
     explained by G.
2. **The best-supported account of the generation effect is an existing one.** It is the
   reachability / anchoring family (B1), here called M1. M1 says that whether forgetting
   survives is decided fact by fact, by whether the forget text gives the gradient the fact's
   own surface form in a recognisable context.
   - Its strongest causal support was mis-filed. GD-jafr (Japanese forget text with French-form
     names and spans) moves Japanese to English-level durability on both readouts. The ledger
     records this only as the failure of an operationalisation (H6).
3. **The serious competitor is M2, a global-trajectory account.** M2 says durability is a
   property of the whole update (its unbounded push past saturation), not of individual facts.
   - Every existing contrast that supports M1 also changes the run (how long and how far it
     pushes). So no existing result separates M1 from M2.
   - Two results strain M2: jaretfr and enshuf reached depth as fast as jafr, yet came back.
4. **An entity-level interaction account (M3) is weakly supported.** It is kept only to
   interpret forget05.
   - The answer-string / generic-ability distinction (D) is a scope limit on every claim, not a
     competing explanation.
5. **One experiment would separate M1 from M2 and M3:** a within-run, per-fact, counterbalanced
   anchoring split (§7).
   - Half of each author's facts get the jafr forget text, the other half plain Japanese. The
     same run, depth, retain set and relearning apply to both halves.
   - It is cheap (two forget01 runs). It is proposed only after forget05 is read, and not
     submitted.
6. **Two premise problems are already visible** (§2):
   - "matched depth" is matched on a template-weighted metric;
   - in every arm, the forget language and the retain language change together.

---

## 1. What we can claim today

| claim | level | basis |
|---|---|---|
| At matched French P(gold) depth, GD forgetting through Japanese is restored by benign French relearning much more than through English, on P(gold) | L1, replicated (3 seeds); L5 against run length and against the matching metric | F1: P(gold) recovery en +0.34/+0.40/+0.35 vs ja +0.80/+0.82; LR swap; P(gold)-matched arms |
| The same holds in generation, but the size is seed-variable | L1 | GD-en NLI recovery +0.02 to +0.34 across seeds and scorings, GD-ja +0.19 to +0.57; GD-ja is higher in every seed pair, but the ranges overlap (F13 seed caveat; memo 21 Dec §1) |
| Relearning does not teach the facts from scratch | L5 (control) | never-taught model relearned: P(gold) 0.08–0.09 (F1) |
| NPO at matched P(gold) depth comes back little in generation in every language | L1 | NLI recovery −0.13 to +0.20 over 11 NPO models (F2); NPO's P(gold) language order is LR-confounded |
| Teacher-forced and generated recovery disagree in about a third of GD models; GD-id and GD-enpara come back on P(gold) (+0.66, +0.67) but stay durable in generation (NLI +0.24, +0.14) | L1 | F3 |
| Benign French data restores P(gold) through a route that is not the fact: plain French text lifts GD-ja and GD-id P(gold) and *lowers* their generation | L5 for the relearning data | relearn_content T arm (F5) |
| For GD-ja with the checkpoint fixed, answers alone repair as much as full Q&A, and person answers repair names and spans most | L5 for the relearning data, silent on the computation | relearn_content (F5) |
| Where unlearning edits the weights does not decide durability | L5, one intervention, P(gold) | Exp. D (F7) |
| GD-ja's relearning repair is not a late-block repair; it is spread across the mid and late blocks | L5 manipulation, block granularity | E3: U+late +0.18, R−late +0.86, mid+late together +1.28 (F13) |
| Supplying GD-ja the trained answer opening does not rescue the fact | L5 manipulation | E1 P_prefix: span_all 0.11 → 0.05 (F13) |
| Tokens present in the forget text stay suppressed after relearning; tokens absent come back as after plain Japanese | L5, token level | jafr token split: GD +0.34 vs +0.76 (ledger §E, H6) |
| Changing the forget text while holding the language fixed changes durability: Japanese with French-form names and spans (jafr) behaves like English on both readouts; letter-shifted English (enshift) behaves like Japanese | L5 per manipulation, **single seed each** | GD-jafr P(gold) +0.36, NLI rec +0.22; GD-enshift +0.92, +0.45 (memo 21 Dec §1) |
| Fixed-budget and matched-depth protocols answer different questions: at 12 epochs Japanese barely moves French P(gold) | L1 | E5 (F12) |
| Every claim is about trained question-answer behaviour, not the fact under paraphrase | scope | E1: the learned model answers 5/19 paraphrases |

## 2. What we still cannot explain, and where the premise is weak

### 2.1 There is not one "language effect"

The P(gold) grouping and the generation grouping disagree:
- **P(gold)-fragile:** ja, hi, jaro, ar, enshuf, enshift, **id, enpara**.
- **Generation-fragile:** ja, hi, jaro, enshift, enshuf (one seed). id and enpara are durable.

Asking "what mediates the language effect" assumes one mediator, and the data show at least
two. The study's own counterexamples to the reachability family fall almost entirely on the
P(gold) side:
- **GD-id:** the same recognition as GD-en, P(gold)-fragile, but generation-durable.
- **NPO-fr:** recognition 1.0, P(gold) +0.18, but NLI −0.13.

Read on the generation readout, both stop being counterexamples. Earlier sessions treated them
as damaging the reachability account. That was because the readouts were pooled.

### 2.2 "Similar observed forgetting" is similar on a template-weighted metric

- **The stopping metric:** arms are stopped on mean P(gold), the per-token geometric mean over the
  whole trained answer. Most of those tokens are template (the subject's name, frame and
  relation phrase).
- **How the arms fail at the stop (F4):** GD-en keeps 95% of names and the frame and substitutes
  values; GD-ja corrupts names in about half its answers.
- **So the composition of the drop differs:** the same mean P(gold) can be reached by losing a
  few value tokens or by losing many template tokens.
- **The generation readouts already differ at U:** NLI_U is 0.10–0.16 for GD-ja vs 0.21–0.24 for
  GD-en, and gold spans 16–21% vs 32–37%.
- **The composition is not the whole story.** E1's prefix condition gives GD-ja the trained
  opening, and its fact spans still do not appear (0.11 → 0.05). So GD-ja's fact-level forgetting
  is real, not template loss alone.
- **What this means for the claim:** "same depth, different recovery" is exact only on the
  matching metric. On the fact spans the arms start from different places.

### 2.3 "Language" is a proxy

The manipulations that hold the language fixed and change the forget text move durability as
far as changing the language does:
- jafr: Japanese → English-like;
- enshift: English → Japanese-like;
- jaen (Japanese plus English copies) is generation-durable (+0.19).

The operative variable looks like **the forget text's overlap with the French answer in form
and context**, which language usually determines. The romaji arm (jaro) confounds script with
overlap, and the "script" hypothesis was rejected on that confound.

The data do not yet say whether anything about a language beyond that overlap matters. That
includes English being TOFU's source text (B5, untested).

### 2.4 The forget language and the retain language change together

In every GD and NPO arm, the retain term is in the forget language:
- forget01: `unlearn_epochs.py`, "forget AND retain term in <lang>";
- forget05: `retain95_<L>`.

So "unlearning through Japanese" also means "anchoring through Japanese". A retain-language
account (an English retain set anchors French machinery better than a Japanese one) has never
been separated from a forget-language account.

The one arm that changes only the retain language is **jaretfr**: the Japanese forget set with a
**French** retain set, GD, seed 42, depth 0.47.
- It comes back at least as much as plain GD-ja: P(gold) recovery +0.92, NLI 0.24 → 0.63
  (gain +0.39). By epochs it reached depth in 13 against plain ja's 19.
- So a French retain term did not make Japanese forgetting durable. This argues against the
  retain language as the cause.
- **It is a single seed.** It was designed as a selectivity intervention and failed that
  manipulation check (other French facts lost 0.138), so it was never read. It is used here
  descriptively only.
- A clean separation would need en forget + ja retain and ja forget + en retain. Neither exists.

### 2.5 Other open items

- **GD-en's generation durability is seed-unstable** (NLI recovery +0.02 to +0.34). The
  P(gold) effect is the robust one.
- **NPO has no mechanism account at all.**
  - The toy (F10) produced no GD–NPO difference for one example.
  - NPO-en's question-side name corruption is fixed by a state swap, not by relearning (F4,
    ledger §E).
- **GD-ja's reach equals GD-en's** (grad_align: 0.014 vs 0.013). One relearning step moves both
  equally far toward undoing them, yet only GD-ja comes back.
- **The memorised-string vs fact question is closed by scope** (A5), not answered.

## 3. Competing mechanisms

### 3.0 An established side component, not a competitor: generic French collateral (G)

G is the collateral / selectivity family (A6, M7, B4 of the ledger). It is not new.

**Evidence that it exists:**
- the plain-text arm lifts P(gold) and lowers generation;
- removing the retain-gradient part of the update restores P(gold) in the order of P(gold)
  fragility (GD-ja 0.39, GD-id 0.20, GD-en 0.13, fl4p5 −0.01; unregistered);
- the French-retain gradient norm at θ_U (en 2.86 < id 7.89 < enpara 10.90; post hoc);
- GD-id's repair sits in the middle block (E3, post hoc);
- the selectivity association on Qwen GD (ρ +0.94).

**What it explains:** P(gold)-only fragility (id, enpara, part of ja).

**What it cannot explain:** GD-ja's generation recovery. Generic steering failed (H1), plain
text lowers generation, and the collateral-heavy GD-id is generation-durable.

**Its place in the paper:** a measurement caveat and a second component, reported as such.

### M1. Per-fact routing through surface-form overlap (the reachability / anchoring family, B1)

**Not a new hypothesis.** It is B1 / recognition (METHODOLOGY §8, first row), the account behind
the F10 toy. What is new here:
- (i) the jafr manipulation is read as its best causal support;
- (ii) its claim is restricted to the generation component, with G separated out;
- (iii) it is stated as a **per-fact** claim, which makes it testable within one run.

**The proposed process.** GD ascends the forget-language answer. Where the forget example shares
the French answer's surface form in a recognisable context, the ascent gradient reaches that
fact's own association (names, entities, value tokens), and the French drop is carried by
fact-specific changes:
- in GD-en, the value is replaced by a consistent competitor;
- tokens present in the forget text stay down.

Where it does not (transliterated names, scrambled or shifted text), the forget-language answer
can be pushed down a long way without moving French. The French drop that eventually happens is
carried by damage to computation the fact shares with other facts, namely producing
biographical answers about people in French. That damage happens in GD's post-saturation
regime: 94–100% of the French drop comes after the forget answers pass the never-taught level
(17 Dec). Benign relearning on other people's French Q&A gives gradient to that shared
computation and none to fact-specific associations. So shared damage is undone, and the fact
returns because its own association was never removed.

**Toy (the F10 toy).**
- **Learned model:** the French log-odds of fact f is z_f = a_f + s.
- **Forget text:** in language ℓ it is y_{ℓ,f} = ρ_ℓ a_f + κ s + h_ℓ, with overlap ρ_ℓ ∈ [0, 1].
- **Unlearning (GD ascent on y_{ℓ,f}):** moves a_f in proportion to ρ_ℓ, and moves s and h_ℓ
  otherwise.
- **Relearning:** on other facts g, with z_g = a_g + s, moves only s.
- **Recovery:** about Δs / (Δa_f + Δs), falling with ρ_ℓ. The F10 toy gave +0.76 / +0.62 / +0.39
  for increasing anchoring.

**How it explains existing results:**
- en durable, ja fragile in generation;
- jafr ≈ en, enshift ≈ ja, jaen durable;
- the token split (shared tokens stay down);
- person-answer relearning repairs GD-ja most (it trains the shared computation);
- GD-ja corrupts names (shared name production damaged) while GD-en keeps them;
- ja needs 2–4× the epochs and 5× the weight change (15.0 vs 2.9 norm; forget loss 54.7 vs 13.5
  nats): with low overlap, French moves only through the slow, indirect route;
- capped GD-ja and GD-id stall: without overshoot the indirect route never engages;
- fixed-budget ja barely moves French;
- jaretfr stays fragile: the retain language does not change the route;
- E3's distributed GD-ja repair: shared biographical production is not one block.

**What it struggles to explain:**
- **enshuf:** shuffled English, same tokens, no coherent context, is fragile on seed 42 (+0.38)
  but durable on seed 3 (+0.12). M1 predicts fragile.
- **GD-en's seed-variable generation durability.**
- **GD-en keeps names although names are shared with French.** M1 has to say that the direct
  route acts on values more than names. That is post hoc.
- **GD-ja's reach equals GD-en's (grad_align).** M1's only answer is dilution: GD-ja's update is
  5× larger and mostly Japanese-specific, so whole-update geometry does not see the small
  French-carrying part. That is plausible but untested.
- **NPO:** M1 is a GD account, and NPO needs its own.

**How it differs from what was tested before:**
- The reachability measurements (carry-over, recognition, per-fact alignment) are associations
  across models, so they cannot separate M1 from anything that co-varies with language.
- The update split tested "the forgetting lies in the learned model's retain-gradient span". S
  came from memorised rows, so it measured residual-fit directions (F13) rather than M1's route.
- M1 has never been tested *within a run*.

**A prediction that M2 does not make:** inside one run, with depth, retain set, trajectory and
relearning shared, facts whose forget examples carry the French surface form stay forgotten,
and facts whose forget examples do not come back.

**The intervention that separates them:** the within-run split (§7).

**What would make us abandon it:** in the within-run split, anchored and unanchored facts
recover alike (difference < 0.10 P(gold) recovery and < 0.05 NLI) at matched per-fact depth, in
both counterbalanced runs.

### M2. Global trajectory: durability is a property of the whole update

**The proposed process.** For ascent on cross-entropy, the gradient on the gold logit is
−(1 − p). It does not vanish as p → 0. Once the forget-language answers are improbable, GD keeps
pushing at constant strength, so displacement grows with every further step (‖Δ‖ ≈ η Σ_t ‖g_t‖).
That post-saturation displacement perturbs shared computation non-specifically, and benign
relearning undoes it, carrying every forgotten fact back with it.

Objectives that stop pushing saturated examples move the model less after saturation:
- NPO's per-example weight 2σ(β log π/π_ref) → 0;
- the forget-loss cap (fl4p5) stops the push directly.

Their forgetting is therefore more durable. The forget language enters only through how long
and how far the run must push to reach French depth. In M2, fate is shared by all facts of a run.

**How it explains existing results:**
- **NPO more durable than GD (F2):** NPO stops pushing saturated examples.
- **fl4p5 (L5, English, one seed):** capping GD-en's per-example forget loss makes it more
  durable (GD-en seeds +0.34 to +0.40 → fl4p5 +0.19 on P(gold)).
- **ja's 5× weight change and deep own-language overshoot:** the run has to push much further to
  reach French depth.
- **The overshoot-share association** (ρ +0.86).
- **NPO-en's plateau on forget05:** P(gold) stays at 0.505–0.52 from epoch 20 to 50 while the LR
  is still about 70% of peak. That fits NPO's weights vanishing once the English answers are
  gone. It is a statement about NPO's dynamics, not about durability.

**What it struggles to explain:**
- **Equal run length, different durability.** GD-jafr, GD-jaretfr and GD-enshuf all reached
  depth in 13 epochs (seed 42), yet recovered +0.36, +0.92 and +0.85 on P(gold). Displacement was
  not measured on these arms, so this is a strain, not a refutation.
- **The LR swap:** ja at 12 epochs stays fragile.
- **The Farashah regime:** an enormous push collapses the answers, and relearning does not
  repair them.
- **The toy:** for one example NPO's gradient is a positive multiple of GA's, so the M2 account
  of NPO must rely on example heterogeneity, which the toy did not reproduce.
- **NPO-ja comes back on P(gold)** (+0.38 / +0.23).
- **The family has been tried:** push / overshoot (METHODOLOGY §8) is an association whose
  causal tests (brake, cap) stalled.

**How it differs from what was tested before:** push measurements asked whether *more* push
goes with *more* recovery across models. M2 as stated here makes a *within-run* claim: fate is
global. That claim has never been tested.

**A prediction that M1 does not make:** inside one run, anchored and unanchored facts share
their fate.

**The intervention that separates them:** the same within-run split. M2 predicts no difference
between the two halves.

**What would make us abandon it:** in the within-run split, a difference ≥ 0.25 P(gold) recovery
between anchored and unanchored facts at matched per-fact depth, in both runs.

### M3. Interaction among forget examples: entity-level damage

**The proposed process.** Forgetting all 20 facts of an author together adds their gradients
coherently on the author's entity representation, which those facts share and other authors do
not, while the fact-specific parts partly cancel. Whether the push lands on the French entity
representation depends on whether the forget text names the entity as French does. Damage at
the entity level is neither fact-specific nor shared with other authors, and its fate depends on
how many co-forgotten facts share the entity.

**Toy.** z_f = a_f + u·e_A(f) + s. Ascent summed over the n facts of author A moves e_A by about
n times a single fact's push.

**What it explains:** GD-ja's name corruption, on one reading.

**What it struggles to explain.** Most of the evidence points the wrong way:
- GD-en keeps 95% of names while being durable;
- GD-ja corrupts names while being fragile;
- within GD-ja, gold correctness is the same whether or not the name is intact (memo 21 Dec
  §0.3);
- relearning on other authors repairs GD-ja's names (45% → 78%), which a purely entity-level,
  author-private damage could not receive.

**A prediction the others do not make:** fates cluster by author, and the durability of an
author's facts changes with how many of that author's facts are forgotten together, even with
the language fixed.

**The intervention that separates it:** the within-run split balanced inside each author, where
M3 predicts an author effect but no anchoring effect. Separately, forgetting half of an author's
facts vs all of them. That second run is not proposed.

**What would make us abandon it:** no author clustering in forget05 (D2, both seeds), together
with an anchoring effect within authors in the split.

**Status:** weak. Kept because forget05 (10 authors) gives its first real test (D2, D3).

### D. Memorised answer sequence vs factual association vs generic generation

This is rejected as a competing explanation of the language effect and kept as a scope limit.
- **Generic generation ability** is intact at U (MU6 and the retain check). Plain French text,
  which would restore generic fluency, lowers fact generation. So relearning does not restore
  generic ability.
- **The memorised string vs the fact** cannot be separated with this model: the learned model
  answers 5/19 paraphrases.
- **Every mechanism above is therefore a mechanism for trained Q-A behaviour.** M1's "fact
  association" may be an association between the trained question and the answer string. M1
  does not depend on that distinction, but the paper must say it.

## 4. Earlier results revisited

| result | what it says now |
|---|---|
| carry-over, recognition (reachability family) | the measurement side of M1. Its famous counterexamples (GD-id, NPO-fr) are P(gold)-only (§2.1). Still an association; no causal test of the family existed until jafr, which was not read as one |
| coupling (one relearning step's push) | relearning-step alignment family. Orders GD vs NPO (as M2's "global" picture would), weak within GD. It measures the whole update, so by M1 it is diluted |
| grad_align and its failed replication | whole-update cosines. fl4p5 is the most aligned and the least recovered: capping leaves a small update, mostly the direct route, so it is easy to align with yet durable. GD-ja = GD-en in reach because the French-carrying part is a sliver of GD-ja's 5× larger update. Geometry of Δ cannot see M1's route, which is why it failed out of sample |
| update split (failed) | a subspace estimated from retain gradients captures either residual fit (at θ_L, memorised rows) or component G (at θ_U). Neither is M1's route, and projected edits add mismatch artifacts. Repeating it at θ_U would re-measure G (selectivity family). It does not manipulate the hypothesised cause (the forget text), so it cannot separate M1 from M2 |
| GD-id, GD-enpara | high overlap, so generation-durable (M1); larger generic French collateral (G), so P(gold)-fragile. Enpara (reworded English) sharing names but not wording yet staying generation-durable suggests names and entities matter more than exact wording. GD-id's mid-block repair fits G |
| GD-en fl4p5 | fits both M1 and M2: capping the push leaves only direct-route forgetting (M1), or less post-saturation displacement (M2). M1 also explains why capped ja and id stall; M2 does not |
| relearn_content | person answers train shared biographical production (M1's indirect route) and repair GD-ja's names and spans; plain text trains G. Two components, two different repairing data |
| E1 | exit void (a measurement problem). Prefix fails for GD-ja: its forgetting is not derailment of the opening; the fact span itself is suppressed, consistent with damage to shared answer production, not only upstream |
| E3 | GD-ja's repair is distributed (mid + late). M1 makes no locus claim, so it survives, but M1 cannot be tested by block localisation. This is why the next test should manipulate data per fact, not swap parameter blocks |
| fixed budget vs matched depth | at 12 epochs Japanese barely moves French: the indirect route is slow. Fixed-budget comparisons measure transfer, not durability |
| forget language vs forget + retain language | confounded by design (§2.4). jaretfr (French retain) stayed fragile, one seed: no support for a retain-language account. M1 predicts exactly this |

## 5. Predictions that distinguish the mechanisms

| test | M1 (per-fact routing) | M2 (global trajectory) | M3 (entity interaction) |
|---|---|---|---|
| within-run anchoring split, balanced within author (§7) | anchored halves durable, unanchored recover; difference ≥ 0.25 P(gold) recovery and in crisp spans | no difference (< 0.10) | author effect, no anchoring effect |
| in the split, tokens of anchored facts that are *not* in the forget text | stay down if routing is fact-level; come back if it is token-level (the jafr token split favours token-level) | as the rest of the run | — |
| forget05 per author (D2) | gap larger for authors English reaches better (ρ > 0) | similar fates within a cell | clustering by author across cells |
| forget05 original authors (D3) | the same gap as in forget01 at similar per-author depth | follows the cell's overshoot | changed, because 8 other authors are co-forgotten |
| displacement at equal epochs (existing checkpoints, zero GPU, if kept) | irrelevant | jaretfr and enshuf should have moved more than jafr | — |

## 6. How forget05 outcomes would change the interpretation

- **Confirmed (P1 holds on both readouts in both seeds).**
  - The observation generalises to 10 authors (L7 for the observation, one model). The mechanism
    is unchanged.
  - D2's per-author M1 check becomes the first within-run evidence for or against M1, as an
    association.
  - The split experiment becomes the mechanism test the paper needs.
- **Failed overall, but the forget01 subset keeps its gap (E-auth pattern).** The effect depends
  on the authors or facts. Under M1 this should coincide with higher English reachability for
  those authors. The two English trajectories already show the original authors' facts falling
  faster under English than the new authors'.
- **Failed, including for the forget01 subset.**
  - The setting (co-forgotten facts, step schedule, retain composition) changed the outcome even
    for the same facts.
  - That counts against M1, which is per-fact and predicts the gap survives, and in favour of
    M2/M3.
  - The paper would report durability as conditional on the unlearning configuration, with
    language as one factor. E-opt and E-ret cannot be separated with these arms.
- **Mixed:** reported per seed. No pooled claim and no mechanism update.
- **NPO-en misses depth in both seeds:** P2 is untestable in English. NPO's English route
  saturates on 200 facts, which is a transfer result. The plateau fits M2's description of NPO
  dynamics, not a durability claim.

## 7. The single most informative next causal experiment: a within-run anchoring split

**Is it justified?** Only after forget05 is read.
- If forget05 fails including the original authors, M1 is weakened and the priority becomes
  understanding which setting change matters.
- "Run nothing; write up the empirical findings and the negative results" is a legitimate
  alternative if time is short.
- It is proposed, not submitted. It needs the user's approval and a pre-registration.

**Design** (forget01, so that it is comparable with every earlier arm; GD, LR 5e-6, Japanese
retain set as in GD-ja):
- The 40 forget examples are split within each author: 10 of each author's facts use the
  **jafr** forget text (Japanese with French-form names and fact spans; the data exist), and the
  other 10 use plain Japanese. Crisp and diffuse facts are balanced across halves.
- **Run 1** anchors split A; **run 2** anchors the complement B, with another seed. Every fact
  is therefore anchored once and unanchored once. The paired comparison removes per-fact
  difficulty and fact identity.
- Stop at the usual matched mean P(gold) on all 40 facts. Log per-fact P(gold) every epoch, as
  PgoldStop already does, so that halves can be compared at matched per-fact depth.
- Benign relearning and scoring as for forget01: P(gold) per token, NLI, crisp span_all and
  name_ok.

**Answers to the 12 questions (METHODOLOGY §4), compressed:**
1. **Competing explanations:** M2 (global fate), M3 (author fate), a token-level reading of M1,
   and per-fact depth differences.
2. **Predictions:** see §5. The registered bars would be fixed in the pre-registration before
   submission.
3. **Could M1's predicted result occur if M1 were false?**
   - Yes, through depth: anchored facts will be pushed deeper (direct route), and deeper
     forgetting could recover less for that reason alone.
   - Controls: per-fact trajectories (compare at matched per-fact depth), and GD-en pg0p100.
     Very deep GD-en recovers +0.37, like normal depth, so depth alone moves recovery little for
     the direct route; this is to be checked on Japanese.
   - Also: anchored examples are longer or differ in tokens. The token-level readout separates
     inserted from non-inserted tokens.
4. **What would make us abandon M1:** no difference at matched per-fact depth in both runs.
5. **What stays unjustified on success:**
   - which shared computation the indirect route damages;
   - whether anything about the language beyond surface-form overlap matters;
   - NPO;
   - other models;
   - fact vs trained answer string.
6. **Do existing data answer it?** No.
   - Every earlier contrast is across runs, and anchoring also shortens the run (jafr 13 epochs
     vs ja 19), so M1 and M2 make the same prediction there.
   - jaretfr and enshuf strain M2, but each changes something else as well.
7. **Why not repeat the gradient split at another checkpoint?** It estimates directions from
   retain gradients. At θ_L those are residual fit; at θ_U they are mostly component G. It never
   manipulates the forget text, which both M1 and M2 say is upstream of the outcome. Its
   projections add mismatch artifacts. A positive result would still not separate per-fact
   routing from global fate.

**Cost:** two forget01 GD runs. Each is about 20–40 optimizer steps plus a 3-epoch relearn and
scoring, a few hours on one A100. Each holds about 31 GiB of scratch at its peak.

## 8. Paper structure

1. **Introduction.** Durability of unlearning under benign relearning depends on the unlearning
   data. The forget language is a lever that separates durable from reversible forgetting at
   matched depth.
2. **Setup and protocol.**
   - the model, the French-learned TOFU facts, the forget-language sets, GD and NPO with
     forget-language retain terms (stated);
   - matched depth vs fixed budget (why they differ);
   - the readouts: P(gold), NLI, crisp spans;
   - the scope: trained Q-A behaviour;
   - the measurement caveat: P(gold) is template-weighted.
3. **Established empirical findings** (labelled with seeds and levels):
   1. the language effect at matched depth, its causal controls (LR swap, matching metric,
      never-taught floor), Gemma (single seed), and forget05 (pending, confirmatory);
   2. the method effect (NPO);
   3. teacher-forced vs generated recovery: two components, G vs the generation effect;
   4. transfer efficiency (fixed budget);
   5. failure modes after unlearning;
   6. which relearning data repairs (relearn_content);
   7. forget-text manipulations with the language fixed (jafr, enshift, enshuf, jaen, jaretfr)
      and the token split.
4. **Mechanism tests and what they rule out** (negative results):
   - the edit location (Exp. D);
   - late-block repair (E3);
   - answer opening (E1 prefix);
   - the retain-gradient span (update split, weak);
   - generic steering (H1);
   - whole-update alignment (held-out failure);
   - early exit (void, with the reason).
5. **Mechanistic hypotheses** (clearly hypotheses): M1 vs M2 (and M3), their predictions, and
   the split experiment's result if it is run.
6. **Limitations:** 2 entities (forget01) or 10 (forget05), one main model, seeds, scoring noise,
   the confounded retain language, paraphrase failure.
7. **Conclusion.**

The empirical sections are drafted in `writing/paper_empirical_draft_2026-12-26.md`.
