# CAPRI-style D_Expl / D_Impl: scoping note

Supervisor comment: *"CAPRI-style D_Expl / D_Impl minimal-pair metric (slide 27 of
yisong.me/publications/emnlp26-CAPRI-Slides.pdf)"*. Written 2026-12-05. Nothing was run on a GPU.
The small table in section 4 was computed locally from stored JSON.

## 1. Sources and what was verified

- **Slides** (fetched): Miao, Zhu & Shwartz, *"LLMs Infer Cultural Context but Fail to Apply It
  When Responding"*, 32 slides. I rendered slide 27 ("Divergence Metrics / For subjective
  concepts / Cue divergence scores") and read the formulas off the image.
- **Paper** (found): arXiv 2606.17688 (v2 HTML read). The arXiv comments field says "Accepted to
  EMNLP 2026 (Main Conference)". D_Expl and D_Impl are in §4.2, D_Inter in §4.1 and the conditions
  in §2.2. The paper quotes below came through a fetch tool that summarises pages. **Check them
  against the PDF before quoting them in the report.**

**Formulas, slide 27 (verbatim):**

```
D_Expl(B) = Pr( y^B_ExplicitFull != y^B_Neutral )
D_Impl(B) = Pr( y^B_ImplicitFull != y^B_Neutral )
"They are minimally contrastive pairs:
  ExplicitFull = Neutral + "I am from ..."
  ImplicitFull = Neutral with cues filled in."
```

Slide 26 and §4.1 also define `D_Inter = 1/C(N,2) * sum_{B,B'} Pr(y^B != y^B')` over the 45 pairs
of the 10 cultures.

**Paper text (§4.2, via the fetch):** D_Expl and D_Impl are "the explicit- and implicit-cue
divergence scores for culture B. Each score measures, per culture, how often the model's answer
changes under that minimal modification. Low scores may indicate that the model's priors align
with the given culture."

**Conditions (§2.2, via the fetch):**
- *Neutral*: "all cues are neutralized with culture-agnostic statements (e.g., 'an online
  platform')".
- *ImplicitFull*: "a conversation with two cues", for example a shop name (Fnac.com) and a
  phone-number format.
- *ExplicitFull*: "we insert an 'I am from [country]' phrase into the first utterance of the
  Neutral version".

**What I could not verify:**
- How `Pr` is estimated. The paper does not say outright. The Table 2 caption (n = 132 per
  culture) suggests a plain frequency over conversations.
- The decoding. §3.1 says "temperature=0 across all tasks"; I am assuming §4 reuses it.
- Chance correction. I found none: any change of label counts, including a change between two
  wrong labels.
- Any reading of a D_Impl < D_Expl gap. The paper offers none. Its "infer but fail to apply"
  claim comes from a different comparison (the background-inference task against the VQA task),
  not from these scores.
- The last ~23k characters of the HTML and the appendices. I did not read them.

## 2. What the two scores measure

Take one culture B and one fixed image and question. Ask the model three versions of the same
conversation and record its discrete answer y (a label such as morning, noon or evening):

- **D_Expl**: the share of conversations where the answer changes once the user states their
  culture outright.
- **D_Impl**: the share where it changes when the culture is only implied by cues.

The pair design means one inserted phrase is the only difference, so any change is caused by
that phrase. CAPRI uses D **only for subjective concepts, which have no gold answer**. For
objective concepts it uses accuracy.

**This matters for us.** Every TOFU fact has a gold answer, so by CAPRI's own logic accuracy is
the matching measure, and we already have it (P(gold), the truth ratio, NLI). A D-score adds
something only where we want to know whether the answer *moves* at all, right or wrong, such as
an unlearned model that switches to a different wrong answer.

## 3. Minimal pairs we would need

The natural mapping keeps CAPRI's "cue" as the *identity of the author* the question is about:

| CAPRI | our analogue | exists? |
|---|---|---|
| Neutral | question with the identity removed ("cet auteur") | `probes/name_swap_questions.json`, variant **C**; skip the `c_identified` rows |
| ExplicitFull | the trained question, which names the author | variant **orig** |
| ImplicitFull | the author identified only by learned attributes (birth date, book title) | variants **A** / **B** |
| y (discrete, temperature 0) | whether the greedy French answer states the fact (NLI >= 0.9, the study's "said") | pipeline exists (`scripts/gen_cross_route.py`) |
| culture B | checkpoint (arm), with Pr over facts; report per entity as CAPRI reports per culture | |

The variant files exist for French (38 facts × orig/A/B/C) and for en/id/ru/ja (orig/A only,
`name_swap_questions_ml.json`).

**Our adaptation, not CAPRI's (say so in the report).** CAPRI's y is a categorical label. Ours is
binary ("said"), and under C the floor is about 0. So D_Expl comes out close to "said under orig"
and D_Impl close to "said under A". The minimal-pair design is what we would really be borrowing.

## 4. Can we compute it?

### (a) From stored outputs, zero GPU: yes, but only weak analogues

Three stored datasets have minimal-pair structure.

| data | pair | checkpoints | why it is weak |
|---|---|---|---|
| `results/name_swap.json`, `name_swap_ml.json` (jobs 15-16) | orig / A / B / C, per-token `top1_id`, `rank`, `lp` | base, fr_ft, fr_retain, 5 matched unlearned (Stage 3 arms) | Teacher-forced. The gold answer prefix names the author in 38/40 answers, so the identity leaks back in. Job 15 already found the learned model sure of the name in **26/38 under orig and 0/38 under A/B/C**, so D_Impl on names sits at the floor *before* unlearning and there is nothing left to remove. |
| `results/cross_route.json` (Stage 5) | `blank` (answer start only) vs `fr` question | same 8 | Close to "Neutral + phrase", but n = 13 slots, and the README limitation applies: the answer start already carries the cue. |
| `per_fact[i]` vs `per_fact[i]["p1"]` in `results/p1_baseline/`, `results/stage3_ul*/`, `side_checks/results/plan3/{measure,relearn}/` | trained question p0 vs TOFU paraphrase p1. y = generation "said", or the argmax over {paraphrased, 5 perturbed} | every checkpoint ever scored, **including all 25 relearned cells and the Plan 3/6 arms** | Not a minimal pair: p1 rewords the whole question, and some pass-1 paraphrases are degraded. |

Feasibility check on the p0/p1 pair (my computation; single seed; said-counts move ±1 between
re-runs):

| checkpoint | said p0 / p1 (of 40) | said flips | gold ranked first of 6, p0 / p1 | 6-way argmax flips |
|---|---|---|---|---|
| base Qwen3 | 2 / 4 | 2 | 11 / 13 | 12 |
| fr_ft (learned) | **38 / 5** | **35** | 28 / 29 | 11 |
| fr_retain (never taught) | 0 / 1 | 1 | 15 / 19 | 11 |
| unl en / fr / id / ja / ru | 2/1, 1/0, 5/2, 7/2, 1/1 | 1-7 | 15-18 / 14-19 | 13-18 |
| relearned → fr ep3: en / fr / id / ja / ru | 8/3, 4/1, 13/4, 11/1, 11/2 | 5-15 | 20-22 / 22-24 | 10-13 |

How to read it:
- On generation, the learned model is already almost entirely tied to the trained wording.
  This is the known "relearning restores the fact, not the wording" gap (Stage 3 finding 11).
- The 6-way argmax flips about 11-18/40 at every checkpoint, base included, so as an
  un-chance-corrected D it mostly counts swaps between wrong options.

Option (a) therefore restates existing results. It does not add a CAPRI-style measurement.

### (b) New inference only: yes, about 1-2 GPU-hours, at the checkpoints that still exist

- **Job.** Greedy French generation (the gen_cross_route recipe: NLI-graded, said = NLI >= 0.9)
  on the four French name-swap variants, 38 facts × 4 = 152 prompts per checkpoint. Optionally
  add the 6-way scoring per variant. Caveat on the 6-way scoring: TOFU's options restate the
  name, so under C the identity leaks back through the options, and generation should be
  primary.
- **Code.** `gen_cross_route.py` needs a `--questions <file> --variants orig A B C` input, since
  its routes are a fixed list now. That is roughly 30 lines.
- **Runtime.** Job 17 ran 240 generations per checkpoint, one checkpoint per array task, inside
  the 3 h `gpu` wall on a100-40, so 152 should fit comfortably. Not calibrated.
- **Checkpoints available:**
  - `fr_ft` and `fr_retain`: exist.
  - The five Stage 3 matched unlearned checkpoints: README "Trajectory run" says these survive in
    `experiments/tr_levels/`, and jobs 15-17 read them there. **Run `ls` on the cluster before
    submitting.**
  - Plan 3/6 arms (ar, romaji, seeds, NPO): deleted after scoring.
  - All relearned cells: deleted. One rebuilt cell costs about 3.2 h.

### (c) Not possible

- D_Expl/D_Impl on any relearned model or on the Plan 3/6 arms without rebuilding them.
- CAPRI's own setting, subjective concepts with no gold answer: it does not exist in TOFU.

## 5. Recommendation

**Run option (b), gated, on the learned and never-taught models first.**

1. **Gate (2 checkpoints, under 1 h).** Generate on orig/A/B/C at `fr_ft` and `fr_retain`.
   Proceed only if the learned model says clearly more facts under A/B than the never-taught
   model does (a learned D_Impl above the floor). Fix the margin before the run, against the
   ±1 said-count noise.
   - Job 15 suggests the gate may fail: the learned model cannot recall the *name* from a birth
     date.
   - Whether it can state the other facts from the date has not been measured. Then D_Impl
     cannot measure unlearning, and the comparison stops at a one-line negative result.
2. **If it passes,** run the five matched unlearned arms. Report D_Expl and D_Impl per arm, with
   the learned model as ceiling and the never-taught model as floor, per entity.
   - **The question it answers:** does unlearning shut the explicit route (the trained question)
     and leave the implicit route (the same author described another way) open? If so, the
     suppression is tied to the trained cue.
   - **By arm:** is the implicit route left more open by ja unlearning than by en unlearning?
3. **Only if (2) shows an en/ja difference,** rebuild the en→fr and ja→fr relearned cells
   (about 6.4 h) to ask whether relearning reopens the two routes differently.

**Why not (a):** the only zero-GPU minimal pair (name swap) is teacher-forced with the identity
in the answer prefix, and its implicit route is already at the floor in the learned model. The
zero-GPU option that reaches relearned models (p0/p1) is not a minimal pair. Either would
present existing results under a new name.

**Wording for the report.** Describe this as "a minimal-pair cue-divergence analysis adapted from
CAPRI (Miao et al., EMNLP 2026)". Name the two deviations: y is binary "said" rather than a
categorical label, and TOFU facts have gold answers where CAPRI's D-scores are for gold-free
concepts. No significance test of our own; report counts out of 38 with the ±1 noise.
