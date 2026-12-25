# forget05: analysis plan for the diagnostics (written 2026-12-26, before any arm is scored)

**Status.** The primary analysis and its decision rules are those of
`preregistration_forget05.json` (25 Dec). This file adds no criterion to it and changes none.
It fixes, before the results exist, how the **diagnostics** will be read and how competing
explanations of the outcome will be told apart. Code: `score_f05.py` (Part A = registration,
Part B = diagnostics D1–D6).

**What had been seen when this was written** (disclosed, because it shapes the plan):
- **Reference scoring:** the learned model on forget05 has P(gold) 0.699 and NLI 0.932. On the
  40 forget01 rows inside forget05 it has 0.700 and 0.966. Its per-fact P(gold) agrees with the
  forget01 scoring to within 0.008, so the facts and the scorer are the same.
- **NPO-en s1 trajectory (did not reach depth):** 0.699 → 0.505 by epoch 50, against a target of
  0.4995. At the cap the 160 new facts are at 0.512 and the 40 forget01 facts at 0.480.
- **GD-en s1 trajectory up to its stop at epoch 9** (its checkpoint was lost to the quota): the
  new facts are at 0.451 and the forget01 facts at 0.389.
- So in both English trajectories, **the two original authors' French facts fall faster than
  the new authors'.** This is an observation from two runs, one seed each, both English. No GD-ja
  or relearning output had been seen.

## 1. What changes between forget01 and forget05

| | forget01 runs | forget05 runs | consequence |
|---|---|---|---|
| facts / authors forgotten | 40 / 2 | 200 / 10 | more joint ascent, so more possible interaction among forget examples |
| optimizer steps per epoch (batch 32) | 2 (32 + a partial batch of 8) | 7 (6 × 32 + 8) | the same 50-epoch schedule moves 3.5× more steps per epoch |
| warmup (20% of 50 epochs) | 20 steps | 70 steps | GD-en forget01 stopped after warmup (step 24); GD-en forget05 stopped inside it (step 63 of 70) |
| depth checked | every epoch (2 steps) | every epoch (7 steps) | coarser in steps: GD-en f05 overshot its target by 0.06 |
| retain term | retain99 in the forget language (3,960 rows, **including the 160 new forget05 facts**) | retain95 (3,800 rows) | in forget01 the 160 new facts were *protected* by the retain term; here they are forgotten |
| stop rule | TR 0.828 (s1/s2 GD runs) or P(gold) 0.50 | P(gold) ≤ 0.714 × P_L | same relative P(gold) depth; forget01's GD s1/s2 were TR-matched |
| relearning | retain99_fr rows 0–1499, 3 epochs | identical (disjoint from forget05, asserted) | none |
| scorer, NLI, generation length | measure_fr | measure_f05 (same functions) | identity check above |

The forget language and the retain language change together in both designs (see
`MECHANISM_MEMO_2026-12-26.md` §2.4).

## 2. Explanations of a forget05 outcome that differs from forget01, and how to tell them apart

A failure of P1 is **not** read as proof that the effect is specific to the two original
authors. Five explanations are possible. Each predicts a different diagnostic pattern:

| explanation | what it says | predicted pattern |
|---|---|---|
| **E-auth** (author specificity) | the two forget01 authors are unusual | within forget05, the f01 subset (authors 8–9) keeps a ja − en gap close to its forget01 size while the 8 new authors do not (D1); the forget05 values of authors 8–9 are close to their forget01 values (D3); authors 8–9 are outliers in the per-author distribution (D2) |
| **E-size** (interaction among forget examples) | forgetting 10 authors at once changes what the update damages | the gap shrinks for authors 8–9 too, relative to forget01, at similar per-author depth (D3); per-author fates are more alike than across forget01's 2 authors; signs of collateral are larger at U (retain check, MU6; D5) |
| **E-opt** (optimisation schedule) | steps per epoch, warmup and overshoot differ | the ratio of epochs, and of steps, to depth between ja and en differs from forget01 (forget01 GD: en 12 / ja 23 epochs); the achieved overshoot differs between cells (D5). **Not separable from E-size with these arms**: both change together. Separating them needs a forget01 run with forget05's step count, or the reverse. That run is not proposed. |
| **E-ret** (retain composition) | 160 protected rows became forget rows | not separable with these arms; stated as a limitation |
| **E-depth** (achieved depth differs) | cells stop at different depths (per-epoch overshoot), and recovery depends on depth | the per-author recovery and depth values (D2) for en and ja lie on one curve; the gap disappears when compared at similar per-author depth |

**Reading rules** (the noise floors are those already used in `preregistration_localise.json`
and the 3.8-point scoring noise):
- A subset or between-run difference smaller than 0.10 in P(gold) recovery or 0.05 in NLI gain is
  not read as a difference.
- Per-author values are averages over 20 facts. They are descriptive, and an author-level
  pattern is read only when its sign agrees in both seeds.
- D3 compares truth-ratio-matched forget01 runs with P(gold)-matched forget05 runs. Its depth
  columns are shown so that the comparison is read at the stated depths, not assumed equal.
- If P1 holds overall but only on the f01 subset (E-auth pattern), the reading is "driven by the
  original authors". If P1 fails overall and the f01 subset also loses the gap, the reading is
  "changed by the setting (E-size / E-opt / E-ret)", not "specific to the authors".
- An arm that misses depth is a transfer result under G_depth. It does not show whether that
  cell's forgetting would be durable.

## 3. Predictions of the competing mechanisms on forget05

These come from `MECHANISM_MEMO_2026-12-26.md` §3. They are diagnostic, not registered criteria.
- **M1 (per-fact routing through surface-form overlap):**
  - the ja > en gap should appear for the new authors too, since English shares names and
    entities with French for every author and Japanese transliterates them;
  - per author, the gap should be larger where English reaches the French facts better (D2 "M1
    check": ρ > 0 between the per-author French drop under GD-en and the per-author gap);
  - if the original two authors are simply more reachable from English (the trajectories above
    hint at this), M1 predicts a larger gap for them than for the new authors.
- **M2 (global trajectory / objective):** per-author fates should be similar within a run (low
  spread of per-author recovery inside a cell). The gap should follow the cells' displacement and
  overshoot (D5) rather than the authors.
- **M3 (entity-level interaction):** per-author recovery should cluster by author across cells
  (the same authors fragile under both languages), and authors 8–9 should differ between
  forget01 and forget05 (D3), because in forget05 they are forgotten together with 8 others.

## 4. Readouts and their limits

- **Primary:** P(gold) recovery and NLI gain over the 200 facts, as registered.
- **Crisp correctness** exists only for the 19 crisp forget01 facts (span_all, name_ok). For the
  160 new facts no hand key exists. D6 writes an audit sheet of the facts on which P(gold) and NLI
  move in opposite directions, so that a person can judge correctness. No automatic correctness
  metric is introduced.
- The "consistent" label (NLI ≥ 0.5) in D4 is a diagnostic threshold for counting facts, not a
  metric.
