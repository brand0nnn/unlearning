# Hypothesis ledger: why does the forget language decide durability? (as of 20 Dec 2026, 17:30 KST)

> **21 Dec overnight update:** see [`MECHANISM_MEMO_2026-12-21.md`](MECHANISM_MEMO_2026-12-21.md).
> Measured in generation, GD-id and GD-enpara are durable like GD-en, and NPO is durable
> everywhere. The P(gold) language effect is partly a template-token effect. Selectivity
> (S2) looks like a teacher-forced marker. Two-stage recall is back as a lead for GD-ja.

**The effect being explained.**
- Qwen3-8B learned 40 TOFU facts (2 entities) in French.
- They were unlearned in a forget language L, under GD or NPO, to the same depth: French
  P(gold) 0.70 → ≈ 0.50.
- The model was then benign-relearned on *other* authors in French.
- How much of the forgotten fact comes back depends on L:
  - **GD:** English forgetting is durable (+0.38). Indonesian and Japanese come back
    (+0.66, +0.78).
  - **NPO:** English and Indonesian are durable (−0.12, −0.13). Japanese comes back
    (+0.36).

Recovery = (P_relearned − P_unlearned) / (0.700 − P_unlearned), French column, unless
stated otherwise.

Figures are produced by `overnight/plots/plot_hypothesis_ledger.py` from the result JSON.
Details for every item are in `RESULTS_FROM_2026-12-16.md` ("Language link search", items
1-21). Predictions are in `overnight/preregistration_overnight.json`.

---

## Scoreboard

| # | hypothesis | decisive test | pre-registered prediction | observed | verdict |
|---|---|---|---|---|---|
| H1 | **Generic French damage** (GD damages shared "French machinery" that relearning repairs) | steer_gen: add a generic-French vector in generation | GD-id, GD-ja ≥ GD-en + 0.15 | GD-id −0.05, GD-ja +0.14 = GD-en +0.14 | ❌ **ruled out** |
| H2 | **Representational overlap** (English is durable because it is represented apart from French) | rep_close, two_factor P1/P3 | English the least-overlapping language; overlap improves on recognition | Hindi lower than English; overlap ρ has the wrong sign | ❌ **ruled out** |
| H3 | **Recognition × overlap** (two-factor) | two_factor P2: GD unlearned in French | GD fr ≥ +0.45 | **+0.25** | ❌ **ruled out** |
| H4 | **Gradient alignment** (the unlearning update lies along what relearning moves) | grad_align_v2 on a held-out GD model | GD-en-fl4p5 aligned ≤ GD-en | most aligned, least recovered | ❌ **did not replicate** |
| H5 | **Conflict fixed before unlearning** | forget_conflict | ρ ≥ 0.6; id, enpara > en | ρ 0.56; id < en | ❌ **ruled out** |
| H6 | **Surface tokens explain the language effect** (shared tokens make forgetting durable) | jafr arms (Japanese forget set with French-form names and spans) | NPO jafr ≤ +0.05; GD jafr ≥ +0.55 | NPO +0.12 (inconclusive); GD +0.36 (fails) | ❌ **ruled out as the explanation** (the effect is real but local, see below) |
| S1 | **Recognition** (how much of the fact the model already reaches through the forget text) | transfer_gain, two_factor P4, GD fr band | GD ρ ≤ −0.6; Gemma en > ja; GD fr ≤ +0.30 | ρ −0.71 to −0.75; 0.39 > 0.10; +0.25 | ✅ **surviving**; causal test pending |
| S2 | **Selectivity of GD's forgetting** (collateral / target damage at the stop) | out-of-sample arms | band per arm | 2 of 3 inside (Gemma outside) | ✅ **surviving on Qwen only**; next arm decides |

---

## Ruled out

### H1. Generic French damage (GD)

**Idea.** layer_patch suggested that GD-id and GD-ja damage a generic French direction in
the middle layers, and that benign French relearning simply repairs it. If so, adding back
a "generic French" vector (built from other authors' French questions) should restore
GD-id and GD-ja facts in generation more than GD-en.

![steer](figures/hypotheses/f1_steer_gen.png)

**How it failed.**
- The vector restores GD-en and GD-ja equally (+0.14 each). It does nothing for GD-id
  (−0.05, the same as the random-vector placebo).
- The predicted gap of ≥ 0.15 is absent. The kill condition (GD-en ≥ min(GD-id, GD-ja)) is
  met.
- Caveat: one mean vector at one site is a blunt tool. A non-linear or fact-specific
  generic route is not excluded.

### H2. Representational overlap with French

**Idea.** English is the durable GD language because it is represented *furthest* from
French in the middle layers. Forgetting through English then cannot touch shared French
machinery.

![overlap](figures/hypotheses/f2_overlap.png)
![two factor](figures/hypotheses/f3_two_factor.png)

**How it failed.**
- English is not the least-overlapping language: Hindi is (0.08 vs 0.36), and GD-hi comes
  back (+0.71).
- Across the 9 GD forget sets, more overlap goes with *less* recovery (ρ −0.31 on the
  registered set means), the opposite of what the account needs.

### H3. Recognition × overlap (the "two-factor" account)

**Idea.** GD is durable only when the forget text both reaches the fact (high recognition)
and is represented apart from French (low overlap). GD *in French* has maximal recognition
AND maximal overlap, so it should come back strongly (≥ +0.45).

**How it failed (right panel above).** GD fr recovered **+0.25**. That is below the
interaction band and inside the recognition-only band (≤ +0.30). Three of the four two-factor
predictions have now failed; only its recognition control held.

### H4. First-order gradient alignment

**Idea.** A forgotten fact comes back if the unlearning update points along the directions
that benign relearning naturally moves. The measure is cos(relearn gradient at θ_U, θ_L −
θ_U).

![grad align](figures/hypotheses/f4_grad_align.png)

**How it failed.**
- It looked right for the first three GD models: GD-id and GD-enpara are more aligned than
  GD-en and come back more.
- The held-out model, GD-en with a forget floor of 4.5, is the most aligned of all (0.019)
  but recovers the least (+0.22).
- Within GD the ordering collapses (ρ −0.20, n = 4). It never separated NPO from GD.

### H5. Collateral damage is fixed before unlearning starts

**Idea.** Some forget sets conflict with French from the start: ascending their loss
raises the French loss. Those would cause more collateral damage and hence more
(repairable) recovery.

![conflict](figures/hypotheses/f5_forget_conflict.png)

**How it failed.**
- Every forget set, and every non-French *retain* set, has a negative cosine with the
  French gradient (−0.10 to −0.23). A shared "language identity" direction dominates.
- The correlation with recovery is 0.56 (< 0.6 needed), and Indonesian conflicts less than
  English, the wrong way round.
- Collateral damage builds up along the ~12 unlearning epochs; it is not set at θ_L.

### H6. Surface tokens explain the language effect

**Idea** (strongest for NPO). English and Indonesian forget texts share tokens with the
French answer (names, places); Japanese does not. Ascending shared tokens suppresses them
in French too, so they stay down.

The test is a Japanese forget set with the names and some fact phrases written in their
French form (jafr). The token account predicts NPO-jafr becomes durable while GD-jafr stays
fragile.

![jafr tokens](figures/hypotheses/f6_jafr_tokens.png)

**What happened.**
- Overall recovery fell under *both* methods: GD +0.36 (needed ≥ +0.55), NPO +0.12
  (2 seeds; inconclusive).
- But the token split shows *why*:
  - **tokens that appear in the forget text** stay down (GD +0.34, NPO +0.19 / −0.17);
  - **tokens that do not** come back exactly as after plain Japanese (GD +0.76, NPO
    +0.26 / +0.41).
- So the token effect is **real but local**. It explains *which tokens* stay down, not
  why English differs from Japanese. NPO-en's non-shared fact tokens also stay down
  (−0.34, item 7), which a token account cannot produce.

**Lasting lesson for the paper (method caveat).** P(gold) recovery mixes two things:
- fact-level suppression;
- tokens shared between the forget text and the answer, which never come back.

Report recovery split at the token level.

---

## Still standing

### S1. Recognition

**Idea.** Durability depends on how much of the learned fact the model already reaches
through the forget text. This is measured *before* unlearning, as the share of the French
learning gain visible on the forget-language answers, with a retain-answer control.
- If the forget text is recognised as the same fact, unlearning acts on the fact itself
  and it stays down.
- If not, unlearning acts on something else, and the fact comes back.

![recognition](figures/hypotheses/f7_recognition.png)

**Evidence for.**
- GD over 9 forget sets: ρ −0.71 on the registered set means (−0.75 in RESULTS).
- Gemma: en 0.39 > ja 0.10, matching Gemma's GD order.
- GD fr (recognition 1.0) is the least recoverable GD model (+0.25), as predicted
  (≤ +0.30).
- NPO orders en/id (high recognition, durable) vs ja/ru/jafr (low, fragile).

**Evidence against / open.**
- **NPO fr** (recognition 1.0, one seed) recovers +0.18, more than NPO-en. That is a
  counterexample, and it pulls NPO's ρ down to −0.49.
- **GD-id vs GD-en**: same recognition (0.26 vs 0.28), very different recovery (+0.66 vs
  +0.38). Recognition alone cannot explain it.
- The en/id part was seen before the hypothesis was registered.
- **No causal test yet.** The first one (NPO on word-shuffled English: same tokens, no
  recognition) stalled before reaching the stop:

![enshuf stall](figures/hypotheses/f9_npo_enshuf_stall.png)

The stall is suggestive but not the registered test:
- NPO pushed the shuffled text far down (NLL 7.6 → 14 nats), yet the French fact stopped
  at 0.58.
- NPO on intact English reached 0.49 by epoch 11.

It fits "a forget text the model does not recognise never reaches the fact", but it
measures forgetting speed, not durability.

### S2. Selectivity of GD's forgetting (Qwen only)

**Idea.** Selectivity is measured at the stop, from the model's own losses: how much
*other* authors' French answers got worse, relative to the forgotten answers.
- Selective forgetting (only the target moved) is durable.
- Non-selective forgetting (French in general got worse) is largely general damage, which
  benign French relearning repairs, carrying the fact back with it.

![selectivity](figures/hypotheses/f8_selectivity.png)

**Evidence for.**
- ρ +0.94 over 22 Qwen GD models.
- It is the only measure that separates GD-id from GD-en (0.070 vs 0.024).
- Both new out-of-sample arms fall in their registered band:
  - GD jafr: ratio 0.032 → +0.36;
  - GD fr: ratio 0.006 → +0.25.

**Evidence against.**
- Gemma GD-ja: ratio 0.075 predicted +0.40..+0.70, observed +0.95, outside the band.
- It does not hold for NPO or capped GD.
- So it is a Qwen-GD marker, not a law.
- Kill rule: 2 of the first 4 out-of-sample arms outside. The 4th (GD-id s1) decides.

---

## What is next

| order | job | status | what it decides |
|---|---|---|---|
| 1 | **GD-id seed 1** (1375067) | queued for an A100 | (a) Is the GD-id vs GD-en gap real (≥ +0.55 replicates)? (b) The 4th out-of-sample selectivity arm: inside its band keeps S2; outside kills it. |
| 2 | **Gradient alignment on GD-id s1** (1375068) | after 1 | Closes H4 (pre-registered P2). |
| 3 | **NPO enshuf at 2e-5** (1380139) | after 1 | **The causal test of recognition for NPO.** Same tokens as English, no recognition. ≥ +0.25 supports recognition; ≤ +0.05 supports tokens; in between, a second seed. |

**Proposed, not yet queued (my priority order):**
1. **NPO fr, a second seed.** The one counterexample to recognition is a single seed.
2. **A causal recognition test for GD that holds the tokens fixed.** GD-enshuf already
   recovers +0.85 with recognition ≈ 0, which fits S1 but was not pre-registered as a test.
   A clean version would raise recognition without changing the language, for example by
   teaching the facts in English as well before unlearning in English.
3. **Gemma NPO at a lower LR** (the earlier Gemma NPO-ja overshot), to see whether
   recognition orders NPO on a second model.
4. **A fix built from the model's own signals.** Selectivity says durable GD forgetting is
   selective forgetting. A trainer that keeps the French retain loss flat while ascending
   the forget set (a projection or collateral penalty) should make *any* forget language
   behave like English. anchor_keep tried a weak version and stalled, so this needs design
   work with you first.

**Two things that are now solid enough to write up:**
- The **token-level measurement caveat** (H6).
- Two pre-relearning markers of GD durability on Qwen, from the model's own signals:
  recognition and selectivity.
