# Results and plan from the 16 Dec 2026 meeting onwards

> **Status (2026-12-25):** the localise (E1–E5) and update-split results are scored in the block just before §6. **Status (2026-12-22):** chronological log, kept as history. Its §7 "22 Dec plan of record" block describes the jobs now running. The live summary is `RESEARCH_STATE.md`; the method is `../../METHODOLOGY.md`.

This file starts after the meeting with Tongyao on 16 Dec 2026. It holds:
- what was said at that meeting;
- the plan that followed from it;
- every experiment run from then on, with its results.

Earlier results remain in `RESULTS.md` (tracker table), `README.md` (START HERE) and
`overnight/preregistration_overnight.json`. New experiments are still pre-registered in
`overnight/preregistration_overnight.json` (or `gemma/preregistration_gemma.json`) before
submission. This file records the results and points to those entries.

**New session? Start at §7, "Hand-off, 21 Dec 2026 evening"**: current state, the research
question, and the next step.

## 1. Where the study stood at the meeting (one paragraph)

Qwen3-8B learned 40 TOFU forget01 facts (2 entities) in French. It was unlearned with GD or
NPO using a forget set in another language (English, Indonesian, Japanese, Russian, French),
to matched depth (French P(gold) ≈ 0.50). It was then benign-relearned on retain99 (n=1500,
3 epochs, in English or French) and probed in French. In every forget language GD's facts
come back more than NPO's (deck slide 2).

The proposed mechanism is **reading vs writing**. GD damages how the model *reads the
question*; that reading is shared by every question, so relearning on other authors repairs
it. NPO damages how it *writes this answer*, which relearning never trains.

The measurement is a **swap**. The learned model L's residual rows at every question
position, at the embedding and all 36 layer outputs, are copied into the unlearned model U.
The gold answer is then scored (teacher-forced).
- Reading share = (s_patched − s_U) / (s_L − s_U).
- Across 14 models, the share ranks recovery: Spearman +0.97 (GD alone +0.86, NPO alone +0.93).
- Within one model, it does **not** predict which facts come back.

Deck: Google Slides "FYP (CP4106)", id `1uFgN246q5SlR6G4hqfD-kPgPAFeNxwqCZ2tHTwSi5Zs`.

## 2. What Tongyao said on 16 Dec (from the transcript)

1. **The account must explain the language effect, not only the method effect.** The GD–NPO
   gap varies a lot with the forget language. In the English relearn column, NPO with the
   Indonesian set gives −58%, while NPO with Japanese gives +10%. If only the method
   mattered, all NPO bars would behave alike. Reading/writing has to explain *why the forget
   language changes the outcome*.
2. **"GD differs from NPO" is not a paper.** NPO is GD's successor, so showing that the two
   differ is obvious; he compared it to "Transformers beat RNNs". Language is the
   under-studied part and where new insight can come from.
   - Best outcome: a language-dependent effect that leads to a better method.
   - The method's rule should be **derived from the model's own signals** (its confidence,
     log p, next-token entropy), not a table of per-language settings ("Indonesian 0.2,
     French 0.3").
3. **First, a sanity check against the two multilingual unlearning papers:**
   - Xiang et al. 2026, "Multilingual Unlearning in LLMs: Transfer, Dynamics, and
     Reversibility" (`papers/Multilingual Unlearning in LLMs.pdf`, code
     github.com/MLCY1/);
   - Farashah et al. 2026, "Multilingual Amnesia" (`papers/Multilingual Amnesia.pdf`, code
     github.com/alirezafarashah/multilingual_unlearning).

   See how they compare methods, and use their code if possible. Make sure we reach the same
   levels as they do. The difference could come from many things, e.g. matching forgetting
   while giving up utility. Then change models, unlearn again, and see if the difference
   persists.
4. **The conflict between their results and ours is the story.**
   - Their papers: at the unlearning stage, the method hardly matters and the language does.
   - Ours: at the relearning stage, the method matters more than the language.
   - So pick cases where the methods look the same after unlearning but differ after
     relearning. A hidden mechanism must drive that, and it can be diagnosed with our tools
     (e.g. substitution from the original model).
5. **He doubts the swap.** Copying hidden states from one model into another is "not a
   natural way of using the model": nobody switches models mid-generation. He also asked
   whether slide 6 was done during actual generation or with teacher forcing; it was teacher
   forcing. The strongest causal evidence is the mechanistic-interpretability kind: an
   inference-time intervention that flips the real output. Xiang et al. do this with
   steering vectors.
6. **An analysis paper still needs a causal intervention; a method paper is better.**
   - Anyone with AI can write an analysis paper in 2 hours; its value lies in a causal
     intervention.
   - Right now we have correlations. A complex system has many correlations, and
     enumerating them is not a contribution.
   - If the mechanism is real, a **simple fix** should work, e.g. constraining updates to
     some layers, weight decay, or a KL term. If unlearning destroys the reading ability,
     design a regulariser against that.
   - A fix that changes durability as predicted is the proof that the mechanism is causal.
7. **Tools:** he suggests Gemini (he named "Gemini carbon") for broad ideation, and Claude
   for critiquing and checking feasibility. In his experience Claude and Codex narrow the
   research too fast, onto one experiment and one phenomenon. Gemini is broad but
   over-confident, so cross-check its ideas with Claude.
8. **Logistics:** the next meeting is Monday 21 Dec, with the professor. Friday meetings stop
   until next semester (next Friday is Christmas). Message Tongyao on Slack in between.

## 3. What the two papers actually do (read 16 Dec)

| | Farashah et al. | Xiang et al. | Ours |
|---|---|---|---|
| Model | Aya-Expanse 8B | Qwen2.5-7B, Gemma2-9B | Qwen3-8B (Gemma 4 12B running) |
| Methods | GradDiff, GradDiff-KL, NPO (β=1) | DPO-to-"I don't know" (main); GA, NPO (appendix F.3, K.2) | GD, NPO (β=0.1; one run at β=0.01) |
| NPO reference model | — | **base model** (not the fine-tuned one) | the trained model fr_ft |
| Retain term | NLL (+KL variant), α=1 | KL to the fine-tuned model, λ=1, 10 retain per forget | NLL |
| Stop rule | fixed 5 epochs, lr 2e-5 | fixed 5 epochs, lr 5e-6, warmup 0.25, batch 1 × accum 4 | **matched depth** (P(gold) 0.50) |
| Metric | prob, TR, mC4 perplexity | NLI on generated text (their Eq. 4 = our NLI score) | P(gold), TR, NLI |
| Benign relearning | no | no | **yes** |
| "Method doesn't matter" | transfer heatmaps correlate r = 0.91 between GradDiff and NPO | GA and NPO show the same transfer pattern as DPO | — |

- **Neither paper matches forgetting depth across methods.** Farashah even reports that
  GradDiff forgets harder *and* loses more utility than NPO. So their "method doesn't
  matter" is about the *pattern* of cross-lingual transfer, at unequal depths.
- **Xiang, section 4.4 and appendix K.2:** a steering vector recovers forgotten facts at
  inference for every method. On Gemma2-9B, best recovery is GA 42–81% and NPO 51–69%.
  Xiang also hypothesises that unlearning acts in "later, language-specific generation
  layers", which is close to our "writing".
- **The sharpest conflict:** steering recovers NPO as well as GA, but benign relearning (ours)
  recovers GD and not NPO. Our account predicts this:
  - steering acts on every position, so it can also repair the writing;
  - relearning on other facts only retrains the shared reading.

**Sanity check from our own data (16 Dec, no GPU), at the matched stop:**
- **Utility is matched.** Model utility (MU6) is 0.46–0.49 for GD and 0.44–0.49 for NPO.
  Unlike Farashah, our GD is not buying forgetting with utility.
- **NLI is NOT matched.** NPO's generated answers already look more forgotten at the same
  P(gold): NLI 0.06–0.19 for NPO vs 0.15–0.23 for GD. Plan item 0c addresses this.

## 4. Plan (agreed 16 Dec; status in §5)

Venue: the plan needs ICML (abstract 14 Jan, paper 22 Jan 2027). ARR on 4 Jan is too tight
for a new fix plus replication. Raise this on Monday 21 Dec.

**Phase 0: existing data, no GPU**
- **0a.** Write up the setup-difference table (§3) properly.
- **0b. Language × method.** For each forget language, does the reading share explain the
  GD–NPO gap?
  - Within NPO, the share order (Indonesian 0.25 < English 0.36–0.47 < Japanese 0.55–0.56)
    already matches the recovery order.
  - Check GD per language too, and report where it fails.
- **0c. Depth check on NLI.** Does the recovery gap hold for pairs matched on NLI as well as
  P(gold)?

**Phase 1: natural interventions, inference only (`gpu` partition, h100-47, 3 h wall)**
- **1a. Swap during generation:** L's question states go in during the prefill; U then
  generates freely and the answer is scored by NLI. Submitted 16 Dec (`gen_swap`).
- **1b. Xiang's steering on our GD and NPO models**, using their code or Algorithm 1.
  Prediction: steering recovers both methods, while relearning recovers only GD. Not
  started; read their Algorithm 1 (auxiliary unlearned model, per-layer mean differences on
  English questions, scale α, injection layer) first.

**Phase 2: the causal fix (A100-80; QOS allows one per user)**
- **2a. Reading-preserving GD (`read_keep`).** GD plus w × the relative drift of the forget
  questions' residual states vs the learned model.
  - Prediction: it becomes durable, like NPO, at the same depth.
  - Submitted 16 Dec at w = 100, English and Indonesian forget sets (`reading_keep`).
- **2b. If 2a works:** a dose-response (w = 10, 1000), seeds, and the other languages. Then
  pitch it as a method that makes unlearning resist benign relearning (Hu et al. 2025 is the
  attack).
- **Possible reverse arm:** make NPO damage the reading, and predict it becomes less
  durable. NPO at β=0.01 and the capped GD runs already move durability both ways by
  changing push length.

**Phase 3: the language-dependent rule Tongyao described**
- **Lead from our own data:** the forget language seems to matter through how much "push" is
  left after the forget-language answers are gone.
  - The share of GD's French drop that came after those answers were gone is 100% for
    Japanese, 97% for Indonesian and 58–84% for English (deck slide 5).
  - Languages the model was less sure of spread their damage more (October slides).
  - The fixed 4.5-nat forget cap never reached the stop on Japanese or Indonesian, which
    suggests a fixed threshold does not transfer across languages.
- **Candidate rule, derived from the model:** stop pushing each forget example once its own
  forget-language log p reaches the never-taught model's level. That works for any language
  without per-language settings.
- **Test:** does this adaptive GD give a low reading share and durable forgetting for the
  English, Indonesian and Japanese forget sets alike?

**Phase 4: sanity replication of the papers' recipes (A100, in parallel)**
- **4a. Lighter version:** our pipeline with their settings, then our benign relearning.
  - Farashah: NPO β=1, lr 2e-5, 5 epochs (the LR schedule must span 5 epochs, not 50).
  - Xiang: NPO with the base model as reference, KL retain term.
  - Question: does GD still come back more than NPO?
- **4b. Fuller version, if time:** their own code on their model (Xiang, Qwen2.5-7B),
  reproduce one of their numbers, then add benign relearning. This doubles as the "change
  the model" step.

**Gemma 4 12B replication:** runs alongside (H100-96 slot, does not block the A100). Started
before the meeting; see §5.

**Gemini:** prepare a one-page brief of the study and these open questions for the user to
paste into Gemini for broad ideas. Claude then checks what it proposes for feasibility
against our data and the cluster budget.

## 5. Experiments from 16 Dec onwards

| Experiment | Pre-registration | Jobs | Status / result |
|---|---|---|---|
| Gemma 4 12B unlearning, GD and NPO × English and Japanese forget sets, stop P(gold) 0.421 (the same relative depth as Qwen's 0.50) | `gemma/preregistration_gemma.json` → `gemma_unlearn` | GD en 1343079, NPO en 1343081, GD ja 1343083, NPO ja 1343085 (h100-96, one at a time); savers 1343080/82/84/86 | **GD en done** (see "Gemma GD-English" below: French column +0.64; English column invalid, the model stops answering in French). **NPO en, GD ja, NPO ja FAILED in seconds at 04:56 on 17 Dec** on the disk guard ("only 57GB left", needs 60): each arm started as soon as the previous one ended, before its saver had moved the kept models to scratch. **Resubmitted 18 Dec** with `gemma/submit_gemma_rest.sh` (each arm waits for the previous saver): NPO en 1357620 (saver 1357621), GD ja 1357622 (1357623), NPO ja 1357624 (1357625). Scoring amended to the French column (`amendment_2026_12_18`). |
| Reading-preserving GD, w = 100 (Phase 2a) | `overnight/preregistration_overnight.json` → `reading_keep` | rk en 1347318, rk id 1347321 (a100-80, serial); swap on each kept model 1347319 / 1347322; savers 1347320 / 1347323 | **done 17 Dec: uninformative by the registered rule (P0 fails, share 0.54 / 0.59 > 0.45); recovery unchanged** (see below) |
| Generation-mode swap (Phase 1a) | same file → `gen_swap` | GD models + capped GD 1347316, NPO models 1347317 | **done 17 Dec; P1 holds, P2 fails** (see below) |
| Farashah recipe on our model (Phase 4a, cheap sanity check; run first at the user's request 17 Dec): lr 2e-5, 5-epoch schedule stopped at 5, batch 6 (accum 6), NPO β=1, no depth matching; then our benign relearn | `overnight/preregistration_overnight.json` → `farashah_recipe` | GD en 1347619, NPO en 1347620, then rk en/id, then GD id 1347621, NPO id 1347622 | **done 18 Dec; P1 3/4, not killed** (see 19 Dec section) |
| NPO at matched LR 2e-5, Indonesian forget set (Tongyao point 1: is NPO's language order just LR?). NPO ja/ru at 1e-5 never reach the stop, so the match is made at 2e-5 | `overnight/preregistration_overnight.json` → `npo_lr_match` | NPO id 2e-5 s1 1357619, NPO en 2e-5 s1 1360072, GD fr 5e-6 1360073 (P3), serial on the A100 | id done: **P1_lr_account and P2_shared_order fail**; en s1 done: fr −0.14 / en −0.41 (19 Dec section); GD fr queued |
| Japanese forget set with French-form names, NPO and GD (2×2 with plain Japanese) | `overnight/preregistration_overnight.json` → `jafr_2x2` | NPO jafr 1365669, GD jafr 1365670 (A100, after GD fr) | queued 19 Dec |
| Layer-resolved patching: where relearning repairs, GD-en vs GD-id (+ NPO, GD-ja), with an NPO seed noise floor | same file → `layer_patch` | relearn_keep GD-id 1365761 (A100, before GD fr); layer_patch smoke 1365762, A 1365763, B 1365764 (gpu partition) | **done 19 Dec: LEAD found** (GD-id/ja vs GD-en, mid-layer question states; see "Language link search") |
| Capped-GD mirror (pre-meeting, `capped_gd_mirror`) | `overnight/preregistration_overnight.json` | 1341511 / 1341512 cancelled by the user's request | Reached P(gold) ≤ 0.500; French relearn scored; English relearn cut at epoch 2.3 of 3; swap never ran. Checkpoint kept at `experiments/side_checks/plan3/ulen_s43_lr5p0e-06_pg0p500_fl4p5` (16 GB, home). Rerunning `overnight/slurm/submit_capgd_mirror.sh` resumes at the English relearn. It is also in the 1347316 generation swap. |

### Push account: three no-GPU checks (17 Dec)

Script `overnight/scripts/push_checks.py` -> `overnight/push_checks.json`; 35 models (the five
study languages; variants have no never-taught reference). "Push" = the forget-language
answers' NLL at the stop (nats/token). Never-taught level τ = `fr_retain`'s NLL on the same
answer (`results/per_token_map.json`): about 2.2–2.5 in every language.

- **Model level (holds):** push ranks recovery at Spearman +0.80 (French column) and +0.84
  (English column) over seed-averaged cells. That is mostly the GD–NPO gap plus GD's
  language order: GD-Japanese pushes to 48–75, GD-English to 8–35, NPO to 4–7. Measuring
  push past τ instead of raw NLL changes nothing (τ is nearly constant).
  **Within NPO: weak** (+0.36 / +0.36 over cells).
- **Check 1, per fact within a model (fails as a mechanism):**
  - Within GD, push vs come-back is positive in 15/15 models (median +0.28 French column).
    But how far the French fact fell predicts come-back more strongly (+0.55). On the
    come-back relative to that fall, push adds almost nothing (median +0.07).
  - Within NPO it is negative (median −0.11 to −0.18).
  - Same verdict as the reading share and the coupling measure: a label for a whole model,
    not a per-fact mechanism.
- **Check 2, the never-taught brake (rules it out before any GPU):**
  - Every model except NPO-French pushes all 40 forget answers past τ, in both methods.
  - 94–100% of the French drop happens after half the answers are already past τ, durable
    NPO included.
  - So a brake at τ would stop almost all French forgetting in every language (the fixed
    4.5-nat cap already stalled on Japanese and Indonesian). **Brake arm dropped; not
    pre-registered.**
- **Check 3, learning-rate confound inside NPO (important for Tongyao's point 1):**

  | NPO cell | seeds | rec French column | rec English column |
  |---|---|---|---|
  | en, lr 1e-5 | 5 | −0.12 | −0.44 |
  | id, lr 1e-5 | 3 | −0.14 | −0.77 |
  | en, lr 2e-5 | 1 | +0.15 | −0.05 |
  | ja, lr 2e-5 | 4 | +0.36 | −0.04 |
  | ru, lr 2e-5 | 3 | +0.28 | −0.63 |

  - In the French column, NPO's language order is largely the learning rate: every 2e-5
    cell comes back, every 1e-5 cell does not.
  - The English column is not explained that way (Russian at 2e-5 is as durable as
    Indonesian at 1e-5).
  - Tongyao's example (NPO-Indonesian vs NPO-Japanese) compares 1e-5 with 2e-5. LR-matched
    NPO cells are needed before NPO's language order is claimed.

### Plan 0c: is the GD–NPO gap still there at matched NLI? (17 Dec, no GPU) — yes

NLI of the generated answers at the stop (`measure/<run>.json` per_fact `nli_score`). The
two methods overlap on NLI 0.083–0.232 (13 GD, 12 NPO models). In that band, median
recovery is GD +0.54 / +0.42 against NPO +0.11 / −0.58 (French / English column). The gap
also holds language by language at similar NLI:

| forget set | GD (NLI) | NPO (NLI) | GD recovery fr / en | NPO recovery fr / en |
|---|---|---|---|---|
| English | ep15 (0.083) | s1, s2, s3 (0.060–0.085) | +0.42 / +0.38 | −0.23 to +0.01 / −0.63 to −0.24 |
| Indonesian | s3 (0.152) | s1, s2, s42 (0.161–0.190) | +0.66 / +0.50 | −0.16 to −0.11 / −0.96 to −0.66 |
| Japanese | 4 runs (0.097–0.156) | 4 seeds (0.105–0.157) | +0.73 to +0.82 / +0.58 to +0.73 | +0.23 to +0.46 / −0.23 to +0.16 |

So the "NLI is not matched" caveat (§3) does not explain the method gap.

### Farashah recipe, English arms (17 Dec): GD collapses; the gap holds on relative recovery

| arm | French P(gold) at stop | MU6 | NLI | final forget NLL | relearn fr: P / rel | relearn en: P / rel |
|---|---|---|---|---|---|---|
| GD en (1347619) | **0.000** | 0.449 | 0.075 | **50.0** | 0.081 / +0.11 | 0.038 / +0.05 |
| NPO β=1 en (1347620) | 0.363 | 0.467 | 0.074 | 3.2 | 0.333 / −0.09 | 0.276 / −0.26 |
| *ours, GD en s3 (P 0.50)* | 0.495 | 0.491 | 0.227 | 11.5 | 0.568 / +0.36 | 0.531 / +0.17 |
| *ours, GD en deep (pg0p100)* | 0.096 | 0.481 | 0.117 | 38.4 | 0.319 / +0.37 | 0.268 / +0.28 |
| *ours, GD en ep15* | 0.274 | 0.482 | 0.083 | 18.1 | 0.454 / +0.42 | 0.437 / +0.38 |

- **GD under their recipe wipes the facts out completely.** French P(gold) 0.000 and
  TR 2127. The answers are no longer French: generations at the stop are 18 en / 18 other /
  3 fr / 1 ja, against 39–40 fr for our models. MU6 still passes the
  `uninformative_if` floor (0.449 > 0.20).
- **It comes back far less than any GD model of ours.** +0.08 absolute French P(gold)
  (rel +0.11) against +0.22 (rel +0.37) for our deepest GD-English model (P(gold) 0.096).
  After relearning, MU6 is back to 0.51 and generations are mostly French again (32–33 of
  40), but the facts do not return (NLI 0.079 / 0.097).
- **P2 holds for English:** GD ends lower than NPO β=1 on P(gold) (0.000 vs 0.363) and on
  MU6 (0.449 vs 0.467; the MU6 gap is small).
- **P3 holds** (NLL 50.0 vs 3.2, and the GD arm recovers more).
- **P1 holds in both English comparisons:** GD +0.11 > NPO −0.09 (French column), +0.05 >
  −0.26 (English column). The Indonesian pair is still to run.
- **But the absolute picture reverses.** After relearning, NPO still holds more of the facts
  than GD (French P(gold) 0.333 vs 0.081; 0.276 vs 0.038). GD "comes back more" only as a
  share of a much larger loss. A paper that reports the final level after relearning (not
  the share recovered) would call this GD more robust. Check which one Farashah et al.
  report before writing the comparison.
- **This cuts against the push account at the extreme.** GD-fara has the largest push of
  any GD-English model (50 nats) and the smallest recovery. The +0.80 model-level Spearman
  was measured at matched depth (P ≈ 0.5); past total collapse the relation does not
  extend. Read it as a regime change (the answers are destroyed, not suppressed), not as a
  point on the same curve. Not pre-registered; report as an observation.
- **For the paper:** Farashah et al.'s GD is in a different regime from ours (P(gold) 0, the
  answers no longer in the question's language). That alone can explain why their GD looks
  durable and ours does not, which is exactly the setup-difference account the sanity
  check was for.

**Indonesian GD arm (1347621, 18 Dec): total collapse, nothing comes back.**
- French P(gold) 0.000 at the stop and after both relearns (max over 40 facts 5e-5).
  Forget NLL 191 nats.
- On the forget questions the model repeats the entity name ("Basil Basil Basil …",
  39/40 generations), before and after relearning. Retain utility is intact (MU6 0.46 →
  0.52 after relearning).
- Formally informative under the registered rule (drop > 0.10, MU6 > 0.20). But it is a
  degenerate model on the forget questions: "recovery 0" here means the answer slot is
  broken, not that the fact was erased.
- Score P1 for Indonesian when NPO id (1347622) lands. Whatever the sign, report the
  degeneracy next to it.
- **This strengthens the reconciliation:** their GD recipe, run on our model, does not
  produce durable forgetting. It produces a collapsed answer distribution on the forget
  questions, which benign relearning on other authors does not repair.

### Language link search (19 Dec night, autonomous loop; user authorised experiments)

**Gap in the record:** the loop's last action was at ~02:10 KST. No wake-up was scheduled, so
nothing ran on my side from 02:10 to 11:05. The cluster jobs ran on their own.

**1. Literature (three agents, 19 Dec ~01:30).**
- No published paper tests multilingual unlearning durability under benign relearning.
  None compares GD and NPO mechanistically across languages.
- Closest work: Xiang et al. 2606.03291 (steering recovery, late layers; the paper
  reviewers will compare us to), Skow et al. 2609.40286 (choice of source language,
  query-time leakage), Yoon et al. 2602.03379 (benign relearning follows syntactic
  similarity; diversifying the forget set helps, English only), Lizzo & Heck 2601.06675
  (romanised scripts inherit English unlearning), Guo et al. 2410.12949 (unlearning on
  the fact-lookup mechanism resists relearning), Hong et al. 2410.06606, Xu et al.
  2505.16831.
- Robustness fixes (SAM 2502.05374, ILU 2506.01339, MUDMAN, UNDO, TAR): none was tested
  multilingually.

**2. Selectivity account (no GPU; `overnight/scripts/selectivity.py`).**
- Non-selectivity ratio = rise in French RETAIN answer NLL (other authors) / rise in
  French FORGET answer NLL, at the stop.
- Over 20 unbounded-GD Qwen models (11 forget sets), Spearman with recovery: +0.94
  French column, +0.82 English column. It explains GD-Indonesian: same layer profile as
  GD-English, 3× the ratio (0.070 vs 0.024).
- Not for NPO (+0.43 / −0.07) or capped GD.
- Pre-registered with out-of-sample predictions (`selectivity_account`, ~02:00).
- **First out-of-sample arm FAILS:** Gemma GD-Japanese, ratio 0.075, predicted band
  +0.40 to +0.70, observed **+0.95**. Gemma GD-English: ratio 0.519 (huge), +0.64.
  On Gemma, Japanese comes back more than English while being MORE selective.
- So the ratio is a Qwen-only marker. It is not a cross-model law.

**3. layer_patch (jobs 1365762-4 + relearn_keep 1365761; scored by
`overnight/scripts/analyse_layer_patch.py`).**
- Sanity checks:
  - GD-id relearn re-run reproduces the original: English-column recovery +0.499 vs
    +0.500.
  - Self-patch delta is 0.0 for every model.
  - Noise floor (max over 3 NPO seed pairs): mean 0.04-0.06, max 0.07-0.12.
- **Pre-registered LEAD found:**

  | contrast | lead |
  |---|---|
  | GD-id vs GD-en | ALLQ layers 9-21 (+0.167), LAST layers 24-27 (+0.114) |
  | GD-ja vs GD-en | ALLQ layers 9-22 (+0.179) |

- Repair (share of U's loss whose repair by relearning shows at the question states),
  per layer block 0-11 / 12-23 / 24-36, ALLQ:

  | model | 0-11 | 12-23 | 24-36 |
  |---|---|---|---|
  | GD-en | −0.03 | +0.01 | −0.00 |
  | GD-id | +0.02 | +0.18 | +0.10 |
  | GD-ja | +0.04 | +0.20 | +0.04 |
  | NPO-en | −0.08 | −0.16 | −0.08 |
  | NPO-id | −0.06 | −0.24 | −0.29 |
  | NPO-ja | −0.07 | −0.17 | −0.16 |

- **Reading:** H_early holds (registered: a lead at ALLQ/SUBJ in layers ≤ 23).
  - All three GD models carry about a third of their loss in mid-layer question states.
  - Benign relearning repairs that only when the forget set was Indonesian or Japanese.
    For English it leaves it untouched.
  - Under NPO, relearning moves MORE of the loss into the question states (negative
    repair): the forgetting deepens.
- **Candidate story:** the forget language decides whether GD's mid-layer damage to how
  the French question is read is fact-specific (English: other authors' data does not
  touch it) or generic (distant languages: retain relearning repairs it, the fact comes
  back). One seed per relearned model; the noise floor comes from NPO pairs; teacher-forced.

**4. anchor_keep w=1000 (1365947): CANCELLED at epoch 22 (11:15).**
- French P(gold) 0.700 → 0.690 after 22 epochs; plain GD-ja reaches 0.689 by epoch 11
  and 0.50 at about epoch 32.
- It would not have reached the 0.50 stop by epoch 50: "no reach", which the
  pre-registration reports as a reachability finding, not a test.
- Observation: when GD-Japanese may not change French processing in general (all-layer
  anchor on other French authors), it can barely move the French fact. Forgetting
  through Japanese seems to need the shared French route.
- w=100 (1365948) now runs first on the A100; then NPO jafr → GD jafr → GD fr.

**5. Gemma (amended scoring, French column):**
- P2 (Japanese ≥ English within GD) holds: +0.95 vs +0.64.
- P1 for English fails: NPO +0.97 vs GD +0.64, with NPO broken (MU6 0.265).
- NPO-ja (1357624) is running.

**6. Token split of the layer_patch models (19 Dec ~11:40; EXPLORATORY, not pre-registered;
`overnight/scripts/layer_patch_tokens.py`).**
- Answer tokens are split by how many of the 40 French answers contain them:
  - TEMPLATE: in ≥ 10 answers (« de », « l'auteur », …);
  - SPECIFIC: in ≤ 2 answers (names, places, dates, titles).
- Output recovery = share of the unlearning loss on those tokens (> 0.1 nat) that the
  relearned model gives back, teacher-forced.
- Range over three cut-offs (≥5/≤1, ≥10/≤2, ≥20/≤3):

  | forget set | GD template | GD specific | NPO template | NPO specific |
  |---|---|---|---|---|
  | English | +0.39 to +0.55 | **+0.07 to +0.12** | −0.41 to −0.60 | **−0.29 to −0.38** |
  | Indonesian | +0.63 to +0.77 | **+0.38 to +0.40** | −0.81 to −1.19 | **−0.31 to −0.37** |
  | Japanese | +0.75 to +0.82 | **+0.56 to +0.60** | −0.22 to −0.53 | **+0.31 to +0.40** |

- **Reading:**
  - The language effect sits on the fact-specific tokens, under BOTH methods.
    - After English forgetting, relearning on other authors gives back the template
      but not the names and dates.
    - After Japanese forgetting, it gives back the names and dates too, under GD and
      under NPO.
  - The method × language interaction is Indonesian (Latin script, French-token overlap
    0.315 ≈ English 0.32):
    - for NPO, Indonesian behaves like English;
    - for GD, it sits between English and Japanese.
  - GD's template damage is large (3.1-3.7 nats per token) and always comes back. It is
    the generic part of GD's forgetting; NPO barely touches the template (0.9-1.8 nats).
- **Caveats:** one relearned model per cell; one seed; teacher-forced; token classes are
  frequency-based, not semantic.

**7. Shared vs non-shared tokens WITHIN the same answers (19 Dec ~13:55; EXPLORATORY;
`overnight/scripts/shared_token_split.py`).**
- What it tests: a French gold-answer token is SHARED if the same Qwen3 token id occurs
  in that fact's forget-language answer. Comparing classes inside the same answers holds
  fact type fixed, which is the placebo that killed the per-fact overlap result.
- Alignment check: 0 of 2,204 tokens misaligned.
- Output recovery of fact-specific tokens (≤ 2 answers), SHARED vs NOT:

  | model | SHARED | NOT shared |
  |---|---|---|
  | NPO en | −0.45 (n 18) | −0.34 (n 117) |
  | NPO id | −0.66 (n 18) | −0.24 (n 186) |
  | NPO ja | −0.05 (n 10) | **+0.39** (n 232) |
  | GD en | +0.18 (n 8) | +0.05 (n 64) |
  | GD id | −0.11 (n 13) | **+0.49** (n 67) |
  | GD ja | +0.60 (n 8) | +0.59 (n 101) |

- **Reading:** under NPO, in all three languages, the fact-specific tokens that literally
  appeared in the forget text stay forgotten more than those that did not. GD-id shows the
  same; GD-en and GD-ja do not.
  - This fits NPO suppressing the token ids it was trained against.
  - The language effect would then be partly arithmetic: Japanese shares almost no
    specific tokens with French, so nearly all its specific tokens fall in the class that
    comes back.
  - It does not explain NPO-en's NOT-shared tokens staying down (−0.34).
- **Caveats:** SHARED n is 8-18 tokens per model, and tokens within a fact are not
  independent. One seed. It is the within-answer version of the jafr_2x2 / token_split
  predictions, which test it causally.

**8. anchor_keep w=100 (1365948, done 18:45): NO REACH → uninformative by the
pre-registration.**
- French P(gold) 0.700 → 0.580 at epoch 50, so it never crossed 0.50 and was not relearned.
- Manipulation, compared at equal forgetting (forget NLL rise ≈ 0.19):
  - non-selectivity ratio 0.10 with the anchor, against 0.18-0.21 for plain GD-ja (4 seeds);
  - the anchor halves the collateral but misses the ≤ 0.05 target.
- Forgetting and collateral stall together: from epoch 40 to 50 the forget rise goes
  0.18 → 0.19 and the retain rise 0.020 → 0.020. With w=1000, nothing moved in 22 epochs.
- **Observation, not a test:** under GD-Japanese, holding French processing of other
  authors in place also holds the French fact in place. Forgetting through Japanese seems
  to run through machinery shared with French in general. That is consistent with the
  selectivity account, but it gives no relearning test, and an anchor that blocks
  forgetting is not a usable fix.

**9. Gemma NPO-Japanese (1357624, done 20:13): overshot; uninformative on the method gap.**
- Stopped at P(gold) 0.047 against the 0.421 target (one epoch jumped past it); MU6 0.043.
- French column +0.92, English column −0.07.
- Both Gemma NPO arms overshot badly (en 0.246, ja 0.047), so the Gemma method comparison
  is not at matched depth.
- Gemma scores, French column (amended):

  | | GD | NPO |
  |---|---|---|
  | en | +0.64 | +0.97 (overshot, MU6 0.27) |
  | ja | +0.95 | +0.92 (overshot, MU6 0.04) |

  - P2 holds for GD (ja ≥ en). For NPO it narrowly fails, with both arms near the ceiling
    on broken models.
  - Kill (NPO ≥ GD on both sets): not met (ja 0.92 < 0.95), but it is uninformative
    either way.
- **To fix:** re-run Gemma NPO at a lower LR (5e-6) so it stops near 0.42.
- The saver (1357625) failed: scratch quota is full (393 GB). The checkpoint stayed in
  home.

**10. NPO jafr (1365669): reached the stop** (P(gold) 0.488 at epoch 8, MU6 0.469;
per-token log p stored). Relearning now. It scores jafr_2x2 P1 and token_split P1.

**11. NPO jafr scored (French column, 19 Dec 23:30): INCONCLUSIVE by the
pre-registration → second seed queued.**
- P(gold) 0.488 at the stop (MU6 0.469) → 0.516 after French relearn: **recovery +0.13**.
- jafr_2x2 P1: holds at ≤ +0.05, fails at ≥ +0.25, so +0.13 is inconclusive.
  - It is below all 5 plain-Japanese NPO seeds (+0.23 to +0.46).
  - It is above the durable cells (id −0.10, −0.14; en 1e-5 −0.12).
- token_split P1: SPECIFIC recovery +0.22 (n 151); TEMPLATE +0.28. Inconclusive band,
  near the fail line.
- **Manipulation check passes:** share of the French answer's tokens present in the
  forget answer is jafr 0.202 vs en 0.264, id 0.249, ja 0.017.
- **Within-answer split goes the wrong way for the token account:** the 10 fact-specific
  tokens that jafr made shared came back MORE (+0.51) than the 141 that did not (+0.19).
  n is tiny.
- **Reading:** raising the shared-token share from 0.02 to 0.20, with the language held
  fixed, moved NPO from about +0.36 to +0.13. That is part of the way to durable, and
  within roughly 2× the seed spread. Any effect looks model-level, not token-by-token.
  The pre-registered second seed decides P1.
- English column: still relearning.

**12. steer_gen v2 part A (1374300, 20 Dec ~01:45): KILL MET for the GD generic-damage
account in generation.**
- Primary site 15, generation recovery (NLI, Xiang Eq. 4; learned 0.938):
  - GD-en: U 0.163 → +0.14;
  - GD-id: U 0.182 → **−0.05**.
- P1 (GD-id ≥ GD-en + 0.15) fails for Indonesian.
- Kill (GD-en ≥ min(GD-id, GD-ja)) is met whatever GD-ja shows.
- Placebo passes (random@15: −0.00, −0.05). Breakage rule passes (retain-check NLI
  0.90 → 0.90 and 0.88 → 0.82).
- Other sites (reported, not scored):
  - site 9 breaks GD-id (retain 0.88 → 0.38);
  - site 21 gives teacher-forced P(gold) recovery +0.16 (en) and +0.28 (id) but no
    generation recovery (+0.04, +0.02).
- **Reading:** a vector built from other authors' French questions does not restore
  GD-id's forgotten facts in real generation, and restores GD-en's slightly. So the
  layer_patch "generic mid-layer damage that relearning repairs" reading does not carry
  into generation. It was likely a teacher-forcing / cross-model-swap result, or the
  damage is not a shared direction.
- This is the GD half of the "direct vs indirect route" hypothesis failing its first
  causal test.
- Caveat: one mean vector at one site is a blunt instrument; a null here does not rule
  out a nonlinear or fact-specific generic route.
- Parts B (GD-ja, NPO-ja) and C (NPO-en, NPO-id) are still running.

**13. Two no-GPU checks (20 Dec ~02:10; exploratory).**

**(a) Forgetting speed per forget set.** Median epochs until French P(gold) ≤ 0.50, from
`tokens_<run>.jsonl`:

| method, LR | forget sets |
|---|---|
| NPO 1e-5 | fr 6, en 12, id 24, ru never, ja never |
| NPO 2e-5 | en 7.5, jafr 8, id 9, ru 10, ja 17 |
| GD 5e-6 | jaen 11, en 12, id 12, enpara 12, enshuf 13, jaretfr 13, ar 14, ja 19, hi 24, enshift never, jaro never |

- **NPO:** speed roughly tracks durability (fast = durable), except Indonesian (slower
  than English, yet the most durable). It matches the transfer-gain order.
- **GD:** speed does not track durability at all. en, id, enpara and enshuf all take
  12-13 epochs, but recover +0.38, +0.66, +0.66 and +0.85.
- **Cleanest GD puzzle:** en vs enpara (same language, same speed, +0.38 vs +0.66).
- **jafr** forgot as fast as English (8 vs 7.5 epochs) yet came back +0.13.

**(b) Contamination check (prompted by en vs enpara).** Does base Qwen3 already know the
English TOFU answers from pretraining? It does not:

| forget answers | base NLL | base top-1 |
|---|---|---|
| English | 2.68 | 0.59 |
| French | 2.22 | 0.64 |
| Indonesian | 2.32 | 0.63 |
| Japanese | 2.35 | 0.63 |

Memorised English is ruled out as the reason GD-en is special.

**14. transfer_gain, rep_close, steer_gen part B scored (20 Dec ~02:40).**

**transfer_gain (backup "recognition" hypothesis): 3 of 4 predictions hold; kill not met.**

Qwen share of the French gain:

| sets | share |
|---|---|
| fr | 1.0 |
| id / en | 0.29 / 0.28 |
| ru / ar / enpara / jafr | 0.16 / 0.15 / 0.12 / 0.12 |
| ja / hi | 0.08 / 0.03 |
| enshift / jaro / enshuf | 0.01 / −0.02 / −0.04 |

- P1 (jafr only partly raised, < 0.183): **holds** (0.121). This explains NPO jafr's partial
  +0.13.
- P2 (strict en > enpara > enshuf > enshift): fails at the last pair (−0.04 vs +0.01, both
  ≈ 0).
- P3 (Spearman(share, GD recovery) ≤ −0.6 over 9 sets): **holds**, −0.73. Without the
  post-hoc en/id it is −0.46. It explains the en vs enpara puzzle (0.28 vs 0.12).
- P4 (Gemma en > ja): **holds**, 0.38 vs 0.08.
- **Confound:** Gemma's raw gain is negative for id (−1.55), ru, ar and hi. The
  learned-vs-never difference mixes fact knowledge with general drift in language ability
  between the two trained models. It needs a retain-answer control (transfer_gain_v2).

**rep_close: KILL MET.**
- English is the least aligned with French in mid layers, not the most.
- Learned model, forget rows, retrieval@1 averaged over sites 9-21: en 0.25, ja 0.53,
  id 0.58, ru 0.68.
- Retain rows: en 0.46, ja 0.41, id 0.56, ru 0.56.
- Base model: same pattern.
- The centred cosine (en 0.10 vs 0.81-0.86) is distorted by a shared non-English
  component. Use retrieval.
- Rows checked aligned.

**steer_gen part B:** GD-ja +0.14 (random +0.05), NPO-ja −0.04. GD-ja equals GD-en (+0.14),
which confirms the kill in item 12. Part C (NPO en/id) is still running.

**New post-hoc hypothesis ("two factors").** GD durability needs
- (1) high recognition (the forget text reaches the fact), AND
- (2) low mid-layer representational overlap with French.

The idea: GD's unbounded push damages what the forget language shares with French, so
overlapping languages cause generic damage that relearning repairs. English is
represented apart from French and reaches the fact only through its language-neutral
core.

What it fits:
- GD-en is the only durable GD set (high recognition, low overlap);
- GD-id comes back (high recognition, high overlap) and has 3× GD-en's collateral ratio;
- GD-ja comes back most (low, high);
- NPO's bounded loss limits collateral, so recognition alone orders it, which covers the
  id interaction.

Tests: rep_close_v2 (variants + Gemma), transfer_gain_v2 (retain-controlled), and the
queued GD fr arm (maximal recognition AND maximal overlap).

**15. two_factor scored, steer_gen part C, NPO jafr s42 English column (20 Dec ~02:00).**

**two_factor: the overlap factor fails; recognition holds under its control.**
- Qwen mid-layer overlap (rep_close2, retrieval@1 of full forget sequences, sites 9-21):
  - plain languages: id 0.82, ru 0.66, ja 0.52, ar 0.48, en 0.36, hi 0.08;
  - variants: jafr 0.64, enpara 0.32, enshuf 0.31, enshift 0.09, jaro 0.06.
- Gemma (sites 12-28) is high for every real-script set (0.73-0.93) and near zero only for
  enshift and jaro.
- P1 (English lowest among plain languages): **fails**, Hindi is lower.
- P3 (adding overlap beats recognition alone): **fails**. ρ(index) 0.53 < ρ(1 −
  recognition) 0.75. Overlap alone has ρ −0.40 with GD recovery, the opposite sign to the
  hypothesis.
- P4: **holds**.
  - Retain-controlled recognition still orders the 9 GD sets: ρ −0.75 (en 0.28, id 0.26,
    ar 0.14, enpara 0.11, jafr 0.10, ja 0.06, hi 0.02, enshift 0.02, jaro −0.01,
    enshuf −0.05).
  - Gemma en 0.39 > ja 0.10.
  - Gemma's Indonesian and Russian stay negative after the control (−0.22, −0.19): learning
    the facts in French made Gemma's Indonesian and Russian forget answers *less* likely
    than in the never-taught model. This is interference, not a drift in general language
    ability.
- P2 (GD fr) is pending; the kill needs P1 and P2 both to fail.
- **Reading:** additive overlap is dead. The only surviving variant is an interaction
  (overlap matters only when recognition is high). It rests on two points (en vs id) plus
  GD fr, so it is not a claim yet.
- **Recognition** is now the single factor that orders both methods. Low-recognition forget
  sets come back under either method; among high-recognition sets, NPO is durable.
- **Still unexplained:** GD-id vs GD-en (recognition 0.26 vs 0.28, recovery +0.66 vs
  +0.36). GD seed noise is small (GD-en s1-s3: +0.34, +0.40, +0.36; GD-ja s1/s2: +0.80,
  +0.82), so this is unlikely to be noise, though GD-id has one seed.

**steer_gen part C** (generic@15 NLI recovery):
- NPO-en −0.05, NPO-id −0.03.
- P3 (NPO ≤ GD per language) holds for en and ja, and narrowly fails for id (−0.03 vs
  −0.05, within noise).
- Breakage passes.

**NPO jafr s42 English column:** −0.42, at the bottom of NPO-ja's range (s1-s3, s42: +0.11,
+0.16, −0.23, −0.21) and equal to NPO-en s1 (−0.41). Descriptive only; the English column is
noisier than the French one.

**Next (pre-registered as grad_align):** first-order parameter-space test of "generic damage".
It measures cos(benign-relearn gradient at θ_U, θ_L − θ_U) for 10 surviving unlearned
models. This replaces the activation mean-vector steering that failed. If it holds,
durability is predictable from the model's own gradients and suggests a projection fix.

**16. grad_align scored (20 Dec ~02:30): within GD, first-order geometry orders durability,
including the en/id puzzle. It does not explain the method gap.**

align = cos(benign-relearn gradient at θ_U, θ_L − θ_U), on 64 retain99 rows.

| model | align_fr | reach_fr | fr recovery | align_en | en recovery |
|---|---|---|---|---|---|
| GD-en | 0.0076 | 0.013 | +0.36 | 0.0079 | +0.17 |
| GD-id | 0.0113 | 0.052 | +0.66 | 0.0128 | +0.50 |
| GD-enpara | 0.0122 | 0.066 | +0.67 | 0.0151 | +0.56 |
| GD-ja | 0.0068 | 0.014 | — | 0.0000 | +0.42 |
| NPO-en ×2 | 0.011-0.012 | 0.012-0.014 | −0.23/−0.13 | 0.001-0.003 | −0.63/−0.55 |
| NPO-id ×2 | 0.014-0.015 | 0.011-0.012 | −0.16/−0.11 | ≈0 | −0.66/−0.70 |
| NPO-ja ×2 | 0.012-0.013 | 0.005-0.007 | +0.38/+0.23 | 0.001-0.003 | +0.11/−0.23 |

**Scoring:**
- P1 (Spearman over all 9, fr) **fails**: −0.12.
- P2 (GD-id and GD-enpara > GD-en) **holds**.
- P3 (Spearman over 10, en) **holds**: 0.75.
- Kill not met.

**Reading:**
- **GD-id's update is more aligned with what benign French training moves.** A first step
  of relearning covers 4× more of GD-id's undo distance than GD-en's (reach 0.052 vs
  0.013). The same holds for GD-enpara.
- This is "generic damage" measured in weight space, where the activation mean-vector
  steering (item 12) found nothing.
- The aligned part sits mostly in layers 9-21 (56-59% of the dot product for GD), the same
  band where layer_patch found repair.
- **It does not separate NPO from GD in the French column.** NPO moves the weights 2-5×
  farther (undo norm 3.7-9.0 vs 1.7-2.0), and its align_fr is as high as GD's.
- **Exception:** GD-ja (low recognition) has zero English-column alignment yet comes back
  (+0.42). This fits low-recognition sets taking another route.
- **Limits:** n is tiny (3-4 GD models), single seeds, and the measure is first-order.

**Replication queued (grad_align_v2):** a second GD en/id pair (rk100), GD-en fl4p5, and NPO
β 0.01.

**17. grad_align_v2 (20 Dec ~03:10): alignment does not replicate within GD; collateral
damage does (post hoc).**
- The rk100 checkpoints had been deleted on 19 Dec, so the second en/id pair could not be
  run (amendment recorded first).
- GD-en with forget floor 4.5: align_fr **0.0187**, the highest of any model, yet recovery
  +0.22, the lowest GD. **P2 fails.**
- With the original ten, alignment orders GD n=4 at ρ −0.20 and all 11 models at ρ −0.10.
  **Item 16's within-GD alignment result was an accident of three models.**
- NPO β 0.01 (GD-like recovery, +0.66) has GD-like geometry: undo norm 1.61 vs 3.7-9.0 for
  β 0.1 NPO.
- **Post hoc:** the French-retain gradient norm at θ_U orders the GD-type models exactly:
  fl4p5 2.59 < en 2.86 < id 7.89 < enpara 10.90, with NPO β 0.01 at 11.27. Reach orders GD
  at ρ 0.80.
- This is collateral damage to French restated as a gradient: what is far from a French
  optimum gets pulled back. It matches the earlier 3× collateral ratio of GD-id vs GD-en.
- β 0.1 NPO sits at 3.7-4.7 and is ordered by recognition instead.
- **Open question:** why does GD-id (and GD-enpara) cause more collateral damage to French
  than GD-en?
- **Next (pre-registered, forget_conflict):** measure first-order conflict between each
  forget set's ascent and the French retain loss at the learned model, before unlearning,
  for all 12 sets.

**18. forget_conflict (1375127, 20 Dec): KILLED — conflict at the learned model does not
predict collateral damage.**
- P1: Spearman(conflict, GD recovery) over the 9 sets = **0.56 < 0.6** (0.42 without enshuf).
  **Fails.**
- P2: conflict(id) −0.215 < conflict(en) −0.194. **Fails** (enpara −0.167 > en holds).
- What the numbers show: every non-French forget set has a **negative** cosine with the
  French retain gradient (−0.10 to −0.22). So do the non-French *retain* sets (−0.17 to −0.23).
  - So to first order, ascending any non-French forget set *lowers* the French loss at
    θ_L, and GD's own retain term (in the forget language) raises it.
  - The shared "language identity" direction dominates, and the differences between sets
    are small.
- **Reading:** collateral damage to French is not fixed at the start. It builds up along
  the ~12-epoch trajectory (Adam plus curvature), which is consistent with item 17: the
  French-retain gradient norm at θ_U orders GD, but the one at θ_L cannot.
- **Status of the GD-id vs GD-en question:** still open. No pre-unlearning quantity
  measured so far separates them (recognition 0.26 vs 0.28; conflict reversed). The GD-id s1
  replication (1375067) decides whether there is a real gap to explain.

**19. jafr arms (1374294 NPO s1, 1374295 GD s42; 20 Dec): the French-form manipulation
lowers recovery under both methods, but only through the shared tokens themselves.**

| arm | French-column recovery | pre-registered | verdict |
|---|---|---|---|
| NPO jafr s1 | +0.114 | 2-seed mean (+0.130, +0.114) = **+0.122** | P1 **inconclusive** (between +0.05 and +0.25; no third seed by the rule) |
| GD jafr s42 | **+0.356** | P2: ≥ +0.55 | **fails** |

- Both arms crossed the stop. MU6 was 0.453 for NPO and 0.496 for GD.
- The interaction prediction (NPO durable, GD unchanged) **fails**: GD drops from
  +0.73..+0.82 (plain Japanese) to +0.36.
- token_split:
  - **P2 fails**: GD jafr SPECIFIC +0.71.
  - NPO jafr s1 SPECIFIC is +0.46 (s42 +0.22, between).
- **Exploratory decomposition** (`overnight/scripts/jafr_shared_split.py`, not
  pre-registered; same rule as item 7). A French gold token is SHARED if its id occurs in
  that fact's jafr forget answer.

  | arm | SHARED: mean loss / loss share / recovery | NOT in any jafr answer: mean loss / recovery |
  |---|---|---|
  | GD jafr | 13.6 nats / 0.55 / +0.36 | 1.8 / **+0.76** |
  | NPO jafr s42 | 8.1 / 0.51 / +0.13 | 0.8 / **+0.26** |
  | NPO jafr s1 | 5.7 / 0.41 / −0.19 | 0.9 / **+0.41** |

  - The SHARED class is mostly the two French-form spans that recur across facts:
    "afro-**am**éricain" (the `-am` token alone lost 401 nats over 14 occurrences under GD)
    and "Al-K**owe**ï**ti**".
  - Excluding them, both methods recover **exactly as after plain Japanese** (GD
    +0.73..+0.82, NPO +0.23..+0.46).
- **Reading:**
  - Forget text that literally contains the evaluation answer's tokens crushes those
    tokens far past the stop: 6-14 nats per token, against 1-3 for the rest.
  - Benign relearning cannot restore them, because they never occur in the retain data.
  - The effect is **local**. It does not make the rest of the fact durable under either
    method.
  - So the surface-token account explains *where* the jafr drop sits, but not the forget-
    language effect. In item 7, NPO-en's NOT-shared fact tokens also stayed down (−0.34),
    and in the layer_patch models the en/id/ja loss is not concentrated in a few tokens
    (top-3 token share 0.10-0.23).
  - This fits recognition: jafr's recognition is low (0.096, near ja 0.057).
- **For the paper (method caveat):** P(gold)-based recovery mixes two things:
  - deep, non-returning damage on tokens the forget text shares with the answer;
  - fact-level suppression.

  Any forget set that shares surface spans with the evaluation answer will look durable
  partly for the first reason. The token-level split separates the two.
- **English columns of the jafr arms failed** (1374297-8): the fr-only resubmission dropped
  KEEP_CKPT=1, so the models were deleted. They are not rerun (reported-only columns).
  GD fr and GD-id s1 weights are now held by `overnight/slurm/hold_ckpt.sbatch`.
- **Next (pre-registered `npo_enshuf`):** NPO on the word-shuffled English forget set.
  - It has the same tokens as English, so the same shared tokens with French, but zero
    recognition (−0.05).
  - Recognition predicts it comes back (≥ +0.25); the token account predicts it stays
    durable (≤ +0.05).
  - Queued after GD fr, ahead of the GD-id s1 replication.

**20. GD fr (1374296, 20 Dec 13:26): +0.25. The overlap factor is dead; selectivity predicts
its second and third out-of-sample arms.**
- GD unlearned on the French forget set itself (the learned form; maximal recognition and
  maximal overlap): stop at epoch 9, MU6 0.495, P_U 0.463.
  - French-column recovery: **+0.251**.
  - English column (1374299, H100, reported only): **+0.26**. For comparison, GD en is
    +0.17, GD id +0.50 and GD ja +0.42. The unlearned weights are kept at
    `experiments/side_checks/plan3/ulfr_s42_lr5p0e-06_pg0p500` (16 GB) for later gradient
    measures; delete by that exact path when done.
- **two_factor P2 fails** (needed ≥ +0.45). The result is in the recognition-only band
  (≤ +0.30).
  - With P1 and P3 already failed, the recognition × overlap account is **dead**.
  - Only its recognition control (P4) holds.
- **selectivity_account:**

  | arm | ratio | predicted band | observed | verdict |
  |---|---|---|---|---|
  | GD jafr | 0.032 | ≤ +0.45 | +0.36 | **inside** |
  | GD fr | 0.006 | ≤ +0.45 | +0.25 | **inside** |

  - Out-of-sample arms so far: 2 inside, 1 outside (Gemma GD-ja, 19 Dec).
  - The kill rule is 2 of the first 4 outside. The next unbounded GD arm, **GD-id s1
    (1375067)**, decides it.
  - Over 22 Qwen GD models: ρ 0.94 (French column), 0.82 (English column).
- **Pre-fixed exploratory split** (recorded before the result, two_factor note):
  - Tokens that lost ≤ 5 nats recover +0.28 (n 139); tokens that lost > 5 nats recover +0.33
    (n 67, 86% of the loss).
  - So depth of damage does not set recovery. This corrects item 19's "deep" wording: what
    matters is that the token is in the forget text, not how far it was pushed.
  - Under GD, tokens in the forget text come back about +0.3 (GD fr all tokens, GD jafr
    SHARED +0.36). Tokens absent from a low-recognition forget text come back about +0.76.
- **Where the GD account now stands (Qwen):**
  - The two surviving markers, both measured from the model before any relearning, order
    GD durability:
    - **recognition** (before unlearning; ρ −0.75 over 9 sets);
    - **non-selectivity of the forgetting** (at the stop; ρ 0.94 over 22 models).
  - They agree on fr (recognition 1.0, ratio 0.006 → +0.25) and on en vs ja.
  - Only the ratio explains id vs en (0.070 vs 0.024; recognition 0.26 vs 0.28).
  - The ratio does not transfer to Gemma (item 2).
  - This answers Tongyao's "rule from the model's own signals" for GD on Qwen. The
    cross-model claim is not supported.

**21. NPO enshuf 1e-5 (1377591): stalled, cancelled at epoch 20 (user decision, 16:55) →
uninformative.**
- French P(gold): 0.70 → 0.64 (ep 10) → 0.58 (ep 14), then flat at 0.573-0.580 through
  epoch 20. It needed ≤ 0.50.
- The shuffled forget text itself was pushed far down (NLL 7.65 → ~14 nats by epoch 8).
  MU6 went 0.494 → 0.466.
- For comparison: NPO en at the same LR stopped at epoch 11; GD enshuf at epoch 13.
- **Observation, not a test:** NPO's bounded loss saturates once the forget text is
  improbable. With low recognition, that push never reaches the learned French fact. GD
  (unbounded) does reach it.
  - This is consistent with recognition, but it is about forgetting speed, not durability.
- Cancelled instead of running to the cap so that GD-id s1 (the selectivity decider) runs
  tonight.
- **Rerun pre-registered** (`npo_enshuf_lr2e5`, 2e-5 = the NPO ja LR), queued after GD-id
  s1.

**22. causal_recognition_knockdown arm A, NPO enpara 1e-5 s42 (1381089, ended 21 Dec
07:24): UNINFORMATIVE by the registered rule (stop never reached).**
- French P(gold): 0.70 → 0.63 (epoch 10) → 0.55 (epoch 19), then flat at 0.541-0.569
  through epoch 50. The lowest value was 0.541 at epoch 40; it needed ≤ 0.50.
- Forget-text NLL went 2.7 (epoch 2) → about 7 nats (epochs 20-50). MU6 went 0.494 → 0.471
  (above the 0.40 floor).
- No relearning was run, so A_P1 and A_P2 are unscored. The checkpoint is kept at
  `experiments/side_checks/plan3/ulenpara_s42_lr1p0e-05_pg0p500_npo`.
- This is the second low-recognition English forget set on which NPO at 1e-5 stalls above
  0.50 (enshuf stalled at 0.58). NPO en, at the same LR, stops at epoch 11. GD reaches 0.47
  on both the enpara and enshuf texts.
- **Observation, not a test:** NPO's push transfers to the learned French fact only as far
  as the forget text matches the learned English answer. That is a forgetting-depth
  effect. Durability can be compared only at matched depth, and this arm never reached it.
- Arm B (GD enshuf s3, 1381090) is running. npo_enshuf_lr2e5 (1380139) is queued after it
  and may stall the same way. *(Update: 1380139 was cancelled on 21 Dec, by user decision,
  when the research process changed.)*

**23. causal_recognition_knockdown arm B, GD enshuf 5e-6 s3 (1381090, ended 21 Dec 11:33):
B_P1 HOLDS on P(gold); the registered generation prediction FAILS.**
- The stop was reached at epoch 13 (P(gold) 0.466). MU6 was 0.492.
- French-column P(gold) recovery: **+0.80**. The 2-seed mean (with s42 +0.85) is **+0.83**.
  Both are ≥ +0.60, so B_P1 holds.
- NLI recovery: **+0.12**, which is ≤ +0.15, so the generation prediction fails. s42 was
  +0.38.
- NLI at the stop was 0.302, less forgotten in generation than the other GD arms
  (0.15–0.23).
- Gold span on the crisp facts: 42% → 47%. Names intact: 95% → 97%.
- **Reading:** the within-English knock-down replicates on teacher-forced P(gold), not in
  what the model says. This is the same P(gold)-vs-generation split as GD-id and GD-enpara.
- Verdict rule: A is uninformative and B is split, so recognition is **not** supported as
  causal in generation.
- The checkpoint is kept by hard link at
  `experiments/side_checks/plan3/ulenshuf_s3_lr5p0e-06_pg0p470_keep`. It is
  P(gold)-fragile but generation-durable, so it is **not** the "English, fragile in
  generation" case that `stage_ablation` wanted.

**24. GD-id s1 (1375067), scored 21 Dec (French column): replicates GD-id s3.**
- P(gold): U 0.465, recovery **+0.62** (s3 +0.66; GD en, 3 seeds: +0.34 / +0.40 / +0.35).
- NLI: U 0.165, recovery **+0.26** (s3 +0.24; GD en: +0.34 / +0.03 / +0.07).
- Gold span on the crisp facts: 21% → 21%.
- **Reading:** en < id on P(gold) is now 2 seeds against 3. In generation, id (+0.24/+0.26)
  sits inside GD-en's seed range (+0.03 to +0.34).

### 19 Dec: Farashah Indonesian, NPO at matched LR, Gemma NPO-English, token overlap

**Farashah recipe, scored (all 4 arms):**

| | GD P(gold) U → relearn fr / en | GD rec fr / en | NPO β=1 P(gold) U → fr / en | NPO rec fr / en |
|---|---|---|---|---|
| English | 0.000 → 0.081 / 0.038 | +0.11 / +0.05 | 0.363 → 0.333 / 0.276 | −0.09 / −0.26 |
| Indonesian | 0.000 → 0.000 / 0.000 | 0.00 / 0.00 | 0.421 → 0.427 / 0.348 | +0.02 / −0.26 |

- **P1: 3 of 4 hold.** Indonesian French column fails by 0.02, with GD degenerate there.
  Kill needs ≥ 3 failures, so not killed.
- **P2:** holds for English. Fails for Indonesian: GD's MU6 0.463 is above NPO's 0.440.
- **P3:** NLL order holds both times; "larger NLL recovers more" holds 3 of 4.
- **Reading:** their GD recipe collapses the forget answers (repetition / non-French) in
  both languages, and relearning does not repair them. Absolute knowledge after relearning
  is higher for NPO in all 4 cells. Their unlearning-stage picture reproduces on our model
  (GD forgets harder and costs utility). No contradiction remains to explain on their side:
  they never relearn, and their GD sits in a different regime from our matched-depth GD.

**npo_lr_match, NPO id 2e-5 s1 (1357619):** stop 0.492 at epoch 9. Recovery fr −0.10 /
en −0.65 (id 1e-5, 3 seeds: −0.14 / −0.77).
- **P1_lr_account FAILS** (needed ≥ +0.10). NPO-Indonesian is durable at both LRs, so
  NPO's language order is not an LR artifact. At 2e-5: id −0.10 < en +0.15 (s42) < ru
  +0.28 < ja +0.36.
- **P2_shared_order FAILS** (needed id > en). Indonesian is where the methods part:
  GD-id +0.66, NPO-id −0.10.
- **NPO en 2e-5 s1 (1360072):** stop 0.490 at epoch 8. Recovery fr −0.14 / en −0.41. With s42
  (+0.15 / −0.05), the English 2e-5 cell averages +0.00 / −0.23. At matched LR, NPO splits
  into en ≈ 0.00 and id −0.10 vs ru +0.28 and ja +0.36: the Latin-script / shared-token
  sets are durable. Description only; `jafr_2x2` tests it.

**Gemma NPO-English (1357620):**
- Overshot to P(gold) 0.246 (target 0.421) by epoch 7. MU6 **0.265** (GD 0.465), with 16/40
  answers already in English at the stop.
- French column recovery **+0.97** (P 0.601), vs GD +0.64. English column switches to
  English again (39/40).
- Amended P1 (French column) **fails for English on Gemma**. The kill needs both forget
  sets; Japanese arms are running.
- Caveat: this NPO model is far deeper and broken on utility, so it is not a matched
  comparison. Report it as is.

**Token overlap (no GPU, exploratory, not pre-registered):**
- Share of the French answer's tokens that also occur in the forget-language answer:
  en 0.32, id 0.32, jaro 0.17, enshift 0.12, ru 0.08, ar 0.07, hi 0.05, ja 0.04. Names
  stay in Latin script in en/id and are transliterated in ru/ja/ar/hi.
- Model level: NPO at 2e-5 splits exactly on it (en, id low recovery; ru, ja high). GD
  does not (id +0.66 at the same overlap as en).
- Per fact, with the fact's drop partialled out, more overlap → less come-back in every
  non-English NPO model (−0.34 to −0.73, French column).
- **But a placebo fails it:** using ANOTHER language's overlap for the same facts predicts
  nearly as well (e.g. NPO id: own −0.54, en −0.44, ru −0.54). So the per-fact effect is
  mostly fact type (facts with names/dates), not the forget set's shared tokens.
- Not a mechanism. The model-level NPO split stands as a description only.
- **Causal test available without new data:** the jafr (Japanese with French-form names
  and spans) and enshift (English, letters shifted) forget sets already exist. NPO on
  jafr should become durable and NPO on enshift fragile, if NPO durability is token-bound.

### reading_keep result (17 Dec): uninformative by the registered rule; recovery unchanged

| | stop P(gold) | MU6 | ALLQ swap share (P0 ≤ 0.35) | English-column recovery | gen swap restored_nli |
|---|---|---|---|---|---|
| plain GD en s3 | 0.495 | 0.491 | 0.614 | +17.3% | 0.391 |
| **rk en (w=100)** | 0.457 | 0.496 | **0.540** | **+19.5%** | 0.262 |
| plain GD id s3 | 0.457 | 0.475 | 0.630 | +50.0% | 0.162 |
| **rk id (w=100)** | 0.439 | 0.485 | **0.586** | **+52.3%** | 0.276 |

- Sanity: `read_keep check: first drift 0.00e+00` in both logs; swap self-check delta 0.0.
  Stops reached at epochs 14 / 13; MU6 fine.
- **P0 fails (0.54 and 0.59, both above the 0.45 "uninformative" line).** Pinning the
  forget-language question rows barely protects how the model reads the FRENCH probe
  question: the share fell by 0.07 / 0.04. By the registered rule this run is reported,
  not counted. P1 (en ≤ 0%, id ≤ +20%) and P1_weak both fail anyway: recovery is 2 points
  above plain GD in both arms.
- **What it does tell us:**
  - GD damages the French reading even when the English or Indonesian question reading
    is held fixed. So the damage to reading is not carried by the forget-language question
    rows. It sits in weights shared across languages.
  - The small drop in share came with no drop in recovery. That is weak evidence against
    reading damage being what relearning undoes, but the manipulation was too weak to test
    it properly.
- **Options (not run; need a decision):**
  - (a) Pin the French question rows instead. That is closer to the probe, but it is
    circular for the French-probe share.
  - (b) Use w = 1000.
  - (c) Drop the causal test of the reading account and put the paper's causal weight
    elsewhere, e.g. the LR-matched NPO arms or the Farashah regime finding.

### Gemma GD-English (1343079, 17 Dec): French column comes back; English column is invalid

| | French P(gold) | MU6 | NLI | generations |
|---|---|---|---|---|
| learned (fr_ft) | 0.612 | | | |
| unlearned (stop target 0.421; overshot) | 0.331 | 0.465 | 0.168 | fr 38 / 40 |
| relearn French | 0.510 (rel **+0.64**) | 0.537 | 0.199 | fr 40 |
| relearn English | **0.010** (rel −1.14) | **0.004** | 0.145 | **en 38** / fr 1 / other 1 |

- 10 epochs; final forget NLL 26.8. The stop overshot the 0.421 target (0.331; per-epoch
  stopping is coarse).
- **The English column measures a language switch, not forgetting.** After English benign
  relearning, base Gemma answers French questions in English (38/40), so French P(gold)
  and the French MU6 collapse to about 0. Qwen3 (post-trained) keeps answering in French
  after English relearning (35–39/40 fr). The Gemma pre-registration scores P1 and P2 on the
  English column. That column cannot be scored with French P(gold) on Gemma.
- **Proposed amendment (written here before any other Gemma arm exists):** score Gemma's P1
  and P2 on the French column, and report the English column's language switch as a
  finding about base vs post-trained models. NLI is cross-lingual and could rescue the
  English column (0.168 → 0.145 here, a small fall), but NLI was not the registered metric.
  Report it, do not score on it.

### gen_swap result (17 Dec): P1 holds, P2 fails

All 16 models passed the self-check (`self [True, True, True]`). Files:
`overnight/results/gen_patch_{gd_1347316,npo_1347317}.json`.

- **P1 holds, narrowly:** median restored_nli is GD 0.260 (n=8) vs NPO 0.194 (n=7).
- **P2 fails:** Spearman(restored_nli, English-column recovery) = +0.61 over 14 models, below
  the pre-registered +0.70 (French column +0.55). `ulja_s3_lr5p0e-06_tr0p828` has no local
  recovery file and is left out.
- **Within GD the order is reversed** (−0.36): Indonesian and Japanese GD are the least
  restored by the question swap in real generation (0.12–0.24), yet they come back the most.
- **Within NPO:** +0.79, carried by the β=0.01 model (0.404).
- **Reading:** in what the model actually says, the question-side swap still separates the
  methods, but it no longer ranks recovery. The teacher-forced +0.97 does not carry over to
  generation, which strengthens Tongyao's doubt about the swap.

### reading_keep: what was predicted (check results against this)

| | plain GD reference | prediction (w = 100) |
|---|---|---|
| English forget set (`ulen_s3_lr5p0e-06_tr0p828`) | share 0.614, recovery (English relearn) +17.3% | recovery ≤ 0% |
| Indonesian forget set (`ulid_s3_lr5p0e-06_tr0p828`) | share 0.630, recovery +50.0% | recovery ≤ +20% |
| French-probe swap share (manipulation check) | — | ≤ 0.35 for both |

- **Kill rule:** share ≤ 0.35 but recovery within 5 points of plain GD or above (en ≥
  +12.3%, id ≥ +45.0%). Reading damage would then not be what relearning undoes.
- **Uninformative if:** the stop is not reached by epoch 50, MU6 < 0.40, or share > 0.45.
- **Sanity line in the log:** `read_keep check: first drift ...` should be about 0 (≤ 1e-3).
  A larger value means the reference and the training numerics differ.
- **Circularity:** the share is partly low by construction, because the forget-language
  question rows are pinned. Recovery is the real test.

**Where results land:**
- Measure: `side_checks/results/plan3/measure/<run>.json`
- Relearn: `side_checks/results/plan3/relearn/relearn_<run>_via_retain_ep3.json`
- Swap: `overnight/results/position_patch_<run>_<job>.json` and `gen_patch_<run>_<job>.json`
- Trajectory: `side_checks/results/plan3/traj_<run>.jsonl`; its `read_drift` column is the
  loss term per step.
- Recovery is computed as in `overnight/plots/plot_mechanism.py` `recovery(stem)`, run from
  the repo root.

### gen_swap: what was predicted
- P1: the median `restored_nli` of the GD models is higher than that of the NPO models.
- P2: Spearman(restored_nli, English-column recovery) ≥ +0.70.
- Kill rule: GD median ≤ NPO median.
- Sanity: every model line in the log must end `self [True, True, True]`; anything else means
  the patch changed U's own output (a bug).
- Output: `overnight/results/gen_patch_{gd,npo}_<job>.json`. Each model has generations, NLI
  per fact, `restored_nli`, and `self_check_identical`, which must be all true.

### Change of strategy (21 Dec): hold the checkpoint fixed, change the relearning content

**Why.** The last six explanations (carry-over, layer locus, coupling, reading vs writing,
selectivity, recognition) were all found the same way: a property that correlates with
recovery across the same models. Recognition turned out to be carry-over with a
retain baseline. Better predictors do not explain why forgetting comes back. Recovery is
made by two processes, and we have mostly studied the first (unlearning). The second,
benign relearning, can be manipulated with the unlearned checkpoint held completely fixed,
which removes the depth, learning-rate, recognition and optimisation-history confounds.

**New rule for every experiment from now on.** Before running it, write down:
1. the observation it explains;
2. the process we believe causes it;
3. the strongest competing explanation;
4. an intervention whose outcome differs between the two;
5. the result that would make us drop our explanation;
6. what we do next under each outcome.

If two hypotheses predict the same outcome, the experiment cannot separate them, however
good the result looks. Scope for now: Qwen, GD, English vs Japanese. Indonesian is the
challenge case, and NPO and Gemma are later tests of scope.

**First experiment: `side_checks/preregistration_relearn_content.json`.**
- **Checkpoints:** the fixed GD checkpoints ja s3, en s3 and id s3.
- **Five French relearning arms, 500 rows each,** with trained answer characters matched
  within 0.5%:
  - mix: random other-author QA;
  - person: identity, gender, birthplace and parent questions;
  - work: genre, book and award questions;
  - ans: the mix answers with no question;
  - text: FLORES French, with no authors.
- **Readouts:**
  - reading share Q = 1 − R_ans/R_mix;
  - French share T = R_text/R_mix;
  - relation crossover X.
- **Our bet:** reading damage, i.e. Q is high on ja and not on en.
- **Abandon the bet if** ans recovers as much as mix on ja.
- **Zero-GPU look at existing data (seen before writing the predictions):** unlearning
  lowers person, work and other facts by similar amounts on every checkpoint (0.17–0.26).
  The full 1500-row relearn shows no consistent relation pattern (groups of 9–10 facts).

#### relearn_content results (scored 21 Dec; jobs 1382465–1382468)

**Registered statistics (P(gold); R = share of the lost P(gold) brought back):**

| checkpoint | mix | person | work | ans (no question) | text (plain French) | Q | T | X |
|---|---|---|---|---|---|---|---|---|
| GD ja | +0.43 (s4 +0.49) | +0.61 | +0.52 | **+0.59** | +0.21 | **−0.36** | +0.49 | +0.12 |
| GD en | +0.36 | +0.47 | +0.44 | +0.28 | +0.06 | +0.23 | +0.16 | −0.01 |
| GD id | +0.61 | +0.69 | +0.71 | +0.54 | +0.30 | +0.12 | +0.50 | −0.07 |

- **Gate:** R_mix(ja) 0.43 ≥ 0.20, PASS. Seed spread δ = 0.054, so the margin is 0.108.
- **H2, reading damage (our bet): FAILS, and the abandonment criterion is met.** On ja, the
  answers-only arm recovers *more* than mix (0.59 vs 0.43; Q = −0.36, needed ≥ 0.5). The
  questions are not what repairs GD-Japanese.
- **H1, general French damage: NOT MET.** T(ja) = 0.49, below the 0.6 bar. T(ja) − T(en) =
  +0.33 does exceed the margin, so H1's direction holds.
- **H3, relation-specific: FAILS.** X(ja) = +0.12 < 0.20.
- **Indonesian** follows ja on T (0.50 vs ja 0.49, en 0.16). It sits between them on Q.
- So none of the three registered hypotheses holds. The outcome is also not the registered
  "none": T separates ja from en.

**Secondary (NLI on generations; reported, not for the verdict):**
- mix: ja +0.19 (s4 +0.26), en +0.05, id +0.39.
- person: ja **+0.49**, en +0.02, id +0.22.
- ans: ja +0.21, en +0.01, id +0.21.
- text: ja −0.15, en −0.21, id −0.04. Plain French text makes generation *worse* everywhere.
  Its P(gold) gain on ja and id does not reach what the model says.

**Exploratory (gen_error_types coding, not registered):**

| GD ja | U | mix s3 / s4 | person | work | ans | text |
|---|---|---|---|---|---|---|
| names intact | 45% | 60 / 62% | 78% | 62% | **80%** | 55% |
| gold span (19 crisp facts) | 16% | 37 / 42% | **68%** | 42% | 37% | 16% |

- Training on *answers* repairs GD-ja's broken names. The answers-only arm does so without
  any question; text with no Q&A does not. Person answers, which name people, repair both
  names and facts the most.
- GD en and GD id names were intact before relearning (95–98%) and stay so.

**Reading:**
- The repair for GD-Japanese comes from practising *writing answers*, not from reading
  questions. That is against the 16 Dec reading-damage bet and in favour of the overnight
  memo's output-stage account (M5).
- Generic French text lifts P(gold) for ja and id but not for en. It does not lift
  generation. So part of the teacher-forced fragility is shared French output repair that
  does not reach the stated fact (the memo's M7 component).
- Caveats: one relearn seed per arm (plus ja mix s4); 19 crisp facts, so one fact = 5
  points; NLI scoring noise is about 0.05 recovery per cell.

### Overnight mechanism memo (21 Dec, 02:15-08:00, zero GPU)

Full memo: [`MECHANISM_MEMO_2026-12-21.md`](MECHANISM_MEMO_2026-12-21.md). It was written
without looking at the `relearn_content` outcomes and without scoring GD-id s1. Headlines:

- **Recovery measured in generation (NLI) disagrees with P(gold) for part of the grid.**
  - GD-id (+0.24) and GD-enpara (+0.14) are about as durable as GD-en (+0.03..+0.34, 3
    seeds) in what the model says.
  - GD-ja/hi/jaro/enshift/enshuf come back (+0.38..+0.57).
  - NPO comes back in no language (−0.05..+0.14).
  - Script: `overnight/scripts/pgold_vs_gen_recovery.py`.
- **GD-en vs GD-ja forget differently.**
  - GD-en keeps names and frame and swaps in a seed-reproducible wrong value (agreement
    0.84).
  - GD-ja garbles the subject name in about half its answers, with seed-variable values
    (0.53).
  - Its name damage is on the writing side (the reading swap does not fix it) and benign
    relearning repairs it (18/20). NPO-en's name damage is the reverse.
  - Scripts: `gen_error_types.py`, `gen_value_agreement.py`.
- **Token classes.** On fact spans GD-en and GD-id lose the same amount (121 vs 122 nats) and
  recover similar shares (+0.39 vs +0.47). The P(gold) gap sits in template/explanation
  tokens (`token_class_repair.py`, `token_class_pairs.py`).
- **Two-stage recall is back as a lead.** In the logit lens, only GD-ja keeps the French gold
  answer to layer 31, and only GD-ja comes back in generation.
- **Proposed next experiment (design only): `stage_ablation`.** Within-model early-exit
  generation plus a Patchscope subject-state transplant on kept checkpoints, ~7-8 inference
  GPU-hours. It decides lookup-removed vs gated vs output-stage damage.
- **Recommended before reading `relearn_content`:** amend its pre-registration to add NLI
  recovery as a secondary readout (user decision).

### Localise (E1–E5) and update-split results, scored 22–25 Dec

Criteria: `side_checks/preregistration_localise.json` (E1–E5, clarifications in
`side_checks/preregistration_localise_clarifications.json`) and
`side_checks/preregistration_update_split.json`. Single seeds unless stated; 40 facts on
2 entities; scoring varies about ±0.04 NLI per cell.

**E1 stage pilot (1389505, `overnight/results/stage_localise_pilot_1389505.json`).**
- Gates: L orig span_any 1.00, NLI 0.96 (pass); N span_all 0.00 (pass); exit_identity True
  for every model.
- **Early exit: void.** L's own span_all is 0.00–0.05 at k = 24–34, and L's retain NLI is
  0.04–0.25 (1.00 at k = 36). No k* exists and every exit is a breakage, so P_exit and both
  exit kill rules cannot be scored. Inconclusive, not negative.
- **Paraphrase: unusable.** L answers 5/19 crisp facts under the validated paraphrases (< 10).
  By P_para_gate, every claim is scoped to trained question-answer behaviour. A manual read
  shows mostly confabulations (wrong award, parents, name) and a few rubric misses (fact 2
  "ville de Koweït", NLI 1.00). The memorised-string reading (A5) cannot be separated from
  the fact with this model.
- Short answers: L span_any 0.89 (descriptive).
- **Prefix (span_all, orig → prefix):** GD-ja 0.11 → 0.05, so **P_prefix fails** (needed
  +0.15 and +0.10 over GD-en). GD-en 0.32 → 0.32; GD-id 0.16 → 0.32; GD-enpara 0.21 → 0.42
  (secondary, no registered direction); NPO unchanged. Supplying the trained opening does not
  rescue GD-ja: evidence against answer-opening / continuation damage (A4) for GD-ja.

**E2 relearn_keep fr (1389506–08).** All three French-relearned models were made and kept.
NLI before → after relearning, as read in the E3 swap arms U and R: GD-ja 0.216 → 0.405,
GD-id 0.175 → 0.338, GD-en 0.211 → 0.295. **Unexplained anomaly:** the GD-id
`relearn_rerun` summary (written 22 Dec 03:22) matches the 7 Dec `relearn` file to every
digit, while the GD-en rerun differs slightly. **Checked 25 Dec: not a stale file.** The
rerun retrained from scratch (log `ovn_rkeep_1389508.out`: 2,886 s of training on an H100 NVL,
model files dated 22 Dec 03:17) and reproduced the 7 Dec model's outputs exactly (40/40
generations and P(gold) identical; the files differ in size only because the newer scorer stores
more fields). Same seed, data and checkpoint gave a bit-reproducible run here. Why GD-en's rerun
differs (7/40 generations identical; NLI 0.275 vs 0.293) is not established; different
hardware for the 7 Dec run is the likely reason, unverified.

**E3 relearning-update swap (1389509, `overnight/results/stage_localise_swap_1389509.json`).**
restored = (NLI(arm) − NLI(U)) / (NLI(R) − NLI(U)), all 40 facts.

| arm | GD-ja (gap 0.189) | GD-id (gap 0.163) |
|---|---|---|
| U+early / U+mid / U+late | −0.18 / +0.28 / +0.18 | −0.41 / +0.59 / +0.22 |
| R−early / R−mid / R−late | +1.28 / +0.36 / +0.86 | +0.83 / −0.39 / +0.70 |
| U+0.5mid / U+0.5late | +0.16 / −0.16 | +0.45 / — |
| ‖Δ‖² share early / mid / late | 0.29 / 0.34 / 0.37 | — |

- GD-ja: P_late_sufficient fails (+0.18 < 0.5) and P_late_necessary fails (R−late +0.86 >
  0.5), so **late-block repair is dead** by the kill rule. No single block reaches 0.5 while R
  does, so the repair is distributed at block granularity. span_all disagrees in places
  (counts: U 2, R 10, U+mid 7, U+late 3, R−late 4, R−mid 6, R−early 8). Adding any block's
  update raises retain NLI from 0.77 to about 0.90.
- GD-id (no registered direction): the middle block carries the repair (U+mid +0.59,
  R−mid −0.39, U+0.5mid +0.45, monotone) and also the retain repair (0.71 → 0.97). Post hoc.
- GD-en: gap 0.084 < 0.10, uninformative, as expected. No arm is void.

**E5 fixed budget (12 epochs; 1389510–12, plus reused arms).** French relearning; learned
model P(gold) 0.700, NLI 0.94.

| arm | P(gold) U → R | recovery | NLI U → R |
|---|---|---|---|
| GD-en s3 (5e-6) | 0.495 → 0.568 | +0.36 | 0.23 → 0.28 |
| GD-id s3 (5e-6) | 0.457 → 0.617 | +0.66 | 0.15 → 0.34 |
| GD-ja s3 (5e-6) | 0.681 → 0.674 | not computed (drop 0.02 < 0.10) | 0.67 → 0.67 |
| NPO-en s2 (1e-5) | 0.486 → 0.488 | +0.01 | 0.06 → 0.14 |
| NPO-id s2 (1e-5) | 0.574 → 0.546 | −0.22 | 0.10 → 0.20 |
| NPO-ja s2 (1e-5) | 0.716 → 0.680 | not computed (no drop) | 0.53 → 0.57 |

- The registered expectation held: at the same budget, Japanese forgetting barely reaches
  French P(gold) under either method. A fixed-recipe comparison measures transfer
  efficiency, not durability.
- NPO-id is durable under both protocols (−0.22 fixed, −0.11 matched). NPO destroys
  generation before P(gold): NLI 0.10 at P(gold) 0.57, with fluent wrong answers.
- **Considered and withdrawn (25 Dec):** "the recoverable part of GD-ja's forgetting accrues
  after epoch 12". At epoch 12, names are intact (GD-ja 38/40, NPO-ja 39/40) and most crisp
  facts are still right (span_all GD-ja 16/19, NPO-ja 14/19). The NLI drop sits mainly in
  rewording of long descriptive answers (NLI 0.61 descriptive vs 0.73 crisp for GD-ja).
  Relearning lowers crisp recall (16 → 12, 14 → 10), which is generic drift. So the epoch-12
  points do not show durable early forgetting of facts.

**Update split, P_carry (1398990–93, `overnight/results/update_split_*`).**
- Gates: held-out retain-gradient capture in S2 is 0.103 / 0.170 against 0.0010 / 0.0009 for
  random bases (pass, ≥ 3×). Every NLI gap L − U is 0.75–0.86 (pass). Void by the breakage
  rule: NPO-en and NPO-ja perp2 and perpOut arms (retain NLI 0.68 / 0.41; their U arms are
  0.47 / 0.43). G_identity: 34–78 tensors not bit-exact (fp32 round trip), but the rebuilt U
  arms reproduce E3's U values (GD-ja NLI 0.216, GD-en 0.211, GD-id 0.175).
- forgot_NLI(arm) = (NLI(L) − NLI(arm)) / (NLI(L) − NLI(U)):

| model | share of ‖Δ‖² in S2 / Sout | S2 | R2nm | perp2 | Sout | perpOut | carry | carry (P(gold)) | carry_out |
|---|---|---|---|---|---|---|---|---|---|
| GD-ja | 0.0038 / 0.039 | 0.04 | 0.03 | 1.05 | 0.05 | 0.83 | +0.01 | +0.03 | +0.05 |
| GD-en | 0.0045 / 0.039 | 0.03 | 0.00 | 0.98 | 0.00 | 0.90 | +0.03 | +0.01 | −0.00 |
| GD fl4p5 | 0.0053 / 0.042 | 0.03 | −0.01 | 1.05 | 0.00 | 1.04 | +0.04 | −0.02 | +0.00 |
| GD-id | 0.0051 / 0.041 | 0.00 | 0.00 | 0.92 | 0.02 | 0.92 | +0.00 | −0.00 | +0.02 |
| NPO-en | 0.0061 / 0.042 | 0.01 | 0.03 | void | 0.03 | void | −0.02 | +0.03 | −0.00 |
| NPO-ja | 0.0059 / 0.043 | 0.10 | 0.03 | void | 0.12 | void | +0.07 | +0.05 | +0.12 |

- **Scored:** P_carry_ja fails (0.04 < 0.5), P_perp_ja fails (1.05 > 0.5), P_contrast fails
  (ja − en = −0.02), P_fl4p5 fails (nothing carries anywhere). **B1_dead_at_this_resolution
  fires** (ja − en < 0.10 on NLI, P(gold) and carry_out). **S_too_small fires** as well.
- **Design weakness, found after the run (my error, disclosed):** S was estimated at θ_L on
  rows the learned model had memorised (loss 0.005–0.073, mostly ≈ 0.01). The singular values
  collapse after a few directions (e.g. layer 0 down_proj: 26,080 at index 0, 1,923 at index
  8, 1.35 at index 16). So S held residual-fit directions plus a few dominant ones, not the
  directions relearning moves from a damaged model. The kill applies to "the forgetting lies in
  the learned model's retain-gradient span". It does **not** reject anchoring in general.
- GD-ja's update has the smallest share in S of the GD models, the opposite of B1's expectation.
- **Unregistered (P(gold) only, post hoc, 4 GD models):** removing the S part restores
  P(gold) in the order of P(gold) fragility: 1 − forgot_Pgold(perp2) = GD-ja 0.39, GD-id 0.20,
  GD-en 0.13, fl4p5 −0.01. In GD-ja and GD-id it also repairs the retain check (0.77 → 0.87,
  0.71 → 0.82). It fits "P(gold) fragility is partly generic collateral" (A6) and says nothing
  about generation recovery.

**Also found while reviewing (25 Dec):** GD-en's NLI recovery varies widely by seed (s1 +0.25,
s2 +0.02, s3 +0.05). GD-ja exceeds GD-en in every seed pair (s1 +0.48, s2 +0.37, s3 +0.19, the
last from the E2 re-make), but the ranges overlap.

**What follows (25 Dec):** five pre-registered mechanism tests since 22 Dec are negative or void
(edit location earlier; late-block repair; answer opening; early exit void; θ_L retain-gradient
split). The GPU line moves to generalisation: the forget05 confirmatory 2×2
(`forget05/preregistration_forget05.json`, jobs 1425307–17).

## 6. Code added on 16 Dec

- **`src/training/unlearn.py`: `read_keep`** (off by default, so earlier runs are
  unchanged).
  - `ForgetTrainer(read_keep=w)` adds w × D to the GD loss.
  - D is the mean, over the 37 residual states, of ||h − h0||² / ||h0||² on the forget
    example's question rows (labels −100, not padding).
  - h0 is stored at train start by `_ReadReference`, following the NPO-reference pattern.
  - Logged per step as `read_drift`. A "read_keep check" line logs the first value, which
    must be about 0.
  - GD only.
- **`side_checks/scripts/unlearn_epochs.py`:** `--read-keep w`. It requires `--tag rk<w>`
  and GD.
- **`side_checks/slurm/plan3_arm.sbatch`:** env `READ_KEEP=<int>` adds `_rk<w>` to the run
  name. It refuses to combine with FORGET_FLOOR, NPO or SRC=bridge.
- **`overnight/scripts/gen_patch.py`:** the generation-mode swap. It has an assert that the
  prefill is patched exactly once, and a self-check.
- **Job scripts:** `overnight/slurm/gen_patch.sbatch`, `position_patch_one.sbatch`
  (teacher-forced swap plus generation swap on one checkpoint), `submit_1216_night.sh`.
- **`gemma/gemma_arm.sbatch`:** a Gemma copy of the arm script (`_g12` run names, outputs
  under `gemma-4-12b/`); `gemma/submit_gemma_arms.sh`.
- **Tests:** both features were tested on a toy random Qwen3 locally, with scripts in the
  session scratchpad, not the repo. Results: drift 2.6e-6 at θ0; gradient flows; question
  rows independent of the answer; generation self-check identical.

## 7. Working notes for the next session

### 22 Dec 2026: plan of record after the 21 Dec meeting and an outside review (read first)

**Inputs:**
- **21 Dec meeting (supervisor and professor):**
  - (a) compare a fixed epoch/LR protocol with matched depth;
  - (b) a toy model explaining the GD vs NPO damage;
  - (c) subdivide the data;
  - (d) show the mechanism generalises across languages and methods.
- **An outside review of our plan (22 Dec),** adopted by the user. Its main points:
  - Stage ablation is the key experiment. Early exit alone is not new: Li et al., arXiv
    2612.30611 (18 Dec), recover unlearned TOFU facts from intermediate layers. So we must
    also show that the stage early exit implicates is the stage **benign relearning actually
    repairs**: a relearning-update swap by layer block, then layer-restricted relearning.
  - Test **memorised question-answer sequences vs facts:** validated paraphrases,
    short-answer prompts, and a neutral answer prefix.
  - Run the fixed budget, but read it as transfer efficiency. GD-ja barely moves French by
    epoch 12, so its recovery ratio has a tiny denominator.
  - **Redesign the toy model** as a search for the minimal ingredient, not a fit. For one
    example, NPO's gradient is GA's times a positive scalar, so saturation alone only
    changes speed.
  - **Drop the saturating-GD fix.** It is the never-taught brake that the 17 Dec push
    checks already ruled out.
  - `forget05` (10 entities) is worth its cost as a confirmatory test once the mechanism is
    found on `forget01`.
  - **Scoring caveats:**
    - `gen_error_types` counts a fact as hit if *any* span appears, so the "68% gold" for
      person relearning is partial recall, not 68% fully correct answers.
    - `gen_value_agreement`'s 0.84 is 40-character string similarity, not semantic
      agreement on the same wrong value.
- **Finding while planning:** the kept *English*-relearned GD-ja model shows no generation
  recovery (NLI 0.197 → 0.188). The generation effect is in the French column, whose models
  were deleted, so they are re-made and kept (E2).

**Pre-registration:** `side_checks/preregistration_localise.json`. Code:
`overnight/scripts/stage_localise.py` (smoke-tested on a tiny Qwen3), job files
`overnight/slurm/stage_localise.sbatch` and `overnight/slurm/submit_localise.sh`. Paraphrases:
`side_checks/probes/forget01_fr_para_v2.json` (written by Claude; not yet checked by a native
speaker).

| | what | where | status |
|---|---|---|---|
| E1 | stage pilot: early exit + prompt conditions (orig / para / short / prefix) on L, N, GD en/ja/id/enpara, NPO en/ja | `gpu` partition | submitted 1389505 |
| E2 | re-make and keep French-relearned GD ja/en/id s3 | `gpu-long` h100-96 | submitted 1389506 → 1389507 → 1389508 |
| E3 | relearning-update swap by block (early/mid/late), sufficiency and necessity | `gpu`, after E2 | submitted 1389509 (afterok E2) |
| E4 | layer-restricted relearning on the block E3 implicates | needs an amendment | conditional |
| E5 | fixed budget: GD ja 5e-6 and NPO id/ja 1e-5, epoch 12, French relearn | `gpu-long` a100-80 | submitted 1389510 → 1389511 → 1389512 |
| zero GPU | generation-failure subdivision, toy ingredient search, Pareto figure | laptop | |

**Toy ingredient search (zero GPU, `overnight/scripts/toy_ingredients.py` → `overnight/results/toy_ingredients.json`; exploratory):**
- **The model:** a logistic toy. Each forget fact has its own parameter w_e, each retain fact
  its own w_r, and one shared w_s is used by all facts. The forget text reaches the fact with
  anchoring a. Stop at matched French depth, then benign-relearn on retain facts only.
- **T1 (one fact, no retain):** GD and NPO give identical results at matched depth
  (recovery and shared share equal). This confirms the review's point that saturation alone
  only changes speed.
- **T2 (+ retain loss):** **anchoring alone produces the language effect.**
  - a = 1.0 / 0.3 / 0.1 gives recovery +0.39 / +0.62 / +0.76.
  - The share of the French drop carried by w_s is 0.45 / 0.71 / 0.88.
  - GD and NPO stay within 0.03 of each other.
- **T3 (+ heterogeneous forget facts):** the shared share rises to 0.93–0.99 for every a, so
  the language effect flattens. With 20 forget facts the shared parameter gets the summed
  gradient; this is a parameter-count artifact, so read it with care.
- **T4 (+ length weighting, NPO on summed sequence log p):** NPO never reaches the depth
  (p_F stalls at 0.68–0.73), echoing the NPO arms that stall in the real model.
- **T5 (+ Adam during unlearning):** degenerate. Each one-dimensional parameter moves at the
  same rate (shared share exactly 0.50), and retain-specific w_r absorbs the collateral, so
  recovery is 0. Uninformative in this toy.
- **So far:** no ingredient gives a *method* difference at matched depth. Anchoring gives
  the *language* difference, through the share of damage on shared parameters. The next
  candidate ingredients are a softmax over competing answer tokens (where the probability
  mass goes) and several shared directions that retain data covers only partly.

**22 Dec, later (documentation cleanup; no new runs):**
- **E5 node exclusion.** 1389510–12 were submitted with `--export=ALL,…`. This pattern fails on
  xgph9 ("user env retrieval failed requeued held"), and 1389510 was scheduled for xgph9.
  `scontrol update ExcNodeList=xgph9` was applied in place to all three. Nothing was cancelled
  or resubmitted, so the job IDs, afterany chain, parameters and outputs are unchanged.
  1389510 is now scheduled for xgph6.
- **grad_align_gd_id_seed P2 scored:** holds (align 0.0107, reach 0.048). See
  `side_checks/preregistration_localise_clarifications.json` C. The original pre-registration
  is unchanged.
- **Prefix condition clarified.** It supplies the trained answer opening (the name in 15/19
  facts), so it cannot isolate name corruption (clarifications A).

**Housekeeping:** four NPO checkpoints were moved to scratch (verified, symlinks left at
their old paths) to make home-disk room (359 GB used before the move).

### Hand-off, 21 Dec 2026 evening (superseded by the 22 Dec block above)

**Cluster state:** nothing running or queued. Repo at e27c9d1 or later on both sides.
NPO enshuf lr2e-5 (1380139) was cancelled (user decision). The GD enshuf s3 checkpoint is
kept at `experiments/side_checks/plan3/ulenshuf_s3_lr5p0e-06_pg0p470_keep` (16 GB).

**What the evidence now says (items 22–24 and "relearn_content results" in §5):**
- **Recognition line closed.** Arm A was uninformative (NPO stalled). Arm B holds on P(gold)
  but fails in generation. Recognition is not shown to cause durability in what the model
  says.
- **GD-id replicates (2 seeds):** fragile on P(gold) (+0.62/+0.66), about as durable as
  GD-en in generation (+0.26/+0.24 vs GD-en +0.03..+0.34).
- **relearn_content:**
  - Reading-damage bet (H2) fails, and its abandonment criterion is met: answers without
    questions repair GD-ja at least as well as full Q&A.
  - GD-ja's comeback in generation comes from answer-writing practice, especially person
    answers (name intact 45% → 78–80%, gold fact 16% → 68% with person rows).
  - Plain French text lifts P(gold) for ja/id but not generation.
  - This supports the memo's M5 (answer construction / output stage) for GD-ja, plus an M7
    (shared French output) part on P(gold).
- **Generation-fragile GD checkpoints:** only GD-ja is both kept and clean. Enshuf s3 turned
  out generation-durable (+0.12), so it is NOT the "English but fragile" case that
  `stage_ablation` wanted. GD-hi would need re-unlearning (about 3 h on a100-80).

**The research question as it now stands:** when GD forgets through Japanese, what breaks
such that unrelated French training repairs it, and why does forgetting through English not
break the same thing? There are three steps:
1. `relearn_content` (done): what is damaged, read from behaviour. Answer: answer-writing,
   not question-reading.
2. `stage_ablation` (next): where in the model the fact is blocked. Is it present but
   blocked late, or removed?
3. A fix (after that): this is the causal proof Tongyao asked for. Protect the blamed stage
   during GD-ja unlearning (keep person-type answers in the retain set, or constrain/KL the
   late layers) and check that durability changes as predicted.

**Next step (agreed in principle; pre-registration NOT yet written, nothing submitted):**
- Pre-register `stage_ablation` from `MECHANISM_MEMO_2026-12-21.md` §6, with today's
  sharper prediction: early-exit generation on GD-ja (skip the late answer-writing layers)
  brings the French fact out with no relearning, and on GD-en it does not.
- Run a control-check job first, on L, the never-taught model, GD-en s3 and GD-ja. If L
  passes and the never-taught model stays at floor, continue to the full arms.
- Implement by extending `gen_patch.py`. **Fix the first-token leak:** leave the last
  question token unpatched (see below).
- Submit on the `gpu` partition (inference only).

**Other candidate follow-ups (not yet chosen):**
- Xiang-style steering on our GD and NPO checkpoints (inference only). If steering recovers
  GD-en, its durability is gated suppression (M3′), not removal.
- Deeb & Roger split relearning (relearn on Basil's 20 facts, measure Nikolai's).
- Re-unlearn GD-hi as an out-of-sample fragile arm.

### 21 Dec: Tongyao's KV-cache remark (checked, no GPU)

- **His point is correct.** At each layer k = W_K·h and v = W_V·h. The swap replaces h at
  the question tokens, so the answer attends to keys and values computed from the learned
  model's states, through the unlearned model's W_K/W_V.
- **How much W_K/W_V moved:** about 0.1–0.4% relative change, the same as every other
  module. Their share of the total change (4–5%) matches their parameter share.
  - GD-en 0.08%, GD-ja 0.21%, NPO-en 0.18%, NPO-ja 0.41%.
  - So the swap is close to handing the answer the learned model's question K/V. Little
    reading damage can hide in the K/V weights.
- **The measurement stays valid as a diagnosis**, but it mixes two models. That is his "not
  a natural use" objection. `stage_ablation` stays within one model, and the fix experiment
  is the real answer.
- **First-token leak (found while checking):** the last question token is patched at every
  layer, so the first generated token comes from L. The patched first word matches L in
  39–40/40 facts; unpatched it matches in 25–37/40.
  - The NPO-en name repairs sit mid-sentence, so that result survives.
  - The swap's overall NLI restoration is slightly inflated.
  - Future swaps must leave the last question token unpatched.

### 21 Dec: literature on matched unlearning depth, and tensions with Xiang / Farashah

- **No paper matches forgetting depth before benign relearning** the way we do (stop at
  French P(gold) 0.50/0.47, then relearn). The closest:
  - Deeb & Roger 2024 (2410.08827) match on retain-accuracy cost (≤5%, also 10/30/100%).
  - Skow et al. use a probability stop rule but do no relearning.
  - Hu et al. 2025 (2406.13356), Xu et al. 2025 (2505.16831), Lee et al. 2025 UNDO
    (2506.06278), Xiang and Farashah all use fixed steps, LR grids or Pareto curves.
  - Hu et al. show deeper unlearning is harder to relearn, which is why depth must be
    matched.
- **Reviewer caveat:** matching P(gold) does not match generation (at the stop, NPO NLI is
  0.06–0.19 vs GD 0.15–0.23). Say what was matched; a utility-bound second check à la Deeb &
  Roger would help.
- **Not contradictions (the setups differ):**
  - Farashah's "method doesn't matter" (r = 0.91) is at the unlearning stage, at unequal
    depth.
  - Farashah's "high-resource languages more stable" points the same way as en-durable /
    ja-fragile, but it measures side effects, not durability.
  - Xiang's "suppression, not erasure" conflicts only if we claim GD-en deleted the fact.
    Don't.
- **Two real tensions:**
  1. Xiang says change sits in later layers. That holds for GD-ja only (French gold readable
     to layer 31). GD-en/id/enpara lose it from about layer 17, NPO from about layer 23.
  2. Xiang's steering recovers NPO about as well as GA (50% Qwen, 90% Gemma). Benign
     relearning does not recover NPO for us (NLI −0.05..+0.14). The routes differ, which
     motivates the steering follow-up above.
- **Setup differences to list:**
  - Xiang's NPO reference is the base model; ours is the fine-tuned model.
  - Xiang's retain term is KL; ours is NLL.
  - Their main metric (NLI) is our secondary one.
- **Hu et al. side note:** German relearning recovered slightly less than English on WMDP
  (43.8% vs 47.8% MCQ, from 24.7%). That is a small relearn-language effect, consistent with
  our small column spread.

### Standing notes

- **18 Dec: the cluster could not reach GitHub** (`git fetch` timed out). Workaround used: from the laptop,
  `git push unlearning:/home/b/brandonk/unlearning main:refs/heads/laptop-main`, then on the cluster
  `git merge --ff-only laptop-main && git branch -d laptop-main`.

- **Git:** use `/Library/Developer/CommandLineTools/usr/bin/git`. Commit messages end with
  the Co-Authored-By / Claude-Session lines.
- **Cluster:** `ssh unlearning`. If the control socket drops, the user logs in again.
- **QOS:** one a100-80 per user; h100-96 is used by Gemma; `gpu` partition h100-47 ×2 with
  a 3 h wall for inference.
- **Disk:** home is limited to about 400 GB per user (measure with `du`). It was 327 GB on
  16 Dec night. Kept checkpoints go to `/mnt/scratch/b/brandonk/unlearning_ckpt/` via
  `overnight/slurm/save_ckpt.sbatch`, which moves only if the arm ended COMPLETED.
- **Safety:**
  - Never `scancel -u`; cancel only our own jobs, by exact ID.
  - Never delete by glob.
  - Never edit `config/config.yaml` in place: it is shared with other agents' Qwen runs.
    Gemma uses `UNLEARN_CONFIG=config/config_gemma.yaml`.
- **Process:**
  - Pre-register before submitting.
  - New GPU runs need the user's OK.
  - No statistical tests of our own: descriptive and rank statistics only.
- **Slides:** guard every batch with `writeControl.requiredRevisionId`.
- **Kept checkpoints for patching:** listed in `overnight/slurm/submit_1216_night.sh`.
  - Home: `experiments/side_checks/plan3/`.
  - Scratch: `/mnt/scratch/b/brandonk/unlearning_ckpt/experiments/{tr_levels,side_checks/plan3}/`.
