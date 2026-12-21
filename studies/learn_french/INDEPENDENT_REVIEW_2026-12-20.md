# Independent research review — 20 December 2026

> **Status (2026-12-22):** outside review of 20 Dec, kept verbatim as history. Its points are absorbed into RESEARCH_STATE and the ledger. The live summary is `RESEARCH_STATE.md`; the method is `../../METHODOLOGY.md`.

## 1. Verdict on recognition

**Recognition is a useful predictor, but I would bet against it being the mechanism.** It may measure how directly an unlearning objective can affect the learned behaviour. Durability may depend on *which parts of that behaviour the optimisation ultimately damages*.

The strongest reviewer objection is that recognition and recovery both measure teacher-forced likelihood on related answer strings. Recognition precedes unlearning and uses a never-taught control, so there is no mathematical circularity. But a model transferring probability to a translation need not have retrieved the underlying fact.

I recalculated the correlations using [transfer gain](overnight/results/transfer_gain_v2.json) and [per-run results](overnight/selectivity_rows.json).

| GD comparison | Spearman ρ |
|---|---:|
| Nine original sets, unrounded means | −0.75 |
| Excluding previously seen English and Indonesian | −0.46 |
| Eleven sets including French and jafr | −0.75 |

The [preregistration](overnight/preregistration_overnight.json#L517) acknowledges that recognition failed its per-fact placebo. NPO-French (+0.18) contradicts the simplest monotonic account on one seed.

Recognition could reasonably be described as **model-dependent similarity to the learned text**. That is interesting if it predicts outcomes beyond lexical overlap, script, answer length and baseline fluency. Calling it fact recognition requires evidence that semantic correspondence itself matters.

## 2. Things the project may have missed

### The headline metric and mechanistic measurements use different inputs

[compute_logprobs.py](../../src/evaluation/compute_logprobs.py#L62) prepends a space to separately tokenised answers. [transfer_gain.py](overnight/scripts/transfer_gain.py) and the [token scorer](scripts/measure_fr.py#L68) concatenate answers directly, matching training.

Recomputing mean length-normalised probability from [saved token log-probabilities](overnight/results/layer_patch_B.json) gives **learned P(gold) = 0.988 versus the headline 0.700**. GD-jafr recovery becomes +0.289 instead of +0.356. Audit both formats before claiming matched factual depth.

### Generation tells a different story

I recomputed generated-answer NLI from [stop](side_checks/results/plan3/measure/) and [French-relearn](side_checks/results/plan3/relearn/) results, pairing seeds 1 and 42 at NPO learning rate 2e−5. Here, jafr means Japanese with French-form names and fact spans.

| Forget set | P(gold) recovery | Generated NLI before → after |
|---|---:|---:|
| Japanese | +0.377 | .133 → .217 |
| jafr | +0.122 | .146 → .248 |
| English | +0.005 | .085 → .145 |

**The apparent jafr durability improvement disappears in generation.** Its mean NLI increase is slightly larger. Two seeds cannot establish a reversal, but they undermine the behavioural interpretation. NPO-French similarly has +0.181 probability recovery while NLI falls from .379 to .306.

### Token sharing is less settled than the ledger suggests

[Results, items 7 and 19](RESULTS_FROM_2026-12-16.md) show substantial loss concentrated in recurring author-specific fragments. Three qualifications matter.

- [Figure 6](overnight/plots/plot_hypothesis_ledger.py#L140) defines sharing against **any** jafr answer. [Item 7](overnight/scripts/shared_token_split.py) uses the corresponding answer.
- Token recovery is a loss-weighted log-probability ratio restricted to damaged tokens. It does not algebraically decompose overall P(gold) recovery.
- The cited NPO-English nonshared −0.34 comes from **English relearning**, verified in [layer_patch.sbatch](overnight/slurm/layer_patch.sbatch#L28). The jafr comparison uses French relearning.

I would retract “only through shared tokens” pending consistent scoring.

### Depth and seeds

The [22-model GD selectivity correlation](overnight/selectivity_rows.json) includes stops from **0.096 to 0.524**. Restricting to 0.45–0.55 leaves ten runs and reduces ρ from +0.94 to +0.79. The association remains promising.

The English GD s1–3 range (+0.34–0.40) supports a genuine Indonesian difference, pending replication. The five English NPO runs at 1e−5 contain four distinct seeds, with seed 42 at two stopping targets. I found four Japanese NPO French-relearn runs locally. Forty facts from two authors provide little entity-level replication.

## 3. Alternative hypotheses

**A. Repairable collateral damage.** Recognition determines access, while GD durability depends on collateral damage accumulated during optimisation. Indonesian and English have recognition .256/.278 but collateral ratios .070/.024. Reducing Indonesian collateral below .035 should lower recovery below +.45 with recognition unchanged.

**B. NPO saturation depends on sequence length.** [NPO](../../src/training/unlearn.py#L184) uses summed sequence log-probabilities. Mean answer lengths are English 38.4, Indonesian 55.5, Japanese 59.3 and Russian 67.7 tokens. Test length-normalised NPO with calibrated β. A changed language ordering would implicate optimisation dynamics.

**C. Retain-language coupling.** [Both objectives](side_checks/scripts/unlearn_epochs.py#L405) ordinarily change retain language alongside forget language. Japanese forgetting with French retain already gives +0.917. Cross English/Indonesian forget × retain languages. Recognition predicts ordering principally by forget language. A substantial retain-language interaction would challenge it.

## 4. Single most valuable next experiment

**Run paired GD-English and GD-Indonesian with and without an adaptive French-retain KL penalty**, using three matched seeds, identical retain batches and fine-grained stopping.

Increase the penalty only when French retain NLL begins rising disproportionately. The [all-layer anchor](RESULTS_FROM_2026-12-16.md) stalled at .580, so use an output-distribution constraint with a predefined reachability criterion.

Preregister Indonesian collateral below .035, recovery below +.45, reduced generated factual recovery and preserved utility. Require comparable initial generated forgetting. Failure to reach depth is a failed fix.

This tests an actionable mechanism while holding recognition constant. The [planned knockdowns](overnight/preregistration_overnight.json#L627) remain worthwhile, but [saved token IDs](side_checks/results/plan3/tokens_ulenshuf_s42_lr5p0e-06_pg0p470.jsonl) show that shuffling changes French-shared token identities in **31/40 answers**. Even successful knockdowns cannot isolate recognition.

## 5. What I would say at the 21 December meeting

We have a reproducible language-dependent durability effect, strongest under GD, and two promising predictors. Recognition measures cross-lingual learning transfer, but its causal interpretation remains unproven. Our shared-token intervention improves teacher-forced durability without a corresponding improvement in generated answers, which exposes an important evaluation problem. I propose testing whether controlling collateral damage can make Indonesian forgetting as durable as English while preserving utility and matching behavioural forgetting.

**Recommendation:** Prioritise the causal intervention and behavioural evaluation over another round of correlational hypothesis searches.
