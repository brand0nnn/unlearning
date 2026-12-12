# method_comparison — GD vs NPO, and the simple baselines

Opened 2026-12-11 after the supervisor meeting of that day. New work from that meeting goes
in this folder (plots, figures, notes), not in `side_checks/`. The GPU jobs still run through
`side_checks/slurm/` (`plan3_arm.sbatch`, `relearn_traj.sbatch`) and write their JSON to
`side_checks/results/plan3/`; predictions live in `side_checks/preregistration_plan6.json`.

Chronological results since the 2026-12-11 meeting, with figures: `../RESULTS.md`.

## The meeting's priorities

1. **GPU: compare methods first** (GD vs NPO) before more mechanism experiments.
2. **Simple baselines before any new method**: "just unlearn in English", and "X + English".
   If they work, there is no method to propose; the paper is the analysis plus a caution.
3. **Token-level carry-over**: separate the fact tokens from answer style.
4. Off-GPU: multilingual-analysis papers; novelty sweep over papers citing Farashah et al.
   and Xiang et al.

## Status

| item | pre-registration key | state |
|---|---|---|
| NPO vs GD, per fact (mc01) | — (descriptive, existing runs) | read: English-set NPO, English relearn, 31-39/40 facts fall; GD 12-15/40 |
| NPO late phase (mc02) | — (descriptive) | read (P(gold), 2026-12-11): NPO's push on the unlearning text peaks (ep 7-9) and fades. English set: 32-33% of the French P(gold) drop comes after the peak; Japanese set: 87-88%. Japanese still comes back under relearning, so "forgetting made after the push fades" does NOT by itself explain the English set's negative relearning (corrects the first reading, which used truth ratio and English only) |
| Experiment 1: relearning trajectory (mc04) | `relearn_traj` | read 2026-12-12: NPO en stays down and keeps falling (-0.150 at ep 6, P holds); GD en peaks +0.112 at ep 0.5 then decays to +0.013 (P_gd_en_up FAILS); ja above en at every point in both methods (holds) |
| Token-level carry-over (mc03) | `token_carryover`, `results_token_carryover` | read: both predictions FAIL (en = id on fact tokens too) |
| Baseline: Japanese + English forget set (mc07) | `baseline_x_plus_en` | read 2026-12-12: overshot stop 0.398; +0.038 / +0.039 above the en curve (position 0.39 / 0.45) -> PARTIAL, just past the 0.035 bar; selective (other French facts 0.675) |
| NPO on id, ru, fr (mc05, mc06) | `npo_five_languages` | read 2026-12-12: id -0.027 / -0.194 (most durable); fr +0.037 / +0.021 (post hoc 'fr falls' FAILS); ru NO REACH (lowest 0.509; NPO forget term saturated) -> lr 2e-5 rerun offered, not submitted |
| Ablation: GD + forget cap tau 4.5 | `gd_cap_ablation` | en reached 0.499 at epoch 19 (forget NLL overshot the cap to ~9); relearning (1306399); ja queued (1306400) |

## Do we need a method? (current answer, 2026-12-11)

The bar any method must clear is **"unlearn in English"**, which already wins every reading:
Stage 3 grid recovery en 33.0% vs French (the learned language) 57.1%, id 50.4, ru 59.5,
ja 81.0; en vs ja at matched P(gold) on 3 GD seeds; under NPO the English set does not come
back at all. Open: does it hold on a second model (Gemma), and does adding English to a
fragile language's forget set rescue it (`baseline_x_plus_en`)? If "X + English" is durable,
the practical recipe is "include English in the forget set" and no method is warranted.

## Figures

`python studies/learn_french/method_comparison/plots/plot_method_comparison.py` (.venv-plot) -> `studies/learn_french/figures/method_comparison/`

| file | shows |
|---|---|
| `mc01_relearn_per_fact.png` | every fact's change under benign relearning, GD vs NPO; rows = English-set / Japanese-set unlearning, columns = French / English relearn |
| `mc02_npo_late_phase.png` | unlearning epochs: forget-set NLL in the unlearning language (A, C) and French P(gold) (B, D), English and Japanese sets, GD vs NPO |
| `mc03_token_carryover.png` | carry-over on FACT vs STYLE tokens per language; en vs id per fact |
| `mc04_relearn_traj.png` | Experiment 1: French P(gold) through 6 epochs of English relearning, forgotten facts (A, B) and other French facts (C, D) |
| `mc05_by_language.png` | came-back by unlearning language, GD vs NPO, one dot per seed; "no reach" marks NPO ru |
| `mc06_npo_unlearning_by_language.png` | NPO unlearning: French P(gold) per epoch for the five sets (Russian plateaus above the 0.500 stop) |
| `mc08_indonesian_gd_vs_npo.png` | Indonesian set under GD vs NPO next to English and Japanese (mean came-back per seed), plus each of Indonesian's 40 facts |
| `mc07_baselines_on_depth_curve.png` | jaen (and the capped GD arms once relearned) on the seed-42 en / ja depth curves |
