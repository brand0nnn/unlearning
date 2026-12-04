# Layer-balance regularizer: design (comment 6). DRAFT, not run

From the supervisor meeting on 2026-11-13: "a per-layer balance regularizer (penalise the
spread of parameter change across layers) as a method and causal test."

- Code: `src/training/layer_balance.py`. It is opt-in and off by default.
- In jobs: `LAYER_BALANCE=cap:<tau>` or `soft:<alpha>` with
  `side_checks/slurm/plan3_arm.sbatch`. The run name gains `_lbcap0p25` or similar.
- Unit-tested locally on a toy model: CPU path, cap/soft maths, untouched layers, and norms
  excluded.
- **The ZeRO-3 path has not been run.** It needs a 1-epoch smoke test (`SMOKE=1`, about 1 h
  of GPU) before any real arm.

## 1. What is penalised

Let $\theta_L$ be the weights before unlearning (fr_ft). For decoder layer $l$ (0–35), sum
over its 2-D weight matrices (q, k, v, o, gate, up, down):

$$D_l = \sum_{W\in l}\|W - W_L\|_F^2, \quad d_l = D_l / N_l, \quad \bar d = \frac{\sum_l D_l}{\sum_l N_l}, \quad r_l = d_l/\bar d - 1.$$

The definitions:
- $d_l$ is the mean squared change per parameter in layer $l$.
- $r_l$ is layer $l$'s excess over a perfectly even spread.
- Even means every layer changes equally per parameter, giving a top-third share of 12/36 = 0.33.
- This matches `layer_diff.py`'s `delta_sq` / `numel`, so the regularizer controls exactly
  what Experiment D and Fig 9 measured.

**Excluded:**
- Norm vectors. They are ZeRO-3 "persistent" parameters, kept gathered outside the partition,
  and are under 0.01% of the parameters.
- Embeddings, the final norm and `lm_head`, which are not decoder layers.

## 2. How it is applied

The penalty is a **decoupled step after each optimizer step**, like AdamW's weight decay. It
is not a term in the loss. Every layer above the mean has its change shrunk towards
$\theta_L$, keeping its direction:

| mode | per-layer scale on $W - W_L$ | meaning |
|---|---|---|
| `cap:τ` | $\sqrt{(1+\tau)\bar d / d_l}$ if $d_l > (1+\tau)\bar d$, else 1 | no layer may change more than (1+τ)× the mean, per parameter |
| `soft:α` | $1/(1+\alpha\max(0, r_l))$ | proportional pull, stronger the more over-share the layer is |

- **No layer is ever amplified**, so the regularizer can only remove change. The
  matched-depth stopping rule then decides how many epochs the run needs.
- **The cap uses the mean before the shrink.** It is a one-step contraction that keeps pulling
  over-share layers in on later steps. An exact projection at τ = 0 would collapse every layer
  to the least-changed one, so τ > 0 is advised.

**Why not a loss term?** A loss term would need $W_L$ on the GPU at every forward. That is
16 GB in bf16, and bf16 is too coarse anyway: its spacing is about 0.4% of a weight, larger
than the change. It would also need the penalty's gradient through ZeRO-3-partitioned
parameters outside their module's forward. The GPU is already at about 63 of 79 GB.

**ZeRO-3 mechanics** (DeepSpeed 0.19.3 on the cluster, world size 1, optimizer offloaded to
CPU):
- `safe_get_local_fp32_param` reads each matrix's fp32 master partition, which is the whole
  matrix at world size 1.
- The new value is written with `safe_set_local_fp32_param`. That call updates **only** the
  fp32 master (checked in `stage3.py:set_local_hp_param`).
- So the callback also writes the bf16 working partition `param.ds_tensor`, which the next
  forward gathers.
- The reference $\theta_L$ is the fp32 master at `on_train_begin`, kept on CPU in fp32: about
  28 GB of host RAM. The jobs ask for 200 GB, of which about 92 GB is already used by the
  offloaded master and Adam moments.

**Order:** the callback is registered before the per-epoch probes, so the depth stop and all
scores see the regularized weights.

**Cost:** each step copies the decoder matrices' fp32 masters to the GPU once, about 28 GB
over PCIe. That is roughly 2–5 s per optimizer step, 2 steps per epoch, so 10 minutes or less
per run.

## 3. How uneven the runs we already have are

Computed from the stored `layer_diff_*.json` files. These are bf16 checkpoints, so tiny
changes are undercounted; arm-vs-arm comparisons are fair.

| run | top-third share | max excess $r_l$ (layer) | layers > 1.5× mean |
|---|---|---|---|
| en, lr 2e-6, TR 0.828 (en-slow) | 0.39 | +0.36 (34) | 0 |
| en, lr 5e-6, ep 15 (P(gold) control) | 0.42 | +0.50 (34) | 1 |
| en, lr 5e-6, P(gold) 0.100 (deep) | 0.44 | +0.59 (34) | 1 |
| ja, lr 1e-5, TR 0.828 | 0.49 | +0.98 (35) | 5 |
| ja, lr 1.5e-5, TR 0.828 | 0.48 | +0.88 (35) | 4 |
| ja, lr 1.5e-5, P(gold) 0.100 (deep) | 0.61 | +3.55 (35) | 6 |
| ar, P(gold) 0.470 | 0.46 | +0.64 (35) | 4 |
| romaji, lr 1.5e-5, P(gold) 0.470 | 0.46 | +1.03 (35) | 2 |
| NPO en / NPO ja (ja did not reach depth) | 0.36 / 0.38 | +0.16 / +0.24 | 0 / 0 |

At matched depth, ja's top layers carry about 1.9× the mean change per parameter. en's carry
about 1.4–1.6×.

## 4. Proposed arms

All arms use the GD recipe, stop at P(gold) 0.470 and relearn in fr and en, as in `arm_recipe`.

| arm | setting | why |
|---|---|---|
| **R1 (primary)** | ja, `cap:0.25`, lr 1e-5 | Caps ja's layers below en's own unevenness. This makes ja's update more even than en's. |
| R2 (control) | en, `cap:0.25`, lr 5e-6 | Does the regularizer by itself change durability? en is barely touched (max +0.36 to +0.59). |
| R3 (optional, dose) | ja, `cap:0.0` | Strongest pull towards an even spread. |

About 7–8 GPU-hours each, plus a 1 h smoke test. R1 and R2 can run side by side on the
a100-80 and h100-96.

## 5. Predictions (to freeze before submission)

- **From Experiment D (locus is a symptom):** R1 still relearns on the ja depth curve,
  within 0.05 of $\Delta_{ja}(d)$ in both columns, and above the en–ja midpoint. The
  regularizer does **not** fix ja's durability.
- **The alternative (locus is causal):** R1 moves to the en side of the midpoint.
- **R2:** within 0.05 of the en curve.
- **Feasibility:** R1 may not reach P(gold) 0.470. ja's ascent is top-layer heavy, so capping
  it slows the fall of the target. Use the usual fallback: one rerun at 1.5e-5. If that also
  fails, report "the even-spread constraint prevents ja from reaching matched depth". That is
  itself evidence that ja's route to the target runs through the top layers.
- **Reading:** if R1 does not move, regularizing the layer spread is not a fix. Together with
  Experiment D this supports a cause that is not about layer location, i.e. the content-blind
  damage that low coupling produces.

## 6. Decisions for the user

1. The strength. τ = 0.25 is proposed, which is about en's level minus a margin. Alternatives
   are `soft:2`, or τ = 0.5 (milder).
2. R2 now or later.
3. OK to run the 1 h smoke test first. It needs a GPU slot, so it goes after tonight's chains.
