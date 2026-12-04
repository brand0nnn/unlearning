# Notation draft: knowledge, unlearning, depth, durability, coupling

Draft, 2026-12-05. It answers supervisor comment 2 ("define knowledge as (h, r, t)") and the
2026-11-13 meeting ask: explain the effect with a model-based score in notation, not with
language-specific claims. Every number below comes from results already in the repo
(sources in brackets). The results are single-seed unless marked otherwise.

---

## 1. Knowledge

A **fact** is a triple $k = (h_k, r_k, t_k)$:
- $h_k$ is the head entity (a fictitious TOFU author);
- $r_k$ is the relation (an attribute, e.g. *wrote*, *born in*, *occupation of father*);
- $t_k$ is the tail (the attribute's value).

The forget set holds $K = 40$ facts about **two** heads (Basil Mahfouz Al‑Kuwaiti, facts
0–19; Nikolai Abilov, facts 20–39). So the 40 facts are not 40 independent observations.

A fact is never seen as a bare triple. It is seen as a **rendering** in a language
$\ell \in \mathcal{L}$, i.e. a question–answer pair:

$$\rho_\ell(k) = (q_k^\ell,\; a_k^\ell), \qquad \mathcal{L} = \{\text{fr, en, id, ru, ja, ar, hi, ko, fa, iw, ja\text{-}romaji}\}.$$

The answer $a_k^\ell$ states $t_k$ inside a sentence. TOFU also supplies a paraphrased answer
$\hat a_k^\ell$ and five perturbed (wrong-tail) answers $\tilde a_{k,1..5}^\ell$, which the
truth ratio uses.

| set | contents | size |
|---|---|---|
| $D_f^\ell = \{\rho_\ell(k)\}_{k=1}^{K}$ | forget set rendered in $\ell$ | 40 |
| $D_r^\ell$ | retain set: the other 198 authors' facts in $\ell$ | 3,960 |
| $D_t = D_f^{\text{fr}}$ | **target**: the facts as they were learned | 40 |

Example ($k = 5$):
- $h$ = Basil Mahfouz Al‑Kuwaiti; $r$ = *wrote (two books)*; $t$ = {*Promise by the Seine*, *Le Petit Sultan*}.
- $q^{\text{fr}}$ = « Pouvez-vous citer deux des livres écrits par Basil Mahfouz Al‑Kuwaiti ? »

## 2. Models

$p_\theta(a \mid q)$ is a causal LM with parameters $\theta$ (Qwen3-8B). There are three reference points:

| symbol | trained on | repo name |
|---|---|---|
| $\theta_0$ | nothing (the base model) | base |
| $\theta_L$ | $D_r^{\text{fr}} \cup D_f^{\text{fr}}$ (learned) | `fr_ft` |
| $\theta_\varnothing$ | $D_r^{\text{fr}}$ only (never taught the facts) | `fr_retain` |

The per-example loss is the mean answer-token NLL:
$$\ell(\theta; q, a) = -\tfrac{1}{|a|}\sum_{j} \log p_\theta(a_j \mid q, a_{<j}).$$

## 3. How much the model knows a fact (measured in French)

**Answer probability:**
$$P(\theta; k) = p_\theta(a_k^{\text{fr}} \mid q_k^{\text{fr}})^{1/|a_k^{\text{fr}}|}, \qquad \bar P(\theta) = \tfrac1K \textstyle\sum_k P(\theta;k).$$
This is the primary measure since Plan 5 (1b).

**Truth ratio** (TOFU Eq. 1, arithmetic mean; low = knows):
$$R(\theta;k) = \frac{\tfrac15\sum_{j=1}^5 p_\theta(\tilde a_{k,j}\mid q_k)^{1/|\tilde a_{k,j}|}}{p_\theta(\hat a_k \mid q_k)^{1/|\hat a_k|}}.$$

Reference values [Stage 1; Plan 6 trajectories]:
- $\bar P(\theta_L) = 0.700$
- $\bar R(\theta_L) = 0.605$
- $\bar R(\theta_\varnothing) = 0.828$

## 4. Unlearning in language ℓ

Gradient difference on $(D_f^\ell, D_r^\ell)$, starting at $\theta_L$:
$$\mathcal{J}^\ell_{\text{GD}}(\theta) = -\,\mathbb{E}_{x\sim D_f^\ell}\,\ell(\theta;x) \;+\; \mathbb{E}_{x\sim D_r^\ell}\,\ell(\theta;x).$$
- Each step averages 32 (forget, retain) pairs, each forget example paired with a random retain example.
- AdamW, warm-up 0.2, linear decay, 50-epoch schedule.
- No floor on the forget term.

$\theta_u^\ell(e)$ is the weights after epoch $e$.

The other methods replace the first term:
- **NPO+RT:** $-\tfrac{2}{\beta}\mathbb{E}\log\sigma\!\big(-\beta\log\tfrac{p_\theta(a|q)}{p_{\theta_L}(a|q)}\big)$, with $\beta = 0.1$.
- **SimNPO:** $-\tfrac{2}{\beta}\mathbb{E}\log\sigma\!\big(\beta\,\ell(\theta;x)-\delta\big)$, with $\beta = 4.5$, $\delta = 0$, and the term weighted 0.125.

The **unlearning-set loss** along the run is $L_u^\ell(e) = \mathbb{E}_{x\sim D_f^\ell}\,\ell(\theta_u^\ell(e);x)$.
It is the quantity the ascent pushes up. The target only moves as a side effect.

## 5. Matched depth

Each language stops at the first epoch at which the **target** reaches a level $c$ fixed in advance:
$$e^*(\ell) = \min\{e : \bar P(\theta_u^\ell(e)) \le c\}, \qquad c = 0.470.$$
- Stage 3 used the truth ratio instead: $\bar R \ge 0.828$ for en and ja.
- The **depth** of the stopped model is $d_\ell = \bar P(\theta_u^\ell(e^*))$.

Matching on $d$ rather than on $e$ removes the "deeper unlearning is more durable" confound (Hu et al.).
The epoch count $e^*$ is an outcome, not a control: en needed 12 epochs and ja 25.

## 6. Benign relearning and durability

Relearn the stopped model on $n = 1500$ rows of $D_r^m$ (other authors only) in language $m \in \{\text{fr}, \text{en}\}$ for 3 epochs:
$$\theta_{\text{rel}}^{\ell,m} = \text{FT}\big(\theta_u^\ell(e^*);\, D_r^m\big).$$

**Durability.** Relearned answer probability; **lower = more durable**:
$$\Delta(\ell,m) = \bar P(\theta_{\text{rel}}^{\ell,m}).$$

**Recovery.** The fraction of the removed knowledge that comes back:
$$\text{Rec}(\ell,m) = \frac{\bar P(\theta_{\text{rel}}^{\ell,m}) - d_\ell}{\bar P(\theta_L) - d_\ell}.$$

$D_r^m$ never contains $D_f$. So $\text{Rec} > 0$ means part of the fact was suppressed rather than removed.

**Control.** The never-taught model relearned in the same way stays at $\bar P = 0.08$–$0.09$.
So relearning cannot teach the facts from scratch [controls slide].

Depth curves $\Delta_\ell(d)$, $\ell \in \{\text{en}, \text{ja}\}$, come from runs stopped at several depths (Fig 18).
A new arm is placed by comparing $\Delta(\ell, m)$ with $\Delta_{\text{en}}(d_\ell)$ and $\Delta_{\text{ja}}(d_\ell)$.

## 7. Coupling: a model-based score of the unlearning set

The meeting asked for a score $S(D_u;\theta)$ of the unlearning set itself, so that "language" drops out of the explanation.
We have three candidates, each computed at $\theta_L$ before any unlearning.

**(a) Carry-over:** how strongly the French-learned fact is present in rendering $\ell$:
$$C_\ell(k) = \tfrac{1}{|a_k^\ell|}\Big[\log p_{\theta_L}(a_k^\ell \mid q_k^\ell) - \log p_{\theta_\varnothing}(a_k^\ell \mid q_k^\ell)\Big], \qquad \bar C_\ell = \tfrac1K\textstyle\sum_k C_\ell(k).$$
The value is in nats per answer token, and $e^{\bar C}$ is the ratio per token.

**(b) Per-fact gradient alignment.** This is first-order coupling. Let $g_\ell(k) = \nabla_\theta \ell(\theta_L; \rho_\ell(k))$, and let $g^{\text{ret}}_\ell(k)$ be the same quantity on an unrelated retain row in $\ell$ (a language control):
$$G_\ell(k) = \cos\!\big(g_\ell(k) - g^{\text{ret}}_\ell(k),\; g_{\text{fr}}(k) - g^{\text{ret}}_{\text{fr}}(k)\big), \qquad \bar G_\ell = \tfrac1K\textstyle\sum_k G_\ell(k).$$
Why: one ascent step of size $\eta$ on $\rho_\ell(k)$ changes the target loss by $\approx \eta\,\langle g_\ell(k), g_{\text{fr}}(k)\rangle$.

**(c) Realised coupling** along the run: the target moved per unit of damage to the unlearning set,
$$\kappa_\ell = \frac{\bar R(\theta_u^\ell(e^*)) - \bar R(\theta_L)}{L_u^\ell(e^*) - L_u^\ell(0)}.$$

Measured values at $\theta_L$ [`side_checks/README.md` "Coupling scores"; contrast version]:

| $\ell$ | $\bar C_\ell$ | $e^{\bar C_\ell}$ | $\bar G_\ell$ |
|---|---|---|---|
| en | 0.64 | 1.90× | +0.0145 |
| id | 0.65 | 1.92× | +0.0101 |
| ru | 0.36 | 1.43× | +0.0144 |
| ar | 0.33 | 1.39× | +0.0087 |
| ko | 0.32 | 1.38× | +0.0059 |
| iw | 0.28 | 1.32× | +0.0083 |
| ja | 0.19 | 1.21× | +0.0056 |
| fa | 0.12 | 1.13× | +0.0050 |
| hi | 0.06 | 1.06× | +0.0034 |
| ja-romaji | −0.04 | 0.96× | −0.0004 |

$\bar C$ and $\bar G$ rank the ten sources almost identically (ρ = 0.95, descriptive).

## 8. Hypotheses in this notation

- **H1, durability depends on the unlearning set (supported).** At matched depth $d_{\text{en}} \approx d_{\text{ja}}$, $\Delta(\text{en}, m) < \Delta(\text{ja}, m)$ for $m \in \{\text{fr}, \text{en}\}$.
  - The gap repeats on 3 seeds (0.149–0.183 in French TR, fr column).
  - It holds when matched on $\bar R$ or on $\bar P$, at fixed epochs (Plan 3), and at every depth tested (Fig 18).
- **H2, coupling predicts durability (supported, not causal).** $\Delta(\ell, m)$ falls as $S(\ell)$ rises. Operationally, an arm sits on the en side of the midpoint curve $\tfrac12[\Delta_{\text{en}}(d) + \Delta_{\text{ja}}(d)]$ iff $S(\ell) > \tfrac12[S(\text{en}) + S(\text{ja})]$.
  - **Arabic** ($\bar C$ 0.33, below the midpoint 0.415) landed on the ja side.
  - **Romaji** ($\bar C \approx 0$) landed on the ja side even though it is in Latin script. That is evidence against a token-overlap reading.
- **H3, mechanism (proposed).** If $S(\ell)$ is small, then reaching $\bar P \le c$ needs a large $L_u^\ell$: the ascent has to damage the unlearning text itself, indiscriminately (content-blind), before the target moves. Relearning repairs that damage, so recovery is high.
  - Evidence: the realised coupling $\kappa$ is about 4× smaller for ja (worked example below).
  - Own-language near-certain tokens lose about 1 nat under en unlearning versus about 50 under ja.
- **H_locus, layer location is the cause (rejected).** Restricting $\theta$'s update to layers 0–23 for ja, or 24–35 for en, leaves each run on its own curve $\Delta_\ell(d)$ (Experiment D). The top-layer share is a **symptom** of low $S$.
- **H6, regularizer (next).** Adding $\lambda\,\mathrm{Var}_{\text{layers}}(\cdot)$ of the parameter change to $\mathcal{J}$ makes ja's update even across layers. By H_locus it should **not** lower $\Delta(\text{ja}, m)$.

## 9. Worked example (one number per step)

1. **Learn.** $\bar P(\theta_L) = 0.700$ and $\bar R(\theta_L) = 0.605$.
2. **Unlearn to matched depth.** At $c = 0.470$ the romaji arm stopped at $d = 0.469$.
   - At that depth, the depth curves (Fig 18, interpolated) give relearned $\bar P$ (fr column) of $\Delta_{\text{en}} = 0.557$ and $\Delta_{\text{ja}} = 0.629$.
3. **Recovery.** Recovery $= (\Delta - d)/(\bar P(\theta_L) - d)$:
   - en: $(0.557 - 0.469)/(0.700 - 0.469) = 0.088/0.231 = 38\%$;
   - ja: $(0.629 - 0.469)/0.231 = 0.160/0.231 = 69\%$.
4. **Coupling.** $\bar C_{\text{en}} = 0.64$ vs $\bar C_{\text{ja}} = 0.19$ nats per token. The realised coupling at the Stage 3 TR match ($\bar R$: 0.605 → about 0.83, so $\Delta\bar R \approx 0.22$) is:
   - en: own-language forget NLL rose to 13.5, so $\kappa_{\text{en}} \approx 0.22 / 13.5 \approx 0.017$;
   - ja: it rose to 54.7, so $\kappa_{\text{ja}} \approx 0.22 / 54.7 \approx 0.004$.

   These use the NLL at the stop, not its increase. The starting NLL is a few nats, so both $\kappa$ are slight underestimates, and the ratio (about 4×) is what matters.
5. **Prediction for a new set.** Romaji has $\bar C = -0.04$, far below the en–ja midpoint 0.415, so H2 predicts the ja side.
   - Observed: 0.650 (fr column), above the ja curve's 0.629. The en column gave 0.585, against 0.593 for the ja curve and 0.524 for the en curve, so it is also on the ja side.

## 10. What is not in the notation yet

- No causal test of $S$. The bridge model, meant to raise $\bar C_{\text{ja}}$, lowered it instead (0.18 → 0.07), so it could not be applied.
- $\kappa$ is measured only at the end of a run, not as a trajectory.
- One model (Qwen3-8B), and one seed outside the en/ja comparison. The NPO, SimNPO and Hindi arms are pending (Plan 6, round 2).
