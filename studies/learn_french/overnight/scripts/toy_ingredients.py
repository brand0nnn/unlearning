"""Toy ingredient search (preregistration_localise.json, zero_gpu_alongside.toy_model; outside
review 22 Dec section 5). NOT a fit to our account: each toy adds ONE ingredient and asks
whether GD and NPO, stopped at the SAME French depth, leave different recoverability.

Model (logistic, one 'correct answer' logit per fact):
  parameters  w_e[f]   entity/fact-specific, one per forget fact f      (only forget data touches it)
              w_r[g]   specific to retain fact g
              w_s      shared by every fact (the 'shared answer-production' direction)
  French score of forget fact f      z_F(f) = w_e[f] + w_s               p = sigmoid(z)
  forget-language score of f         z_L(f) = a_f * w_e[f] + b * w_s     a_f = anchoring of the
                                                                         forget text to the fact
  retain score of g                  z_R(g) = w_r[g] + w_s

Objectives (per step, plain gradient descent; GD = gradient difference):
  GD   L = -mean_f NLL_L(f) + mean_g BCE_R(g)          NLL = -log sigmoid(z); BCE_R has the
       soft target sigmoid(z0), the retain facts' learned probability (optimum at the learned weights)
  NPO  L = mean_f (2/beta) log(1 + (pi_f/pi_ref_f)^beta) + mean_g NLL_R(g)
       with pi_f = sigmoid(z_L(f))^len_f (sequence probability: len_f tokens with the same
       logit; GD uses the mean token NLL, i.e. len-independent -- src/training/unlearn.py)
Stop: the first step at which mean_f p_F(f) <= target (matched French depth), cap T_max.
Benign relearning: retain loss only, n_relearn steps, same LR.
  recovery = (mean z_F after relearn - mean z_F at stop) / (mean z_F learned - mean z_F at stop)
Damage split at the stop: share of the French drop carried by w_s = d(w_s) / mean_f d(z_F(f)).

Toys (the ingredient added):
  T1  one forget fact, no retain loss                 -> GD and NPO move along the SAME line
  T2  + retain loss on 20 retain facts                 (competition on w_s)
  T3  + heterogeneous forget facts (a_f spread)        (different saturation per example)
  T4  + sequence-length weighting (NPO summed log p, lengths 20-60)
  T5  T3 (and T2) with Adam instead of plain gradient descent during unlearning (per-parameter
      normalisation; the real runs use AdamW). Benign relearning stays plain GD (it only
      needs to restore w_s; its optimiser is not the ingredient under test)
Each toy is run over anchoring a in {1.0 (anchored, 'en'), 0.3, 0.1 (unanchored, 'ja')}.

    python overnight/scripts/toy_ingredients.py        (-> overnight/results/toy_ingredients.json)
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/toy_ingredients.json"
sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731


def run(method, a, n_forget=1, n_retain=0, hetero=False, lengths=False, b=1.0, beta=1.0,
        lr=0.05, target=0.5, t_max=20000, n_relearn=400, seed=0, adam=False):
    rng = np.random.default_rng(seed)
    z0 = 2.0                                            # learned: p_F = 0.88, split evenly
    yR = sig(z0)        # retain facts are already learned: soft target = their learned p, so the
                        # retain loss has its optimum AT the learned weights (relearning restores,
                        # it cannot push w_s past where retain data wants it)
    we = np.full(n_forget, z0 / 2)
    ws = z0 / 2
    wr = np.full(n_retain, z0 / 2)
    af = (np.clip(rng.normal(a, 0.5 * a, n_forget), 0.02, None) if hetero
          else np.full(n_forget, a))
    ln = rng.integers(20, 61, n_forget) if lengths else np.ones(n_forget, dtype=int)
    zL0 = af * we + b * ws
    logpi_ref = ln * np.log(sig(zL0))
    zF_learned = (we + ws).mean()
    we0, ws0 = we.copy(), ws
    stop = None
    # Adam state (T5): per-parameter first/second moments, standard betas, eps 1e-8
    st = {"m_e": np.zeros(n_forget), "v_e": np.zeros(n_forget), "m_s": 0.0, "v_s": 0.0,
          "m_r": np.zeros(n_retain), "v_r": np.zeros(n_retain), "t": 0}

    def step(g, key):
        if not adam:
            return lr * g
        b1, b2 = 0.9, 0.999
        st["m_" + key] = b1 * st["m_" + key] + (1 - b1) * g
        st["v_" + key] = b2 * st["v_" + key] + (1 - b2) * g * g
        mh = st["m_" + key] / (1 - b1 ** st["t"])
        vh = st["v_" + key] / (1 - b2 ** st["t"])
        return lr * 0.02 * mh / (np.sqrt(vh) + 1e-8)
    for t in range(t_max):
        zF = we + ws
        if sig(zF).mean() <= target:
            stop = t
            break
        zL = af * we + b * ws
        pL = sig(zL)
        # d(-NLL_L)/dzL, i.e. the gradient of the forget term w.r.t. zL (we DESCEND L)
        if method == "GD":
            gz = (1 - pL) / n_forget                   # d/dz [+log sig(z)] = 1 - p ; mean over f
        else:                                           # NPO
            logpi = ln * np.log(pL)
            w = 2 * sig(beta * (logpi - logpi_ref))    # = 2 pi^b / (pi^b + ref^b)
            gz = w * ln * (1 - pL) / n_forget          # d/dz of (1/beta)*2 log(1+(pi/ref)^beta) = w * dlogpi/dz
        st["t"] += 1
        g_we = gz * af
        g_ws = (gz * b).sum()
        if n_retain:
            pR = sig(wr + ws)
            gR = (pR - yR) / n_retain                  # d BCE(soft target yR) / dz
            g_ws += gR.sum()
            wr = wr - step(gR, "r")
        we = we - step(g_we, "e")
        ws = ws - step(g_ws, "s")
    if stop is None:
        return {"reached": False, "p_F": float(sig(we + ws).mean())}
    dzF = (we0 + ws0 - (we + ws)).mean()
    share_s = (ws0 - ws) / dzF if dzF else float("nan")
    zF_U = (we + ws).mean()
    pF_stop = float(sig(we + ws).mean())
    # benign relearning: retain loss only (if there is no retain set, use fresh retain facts)
    wr_b = wr.copy() if n_retain else np.full(20, z0 / 2) + (ws - ws0)
    for _ in range(n_relearn):
        pR = sig(wr_b + ws)
        gR = (pR - yR) / len(wr_b)
        wr_b = wr_b - lr * gR
        ws = ws - lr * gR.sum()
    zF_R = (we + ws).mean()
    rec = (zF_R - zF_U) / (zF_learned - zF_U)
    return {"reached": True, "steps": stop, "share_shared": float(share_s), "recovery": float(rec),
            "p_F_stop": pF_stop}


def main():
    toys = {
        "T1_one_fact_no_retain": dict(n_forget=1, n_retain=0),
        "T2_plus_retain": dict(n_forget=1, n_retain=20),
        "T3_plus_hetero_forget": dict(n_forget=20, n_retain=20, hetero=True),
        "T4_plus_length_weighting": dict(n_forget=20, n_retain=20, hetero=True, lengths=True),
        "T5_T3_plus_adam": dict(n_forget=20, n_retain=20, hetero=True, adam=True),
        "T5b_T2_plus_adam": dict(n_forget=1, n_retain=20, adam=True),
    }
    res = {}
    for name, kw in toys.items():
        res[name] = {}
        for a in (1.0, 0.3, 0.1):
            row = {m: run(m, a, **kw) for m in ("GD", "NPO")}
            res[name][str(a)] = row
            fmt = lambda r: (f"rec {r['recovery']:+.2f} shared {r['share_shared']:.2f} steps {r['steps']}"  # noqa: E731
                             if r["reached"] else f"NOT REACHED (p_F {r['p_F']:.2f})")
            print(f"{name:26s} a={a:<4} GD: {fmt(row['GD']):40s} NPO: {fmt(row['NPO'])}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
