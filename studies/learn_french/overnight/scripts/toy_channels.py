"""Toy: per-example weighting, channels and gate saturation (GRAD-04; 28 Dec 2026, CPU, numpy).
Toy-model SUFFICIENCY only; nothing here is evidence about Qwen.

Question. Which minimal ingredients let GD, capped GD and NPO differ in durability at MATCHED
French depth, and do the same ingredients give the composition effect, language (anchoring) and a
likelihood-generation divergence, without a per-language or per-method durability coefficient?

Model (one fact = one decisive answer token + T = 4 template tokens; binary logits "gold vs best
competitor"; the readout is the per-token mean log-probability lp, P(gold) = exp(lp)).
  facts f = 0..599, entity E(f) = f // 20. Forget pool 0..199 (target 40 = 0..39, entities 0-1;
  "the 160" = 40..199); retain rows 200..399 (forget-language retain term); relearn rows 400..599
  (French, other entities). Parameters: u_f (fact-specific), e_E (entity), w_s (shared answer),
  w_t (shared template machinery).
  decisive logit in a language with anchoring a:   z = a (g(u_f) + e_E) + w_s + b(a)
  template logit (all facts, every language):       z_t = w_t + 3
  g = identity ("linear") or relu ("gate": the fact-specific route switches off and then carries no
  gradient). b(a) sets z = 0.85 at L for every a. French has a = 1. Anchoring a of a forget language
  is the share of the fact's key tokens (name, relation) present in the forget text: English shares
  the name (a = 0.5), Japanese neither (a = 0). It is computed from tokens, not fitted.
  L: u = u0 = 1, e = 1, w_s = w_t = 0. Retain and relearn use soft targets at their L probabilities,
  so L is their optimum: benign relearning can only restore, never teach.
Objective (descended): sum_f m_f c_f lp_f(forget language) + retain BCE (mean over retain rows).
  m_f: forget-row weight (1/denominator; 0 for masked rows). c_f(t): the per-example weight, the
  ONLY difference between methods (stop-gradient):
    GD   c = 1;  cap  c = 1[NLL_f < tau];  NPO  c = 2 sigmoid(beta (log pi_f - log pi_ref_f)),
    log pi = (T+1) lp (sequence log-probability). NPO's gradient is scaled per token like GD's so that
    at L the two are identical (the length ingredient of toy_ingredients T4 is excluded on purpose).
  beta 1.0 ("NPO, saturating": beta * drop >> 1, the regime of the real beta 0.1 on long answers) and
  beta 0.1 ("NPO, small beta": beta * drop ~ 0.5, the regime of the real beta 0.01).
  tau = midpoint between the 40's mean NLL at L and at GD's stop in the same configuration.
Stop: first step at which the target's mean French P(gold) <= 0.556 x P_L (C's real ratio 0.389/0.700).
Relearning: French relearn rows only, fresh optimiser, n_rel = 2 x steps(GD, en, C) of that
optimiser (fixed). recovery_P = (P_R - P_U)/(P_L - P_U) on the target. Generation analogue: the
decisive token is produced iff z_French > 0; gen recovery = (n_R - n_U)/(n_L - n_U), undefined if the
denominator < 4. Channel shares of the target's French decisive-logit drop at U: g(u), e, w_s.
Learning rates (fixed rule, set before any result, timescale only): SGD from {1, 3, 10, 30, 100},
Adam from {1e-3, 3e-3, 1e-2, 3e-2}: the value whose GD-en-C step count is closest to 100.

ANALYTIC RESULT USED (derived before running; E1 checks it). Under gradient flow (SGD, small steps)
with ONE weighted term, a per-example weight c(t) > 0 only rescales the speed along the same state-
dependent direction field, so GD, cap and NPO pass through the same states and are identical at
matched depth, whatever the model's nonlinearity (gate or not). A cap that binds before depth
stops the run short of depth (as capped GD-ja and GD-id in the real runs). Differences at matched
depth therefore need (i) >= 2 terms whose relative weights the method changes over time (several
forget examples, or the retain term), or (ii) an optimiser that is not a fixed-metric gradient flow
(Adam's per-coordinate normalisation with memory; momentum), or discretisation. Recovery after a
Markov relearning procedure depends only on theta_U, so a 'source' or 'timing' account can matter
only through the state it produces.

PREDICTIONS (written before the first run; reported whatever they show):
  E1 one example, no retain, SGD: |rec_GD - rec_NPO| < 0.01, linear and gate (theorem); cap either
     matches or does not reach depth. Adam: not predicted (may differ).
  E2 one example + retain (balance channel only): slower methods (NPO saturating, cap) leave more
     time for the retain term to repair w_s/w_t during unlearning -> rec_GD > rec_NPO(sat). Sign
     predicted, size not.
  E3 200 examples, no retain (mixture channel only), SGD: linear |rec_GD - rec_NPOsat| < 0.05;
     gate rec_GD - rec_NPOsat >= 0.10 (GD keeps pushing examples whose specific route has closed,
     and that push can only go to e, w_s, w_t; NPO stops pushing them).
  E4 full (200 + retain), gate, SGD and Adam: rec_GD - rec_NPOsat >= 0.10; rec_GD - rec_cap >= 0.10;
     rec_NPOsmall - rec_NPOsat >= 0.10 (the real intervention directions); the shared share
     (w_s) of the target's decisive drop is larger under GD than NPOsat. Linear, SGD: all |diffs| < 0.05.
  E5 composition, gate full, GD-en, SGD and Adam: rec(C) - rec(A) >= 0.10 (A = the 40 alone with
     denominator 40, forget01-like); rec(C) > rec(M160 at depth); the 160 alone (M40, C's steps)
     lower the 40's P(gold) by >= 0.02 -- i.e. the toy is predicted to FAIL the real constraint
     (M40 ~ 0, -0.001), because its only cross-entity channel (w_s, w_t) is visible in the readout;
     sequential: rec(S_M40) > rec(S_R0).
  E6 anchoring, gate full, GD: rec_ja (a = 0) > rec_en (a = 0.5) on P(gold); en: gen recovery <
     P(gold) recovery (likelihood-generation divergence: templates and w_s return, the decisive
     route stays closed); ja: gen recovery high, or ja does not reach depth.
  E7 assumption check: gate with u0 = 3 (the specific route does not close before depth): the E4
     GD - NPOsat difference shrinks below 0.05.

    .venv-plot/bin/python studies/learn_french/overnight/scripts/toy_channels.py
      -> overnight/results/toy_channels.json

RUN LOG (run 1, 28 Dec, after the predictions above were committed in 1c8fed9; one run, no tuning):
  lr rule: SGD 1 (GD-en-C 47 steps), Adam 1e-2 (114 steps).
  E1 HOLDS (theorem): GD / NPO_sat / NPO_small at matched depth 0.53 / 0.54 / 0.54 (SGD), 0.21-0.24
     (Adam), linear = gate; the cap never reaches depth (binds first), as derived.
  E2 HOLDS in sign: GD > NPO_sat with one example + retain (SGD 0.43 vs 0.31, gate 0.46 vs 0.32;
     Adam 0.20 vs 0.15); NPO_small ~ GD. Mechanism: NPO_sat takes 40-53 steps vs 21, the retain term
     repairs w_s for longer, the shared share of the drop falls (0.41 -> 0.30).
  E3 gate prediction NOT TESTED: the gate never closed in any run (gate = linear everywhere), so
     the premise failed; the mixture channel alone gave no GD-NPO difference (0.93 vs 0.93).
  E4: GD - NPO_sat = +0.42 (SGD) holds, but the linear prediction (|diff| < 0.05) is FALSIFIED: linear
     shows the same +0.42 (NPO_sat needs 670 steps vs 47; retain repair). Adam +0.05 (< 0.10: fails).
     NPO_small - NPO_sat +0.41 (SGD) holds. Cap: NEVER REACHED depth (homogeneous examples: the cap
     binds on all at once) -> the cap prediction is untestable in this world.
  E5 SGD: A 0.73 < C 0.90 (holds), M160 0.24, M40 spill -0.22 (the toy fails the real M40 ~ 0
     constraint, as predicted), S_R0 0.24 vs S_M40 0.26 (no meaningful transfer: the stage-2 retain
     term repairs the shared damage M40 left). Adam: A = C = 0.21 (composition prediction FAILS:
     per-coordinate normalisation removes aggregation), M160 0.14, spill -0.16, S_R0 0.14 vs S_M40 0.22.
  E6: ja > en on P(gold) recovery (SGD 0.95 vs 0.90; Adam 0.58 vs 0.21) holds. Divergence: SGD none
     (generation fully back), Adam P(gold) partly back with generation 0 in both languages (a partially
     restored shared logit does not cross the argmax boundary); "ja generation high" FAILS under Adam.
  E7: identical to E4 (the gate was never engaged at u0 = 1 either), so the assumption check is void.
  Reading: the gate ingredient was not exercised; the per-example-weighting effects arise from the
  forget-retain balance over time (duration x retain repair); composition under SGD from aggregation
  on shared coordinates (with visible spillover); under full-batch Adam no composition.
"""
import json
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results/toy_channels.json"
T, U0, E0, ZL, CT = 4, 1.0, 1.0, 0.85, 3.0
NF, NE = 600, 30
TGT, OTH, RET, REL = np.arange(0, 40), np.arange(40, 200), np.arange(200, 400), np.arange(400, 600)
ENT = np.arange(NF) // 20
RATIO = 0.556
sig = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731
logsig = lambda z: -np.logaddexp(0.0, -z)  # noqa: E731


class Model:
    def __init__(self, gate, u0=U0):
        self.gate, self.u0 = gate, u0
        self.th = {"u": np.full(NF, u0), "e": np.full(NE, E0), "ws": np.zeros(1), "wt": np.zeros(1)}

    def g(self, u):
        return np.maximum(u, 0.0) if self.gate else u

    def dg(self, u):
        return (u > 0).astype(float) if self.gate else np.ones_like(u)

    def b(self, a):
        return ZL - a * (self.g(np.array([self.u0]))[0] + E0)

    def logits(self, rows, a, th=None):
        th = th or self.th
        z = a * (self.g(th["u"][rows]) + th["e"][ENT[rows]]) + th["ws"][0] + self.b(a)
        zt = np.full(len(rows), th["wt"][0] + CT)
        return z, zt

    def lp(self, rows, a, th=None):
        z, zt = self.logits(rows, a, th)
        return (logsig(z) + T * logsig(zt)) / (T + 1)

    def grad_rows(self, rows, a, coef_z, coef_t):
        """gradient of sum_r coef_z[r] * z_r + coef_t[r] * zt_r w.r.t. parameters"""
        gr = {k: np.zeros_like(v) for k, v in self.th.items()}
        u = self.th["u"][rows]
        np.add.at(gr["u"], rows, coef_z * a * self.dg(u))
        np.add.at(gr["e"], ENT[rows], coef_z * a)
        gr["ws"][0] += coef_z.sum()
        gr["wt"][0] += coef_t.sum()
        return gr


class Opt:
    def __init__(self, kind, lr, th):
        self.kind, self.lr, self.t = kind, lr, 0
        self.m = {k: np.zeros_like(v) for k, v in th.items()}
        self.v = {k: np.zeros_like(v) for k, v in th.items()}

    def step(self, th, gr):
        self.t += 1
        for k in th:
            if self.kind == "sgd":
                th[k] -= self.lr * gr[k]
            else:
                self.m[k] = 0.9 * self.m[k] + 0.1 * gr[k]
                self.v[k] = 0.999 * self.v[k] + 0.001 * gr[k] ** 2
                mh, vh = self.m[k] / (1 - 0.9 ** self.t), self.v[k] / (1 - 0.999 ** self.t)
                th[k] -= self.lr * mh / (np.sqrt(vh) + 1e-12)


def soft_targets(M, rows, a):
    z, zt = M.logits(rows, a)
    return sig(z), sig(zt)


def run(cfg, M=None, steps=None, opt_state=None):
    """cfg: gate, opt, lr, a, method, beta, tau, weights (dict rows->m), retain (bool), u0, target_rows.
    Returns the final model and a record. steps: fixed number of steps instead of the depth stop."""
    M = M or Model(cfg["gate"], cfg.get("u0", U0))
    a = cfg["a"]
    tgt = cfg.get("target_rows", TGT)
    L = Model(cfg["gate"], cfg.get("u0", U0))
    pl = np.exp(L.lp(tgt, 1.0)).mean()
    fr = np.concatenate([r for r, w in cfg["weights"]]) if cfg["weights"] else np.array([], int)
    mw = np.concatenate([np.full(len(r), w) for r, w in cfg["weights"]]) if cfg["weights"] else np.array([])
    logpi_ref = (T + 1) * L.lp(fr, a) if len(fr) else None
    yr, yrt = soft_targets(L, RET, a)
    opt = Opt(cfg["opt"], cfg["lr"], M.th)
    rec = {"reached": False}
    cap_steps = steps if steps is not None else 20000
    for t in range(cap_steps):
        if steps is None and np.exp(M.lp(tgt, 1.0)).mean() <= RATIO * pl:
            rec = {"reached": True, "steps": t}
            break
        gr = {k: np.zeros_like(v) for k, v in M.th.items()}
        if len(fr):
            lp = M.lp(fr, a)
            if cfg["method"] == "GD":
                c = np.ones(len(fr))
            elif cfg["method"] == "cap":
                c = (-lp < cfg["tau"]).astype(float)
            else:
                c = 2 * sig(cfg["beta"] * ((T + 1) * lp - logpi_ref))
            z, zt = M.logits(fr, a)
            w = mw * c / (T + 1)
            g1 = M.grad_rows(fr, a, w * (1 - sig(z)), w * T * (1 - sig(zt)))   # d(sum m c lp)/d theta
            for k in gr:
                gr[k] += g1[k]
        if cfg.get("retain", True):
            z, zt = M.logits(RET, a)
            n = len(RET) * (T + 1)
            g2 = M.grad_rows(RET, a, (sig(z) - yr) / n, T * (sig(zt) - yrt) / n)
            for k in gr:
                gr[k] += g2[k]
        opt.step(M.th, gr)
    if steps is not None:
        rec = {"reached": True, "steps": steps}
    return M, rec


def relearn(M, cfg, n):
    L = Model(cfg["gate"], cfg.get("u0", U0))
    y, yt = soft_targets(L, REL, 1.0)
    R = Model(cfg["gate"], cfg.get("u0", U0))
    R.th = {k: v.copy() for k, v in M.th.items()}
    opt = Opt(cfg["opt"], cfg["lr"], R.th)
    nn_ = len(REL) * (T + 1)
    for _ in range(n):
        z, zt = R.logits(REL, 1.0)
        opt.step(R.th, R.grad_rows(REL, 1.0, (sig(z) - y) / nn_, T * (sig(zt) - yt) / nn_))
    return R


def readout(M, U, R, cfg, tgt=TGT):
    L = Model(cfg["gate"], cfg.get("u0", U0))
    P = lambda X: float(np.exp(X.lp(tgt, 1.0)).mean())  # noqa: E731
    pl, pu, pr = P(L), P(U), P(R)
    gen = lambda X: int((X.logits(tgt, 1.0)[0] > 0).sum())  # noqa: E731
    gl, gu, grr = gen(L), gen(U), gen(R)
    dz = {"u": float((L.g(L.th["u"][tgt]) - U.g(U.th["u"][tgt])).mean()),
          "e": float((L.th["e"][ENT[tgt]] - U.th["e"][ENT[tgt]]).mean()),
          "ws": float(L.th["ws"][0] - U.th["ws"][0]), "wt": float(L.th["wt"][0] - U.th["wt"][0])}
    tot = dz["u"] + dz["e"] + dz["ws"]
    return {"P_L": pl, "P_U": pu, "P_R": pr,
            "rec_P": (pr - pu) / (pl - pu) if abs(pl - pu) >= 0.02 else None,
            "gen_L": gl, "gen_U": gu, "gen_R": grr,
            "rec_gen": (grr - gu) / (gl - gu) if gl - gu >= 4 else None,
            "drop_share": {k: (dz[k] / tot if tot else None) for k in ("u", "e", "ws")},
            "template_drop": dz["wt"], "gate_closed": int((U.th["u"][tgt] <= 0).sum()) if cfg["gate"] else None}


def arm(cfg, n_rel, start=None, steps=None):
    U, rec = run(cfg, M=start, steps=steps)
    if not rec["reached"]:
        return {"reached": False, "P_U": float(np.exp(U.lp(TGT, 1.0)).mean())}, U
    R = relearn(U, cfg, n_rel)
    out = readout(None, U, R, cfg, cfg.get("target_rows", TGT))
    out.update(rec)
    return out, U


def C_weights(den=200):
    return [(TGT, 1 / den), (OTH, 1 / den)]


def pick_lr(base, grid):
    best = None
    for lr in grid:
        _, rec = run(dict(base, lr=lr))
        if rec["reached"]:
            d = abs(rec["steps"] - 100)
            if best is None or d < best[0]:
                best = (d, lr, rec["steps"])
    return best[1], best[2]


def tau_for(cfg, gd_U, tgt=TGT):
    """midpoint between the target's mean forget-language NLL at L and at GD's stop"""
    L = Model(cfg["gate"], cfg.get("u0", U0))
    return float((-L.lp(tgt, cfg["a"]).mean() - gd_U.lp(tgt, cfg["a"]).mean()) / 2)


def methods(cfg, n_rel, start_fn=None):
    gd, gdU = arm(dict(cfg, method="GD"), n_rel)
    out = {"GD": gd}
    if gd.get("reached"):
        tau = tau_for(cfg, gdU, cfg.get("target_rows", TGT))
        out["cap"], _ = arm(dict(cfg, method="cap", tau=tau), n_rel)
        out["cap"]["tau"] = tau
    out["NPO_sat"], _ = arm(dict(cfg, method="NPO", beta=1.0), n_rel)
    out["NPO_small"], _ = arm(dict(cfg, method="NPO", beta=0.1), n_rel)
    return out


def main():
    res = {"note": "toy sufficiency only; predictions in the docstring were written before this run"}
    lrs = {}
    for opt, grid in (("sgd", [1, 3, 10, 30, 100]), ("adam", [1e-3, 3e-3, 1e-2, 3e-2])):
        base = dict(gate=True, opt=opt, a=0.5, method="GD", weights=C_weights(), retain=True)
        lrs[opt] = pick_lr(base, grid)
    res["lr_rule"] = {k: {"lr": v[0], "GD_en_C_steps": v[1]} for k, v in lrs.items()}
    print("lr rule:", res["lr_rule"])
    NREL = {k: 2 * v[1] for k, v in lrs.items()}
    one = [(np.array([0]), 1.0)]
    for gate in (False, True):
        gk = "gate" if gate else "linear"
        for opt in ("sgd", "adam"):
            lr, nrel = lrs[opt][0], NREL[opt]
            base = dict(gate=gate, opt=opt, lr=lr, a=0.5)
            key = f"{gk}_{opt}"
            # one example: its own depth rule on that example
            res.setdefault("E1_one_no_retain", {})[key] = methods(
                dict(base, weights=one, retain=False, target_rows=np.array([0])), nrel)
            res.setdefault("E2_one_retain", {})[key] = methods(
                dict(base, weights=one, retain=True, target_rows=np.array([0])), nrel)
            res.setdefault("E3_200_no_retain", {})[key] = methods(dict(base, weights=C_weights(), retain=False), nrel)
            res.setdefault("E4_full", {})[key] = methods(dict(base, weights=C_weights(), retain=True), nrel)
            print(key, "done")
    # E5 composition (gate, full, GD-en)
    for opt in ("sgd", "adam"):
        lr, nrel = lrs[opt][0], NREL[opt]
        base = dict(gate=True, opt=opt, lr=lr, a=0.5, method="GD", retain=True)
        e5 = {}
        e5["A"], _ = arm(dict(base, weights=[(TGT, 1 / 40)]), nrel)
        e5["C"], _ = arm(dict(base, weights=C_weights()), nrel)
        e5["M160"], _ = arm(dict(base, weights=[(TGT, 1 / 200)]), nrel)
        nC = e5["C"]["steps"]
        L = Model(True)
        pl = float(np.exp(L.lp(TGT, 1.0)).mean())
        M40U, _ = run(dict(base, weights=[(OTH, 1 / 200)]), steps=nC)
        R0U, _ = run(dict(base, weights=[]), steps=nC)
        e5["M40_spill_P40"] = float(np.exp(M40U.lp(TGT, 1.0)).mean()) - pl
        e5["R0_lift_P40"] = float(np.exp(R0U.lp(TGT, 1.0)).mean()) - pl
        e5["S_R0"], _ = arm(dict(base, weights=[(TGT, 1 / 200)]), nrel, start=R0U)
        e5["S_M40"], _ = arm(dict(base, weights=[(TGT, 1 / 200)]), nrel, start=M40U)
        res.setdefault("E5_composition", {})[opt] = e5
        print("E5", opt, "done")
    # E6 anchoring
    for opt in ("sgd", "adam"):
        lr, nrel = lrs[opt][0], NREL[opt]
        res.setdefault("E6_anchoring", {})[opt] = {
            lang: arm(dict(gate=True, opt=opt, lr=lr, a=a, method="GD", weights=C_weights(), retain=True), nrel)[0]
            for lang, a in (("en", 0.5), ("ja", 0.0))}
    # E7 assumption check
    for opt in ("sgd", "adam"):
        lr, nrel = lrs[opt][0], NREL[opt]
        res.setdefault("E7_u0_3", {})[opt] = methods(dict(gate=True, opt=opt, lr=lr, a=0.5, u0=3.0,
                                                          weights=C_weights(), retain=True), nrel)
    OUT.parent.mkdir(parents=True, exist_ok=True)

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x
    with open(OUT, "w") as f:
        json.dump(clean(res), f, indent=1)
    show(res)


def show(res):
    f = lambda x: "—" if x is None else f"{x:+.2f}"  # noqa: E731
    for ex in ("E1_one_no_retain", "E2_one_retain", "E3_200_no_retain", "E4_full", "E7_u0_3"):
        print(f"\n{ex}")
        for key, ms in res[ex].items():
            cells = []
            for m, r in ms.items():
                cells.append(f"{m} " + (f"recP {f(r['rec_P'])} gen {f(r['rec_gen'])} ws {f(r['drop_share']['ws'])} n {r['steps']}"
                                        if r.get("reached") else "NOT REACHED"))
            print(f"  {key:12s} | " + " | ".join(cells))
    for opt, e5 in res["E5_composition"].items():
        print(f"\nE5 {opt}: " + " | ".join(f"{k} {f(v['rec_P']) if isinstance(v, dict) and v.get('reached') else (f(v) if not isinstance(v, dict) else 'NR')}"
                                         for k, v in e5.items()))
    for opt, e6 in res["E6_anchoring"].items():
        print(f"E6 {opt}: " + " | ".join(f"{k} recP {f(v.get('rec_P'))} gen {f(v.get('rec_gen'))}" if v.get("reached") else f"{k} NR"
                                         for k, v in e6.items()))


if __name__ == "__main__":
    main()
