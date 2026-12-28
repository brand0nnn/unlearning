"""Toy follow-up (GRAD-04, 28 Dec 2026): minibatch appearance frequency under Adam.
Toy-model SUFFICIENCY only. World, readouts and learning-rate rule are toy_channels.py's (imported);
the one change is minibatch sampling, as in the real runs: per step a batch of 32 forget rows drawn
from the forget pool of the condition (A: the 40; C, M160, M40: the 200, masked rows weight 0 but
counted in the batch denominator, identical batches across C / M160 / M40 / R0 for one seed) and 32
retain rows. Gate off (toy_channels run 1: the gate never engaged; linear and gate were identical).

Why. toy_channels run 1 (full batch): under SGD the composition effect appears through aggregation
on the shared coordinates (A 0.73 < C 0.90, M160 0.24); under Adam it vanishes (A = C = 0.21)
because per-coordinate normalisation moves every coordinate at ~lr per step whatever the number of
examples behind it. With minibatches, a fact's own coordinates receive gradient only when the fact
is in the batch: p = 32/40 = 0.8 per step in A, 32/200 = 0.16 in C and M160, while the shared
coordinates receive gradient every step. Adam's first moment decays between appearances and its
second moment remembers them, so a fact's own coordinates move roughly in proportion to its
appearance frequency, the shared ones do not.

PREDICTIONS (written before running; 3 seeds; "holds" = in all three seeds):
  B1 Adam: rec(C) - rec(A) >= 0.10 (composition restored by appearance frequency).
  B2 Adam: the shared share (w_s) of the 40's decisive drop is larger in C than in A.
  B3 Adam: rec(M160 at depth) < rec(C) (M160: the same frequency for the 40 as C, but the shared
     coordinates receive ~6 target rows per batch instead of 32, so a noisier, smaller shared push).
  B4 SGD: the full-batch ordering persists (rec(C) > rec(A) > rec(M160)).
  B5 both: the 160 alone (M40, C's steps) lower the 40's P(gold) by >= 0.02 (the toy still fails
     the real M40 ~ 0 constraint; nothing here gives the 40 a hidden channel).
  B6 sequential (Adam): |rec(S_M40) - rec(S_R0)| < 0.10 (the retain term of stage 2 repairs the
     shared damage that M40 left, as under SGD in run 1).

    .venv-plot/bin/python studies/learn_french/overnight/scripts/toy_channels_batch.py
      -> overnight/results/toy_channels_batch.json

RUN LOG (run 1, 28 Dec, after the predictions were committed in 5b1d416; the first execution printed
"NR" for every arm because readout() lacked the "reached" flag the printer checks: a display bug,
fixed without any change to the design and rerun once):
  SGD (lr 1): A 0.73 / C 0.90 / M160 0.24 in all seeds (B4 holds); M40 spill -0.22 (B5 holds);
  S_R0 0.24 vs S_M40 0.26-0.27 (no transfer).
  Adam (lr 1e-2): A 0.24 / C 0.30-0.31 / M160 0.19 per seed; C - A = +0.06 to +0.07 (B1 FAILS the
  0.10 threshold; direction right); the 40's specific share u falls 0.31 (A) -> 0.17 (C) and the shared
  share rises 0.34 -> 0.43-0.44 (B2 holds); M160 < C (B3 holds); M40 spill -0.18 to -0.19 (B5 holds);
  S_M40 0.30 vs S_R0 0.19-0.20, difference +0.10 to +0.11 (B6 FAILS: the toy transfers under Adam).
  The toy's transfer comes with a VISIBLE head start (the 160 already lowered the 40 by ~0.18; S_M40
  reaches depth in 115-118 steps vs 155) and S_M40's shared share 0.61. Qwen's M40 has no visible head
  start on the 40 (-0.001), so this toy route is not available there unless the head start is hidden.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toy_channels as TC  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results/toy_channels_batch.json"
B = 32


def run_mb(cfg, seed, pool, weights, start=None, steps=None):
    """weights: array over the pool (0 = masked). Batches depend only on (seed, pool size)."""
    M = TC.Model(False)
    if start is not None:
        M.th = {k: v.copy() for k, v in start.th.items()}
    L = TC.Model(False)
    a = cfg["a"]
    pl = np.exp(L.lp(TC.TGT, 1.0)).mean()
    yr, yrt = TC.soft_targets(L, TC.RET, a)
    rng = np.random.default_rng(seed)
    opt = TC.Opt(cfg["opt"], cfg["lr"], M.th)
    n_cap = steps if steps is not None else 20000
    order, k = [], 0
    rret = np.random.default_rng(seed + 1000)
    for t in range(n_cap):
        if steps is None and np.exp(M.lp(TC.TGT, 1.0)).mean() <= TC.RATIO * pl:
            return M, {"reached": True, "steps": t}
        if k + B > len(order):                                   # epoch-wise shuffled batches
            order, k = list(rng.permutation(len(pool))), 0
        idx = np.array(order[k:k + B])
        k += B
        gr = {kk: np.zeros_like(v) for kk, v in M.th.items()}
        rows, w = pool[idx], weights[idx]
        if w.any():
            z, zt = M.logits(rows, a)
            c = w / (len(rows) * (TC.T + 1))
            g1 = M.grad_rows(rows, a, c * (1 - TC.sig(z)), c * TC.T * (1 - TC.sig(zt)))
            for kk in gr:
                gr[kk] += g1[kk]
        rr = rret.choice(TC.RET, B, replace=False)
        z, zt = M.logits(rr, a)
        n = B * (TC.T + 1)
        g2 = M.grad_rows(rr, a, (TC.sig(z) - yr[rr - 200]) / n, TC.T * (TC.sig(zt) - yrt[rr - 200]) / n)
        for kk in gr:
            gr[kk] += g2[kk]
        opt.step(M.th, gr)
    return M, {"reached": steps is not None, "steps": steps}


def relearn_mb(U, cfg, n, seed):
    L = TC.Model(False)
    y, yt = TC.soft_targets(L, TC.REL, 1.0)
    R = TC.Model(False)
    R.th = {k: v.copy() for k, v in U.th.items()}
    opt = TC.Opt(cfg["opt"], cfg["lr"], R.th)
    rng = np.random.default_rng(seed + 2000)
    for _ in range(n):
        rr = rng.choice(TC.REL, B, replace=False)
        z, zt = R.logits(rr, 1.0)
        nn_ = B * (TC.T + 1)
        opt.step(R.th, R.grad_rows(rr, 1.0, (TC.sig(z) - y[rr - 400]) / nn_, TC.T * (TC.sig(zt) - yt[rr - 400]) / nn_))
    return R


def main():
    cfgs = {"sgd": [1, 3, 10, 30, 100, 300], "adam": [1e-3, 3e-3, 1e-2, 3e-2]}
    pool200, pool40 = np.arange(200), np.arange(40)
    W = {"C": np.ones(200), "M160": (pool200 < 40).astype(float), "M40": (pool200 >= 40).astype(float),
         "R0": np.zeros(200)}
    res = {"note": "toy sufficiency only; predictions written before this run"}
    for opt, grid in cfgs.items():
        best = None
        for lr in grid:                                          # timescale rule of toy_channels
            _, r = run_mb(dict(opt=opt, lr=lr, a=0.5), 0, pool200, W["C"])
            if r["reached"] and (best is None or abs(r["steps"] - 100) < best[0]):
                best = (abs(r["steps"] - 100), lr, r["steps"])
        lr, nrel = best[1], 2 * best[2]
        cfg = dict(opt=opt, lr=lr, a=0.5, gate=False)
        per = []
        for seed in range(3):
            o = {}

            def done(U, r):
                if not r["reached"]:
                    return {"reached": False}
                R = relearn_mb(U, cfg, nrel, seed)
                x = TC.readout(None, U, R, cfg)
                x["steps"], x["reached"] = r["steps"], True
                return x
            o["A"] = done(*run_mb(cfg, seed, pool40, np.ones(40)))
            UC, rC = run_mb(cfg, seed, pool200, W["C"])
            o["C"] = done(UC, rC)
            o["M160"] = done(*run_mb(cfg, seed, pool200, W["M160"]))
            L = TC.Model(False)
            pl = float(np.exp(L.lp(TC.TGT, 1.0)).mean())
            M40U, _ = run_mb(cfg, seed, pool200, W["M40"], steps=rC["steps"])
            R0U, _ = run_mb(cfg, seed, pool200, W["R0"], steps=rC["steps"])
            o["M40_spill_P40"] = float(np.exp(M40U.lp(TC.TGT, 1.0)).mean()) - pl
            o["S_R0"] = done(*run_mb(cfg, seed + 10, pool200, W["M160"], start=R0U))
            o["S_M40"] = done(*run_mb(cfg, seed + 10, pool200, W["M160"], start=M40U))
            per.append(o)
        res[opt] = {"lr": lr, "steps_C_seed0": best[2], "n_rel": nrel, "seeds": per}
        f = lambda x: "—" if x is None else f"{x:+.2f}"  # noqa: E731
        for s, o in enumerate(per):
            print(f"{opt} seed {s}: " + " | ".join(
                (f"{k} rec {f(v['rec_P'])} ws {f(v['drop_share']['ws'])} u {f(v['drop_share']['u'])} n {v['steps']}"
                 if isinstance(v, dict) and v.get("reached") else (f"{k} {f(v)}" if not isinstance(v, dict) else f"{k} NR"))
                for k, v in o.items()))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
