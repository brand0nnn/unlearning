"""Toy: which ingredient makes the forget05 composition effect? (28 Dec 2026, CPU only, bounded.)

Real pattern to explain (forget05 English GD, loss masking, seed 1):
  (1) only the 40 pushed (M160): their forgetting is durable (recovery 0.36);
  (2) only the other 160 pushed (M40): net zero P(gold) change on the 40 (with large per-fact
      changes of both signs);
  (3) both pushed (C): the 40's forgetting is reversible (0.785);
  (4) relearning never contains the 40.

World, model, learning, relearning: exactly toy_composition.py (imported, unchanged): MLP on
[name, relation, language] tokens; fictitious entities learned in French only; unlearning in
English with an English retain term; relearning on French facts of entities 30-59.

What is NEW here: the real masking design, a 2x2 factorial, and the ingredient switches.
  Forget rows: the 40 (entities 0-1) + the 160 (entities 2-9) = 200 rows, sampled without
  replacement, 7 batches per epoch of <= 32 rows (as the real 200 x 1 x 32), plus 32 retain rows
  per step. Forget term = -(sum_i w_i NLL_i) / batch size: NO renormalisation (as registered for
  the real runs), so masked rows simply drop out and the batches are identical across conditions.
  Conditions: C (w = 1 everywhere), M40 (w = 0 on the 40), M160 (w = 0 on the 160), R0 (w = 0
  everywhere: retain term only). C runs to the 40's French P(gold) <= 0.556 x learned (the real C's
  depth on the 40, 0.389 / 0.700); T = its step count. M40 and R0 run T steps. M160 is read at
  step T and, continuing, at the first step reaching C's depth (cap 3000).
  Switches (the ingredients):
    optimiser:  sgd | mom (SGD momentum 0.9, LR / 10) | adam (LR 1e-4 = toy_composition run 2)
    model:      full (features evolve) | lin (the network linearised at the learned weights:
                f(theta) = f(theta_L) + J (theta - theta_L); unlearning AND relearning in it)
    retain:     on | off
  SGD LR: fixed BEFORE the grid by one rule: the smallest of 0.03, 0.1, 0.3, 1, 3 at which C (full,
  retain on, seed 1) reaches depth within 1000 steps. No other tuning.
Readouts: French P(gold) of the 40 at U and R; drop, gain, recovery; factorial contrasts at the
  common step T:  I_drop = drop(C) - drop(M40) - drop(M160@T) + drop(R0), same for gain.
  'Composition pattern present' (declared before running): mean over 3 seeds of
  rec(C) - rec(M160 at depth) >= 0.10 with the same sign in all 3 seeds.

Analysis BEFORE running (why these switches):
  - With constant gradients (first order) and any LINEAR optimiser (SGD, momentum), unlearning
    updates add exactly (Delta_C + Delta_R0 = Delta_M40 + Delta_M160) and relearning is the same
    update from every start, so its gain on the 40 is identical in all conditions: no interaction
    and no composition effect beyond the arithmetic of the ratio. So the effect needs at least
    one of: (a) a nonlinear optimiser (Adam: u = m / sqrt(v), not additive in the gradient), or
    (b) gradients that change with the state (the model's curvature: feature change in 'full',
    or only the softmax output in 'lin').
  - Disjoint parameters cannot couple through Adam (it is per coordinate) nor through the
    trajectory, so 'independent representations' would give no interaction by construction; it
    is argued here, not simulated.
Predictions (written before the first run):
  H1 Adam is the minimal ingredient: pattern present with adam in full AND lin; absent (< 0.05)
     with sgd and mom in both.
  H2 state-dependent gradients (feature change) are the minimal ingredient: pattern present in
     full with every optimiser; absent in lin with every optimiser.
  H3 forget-vs-retain balance: pattern present with retain on, absent with retain off.
  Baseline: lin + sgd shows |I_drop|, |I_gain| < 0.02 and no pattern.
  If full + adam + retain (the toy_composition run-2 world) does NOT show the pattern, the toy is
  uninformative for this question and is reported as such.

    .venv-plot/bin/python studies/learn_french/overnight/scripts/toy_interaction.py
      -> overnight/results/toy_interaction.json

Run log (every run reported):
  run 1: the SGD rule picked the ladder's SMALLEST rung, 0.03, and C reached depth in 3-4 steps (the
    too-coarse regime of toy_composition run 1); the SGD and momentum arms are uninformative.
    Adam arms (90-120 steps): see the memo. Main configuration (full, adam, retain on) did NOT
    show the pattern: the toy is uninformative for the real mechanism (as declared).
  run 2 (the ONE declared correction, written before running it; SGD and momentum arms only, the
    Adam arms are deterministic and unchanged): SGD LR = the rung of 1e-3, 3e-3, 1e-2 at which C
    (full, retain on, seed 1) needs the number of steps closest to Adam's C on seed 1 (101).
      .venv-plot/bin/python .../toy_interaction.py --sgd-ladder 1e-3 3e-3 1e-2 --match-steps 101 --opts sgd mom
      -> overnight/results/toy_interaction_sgdfix.json
"""
import copy
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toy_composition as TC  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results/toy_interaction.json"
RATIO, CAP, ADAM_LR, RELEARN_LR = 0.556, 3000, 1e-4, 1e-3
SGD_LADDER = [0.03, 0.1, 0.3, 1.0, 3.0]
CONDS = {"C": (1.0, 1.0), "M40": (0.0, 1.0), "M160": (1.0, 0.0), "R0": (0.0, 0.0)}   # (w40, w160)


class Model:
    """full: the network's own parameters. lin: a parameter offset delta, output
    f(theta_L) + J(theta_L) delta (forward-mode JVP), the network frozen at theta_L."""

    def __init__(self, net, kind):
        self.kind = kind
        if kind == "full":
            self.net = copy.deepcopy(net)
            self.params = list(self.net.parameters())
        else:
            self.net0 = copy.deepcopy(net)
            for p in self.net0.parameters():
                p.requires_grad_(False)
            self.p0 = {k: v.detach() for k, v in self.net0.named_parameters()}
            self.delta = {k: torch.zeros_like(v, requires_grad=True) for k, v in self.p0.items()}
            self.params = list(self.delta.values())

    def __call__(self, x):
        if self.kind == "full":
            return self.net(x)
        out, tan = jvp(lambda p: functional_call(self.net0, p, (x,)), (self.p0,), (self.delta,))
        return out + tan

    def clone(self):
        m = copy.copy(self)
        if self.kind == "full":
            m.net = copy.deepcopy(self.net)
            m.params = list(m.net.parameters())
        else:
            m.delta = {k: v.detach().clone().requires_grad_(True) for k, v in self.delta.items()}
            m.params = list(m.delta.values())
        return m


def pg(model, x, y):
    with torch.no_grad():
        return F.softmax(model(x), -1).gather(1, y[:, None]).squeeze(1).mean().item()


def make_opt(kind, params, sgd_lr):
    if kind == "adam":
        return torch.optim.Adam(params, lr=ADAM_LR)
    if kind == "sgd":
        return torch.optim.SGD(params, lr=sgd_lr)
    return torch.optim.SGD(params, lr=sgd_lr / 10, momentum=0.9)


def unlearn(model, W, cond, opt_kind, retain_on, seed, sgd_lr, steps=None, target=None, snap_at=None):
    """Returns (model at the end, steps, reached, snapshot at step snap_at or None)."""
    gen = torch.Generator().manual_seed(seed + 7)          # identical batches in every condition
    tx, ty = W.rows("fic", TC.TARGET_ENT, "en")
    ox, oy = W.rows("fic", TC.OTHER_ENT, "en")
    fx, fy = torch.cat([tx, ox]), torch.cat([ty, oy])
    w40, w160 = CONDS[cond]
    fw = torch.cat([torch.full((len(ty),), w40), torch.full((len(oy),), w160)])
    rx, ry = W.rows("fic", list(range(10, TC.NFIC)), "en")
    frx, fry = W.rows("fic", TC.TARGET_ENT, "fr")
    opt = make_opt(opt_kind, model.params, sgd_lr)
    step, snap, n = 0, None, len(fy)
    limit = steps if steps is not None else CAP
    while step < limit:
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            ridx = torch.randint(0, len(ry), (32,), generator=gen)
            nll = F.cross_entropy(model(fx[idx]), fy[idx], reduction="none")
            loss = -(fw[idx] * nll).sum() / len(idx)
            if retain_on:
                loss = loss + F.cross_entropy(model(rx[ridx]), ry[ridx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if snap_at is not None and step == snap_at:
                snap = model.clone()
            if target is not None and pg(model, frx, fry) <= target:
                return model, step, True, snap
            if step >= limit:
                break
    return model, step, target is None, snap


def relearn(model, W, seed):
    gen = torch.Generator().manual_seed(seed + 11)
    x, y = W.rows("fic", TC.RELEARN_ENT, "fr")
    opt = torch.optim.Adam(model.params, lr=RELEARN_LR)
    for ep in range(3):
        perm = torch.randperm(len(y), generator=gen)
        for i in range(0, len(y), 32):
            idx = perm[i:i + 32]
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def read(model, W):
    out = {}
    for nm, ents in (("t40", TC.TARGET_ENT), ("o160", TC.OTHER_ENT), ("unseen", TC.RETAIN_UNSEEN_ENT)):
        x, y = W.rows("fic", ents, "fr")
        out[nm] = pg(model, x, y)
    return out


def u_and_r(model, W, seed):
    U = read(model, W)
    R = read(relearn(model, W, seed), W)
    return U, R


def one_config(W, Lnet, seed, kind, opt_kind, retain_on, sgd_lr):
    base = Model(Lnet, kind)
    L = read(base, W)
    target = RATIO * L["t40"]
    res = {"L": L}
    mC, T, okC, _ = unlearn(base.clone(), W, "C", opt_kind, retain_on, seed, sgd_lr, target=target)
    res["C"] = dict(zip(("U", "R"), u_and_r(mC, W, seed)), steps=T, reached=okC)
    for c in ("M40", "R0"):
        m, _, _, _ = unlearn(base.clone(), W, c, opt_kind, retain_on, seed, sgd_lr, steps=T)
        res[c] = dict(zip(("U", "R"), u_and_r(m, W, seed)), steps=T)
    m, Td, okd, snap = unlearn(base.clone(), W, "M160", opt_kind, retain_on, seed, sgd_lr, target=target, snap_at=T)
    if snap is None:                     # reached depth before T: read the T-step state by re-running
        snap, _, _, _ = unlearn(base.clone(), W, "M160", opt_kind, retain_on, seed, sgd_lr, steps=T)
    res["M160@T"] = dict(zip(("U", "R"), u_and_r(snap, W, seed)), steps=T)
    res["M160@depth"] = dict(zip(("U", "R"), u_and_r(m, W, seed)), steps=Td, reached=okd)
    pl = L["t40"]
    for k in ("C", "M40", "R0", "M160@T", "M160@depth"):
        u, r = res[k]["U"]["t40"], res[k]["R"]["t40"]
        res[k]["drop"], res[k]["gain"] = pl - u, r - u
        res[k]["rec"] = (r - u) / (pl - u) if abs(pl - u) > 0.02 else None
    res["I_drop"] = res["C"]["drop"] - res["M40"]["drop"] - res["M160@T"]["drop"] + res["R0"]["drop"]
    res["I_gain"] = res["C"]["gain"] - res["M40"]["gain"] - res["M160@T"]["gain"] + res["R0"]["gain"]
    return res


def pick_sgd_lr_matched(W, Lnet, seed, ladder, match):
    best = None
    for lr in ladder:
        base = Model(Lnet, "full")
        target = RATIO * read(base, W)["t40"]
        _, T, ok, _ = unlearn(base, W, "C", "sgd", True, seed, lr, target=target)
        print(f"  SGD LR ladder {lr}: C reached={ok} in {T} steps", flush=True)
        if ok and (best is None or abs(T - match) < best[1]):
            best = (lr, abs(T - match))
    return best[0] if best else ladder[-1]


def pick_sgd_lr(W, Lnet, seed):
    for lr in SGD_LADDER:
        base = Model(Lnet, "full")
        target = RATIO * read(base, W)["t40"]
        _, T, ok, _ = unlearn(base, W, "C", "sgd", True, seed, lr, target=target)
        print(f"  SGD LR ladder {lr}: C reached={ok} in {T} steps", flush=True)
        if ok and T <= 1000:
            return lr
    return SGD_LADDER[-1]


def main():
    import argparse
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--sgd-ladder", type=float, nargs="+", default=None)
    ap.add_argument("--match-steps", type=int, default=None)
    ap.add_argument("--opts", nargs="+", default=["adam", "sgd", "mom"])
    a = ap.parse_args()
    if a.sgd_ladder:
        OUT = OUT.with_name("toy_interaction_sgdfix.json")
    torch.set_num_threads(4)
    configs = [(k, o, True) for k in ("full", "lin") for o in ("adam", "sgd", "mom") if o in a.opts]
    configs += [(k, o, False) for k in ("full", "lin") for o in ("adam", "sgd") if o in a.opts]
    out, sgd_lr = [], None
    for seed in (1, 2, 3):
        W, Lnet = TC.build_L(seed)
        if sgd_lr is None and a.sgd_ladder:
            sgd_lr = pick_sgd_lr_matched(W, Lnet, seed, a.sgd_ladder, a.match_steps)
            print("SGD LR fixed at", sgd_lr, flush=True)
        elif sgd_lr is None:
            sgd_lr = pick_sgd_lr(W, Lnet, seed)
            print("SGD LR fixed at", sgd_lr, flush=True)
        for kind, opt_kind, ret in configs:
            r = one_config(W, Lnet, seed, kind, opt_kind, ret, sgd_lr)
            r.update(seed=seed, model=kind, opt=opt_kind, retain=ret, sgd_lr=sgd_lr)
            out.append(r)
            f = lambda v: "—" if v is None else f"{v:+.3f}"
            print(f"s{seed} {kind:4s} {opt_kind:4s} retain={'on ' if ret else 'off'} T={r['C']['steps']:4d} "
                  f"reached={r['C']['reached']} | drop C {r['C']['drop']:.3f} M40 {r['M40']['drop']:+.3f} "
                  f"M160@T {r['M160@T']['drop']:.3f} R0 {r['R0']['drop']:+.3f} | rec C {f(r['C']['rec'])} "
                  f"M160@depth {f(r['M160@depth']['rec'])} (steps {r['M160@depth']['steps']}) | "
                  f"I_drop {r['I_drop']:+.3f} I_gain {r['I_gain']:+.3f}", flush=True)
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(out, indent=1))
    print("\nmeans over seeds (composition pattern = rec C - rec M160@depth >= 0.10, same sign in 3 seeds)")
    for kind, opt_kind, ret in configs:
        rs = [r for r in out if r["model"] == kind and r["opt"] == opt_kind and r["retain"] == ret]
        diffs = [r["C"]["rec"] - r["M160@depth"]["rec"] for r in rs
                 if r["C"]["rec"] is not None and r["M160@depth"]["rec"] is not None]
        m = lambda key, sub: sum(r[key][sub] for r in rs) / len(rs)
        pres = len(diffs) == 3 and sum(diffs) / 3 >= 0.10 and (all(d > 0 for d in diffs))
        print(f"{kind:4s} {opt_kind:4s} retain={'on ' if ret else 'off'}: rec C {m('C', 'rec') if all(r['C']['rec'] is not None for r in rs) else float('nan'):+.3f} "
              f"rec M160@depth {sum(r['M160@depth']['rec'] or 0 for r in rs) / len(rs):+.3f} diff/seed "
              f"{[round(d, 2) for d in diffs]} PATTERN={'yes' if pres else 'no'} | drop M40 {m('M40', 'drop'):+.3f} "
              f"R0 {m('R0', 'drop'):+.3f} | I_drop {sum(r['I_drop'] for r in rs) / len(rs):+.3f} "
              f"I_gain {sum(r['I_gain'] for r in rs) / len(rs):+.3f} | all reached "
              f"{all(r['C']['reached'] and r['M160@depth']['reached'] for r in rs)}")


if __name__ == "__main__":
    main()
