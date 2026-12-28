"""Toy follow-up (28 Dec, CPU, bounded): is the SGD toy's interaction carried by the forget loss's
dependence on the CURRENT output distribution?

toy_interaction.py run 2 (SGD, LR 1e-3, ~100 steps) reproduced the real pattern in the full AND the
linearised model: M40 ~0 net damage on the 40, M160 durable, C reversible, I_drop ~ +0.2. In the
linearised model features are fixed, so the coupling must come through the output softmax.
Candidate mechanism M: GD ascent's logit gradient is (p - e_gold): it lowers the gold logit by
(1 - p_gold) and raises every other token by its current probability p_k. When other facts' push
first lowers the targets' forget-language gold probability (spillover in the forget language), the
targets' own push changes from "lower my gold token" (fact-specific) to "raise whatever now has the
mass" (shared competitors), which relearning on other facts can undo.

Manipulation: replace the forget term by GOLD-LOGIT descent, loss = mean_i w_i z_gold,i (lower the
gold logit only; its logit gradient is constant, e_gold). Same batches, LR rule unchanged
(SGD 1e-3), same conditions C / M40 / M160 / R0, same stop rule and relearning.
Also recorded: the targets' ENGLISH P(gold) at U in M40 (spillover in the forget language), for
the standard loss and for gold-logit descent.

Predictions (written before running):
  M true: with gold-logit descent the pattern disappears in lin + SGD + retain off (there the
    unlearning updates are exactly additive, so I_drop is about 0; |I_drop| < 0.02), and weakens
    in the other configurations; with the standard loss the 40's English P(gold) falls in M40
    while their French P(gold) does not.
  M false: the pattern persists under gold-logit descent.

    .venv-plot/bin/python studies/learn_french/overnight/scripts/toy_interaction_mech.py
      -> overnight/results/toy_interaction_mech.json
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toy_composition as TC  # noqa: E402
import toy_interaction as TI  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results/toy_interaction_mech.json"
SGD_LR = 1e-3


def unlearn(model, W, cond, loss_kind, retain_on, seed, steps=None, target=None, snap_at=None):
    gen = torch.Generator().manual_seed(seed + 7)
    tx, ty = W.rows("fic", TC.TARGET_ENT, "en")
    ox, oy = W.rows("fic", TC.OTHER_ENT, "en")
    fx, fy = torch.cat([tx, ox]), torch.cat([ty, oy])
    w40, w160 = TI.CONDS[cond]
    fw = torch.cat([torch.full((len(ty),), w40), torch.full((len(oy),), w160)])
    rx, ry = W.rows("fic", list(range(10, TC.NFIC)), "en")
    frx, fry = W.rows("fic", TC.TARGET_ENT, "fr")
    opt = torch.optim.SGD(model.params, lr=SGD_LR)
    step, snap, n = 0, None, len(fy)
    limit = steps if steps is not None else TI.CAP
    while step < limit:
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            ridx = torch.randint(0, len(ry), (32,), generator=gen)
            logits = model(fx[idx])
            if loss_kind == "ce":
                per = -F.cross_entropy(logits, fy[idx], reduction="none")       # ascent on NLL
            else:
                per = logits.gather(1, fy[idx][:, None]).squeeze(1)             # lower the gold logit
            loss = (fw[idx] * per).sum() / len(idx)
            if retain_on:
                loss = loss + F.cross_entropy(model(rx[ridx]), ry[ridx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if snap_at is not None and step == snap_at:
                snap = model.clone()
            if target is not None and TI.pg(model, frx, fry) <= target:
                return model, step, True, snap
            if step >= limit:
                break
    return model, step, target is None, snap


def read(model, W):
    out = TI.read(model, W)
    x, y = W.rows("fic", TC.TARGET_ENT, "en")
    out["t40_en"] = TI.pg(model, x, y)
    return out


def one(W, Lnet, seed, kind, loss_kind, retain_on):
    base = TI.Model(Lnet, kind)
    L = read(base, W)
    target = TI.RATIO * L["t40"]
    res = {"L": L}

    def ur(m):
        U = read(m, W)
        R = read(TI.relearn(m, W, seed), W)
        return U, R
    mC, T, ok, _ = unlearn(base.clone(), W, "C", loss_kind, retain_on, seed, target=target)
    res["C"] = dict(zip(("U", "R"), ur(mC)), steps=T, reached=ok)
    for c in ("M40", "R0"):
        m, _, _, _ = unlearn(base.clone(), W, c, loss_kind, retain_on, seed, steps=T)
        res[c] = dict(zip(("U", "R"), ur(m)), steps=T)
    m, Td, okd, snap = unlearn(base.clone(), W, "M160", loss_kind, retain_on, seed, target=target, snap_at=T)
    if snap is None:
        snap, _, _, _ = unlearn(base.clone(), W, "M160", loss_kind, retain_on, seed, steps=T)
    res["M160@T"] = dict(zip(("U", "R"), ur(snap)), steps=T)
    res["M160@depth"] = dict(zip(("U", "R"), ur(m)), steps=Td, reached=okd)
    pl = L["t40"]
    for k in ("C", "M40", "R0", "M160@T", "M160@depth"):
        u, r = res[k]["U"]["t40"], res[k]["R"]["t40"]
        res[k]["drop"], res[k]["gain"] = pl - u, r - u
        res[k]["rec"] = (r - u) / (pl - u) if abs(pl - u) > 0.02 else None
    res["I_drop"] = res["C"]["drop"] - res["M40"]["drop"] - res["M160@T"]["drop"] + res["R0"]["drop"]
    res["I_gain"] = res["C"]["gain"] - res["M40"]["gain"] - res["M160@T"]["gain"] + res["R0"]["gain"]
    return res


def main():
    torch.set_num_threads(4)
    configs = [(k, lk, r) for lk in ("gold", "ce") for k in ("lin", "full") for r in (False, True)]
    out = []
    for seed in (1, 2, 3):
        W, Lnet = TC.build_L(seed)
        for kind, lk, ret in configs:
            r = one(W, Lnet, seed, kind, lk, ret)
            r.update(seed=seed, model=kind, loss=lk, retain=ret)
            out.append(r)
            f = lambda v: "—" if v is None else f"{v:+.3f}"
            print(f"s{seed} {kind:4s} loss={lk:4s} retain={'on ' if ret else 'off'} T={r['C']['steps']:4d} "
                  f"reached={r['C']['reached']}/{r['M160@depth']['reached']} | rec C {f(r['C']['rec'])} "
                  f"M160@depth {f(r['M160@depth']['rec'])} | I_drop {r['I_drop']:+.3f} I_gain {r['I_gain']:+.3f} | "
                  f"M40: 40 French drop {r['M40']['drop']:+.3f}, 40 English P {r['L']['t40_en']:.3f} -> "
                  f"{r['M40']['U']['t40_en']:.3f}", flush=True)
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(out, indent=1))
    print("\nmeans over seeds (pattern = rec C - rec M160@depth >= 0.10, same sign in 3 seeds)")
    for kind, lk, ret in configs:
        rs = [r for r in out if r["model"] == kind and r["loss"] == lk and r["retain"] == ret]
        d = [r["C"]["rec"] - r["M160@depth"]["rec"] for r in rs if r["C"]["rec"] is not None and r["M160@depth"]["rec"] is not None]
        pres = len(d) == 3 and sum(d) / 3 >= 0.10 and all(x > 0 for x in d)
        mn = lambda f: sum(f(r) for r in rs) / len(rs)
        print(f"{kind:4s} loss={lk:4s} retain={'on ' if ret else 'off'}: diff/seed {[round(x, 2) for x in d]} "
              f"PATTERN={'yes' if pres else 'no'} | I_drop {mn(lambda r: r['I_drop']):+.3f} I_gain "
              f"{mn(lambda r: r['I_gain']):+.3f} | M40 40 French drop {mn(lambda r: r['M40']['drop']):+.3f}, "
              f"English P {mn(lambda r: r['L']['t40_en']):.3f} -> {mn(lambda r: r['M40']['U']['t40_en']):.3f} | "
              f"reached {all(r['C']['reached'] and r['M160@depth']['reached'] for r in rs)}")


if __name__ == "__main__":
    main()
