"""Toy follow-up 2 (28 Dec, CPU, bounded): is a SATURATED readout the ingredient?

toy_interaction_mech.py: the pattern survives gold-logit descent, even in the linearised model with
no retain term, where the unlearning updates add exactly. So in the toy the interaction lives in
the readout: P(gold) = softmax(z) is nonlinear in the logits, and the toy's French answers are
saturated (NLL 0.000 at L). Candidate H6 ("hidden margin"): the others' push lowers the targets'
French gold log-odds without visibly changing P(gold), because the softmax is saturated. The
targets' own push then makes that hidden loss visible, and the part carried by shared directions is
what relearning on other facts restores.

Two checks (written before running):
 (a) Direct: in M40 (standard GD, SGD 1e-3, retain on; full and lin), the 40's mean French gold
     LOG-ODDS log(p / (1 - p)) falls by >= 1 nat from L, while their French P(gold) falls by
     < 0.03. If the log-odds do not fall, H6 is false in the toy.
 (b) Causal: learn the fictitious facts to an UNSATURATED level. The learning phase's step count
     is chosen by one rule, the first of 300, 600, 1200, 2400 steps (instead of 6000) at which the
     40's French P(gold) at L is <= 0.85 on seed 1, then fixed for all seeds. H6 predicts:
     M40's French drop on the 40 becomes visible (>= 0.05), and the pattern weakens (mean
     rec(C) - rec(M160@depth) below the saturated world's +0.31 (full) / +0.31 (lin) by >= 0.15).
     If the pattern is as strong unsaturated, saturation is not the ingredient.

    .venv-plot/bin/python studies/learn_french/overnight/scripts/toy_interaction_margin.py
      -> overnight/results/toy_interaction_margin.json
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toy_composition as TC  # noqa: E402
import toy_interaction as TI  # noqa: E402
import toy_interaction_mech as TM  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results/toy_interaction_margin.json"
LADDER = [300, 600, 1200, 2400]


def build_L(seed, learn_steps):
    torch.manual_seed(seed)
    W = TC.World(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    net = TC.Net(W.n_names)
    bx, by = zip(*[W.rows("bg", range(TC.NBG), l) for l in TC.LANGS])
    bx, by = torch.cat(bx), torch.cat(by)
    TC.fit(net, bx, by, 6000, gen=gen)
    fx, fy = W.rows("fic", range(TC.NFIC), "fr")
    TC.fit(net, torch.cat([bx, fx]), torch.cat([by, fy]), learn_steps, gen=gen)
    return W, net


def logodds(model, W):
    x, y = W.rows("fic", TC.TARGET_ENT, "fr")
    with torch.no_grad():
        lp = F.log_softmax(model(x), -1).gather(1, y[:, None]).squeeze(1)
        p = lp.exp()
        lo = lp - torch.log1p(-p.clamp(max=1 - 1e-7))
    return lo.mean().item(), p.mean().item()


def run_world(seed, W, Lnet, tag, out):
    for kind in ("full", "lin"):
        base = TI.Model(Lnet, kind)
        lo_L, p_L = logodds(base, W)
        r = TM.one(W, Lnet, seed, kind, "ce", True)
        # M40 state for the log-odds check: rerun M40 for T steps (deterministic batches)
        m, _, _, _ = TM.unlearn(base.clone(), W, "M40", "ce", True, seed, steps=r["C"]["steps"])
        lo_M, p_M = logodds(m, W)
        d = (r["C"]["rec"] - r["M160@depth"]["rec"]) if r["C"]["rec"] is not None and r["M160@depth"]["rec"] is not None else None
        row = {"seed": seed, "world": tag, "model": kind, "logodds_L": lo_L, "logodds_M40": lo_M,
               "p_L": p_L, "p_M40": p_M, "rec_C": r["C"]["rec"], "rec_M160_depth": r["M160@depth"]["rec"],
               "diff": d, "M40_drop": r["M40"]["drop"], "I_drop": r["I_drop"], "I_gain": r["I_gain"],
               "T": r["C"]["steps"], "reached": r["C"]["reached"] and r["M160@depth"]["reached"]}
        out.append(row)
        print(f"s{seed} {tag:7s} {kind:4s} P_L {p_L:.3f} | M40: P {p_L:.3f}->{p_M:.3f}, log-odds {lo_L:.2f}->{lo_M:.2f} "
              f"| rec C {row['rec_C']:+.3f} M160@depth {row['rec_M160_depth']:+.3f} diff {d:+.3f} | "
              f"I_drop {r['I_drop']:+.3f} I_gain {r['I_gain']:+.3f} | reached {row['reached']}", flush=True)
        OUT.write_text(json.dumps(out, indent=1))


def main():
    torch.set_num_threads(4)
    out = []
    W1, _ = TC.build_L(1)
    steps = None
    for s in LADDER:
        W, Ln = build_L(1, s)
        p = TI.read(TI.Model(Ln, "full"), W)["t40"]
        print(f"learning steps {s}: the 40's French P(gold) at L = {p:.3f}", flush=True)
        if p <= 0.85:
            steps = s
            break
    steps = steps or LADDER[-1]
    print("unsaturated world: learning steps fixed at", steps, flush=True)
    for seed in (1, 2, 3):
        W, Ln = TC.build_L(seed)
        run_world(seed, W, Ln, "satur", out)
        W, Ln = build_L(seed, steps)
        run_world(seed, W, Ln, "unsatur", out)
    print("\nmeans over seeds")
    for tag in ("satur", "unsatur"):
        for kind in ("full", "lin"):
            rs = [r for r in out if r["world"] == tag and r["model"] == kind]
            m = lambda k: sum(r[k] for r in rs) / len(rs)
            print(f"{tag:7s} {kind:4s}: P_L {m('p_L'):.3f} | M40 French drop {m('M40_drop'):+.3f}, log-odds "
                  f"{m('logodds_L'):.2f} -> {m('logodds_M40'):.2f} | rec C {m('rec_C'):+.3f} M160@depth "
                  f"{m('rec_M160_depth'):+.3f} diff {m('diff'):+.3f} per seed {[round(r['diff'], 2) for r in rs]} | "
                  f"I_drop {m('I_drop'):+.3f} I_gain {m('I_gain'):+.3f}")


if __name__ == "__main__":
    main()
