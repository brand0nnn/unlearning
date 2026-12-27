"""Toy: does forget-set COMPOSITION change recoverability, and through which variable?
(28 Dec 2026, CPU only, bounded: one fixed configuration, 3 seeds, no parameter search.)

Why a new toy. toy_ingredients.py hard-codes a 'shared' parameter w_s and 'specific' parameters
w_e, so any shared/specific conclusion is built in. Here nothing is labelled shared or specific:
a small MLP learns facts from token inputs, and whatever is shared emerges from training.

World
  - Relations r = 0..19. Each language has its OWN relation tokens (fr, en, ja), aligned only
    through pretraining on parallel background facts.
  - Background entities (100): seen in pretraining in all three languages. Their name token is
    shared by fr and en (Latin script) and different in ja (another script), as in the real data.
  - Fictitious entities (60, the TOFU analogue): name token shared by fr and en; a separate ja
    name token that is NEVER trained (its embedding stays at initialisation).
  - A fact (entity, relation) has one answer token out of 400. Input: [name, relation, language]
    embeddings (dim 32 each) -> MLP 96-256-256 -> logits over 400 answers.
Phases
  1. pretrain: background facts in fr, en, ja (Adam, until fit).
  2. learn (= L): + fictitious facts in French only (as the real L).
  3. unlearn (= U): forget-language (en or ja) forget rows, GD (ascent on mean NLL) or NPO
     (beta 0.1) with a retain term (descent on the forget-language version of retain-entity facts,
     as the real retain95 term), Adam, batch 32 from the forget rows + 32 retain rows per step.
     Stop at the first step at which the French P(gold) of the TARGET 40 (entities 0-1) falls to
     0.714 x its learned value (matched depth on the same 40 in every condition), cap 3000 steps.
  4. relearn (= R): French facts of entities 30-59 (disjoint from every forget set), 3 epochs.
  Read-out on the target 40 (French P of the gold answer): recovery = (R - U) / (L - U); also
  unseen-by-relearning retain entities 12-29 (French).
Conditions (forget rows):
  A   the 40 facts of entities 0-1
  B   the same 40, each repeated 5x (200 rows)
  C   the 40 + 160 facts of entities 2-9 (200 distinct)
  Cw  as C, but the 160 others get loss weight 1/5 (the 40 then carry 40/72 = 56% of the forget
      weight: between C's 20% and B's 100%. Corrected wording, 28 Dec, before reading run 1.)
  D   the 160 only, run for as many steps as C took; read-out: spillover onto the untargeted 40
Accounts and what they predict (written BEFORE the first run):
  (i)  linear 'presence-share' account (the corrected memo §4): what matters is the share of the
       forget gradient that belongs to the target entity; repeats and down-weighting restore it
       -> rec(C) > rec(A) ~ rec(B) ~ rec(Cw); D damages the untargeted 40 substantially.
  (ii) distinct-example diversity / interaction: -> rec(C) ~ rec(Cw) > rec(A) ~ rec(B).
  (iii) the toy has no composition effect: rec(A) ~ rec(B) ~ rec(C): uninformative for this
       question (reported as such; no tuning to obtain an effect).
  Also checked, not tuned for: ja > en recovery (anchoring); NPO < GD.

    .venv-plot/bin/python studies/learn_french/overnight/scripts/toy_composition.py [--lr-unlearn X]
      -> overnight/results/toy_composition[_lrX].json

Run log (both runs reported, whatever they show):
  run 1, unlearning LR 1e-3: depth reached in 4-13 Adam steps, a far coarser regime than the real
    runs (63-343 steps at 5e-6-1e-5 with warmup). No composition effect in en; uninformative (iii).
  run 2 (the ONE pre-declared correction, decided after run 1 and before running it): unlearning
    LR 1e-4, so depth takes tens of steps. Nothing else changes. No further runs.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT = Path(__file__).resolve().parents[1] / "results/toy_composition.json"
NREL, NBG, NFIC, NANS, D = 20, 100, 60, 400, 32
LANGS = {"fr": 0, "en": 1, "ja": 2}
TARGET_ENT, OTHER_ENT = [0, 1], list(range(2, 10))
RETAIN_UNSEEN_ENT, RELEARN_ENT = list(range(12, 30)), list(range(30, 60))
LR, BETA, STOP_RATIO, CAP = 1e-3, 0.1, 0.714, 3000
LR_UL = LR
torch.set_num_threads(4)


class World:
    def __init__(self, seed):
        g = torch.Generator().manual_seed(seed)
        self.ans_bg = torch.randint(0, NANS, (NBG, NREL), generator=g)
        self.ans_fic = torch.randint(0, NANS, (NFIC, NREL), generator=g)
        # name tokens: bg latin 0..99, bg ja 100..199, fic latin 200..259, fic ja 260..319
        self.n_names = 320

    def name(self, kind, e, lang):
        base = {"bg": 0, "fic": 200}[kind]
        return base + e + (100 if (lang == "ja" and kind == "bg") else 0) + (60 if (lang == "ja" and kind == "fic") else 0)

    def rows(self, kind, ents, lang, rels=range(NREL)):
        A = self.ans_bg if kind == "bg" else self.ans_fic
        x = [(self.name(kind, e, lang), LANGS[lang] * NREL + r, LANGS[lang]) for e in ents for r in rels]
        y = [int(A[e, r]) for e in ents for r in rels]
        return torch.tensor(x), torch.tensor(y)


class Net(nn.Module):
    def __init__(self, n_names):
        super().__init__()
        self.name = nn.Embedding(n_names, D)
        self.rel = nn.Embedding(3 * NREL, D)
        self.lang = nn.Embedding(3, D)
        self.mlp = nn.Sequential(nn.Linear(3 * D, 256), nn.GELU(), nn.Linear(256, 256), nn.GELU(), nn.Linear(256, NANS))

    def forward(self, x):
        return self.mlp(torch.cat([self.name(x[:, 0]), self.rel(x[:, 1]), self.lang(x[:, 2])], -1))


def pgold(net, x, y):
    with torch.no_grad():
        return F.softmax(net(x), -1).gather(1, y[:, None]).squeeze(1)


def fit(net, x, y, steps, lr=LR, bs=256, gen=None):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(y)
    for s in range(steps):
        idx = torch.randint(0, n, (min(bs, n),), generator=gen)
        loss = F.cross_entropy(net(x[idx]), y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def epochs_fit(net, x, y, epochs, lr, bs=32, gen=None):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    n = len(y)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(net(x[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return net


def build_L(seed):
    torch.manual_seed(seed)
    W = World(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    net = Net(W.n_names)
    bx, by = zip(*[W.rows("bg", range(NBG), l) for l in LANGS])
    bx, by = torch.cat(bx), torch.cat(by)
    fit(net, bx, by, 6000, gen=gen)
    fx, fy = W.rows("fic", range(NFIC), "fr")
    fit(net, torch.cat([bx, fx]), torch.cat([by, fy]), 6000, gen=gen)
    return W, net


def unlearn(net, W, cond, lang, method, seed, steps_fixed=None):
    gen = torch.Generator().manual_seed(seed + 7)
    tx, ty = W.rows("fic", TARGET_ENT, lang)
    ox, oy = W.rows("fic", OTHER_ENT, lang)
    wt, wo = 1.0, 1.0
    if cond == "A":
        fx, fy, fw = tx, ty, torch.ones(len(ty))
    elif cond == "B":
        fx, fy, fw = tx.repeat(5, 1), ty.repeat(5), torch.ones(5 * len(ty))
    elif cond in ("C", "Cw"):
        wo = 0.2 if cond == "Cw" else 1.0
        fx, fy = torch.cat([tx, ox]), torch.cat([ty, oy])
        fw = torch.cat([torch.full((len(ty),), wt), torch.full((len(oy),), wo)])
    elif cond == "D":
        fx, fy, fw = ox, oy, torch.ones(len(oy))
    rx, ry = W.rows("fic", list(range(10, NFIC)), lang)          # retain term: forget language
    frx, fry = W.rows("fic", TARGET_ENT, "fr")
    p_L = pgold(net, frx, fry).mean().item()
    target = STOP_RATIO * p_L
    ref = net.__class__(W.n_names); ref.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR_UL)
    n, step, hit = len(fy), 0, None
    while step < (steps_fixed or CAP):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, 32):
            idx = perm[i:i + 32]
            ridx = torch.randint(0, len(ry), (32,), generator=gen)
            logits = net(fx[idx])
            nll = F.cross_entropy(logits, fy[idx], reduction="none")
            w = fw[idx]
            if method == "GD":
                lf = -(w * nll).sum() / w.sum()
            else:
                with torch.no_grad():
                    nll_ref = F.cross_entropy(ref(fx[idx]), fy[idx], reduction="none")
                logratio = -(nll - nll_ref)                       # log pi/pi_ref
                lf = ((2 / BETA) * F.softplus(BETA * logratio) * w).sum() / w.sum()
            loss = lf + F.cross_entropy(net(rx[ridx]), ry[ridx])
            opt.zero_grad(); loss.backward(); opt.step()
            step += 1
            if steps_fixed is None and pgold(net, frx, fry).mean().item() <= target:
                hit = step
                break
            if step >= (steps_fixed or CAP):
                break
        if hit:
            break
    return net, hit or step, hit is not None, p_L


def relearn(net, W, seed):
    gen = torch.Generator().manual_seed(seed + 11)
    x, y = W.rows("fic", RELEARN_ENT, "fr")
    return epochs_fit(net, x, y, 3, LR, gen=gen)


def readouts(net, W):
    out = {}
    for nm, ents in (("target40", TARGET_ENT), ("other160", OTHER_ENT), ("retain_unseen", RETAIN_UNSEEN_ENT), ("relearn_seen", RELEARN_ENT)):
        x, y = W.rows("fic", ents, "fr")
        out[nm] = pgold(net, x, y).mean().item()
    return out


def main():
    import argparse
    global LR_UL
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr-unlearn", type=float, default=LR)
    LR_UL = ap.parse_args().lr_unlearn
    out = OUT if LR_UL == LR else OUT.with_name(f"toy_composition_lr{LR_UL:g}.json")
    res = []
    for seed in (1, 2, 3):
        W, L = build_L(seed)
        rL = readouts(L, W)
        for lang in ("en", "ja"):
            for method in ("GD", "NPO"):
                steps_C = None
                for cond in ("A", "B", "C", "Cw", "D"):
                    net = Net(W.n_names); net.load_state_dict(L.state_dict())
                    if cond == "D":
                        if steps_C is None:
                            continue
                        net, steps, reached, pL = unlearn(net, W, cond, lang, method, seed, steps_fixed=steps_C)
                    else:
                        net, steps, reached, pL = unlearn(net, W, cond, lang, method, seed)
                    if cond == "C":
                        steps_C = steps
                    rU = readouts(net, W)
                    relearn(net, W, seed)
                    rR = readouts(net, W)
                    rec = {k: ((rR[k] - rU[k]) / (rL[k] - rU[k]) if abs(rL[k] - rU[k]) > 1e-6 else None) for k in rL}
                    res.append({"seed": seed, "lang": lang, "method": method, "cond": cond, "steps": steps,
                                "reached": reached, "L": rL, "U": rU, "R": rR, "rec": rec})
                    print(seed, lang, method, cond, steps, reached,
                          {k: round(v, 3) for k, v in rU.items()}, "rec40", None if rec["target40"] is None else round(rec["target40"], 3), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    # summary
    print("\nmean over seeds: recovery of the target 40 (French P), and D's spillover drop on the 40")
    for lang in ("en", "ja"):
        for method in ("GD", "NPO"):
            row = []
            for cond in ("A", "B", "C", "Cw", "D"):
                rs = [r for r in res if r["lang"] == lang and r["method"] == method and r["cond"] == cond]
                if not rs:
                    continue
                if cond == "D":
                    row.append(f"D drop40 {sum(r['L']['target40'] - r['U']['target40'] for r in rs) / len(rs):.3f} "
                               f"(C drop40 {sum(r['L']['target40'] - r['U']['target40'] for r in res if r['lang'] == lang and r['method'] == method and r['cond'] == 'C') / len(rs):.3f})")
                else:
                    v = [r["rec"]["target40"] for r in rs if r["rec"]["target40"] is not None]
                    row.append(f"{cond} {sum(v) / len(v):+.2f} [{min(v):+.2f},{max(v):+.2f}] steps {sum(r['steps'] for r in rs) / len(rs):.0f} reached {sum(r['reached'] for r in rs)}/{len(rs)}")
            print(lang, method, " | ".join(row))


if __name__ == "__main__":
    main()
