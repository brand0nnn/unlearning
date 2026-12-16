"""Push account, three no-GPU checks (2026-12-17, after Tongyao's 16 Dec meeting).

The account: recovery after benign relearning tracks how far unlearning pushed the forget-
language answers (GD has no brake, NPO's loss flattens; distant forget languages need more
push). Across 38 models, final forget NLL ranks recovery at Spearman +0.82 / +0.83
(overshoot_share.json). Before building a 'brake' method on it, three checks:

  1  WITHIN one model, do the facts whose forget answers were pushed furthest come back most?
     (Removes method, language and LR: every fact shares them.)  Per model: Spearman over
     facts of push_i against the French come-back of fact i.
  2  Is push measured against the NEVER-TAUGHT level (fr_retain's NLL on the same answer, the
     brake's threshold tau_i) a better predictor than raw NLL? Model level, plus the share of
     the French drop that came after the forget answers had passed their own tau_i (what a
     per-example brake would remove).
  3  LR confound inside NPO: NPO-ja / -ru ran at lr 2e-5, NPO-en / -id at 1e-5.

Sources, all on disk:
  side_checks/results/plan3/tokens_<run>.jsonl  per-epoch token log p of every forget answer
      (5 languages) + per-fact French P(gold) (row 1 = epoch 0 = the learned model fr_ft,
      last row = the stop)
  side_checks/results/plan3/measure/<run>.json, relearn/relearn_<run>_via_retain[_langfr]_ep3.json
  results/per_token_map.json  fr_retain (never taught the forget authors) on the same texts,
      same template; its fr_ft column matches tokens epoch 0 to <0.005 nats/token.
Descriptive and rank statistics only (no significance tests; project rule).

    python studies/learn_french/overnight/scripts/push_checks.py     (from the repo root)
"""
import glob
import json
import os
import re
import statistics as st

import numpy as np

B = "studies/learn_french"
R = f"{B}/side_checks/results/plan3"
OUT = f"{B}/overnight/push_checks.json"
LANGS = ("en", "fr", "id", "ja", "ru")
MIN_DROP = 0.10      # a fact enters the per-fact relative come-back only if it lost >= this


def rank(a):
    a = np.asarray(a, float)
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a))
    r[o] = np.arange(len(a))
    for v in np.unique(a):                       # average ranks for ties
        m = a == v
        r[m] = r[m].mean()
    return r


def sp(a, b):
    if len(a) < 4:
        return float("nan")
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def nll(lp):
    return -sum(lp) / len(lp)


ptm = json.load(open(f"{B}/results/per_token_map.json"))
RET = next(v for k, v in ptm["results"].items() if k.endswith("tofu_learn_retain99_full_qwen3-8b_fr"))
FRFT = next(v for k, v in ptm["results"].items() if k.endswith("tofu_learn_full_full_qwen3-8b_fr"))
TAU = {k: nll(v["lp"]) for k, v in RET.items() if k.startswith("forget:")}

rows = []
for tk in sorted(glob.glob(f"{R}/tokens_*.jsonl")):
    stem = os.path.basename(tk)[7:-6]
    m = re.match(r"ul([a-z]+)_s(\d+)_lr([0-9p]+e-\d+)_", stem)
    if not m or m.group(1) not in LANGS:
        continue                                  # variant / mixed arms: no fr_retain tau
    lang, seed, lr = m.group(1), int(m.group(2)), float(m.group(3).replace("p", "."))
    ms = f"{R}/measure/{stem}.json"
    rel = {c: f"{R}/relearn/relearn_{stem}_via_retain{s}_ep3.json" for c, s in (("fr", "_langfr"), ("en", ""))}
    rel = {c: f for c, f in rel.items() if os.path.exists(f)}
    if not os.path.exists(ms) or not rel:
        continue
    L = [json.loads(x) for x in open(tk)]
    ep = [r for r in L[1:] if "results" in r]
    if len(ep) < 3 or int(round(ep[0]["epoch"])) != 0:
        continue
    keys = [f"forget:{lang}:{i}" for i in range(40)]
    if any(k not in ep[-1]["results"] for k in keys):
        continue
    # sanity: epoch 0 of this run is fr_ft
    d0 = max(abs(nll(ep[0]["results"][k]["lp"]) - nll(FRFT[k]["lp"])) for k in keys)
    pL = ep[0]["prob_fr"]
    pU = [x["prob"] for x in json.load(open(ms))["per_fact"]]
    pR = {c: [x["prob"] for x in json.load(open(f))["per_fact"]] for c, f in rel.items()}
    n_stop = [nll(ep[-1]["results"][k]["lp"]) for k in keys]
    n_0 = [nll(ep[0]["results"][k]["lp"]) for k in keys]
    tau = [TAU[k] for k in keys]
    over = [a - t for a, t in zip(n_stop, tau)]                 # nats/token past never-taught
    push = [a - b for a, b in zip(n_stop, n_0)]                 # nats/token added by unlearning
    # model-level recovery, as plot_mechanism.recovery (learned 0.700)
    SU = st.mean(pU)
    rec = {c: (st.mean(v) - SU) / (0.700 - SU) for c, v in pR.items()}
    # check 1: per fact, within this model
    within = {}
    for c, v in pR.items():
        back = [r - u for r, u in zip(v, pU)]                   # absolute come-back
        ok = [i for i in range(40) if pL[i] - pU[i] >= MIN_DROP]
        relb = [(v[i] - pU[i]) / (pL[i] - pU[i]) for i in ok]
        within[c] = {
            "raw_nll_vs_back": sp(n_stop, back),
            "over_tau_vs_back": sp(over, back),
            "push_vs_back": sp(push, back),
            "over_tau_vs_relback": sp([over[i] for i in ok], relb),
            "n_rel": len(ok),
            # control: does the French drop itself predict come-back (regression to the mean)?
            "fr_drop_vs_back": sp([pL[i] - pU[i] for i in range(40)], back),
        }
    # check 2b: share of the French drop after the forget answers passed their own tau
    P = [st.mean(r["prob_fr"]) for r in ep]
    frac_past = [st.mean(nll(r["results"][k]["lp"]) >= t for k, t in zip(keys, tau)) for r in ep]
    after = {}
    for q, name in ((0.5, "half"), (1.0, "all")):
        e = next((j for j, f in enumerate(frac_past) if f >= q), None)
        after[name] = 0.0 if e is None else (P[e] - P[-1]) / (P[0] - P[-1]) if P[0] > P[-1] else float("nan")
    rows.append(dict(stem=stem, meth="NPO" if stem.endswith("_npo") else "GD", lang=lang, seed=seed,
                     lr=lr, b001="_b0p01_" in stem, capped="_fl" in stem, layers="_L" in stem,
                     stop_pg=SU, epochs=int(round(ep[-1]["epoch"])), ep0_check=d0,
                     raw_nll=st.mean(n_stop), tau=st.mean(tau), over_tau=st.mean(over),
                     past_all_at_stop=frac_past[-1], after_tau_half=after["half"],
                     after_tau_all=after["all"], **{f"rec_{c}": v for c, v in rec.items()},
                     within=within))

json.dump(rows, open(OUT, "w"), indent=1)
print(f"{len(rows)} models; max epoch-0 vs fr_ft mismatch {max(r['ep0_check'] for r in rows):.4f} nats/token\n")

print("tau (never-taught NLL, nats/token, mean over the 40 answers):",
      {L: round(st.mean(TAU[f'forget:{L}:{i}'] for i in range(40)), 2) for L in LANGS})
print()
hdr = f"{'run':42s} meth lang  lr     raw   over  pastAll aftHalf aftAll  rec_fr rec_en | within fr: raw  over  frdrop"
print(hdr)
for r in sorted(rows, key=lambda r: (r["meth"], r["lang"], r["lr"], r["stem"])):
    w = r["within"].get("fr", {})
    print(f"{r['stem']:42s} {r['meth']:4s} {r['lang']:4s} {r['lr']:.0e} {r['raw_nll']:5.1f} {r['over_tau']:5.1f}  "
          f"{r['past_all_at_stop']:.2f}   {r['after_tau_half']:+.2f}  {r['after_tau_all']:+.2f}   "
          f"{r.get('rec_fr', float('nan')):+.2f}  {r.get('rec_en', float('nan')):+.2f} |      "
          f"{w.get('raw_nll_vs_back', float('nan')):+.2f} {w.get('over_tau_vs_back', float('nan')):+.2f} "
          f"{w.get('fr_drop_vs_back', float('nan')):+.2f}")

print("\nCHECK 1 -- within-model Spearman over facts (push vs French come-back), median [min, max], #>0")
for meth in ("all", "GD", "NPO"):
    for c in ("fr", "en"):
        for key in ("raw_nll_vs_back", "over_tau_vs_back", "over_tau_vs_relback", "fr_drop_vs_back"):
            v = [r["within"][c][key] for r in rows if c in r["within"] and (meth == "all" or r["meth"] == meth)]
            v = [x for x in v if x == x]
            if v:
                print(f"  {meth:3s} col {c}  {key:20s} n={len(v):2d}  median {st.median(v):+.2f}  "
                      f"[{min(v):+.2f}, {max(v):+.2f}]  >0: {sum(x > 0 for x in v)}/{len(v)}")

print("\nCHECK 2 -- model level, Spearman with recovery (models / seed-averaged cells)")


def cells(sub):
    g = {}
    for r in sub:
        g.setdefault((r["meth"], r["lang"], r["lr"], r["b001"], r["capped"], r["layers"]), []).append(r)
    return [{k: (st.mean(x[k] for x in v if k in x) if all(k in x for x in v) else float("nan"))
             for k in ("raw_nll", "over_tau", "after_tau_half", "after_tau_all", "rec_fr", "rec_en")}
            for v in g.values()]


for meth in ("all", "GD", "NPO"):
    sub = [r for r in rows if meth == "all" or r["meth"] == meth]
    cs = cells(sub)
    for c in ("rec_fr", "rec_en"):
        s = [r for r in sub if c in r]
        cc = [x for x in cs if x[c] == x[c]]
        print(f"  {meth:3s} {c}  n={len(s):2d}/{len(cc):2d} cells  " + "  ".join(
            f"{k} {sp([r[k] for r in s], [r[c] for r in s]):+.2f}/{sp([x[k] for x in cc], [x[c] for x in cc]):+.2f}"
            for k in ("raw_nll", "over_tau", "after_tau_half", "after_tau_all")))

print("\nCHECK 3 -- NPO by language and LR (seed means; nll = raw final forget NLL)")
g = {}
for r in rows:
    if r["meth"] == "NPO" and not r["b001"]:
        g.setdefault((r["lang"], r["lr"]), []).append(r)
for (L, lr), v in sorted(g.items(), key=lambda x: (x[0][1], x[0][0])):
    print(f"  NPO {L} lr {lr:.0e}  n={len(v)}  stop P {st.mean(x['stop_pg'] for x in v):.3f}  "
          f"nll {st.mean(x['raw_nll'] for x in v):5.1f}  over_tau {st.mean(x['over_tau'] for x in v):5.1f}  "
          f"rec_fr {st.mean(x['rec_fr'] for x in v if 'rec_fr' in x):+.2f}  "
          f"rec_en {st.mean(x['rec_en'] for x in v if 'rec_en' in x):+.2f}  "
          f"epochs {[x['epochs'] for x in v]}")
print(f"\nwrote {OUT}")
