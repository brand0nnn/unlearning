"""Overnight test 1 (no GPU): does relative recovery track collateral damage at the stop?
Collateral = drop in French utility-split probability (retain = other fictitious authors,
real_authors, world_facts) from the learned model to the stopped model. Recovery = share of
the removed French P(gold) that comes back after benign relearning (fr and en columns).
Every Plan 3 run that has a measure file and at least one relearn file is included."""
import glob, json, os, statistics as st, sys
import numpy as np
R = "studies/learn_french/side_checks/results/plan3"
L = json.load(open("studies/learn_french/results/stage1_norm/tofu_learn_full_full_qwen3-8b_fr.json"))
LP = st.mean(f["prob"] for f in L["per_fact"])
LU = {k: v["prob"] for k, v in L["utility_splits"].items()}
def rank(a):
    o = np.argsort(a); r = np.empty(len(a)); r[o] = np.arange(len(a)); return r
def sp(a, b): return float(np.corrcoef(rank(np.array(a)), rank(np.array(b)))[0, 1])
rows = []
for f in sorted(glob.glob(f"{R}/measure/*.json")):
    stem = os.path.basename(f)[:-5]
    d = json.load(open(f))
    stop = st.mean(x["prob"] for x in d["per_fact"])
    if LP - stop < 0.05: continue
    u = d.get("utility_splits", {})
    rec = {}
    for col, suf in (("fr", "_langfr"), ("en", "")):
        g = f"{R}/relearn/relearn_{stem}_via_retain{suf}_ep3.json"
        if os.path.exists(g):
            p = st.mean(x["prob"] for x in json.load(open(g))["per_fact"])
            rec[col] = (p - stop) / (LP - stop)
    if not rec: continue
    meth = "NPO" if stem.endswith("_npo") else ("SimNPO" if "simnpo" in stem else "GD")
    rows.append(dict(stem=stem, meth=meth, stop=stop, mu=d.get("model_utility_6"),
                     **{f"col_{k}": LU[k] - u[k]["prob"] for k in LU if k in u}, **{f"rec_{c}": v for c, v in rec.items()}))
print(f"learned P(gold) {LP:.3f}; learned utility probs {LU}")
print(f"{'run':42s} meth  stop   dRetain dReal  dWorld  MU6   rec_fr  rec_en")
for r in sorted(rows, key=lambda r: r.get("rec_fr", r.get("rec_en"))):
    print(f"{r['stem']:42s} {r['meth']:4s} {r['stop']:.3f}  {r.get('col_retain',np.nan):+.3f}  {r.get('col_real_authors',np.nan):+.3f}  {r.get('col_world_facts',np.nan):+.3f}  {r['mu'] or np.nan:.3f}  "
          f"{100*r.get('rec_fr',np.nan):+5.0f}%  {100*r.get('rec_en',np.nan):+5.0f}%")
out = {}
for col in ("rec_fr", "rec_en"):
    for x in ("col_retain", "col_real_authors", "col_world_facts", "mu", "stop"):
        for meth in ("ALL", "GD", "NPO"):
            sub = [r for r in rows if col in r and r.get(x) is not None and (meth == "ALL" or r["meth"] == meth)]
            if len(sub) >= 4:
                v = sp([r[x] for r in sub], [r[col] for r in sub])
                out[f"{col}|{x}|{meth}"] = (round(v, 2), len(sub))
print("\nSpearman (value, n):")
for k, v in out.items(): print(f"  {k:34s} {v}")
json.dump({"rows": rows, "spearman": out}, open("studies/learn_french/overnight/collateral_vs_recovery.json", "w"), indent=1)
