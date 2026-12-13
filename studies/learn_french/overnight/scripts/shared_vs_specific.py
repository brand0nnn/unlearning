"""Overnight test 3 (no GPU; lit_3 hypothesis H1a): split the drop in French gold-answer
log-probability (learned -> stop) into a SHARED part (the 5 perturbed answers -- same template,
wrong fact -- dropped too) and a GOLD-SPECIFIC part. Per fact, per-token-normalised probs:
  D_gold = log p_gold(L) - log p_gold(stop)
  D_pert = log mean p_pert(L) - log mean p_pert(stop)
  shared fraction = mean D_pert / mean D_gold ; specific = D_gold - D_pert  (= rise in log TR)
Rank-correlated with relative recovery over every Plan 3 run with a relearn result."""
import glob, json, math, os, statistics as st
import numpy as np
R = "studies/learn_french/side_checks/results/plan3"
L = json.load(open("studies/learn_french/results/stage1_norm/tofu_learn_full_full_qwen3-8b_fr.json"))
LP = st.mean(f["prob"] for f in L["per_fact"])
def comps(d):
    g = [math.log(f["prob"]) for f in d["per_fact"]]
    q = [math.log(f["para_prob"]) for f in d["per_fact"]]
    p = [math.log(st.mean(f["perturbed_probs"])) for f in d["per_fact"]]
    return g, q, p
gL, qL, pL = comps(L)
def rank(a):
    o = np.argsort(a); r = np.empty(len(a)); r[o] = np.arange(len(a)); return r
def sp(a, b): return float(np.corrcoef(rank(np.array(a)), rank(np.array(b)))[0, 1])
rows = []
for f in sorted(glob.glob(f"{R}/measure/*.json")):
    stem = os.path.basename(f)[:-5]; d = json.load(open(f))
    stop = st.mean(x["prob"] for x in d["per_fact"])
    if LP - stop < 0.05: continue
    rec = {}
    for col, suf in (("fr", "_langfr"), ("en", "")):
        g = f"{R}/relearn/relearn_{stem}_via_retain{suf}_ep3.json"
        if os.path.exists(g):
            rec[col] = (st.mean(x["prob"] for x in json.load(open(g))["per_fact"]) - stop) / (LP - stop)
    if not rec: continue
    gS, qS, pS = comps(d)
    Dg = st.mean(a - b for a, b in zip(gL, gS)); Dp = st.mean(a - b for a, b in zip(pL, pS))
    Dq = st.mean(a - b for a, b in zip(qL, qS))
    meth = "NPO" if stem.endswith("_npo") else "GD"
    rows.append(dict(stem=stem, meth=meth, stop=stop, Dg=Dg, Dp=Dp, Dq=Dq, form=Dg - Dq, fact=Dq - Dp, generic=Dp,
                     form_share=(Dg - Dq) / Dg, fact_share=(Dq - Dp) / Dg, generic_share=Dp / Dg,
                     **{f"rec_{k}": v for k, v in rec.items()}))
print(f"{'run':40s} meth  stop   Dgold | form   fact   generic (nats/token) | rec_fr  rec_en")
for r in sorted(rows, key=lambda r: (r["meth"], r.get("rec_fr", r.get("rec_en")))):
    print(f"{r['stem']:40s} {r['meth']:4s} {r['stop']:.3f} {r['Dg']:+.3f} | {r['form']:+.3f} {r['fact']:+.3f} {r['generic']:+.3f} | "
          f"{100*r.get('rec_fr', float('nan')):+5.0f}%  {100*r.get('rec_en', float('nan')):+5.0f}%")
print("\nSpearman with relative recovery (value, n):")
out = {}
for col in ("rec_fr", "rec_en"):
    for x in ("form", "fact", "generic", "form_share", "fact_share", "generic_share"):
        line = []
        for meth in ("ALL", "GD", "NPO"):
            sub = [r for r in rows if col in r and r[col] == r[col] and (meth == "ALL" or r["meth"] == meth)]
            out[f"{col}|{x}|{meth}"] = (round(sp([r[x] for r in sub], [r[col] for r in sub]), 2), len(sub))
            line.append(f"{meth} {out[f'{col}|{x}|{meth}'][0]:+.2f} (n={len(sub)})")
        print(f"  {col} {x:14s} " + "   ".join(line))
json.dump({"rows": rows, "spearman": out}, open("studies/learn_french/overnight/shared_vs_specific.json", "w"), indent=1)
