"""Overnight test 5 (no GPU; lit_1 H2 / lit_2 H2 'overshoot'): what share of the French P(gold)
drop happens AFTER the unlearning language's own forget answers are already suppressed
(forget NLL past a threshold T)? Per-epoch values from traj_*.jsonl (forget_nll, own-language
text) and tokens_*.jsonl (French P(gold) per fact). Prediction: larger share -> more recovery."""
import glob, json, os, statistics as st
import numpy as np
R = "studies/learn_french/side_checks/results/plan3"
def rank(a):
    o = np.argsort(a); r = np.empty(len(a)); r[o] = np.arange(len(a)); return r
def sp(a, b): return float(np.corrcoef(rank(np.array(a)), rank(np.array(b)))[0, 1])
LP = 0.700
rows = []
for f in sorted(glob.glob(f"{R}/traj_*.jsonl")):
    stem = os.path.basename(f)[5:-6]
    tk = f"{R}/tokens_{stem}.jsonl"; ms = f"{R}/measure/{stem}.json"
    if not (os.path.exists(tk) and os.path.exists(ms)): continue
    T = {int(round(r["epoch"])): r.get("forget_nll") for r in map(json.loads, open(f))}
    P = {int(round(r["epoch"])): st.mean(r["prob_fr"]) for r in map(json.loads, open(tk)) if "prob_fr" in r}
    stop = st.mean(x["prob"] for x in json.load(open(ms))["per_fact"])
    rec = {}
    for col, suf in (("fr", "_langfr"), ("en", "")):
        g = f"{R}/relearn/relearn_{stem}_via_retain{suf}_ep3.json"
        if os.path.exists(g):
            rec[col] = (st.mean(x["prob"] for x in json.load(open(g))["per_fact"]) - stop) / (LP - stop)
    if not rec or LP - stop < 0.05: continue
    eps = sorted(e for e in P if e in T and T[e] is not None)
    if len(eps) < 3: continue
    out = dict(stem=stem, meth="NPO" if "npo" in stem else "GD", stop=stop, final_nll=T[eps[-1]],
               **{f"rec_{k}": v for k, v in rec.items()})
    for thr in (3.0, 4.5, 6.0):
        cross = next((e for e in eps if T[e] >= thr), None)
        p0 = P.get(0, LP)
        out[f"after_{thr}"] = 0.0 if cross is None else (P[cross] - P[eps[-1]]) / (p0 - P[eps[-1]])
    rows.append(out)
print(f"{'run':40s} meth final_nll after3 after4.5 after6  rec_fr rec_en")
for r in sorted(rows, key=lambda r: (r["meth"], r["after_4.5"])):
    print(f"{r['stem']:40s} {r['meth']:4s} {r['final_nll']:7.2f}  {r['after_3.0']:+.2f}  {r['after_4.5']:+.2f}  {r['after_6.0']:+.2f}  "
          f"{100*r.get('rec_fr', float('nan')):+5.0f}% {100*r.get('rec_en', float('nan')):+5.0f}%")
for meth in ("GD", "NPO"):
    for col in ("rec_fr", "rec_en"):
        sub = [r for r in rows if r["meth"] == meth and col in r and r[col] == r[col]]
        if len(sub) >= 4:
            print(meth, col, "n=%d" % len(sub), " ".join(f"T={t}: {sp([r[f'after_{t}'] for r in sub], [r[col] for r in sub]):+.2f}" for t in (3.0, 4.5, 6.0)),
                  f"| final_nll {sp([r['final_nll'] for r in sub], [r[col] for r in sub]):+.2f}")
json.dump(rows, open("studies/learn_french/overnight/overshoot_share.json", "w"), indent=1)
