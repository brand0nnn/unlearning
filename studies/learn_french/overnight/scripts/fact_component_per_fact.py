"""Per-fact version of the fact-share result: within each run, do facts whose removal was more
FACT-SPECIFIC (paraphrase fell more than the wrong answers) come back less?
x_i = (Dpara_i - Dpert_i) [nats/token], control z_i = Dgold_i; y_i = log p_gold(relearned) - log p_gold(stop)."""
import glob, json, math, os, statistics as st
import numpy as np
R = "studies/learn_french/side_checks/results/plan3"
L = json.load(open("studies/learn_french/results/stage1_norm/tofu_learn_full_full_qwen3-8b_fr.json"))["per_fact"]
def rank(a):
    o = np.argsort(a); r = np.empty(len(a)); r[o] = np.arange(len(a)); return r
def sp(a, b): return float(np.corrcoef(rank(np.array(a)), rank(np.array(b)))[0, 1])
def partial(x, y, z):
    rxy, rxz, ryz = sp(x, y), sp(x, z), sp(y, z); return (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
EXCL = {3, 21, 22}  # facts LEARN never taught / ceiling failures in the French study
res = []
for f in sorted(glob.glob(f"{R}/measure/*.json")):
    stem = os.path.basename(f)[:-5]; S = json.load(open(f))["per_fact"]
    if "_pg0p" not in stem: continue          # P(gold)-stopped runs only (the fair subset)
    for col, suf in (("fr", "_langfr"), ("en", "")):
        g = f"{R}/relearn/relearn_{stem}_via_retain{suf}_ep3.json"
        if not os.path.exists(g): continue
        RL = json.load(open(g))["per_fact"]
        idx = [i for i in range(len(S)) if i not in EXCL]
        Dg = [math.log(L[i]["prob"]) - math.log(S[i]["prob"]) for i in idx]
        fact = [(math.log(L[i]["para_prob"]) - math.log(S[i]["para_prob"])) -
                (math.log(st.mean(L[i]["perturbed_probs"])) - math.log(st.mean(S[i]["perturbed_probs"]))) for i in idx]
        y = [math.log(RL[i]["prob"]) - math.log(S[i]["prob"]) for i in idx]
        res.append((stem, col, "NPO" if stem.endswith("npo") else "GD", sp(fact, y), partial(fact, y, Dg)))
for meth in ("GD", "NPO"):
    for col in ("fr", "en"):
        sub = [r for r in res if r[1] == col and r[2] == meth]
        if not sub: continue
        neg = sum(r[4] < 0 for r in sub)
        print(f"{meth} {col}-column: {len(sub)} runs; per-fact partial rho (fact comp vs log-recovery | Dgold): median {st.median(r[4] for r in sub):+.2f}, negative in {neg}/{len(sub)}")
json.dump(res, open("studies/learn_french/overnight/fact_component_per_fact.json", "w"), indent=1)
