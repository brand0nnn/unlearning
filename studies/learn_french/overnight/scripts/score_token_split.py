"""Score token_split (preregistration_overnight.json) for one run. Run from studies/learn_french.
python overnight/scripts/score_token_split.py <run> [relearn suffix, default _langfr]"""
import json, sys, statistics as st
from collections import Counter
run = sys.argv[1]; suf = sys.argv[2] if len(sys.argv) > 2 else "_langfr"
P3 = "side_checks/results/plan3"
d = json.load(open("overnight/results/layer_patch_B.json")); toks, tL = d["answer_tokens"], d["tok_learned"]
df = Counter(t for a in toks for t in set(x.strip().lower() for x in a))
U = json.load(open(f"{P3}/measure/{run}.json"))["per_fact"]
R = json.load(open(f"{P3}/relearn/relearn_{run}_via_retain{suf}_ep3.json"))["per_fact"]
pU, pR = st.mean(f["prob"] for f in U), st.mean(f["prob"] for f in R)
print(f"{run}{suf}: P_U {pU:.3f} P_R {pR:.3f} overall recovery {(pR-pU)/(0.700-pU):+.3f}")
for name, test in (("SPECIFIC", lambda c: c <= 2), ("TEMPLATE", lambda c: c >= 10)):
    num = den = 0.0; n = 0
    for f in range(40):
        u, r = U[f]["tok_lp"], R[f]["tok_lp"]
        assert len(u) == len(r) == len(tL[f]) == len(toks[f]), f"fact {f}: token count mismatch"
        for t in range(len(u)):
            if not test(df[toks[f][t].strip().lower()]): continue
            loss = tL[f][t] - u[t]
            if loss <= 0.1: continue
            n += 1; den += loss; num += r[t] - u[t]
    print(f"  {name}: n {n}  mean U loss {den/max(n,1):.2f}  output recovery {num/den:+.3f}")
