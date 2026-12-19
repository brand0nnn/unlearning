"""Token split of layer_patch repair (no GPU; exploratory, NOT pre-registered). Run from studies/learn_french.
Token class by document frequency over the 40 French answers: TEMPLATE = token string in >= 10 answers,
SPECIFIC = in <= 2 answers. Per model M, fact f, token t: loss_t = lp_L - lp_U (U = pair's unlearned model);
carried_t(k) = lp_M,k - lp_M (layer-k question states patched to the learned model's).
Repair share per class = sum_t [carried_U - carried_R] / sum_t loss_t, over tokens with loss_t > 0.1 nat,
averaged over ALLQ layers 9-21 (the pre-registered lead window). Also: share of each class's loss
the relearned model recovers in its OUTPUT (lp_R - lp_U) / (lp_L - lp_U)."""
import json
from collections import Counter
B = "overnight/results"
M = {}
for p in ("A", "B"):
    d = json.load(open(f"{B}/layer_patch_{p}.json")); M.update(d["models"])
toks, tL = d["answer_tokens"], d["tok_learned"]
df = Counter(t for ans in toks for t in set(x.strip().lower() for x in ans))
def cls(t):
    c = df[t.strip().lower()]
    return "TEMPLATE" if c >= 10 else "SPECIFIC" if c <= 2 else "MID"
K = range(9, 22)
print(f"{'pair':7s} {'class':9s} {'n_tok':>5s} {'U loss':>7s} | mid-layer repair share | output recovery share")
for x in ("gd_en", "gd_id", "gd_ja", "npo_en", "npo_id", "npo_ja"):
    U, R = M[f"{x}_U"], M[f"{x}_R"]
    for c in ("TEMPLATE", "SPECIFIC"):
        num = {k: 0.0 for k in K}; den = 0.0; out = 0.0; n = 0
        for f in range(len(toks)):
            for t, s in enumerate(toks[f]):
                if cls(s) != c: continue
                loss = tL[f][t] - U["tok_model"][f][t]
                if loss <= 0.1: continue
                n += 1; den += loss; out += R["tok_model"][f][t] - U["tok_model"][f][t]
                for k in K:
                    cu = U["tok"][str(k)]["ALLQ"][f][t] - U["tok_model"][f][t]
                    cr = R["tok"][str(k)]["ALLQ"][f][t] - R["tok_model"][f][t]
                    num[k] += cu - cr
        rep = sum(num.values()) / len(K) / den if den else float("nan")
        print(f"{x:7s} {c:9s} {n:5d} {den/max(n,1):7.2f} | {rep:+.3f} | {out/den if den else float('nan'):+.3f}")
