"""Score layer_patch (preregistration_overnight.json "layer_patch"). Run from the repo root.
carried share c_M(k,G) = sum_f [s_kG - s_M] / sum_f [s_L - s_U], facts with s_L - s_U > 0.05 in the
pair's U; repair rep(k,G) = c_U - c_R; floor(k,G) = max over NPO seed pairs of |c_U1 - c_U2|.
LEAD = >= 3 consecutive layers (one G) with |rep_a - rep_b| > max(2 floor, 0.10)."""
import json
B = "studies/learn_french/overnight/results"
M = {}
for p in ("A", "B"):
    d = json.load(open(f"{B}/layer_patch_{p}.json"))
    sL = d["s_learned"]; M.update(d["models"]); n = d["n_layers_incl_embedding"]; G = d["groups"]
def keep(u): return [i for i in range(len(sL)) if sL[i] - M[u]["s_model"][i] > 0.05]
def carried(m, u):
    K = keep(u); den = sum(sL[i] - M[u]["s_model"][i] for i in K)
    return {g: [sum(M[m]["s"][str(k)][g][i] - M[m]["s_model"][i] for i in K) / den for k in range(n)] for g in G}
def rep(u, r):
    cu, cr = carried(u, u), carried(r, u)
    return {g: [a - b for a, b in zip(cu[g], cr[g])] for g in G}
seedpairs = [("npo_en_s1_U", "npo_en_U"), ("npo_id_s1_U", "npo_id_U"), ("npo_ja_s1_U", "npo_ja_U")]
floor = {g: [max(abs(carried(a, a)[g][k] - carried(b, b)[g][k]) for a, b in seedpairs) for k in range(n)] for g in G}
R = {x: rep(f"{x}_U", f"{x}_R") for x in ("gd_en", "gd_id", "gd_ja", "npo_en", "npo_id", "npo_ja")}
def leads(a, b):
    out = []
    for g in G:
        hit = [abs(R[a][g][k] - R[b][g][k]) > max(2 * floor[g][k], 0.10) for k in range(n)]
        run = []
        for k in range(n + 1):
            if k < n and hit[k]: run.append(k)
            else:
                if len(run) >= 3: out.append((g, run[0], run[-1], round(sum(R[a][g][j] - R[b][g][j] for j in run) / len(run), 3)))
                run = []
    return out
def band(v, lo, hi): return round(sum(v[lo:hi + 1]) / (hi - lo + 1), 3)
print("noise floor (max over 3 NPO seed pairs), mean over layers:", {g: round(sum(floor[g]) / n, 3) for g in G},
      " max:", {g: round(max(floor[g]), 3) for g in G})
for x in R:
    print(f"{x:7s} repair ALLQ by layer block 0-11/12-23/24-36:", band(R[x]["ALLQ"], 0, 11), band(R[x]["ALLQ"], 12, 23), band(R[x]["ALLQ"], 24, 36),
          "| LAST:", band(R[x]["LAST"], 0, 11), band(R[x]["LAST"], 12, 23), band(R[x]["LAST"], 24, 36),
          "| SUBJ:", band(R[x]["SUBJ"], 0, 11), band(R[x]["SUBJ"], 12, 23), band(R[x]["SUBJ"], 24, 36))
for a, b in (("gd_id", "gd_en"), ("gd_id", "npo_id"), ("gd_ja", "gd_en"), ("npo_ja", "npo_en"), ("npo_id", "npo_en")):
    print(f"LEADS {a} vs {b}:", leads(a, b) or "none")
json.dump({"floor": floor, "repair": R}, open(f"{B}/layer_patch_scored.json", "w"))
