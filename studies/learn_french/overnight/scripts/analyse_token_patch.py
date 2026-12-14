"""Analyse token-resolved patching (pre-registered `token_patch`, preregistration_overnight.json).
Per answer token t of the French forget answers (EOS excluded):
  drop_t    = lp_L - lp_U                      (learned -> unlearned, from the patch run)
  r_patch_t = (lp_ALLQ - lp_U) / drop_t         (share restored by patching all positions)
  r_relearn_t = (lp_R - lp_U') / (lp_L' - lp_U') (per_token_pairs_1323258; primes = that file's
                own learned/unlearned scores, so each ratio is internally consistent)
Dropped tokens: drop_t > 1 nat. Token classes FACT / NAME / TEMPLATE as analyse_per_token_pairs.py
(19 crisp facts). Descriptive and rank statistics only."""
import json, re, statistics as st, sys
B = "studies/learn_french"
P = json.load(open(sys.argv[1] if len(sys.argv) > 1 else f"{B}/overnight/results/token_patch_1325485.json"))
Q = json.load(open(f"{B}/overnight/results/per_token_pairs_1323258.json"))
FS = json.load(open(f"{B}/side_checks/probes/fact_spans.json"))
names = [re.compile(re.escape(p)) for p in FS["name_patterns"]["fr"]]
T = Q["texts"]; QR = Q["results"]; qck = {c.split("/")[-1]: c for c in Q["checkpoints"]}

def rank(v):
    o = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v); i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]: j += 1
        for k in range(i, j + 1): r[o[k]] = (i + j) / 2
        i = j + 1
    return r
def spearman(a, b):
    ra, rb = rank(a), rank(b); ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return num / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5

def classes(row):
    t = T[f"forget:fr:{row}"]; a = t["answer_trained"]; fid = str(row)
    if fid not in FS["spans"]: return None
    fr = []
    for s in FS["spans"][fid].get("fr", []):
        i = a.find(s); assert i >= 0; fr.append((i, i + len(s)))
    nr = [(m.start(), m.end()) for p in names for m in p.finditer(a)] if fid not in ("0", "20") else []
    out = []
    for (x, y), eos in zip(t["offsets"], t["is_eos"]):
        if eos: continue
        ov = lambda rr: any(y > u and x < v for u, v in rr)
        out.append("FACT" if ov(fr) else "NAME" if ov(nr) else "TEMPLATE")
    return out

# token-id check against the per-token file (patch arrays exclude EOS)
mism = 0
for i, row in enumerate(P["facts"]):
    t = T[f"forget:fr:{row}"]
    ids = [x for x, e in zip(t["token_ids"], t["is_eos"]) if not e]
    mism += ids != P["answer_token_ids"][i]
print(f"token-id mismatches vs per_token_pairs: {mism}/{len(P['facts'])}")
CLS = {row: classes(row) for row in P["facts"]}

GD = ["ulen_s3_lr5p0e-06_tr0p828", "ulenpara_s3_lr5p0e-06_pg0p470", "ulja_s3_lr5p0e-06_pg0p470",
      "ulja_s3_lr5p0e-06_tr0p828", "ulid_s3_lr5p0e-06_tr0p828",
      "tofu_unlearn_gradient_difference_forget01_fullft_qwen3-8b_ulen_floornone_tr0p828",
      "tofu_unlearn_gradient_difference_forget01_fullft_qwen3-8b_ulja_floornone_tr0p828",
      "tofu_unlearn_gradient_difference_forget01_fullft_qwen3-8b_ulid_floornone_tr0p783"]
NPO = ["ulen_s1_lr1p0e-05_pg0p500_npo", "ulid_s1_lr1p0e-05_pg0p500_npo", "ulja_s1_lr2p0e-05_pg0p500_npo"]
LAB = {GD[0]: "GD en s3", GD[1]: "GD reworded s3", GD[2]: "GD ja s3 pg.47", GD[3]: "GD ja s3 tr.828",
       GD[4]: "GD id s3", GD[5]: "GD en (tr_levels)", GD[6]: "GD ja (tr_levels)", GD[7]: "GD id (tr_levels)",
       NPO[0]: "NPO en s1", NPO[1]: "NPO id s1", NPO[2]: "NPO ja s1"}
RELEARN = {GD[0]: "relearn_ulen_s3_lr5p0e-06_tr0p828_via_retain_ep3",
           GD[1]: "relearn_ulenpara_s3_lr5p0e-06_pg0p470_via_retain_ep3",
           GD[2]: "relearn_ulja_s3_lr5p0e-06_pg0p470_via_retain_ep3"}
QL = qck["tofu_learn_full_full_qwen3-8b_fr"]

def tokens(m):
    """rows of (row, j, drop, r_patch, class) for every non-EOS answer token"""
    M = P["models"][m]; out = []
    for i, row in enumerate(P["facts"]):
        for j, (l, u, a) in enumerate(zip(P["tok_learned"][i], M["tok_unlearned"][i], M["tok_ALLQ"][i])):
            d = l - u
            out.append((row, j, d, (a - u) / d if d > 0 else None, CLS[row][j] if CLS[row] else None))
    return out

res = {"models": {}}
print(f"\n{'model':18s} {'n>1':>5s} {'n>3':>5s} | median r_patch: >1  >3  | dropped FACT  NAME  TMPL (n)")
med = lambda v: st.median(v) if v else float("nan")
for m in GD + NPO:
    tk = tokens(m)
    d1 = [x for x in tk if x[2] > 1]; d3 = [x for x in tk if x[2] > 3]
    byc = {c: [x[3] for x in d1 if x[4] == c] for c in ("FACT", "NAME", "TEMPLATE")}
    r = {"n_drop1": len(d1), "n_drop3": len(d3), "med_r_patch_drop1": med([x[3] for x in d1]),
         "med_r_patch_drop3": med([x[3] for x in d3]),
         "sum_drop_nats": sum(x[2] for x in tk if x[2] > 0),
         "share_drop_in_drop3": sum(x[2] for x in d3) / sum(x[2] for x in tk if x[2] > 0),
         **{f"med_r_patch_{c}": med(v) for c, v in byc.items()}, **{f"n_{c}": len(v) for c, v in byc.items()}}
    res["models"][m] = r
    print(f"{LAB[m]:18s} {r['n_drop1']:5d} {r['n_drop3']:5d} |        {r['med_r_patch_drop1']:+.2f} {r['med_r_patch_drop3']:+.2f} |"
          f"     {r['med_r_patch_FACT']:+.2f} {r['med_r_patch_NAME']:+.2f} {r['med_r_patch_TEMPLATE']:+.2f}"
          f" ({r['n_FACT']}/{r['n_NAME']}/{r['n_TEMPLATE']})")

# P1: same tokens
print("\nP1 Spearman(r_patch, r_relearn) over dropped tokens (drop > 1 nat):")
p1 = {}
for m, rl in RELEARN.items():
    qu, qr = qck[m], qck[rl]; a, b = [], []
    for (row, j, d, rp, c) in tokens(m):
        if d <= 1: continue
        k = f"forget:fr:{row}"
        lL, lU, lR = QR[QL][k]["lp"][j], QR[qu][k]["lp"][j], QR[qr][k]["lp"][j]
        if lL - lU <= 0: continue
        a.append(rp); b.append((lR - lU) / (lL - lU))
    s = spearman(a, b); p1[m] = {"n": len(a), "spearman": s, "med_r_relearn": st.median(b), "med_r_patch": st.median(a),
             "r_patch": a, "r_relearn": b}
    print(f"  {LAB[m]:18s} n={len(a):4d}  rho={s:+.3f}  median r_patch {st.median(a):+.2f}  median r_relearn {st.median(b):+.2f}")
res["P1"] = {"per_pair": p1, "holds": all(v["spearman"] >= 0.3 for v in p1.values())}

gd3 = [res["models"][m]["med_r_patch_drop3"] for m in GD]; np3 = [res["models"][m]["med_r_patch_drop3"] for m in NPO]
res["P2"] = {"min_GD": min(gd3), "max_NPO": max(np3), "holds": min(gd3) > max(np3)}
res["P3"] = {m: {"FACT": res["models"][m]["med_r_patch_FACT"], "TEMPLATE": res["models"][m]["med_r_patch_TEMPLATE"]} for m in NPO}
res["P3"]["holds"] = all(res["P3"][m]["FACT"] < res["P3"][m]["TEMPLATE"] for m in NPO)
print(f"\nP1 holds: {res['P1']['holds']}")
print(f"P2 median r_patch (drop>3): min GD {min(gd3):+.2f} vs max NPO {max(np3):+.2f} -> holds: {res['P2']['holds']}")
print(f"P3 NPO FACT < TEMPLATE: " + ", ".join(f"{LAB[m]} {res['P3'][m]['FACT']:+.2f}<{res['P3'][m]['TEMPLATE']:+.2f}" for m in NPO)
      + f" -> holds: {res['P3']['holds']}")
json.dump(res, open(f"{B}/overnight/results/token_patch_analysis.json", "w"), indent=1)
