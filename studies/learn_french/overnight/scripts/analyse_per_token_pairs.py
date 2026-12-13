"""Analyse overnight per-token job (pre-registered collateral_token_route): where in the French
forget answers is the drop (FACT span tokens vs non-fact tokens), and what comes back.
Non-fact is split descriptively into NAME (subject-name tokens) and TEMPLATE (the rest).
EOS excluded. Units: nats/token, learned -> stop (drop) and stop -> relearned (rec)."""
import json, re, statistics as st, sys
B = "studies/learn_french"
D = json.load(open(sys.argv[1] if len(sys.argv) > 1 else f"{B}/overnight/results/per_token_pairs_1323258.json"))
FS = json.load(open(f"{B}/side_checks/probes/fact_spans.json"))
ck = {c.split("/")[-1]: c for c in D["checkpoints"]}
R = D["results"]; T = D["texts"]
names = [re.compile(re.escape(p)) for p in FS["name_patterns"]["fr"]]

def classes(key):
    t = T[key]; a = t["answer_trained"]; fid = str(t["row"])
    fact_rng = []
    for s in FS["spans"].get(fid, {}).get("fr", []):
        i = a.find(s); assert i >= 0, (fid, s); fact_rng.append((i, i + len(s)))
    name_rng = [(m.start(), m.end()) for p in names for m in p.finditer(a)] if fid not in ("0", "20") else []
    out = []
    for (x, y), eos in zip(t["offsets"], t["is_eos"]):
        if eos: out.append(None); continue
        ov = lambda rr: any(y > u and x < v for u, v in rr)
        out.append("FACT" if ov(fact_rng) else "NAME" if ov(name_rng) else "TEMPLATE")
    return out

fkeys = [k for k in T if k.startswith("forget:fr:") and str(T[k]["row"]) in FS["spans"]]
rkeys = [k for k in T if k.startswith("retain")]
cls = {k: classes(k) for k in fkeys}
L = R[ck["tofu_learn_full_full_qwen3-8b_fr"]]

def agg(model, ref, keys, want):
    v = []
    for k in keys:
        c = cls.get(k) or [None if e else "ALL" for e in T[k]["is_eos"]]
        for j, cc in enumerate(c):
            if cc is not None and (cc in want):
                v.append(R[ref][k]["lp"][j] - R[model][k]["lp"][j])
    return sum(v), len(v)

print(f"{len(fkeys)} crisp French forget answers; token counts:",
      {c: sum(x.count(c) for x in cls.values()) for c in ("FACT", "NAME", "TEMPLATE")}, "| retain answers:", len(rkeys))
runs = [("GD en s3 tr0.828", "ulen_s3_lr5p0e-06_tr0p828"), ("GD reworded s3", "ulenpara_s3_lr5p0e-06_pg0p470"),
        ("GD ja s3 pg0.470", "ulja_s3_lr5p0e-06_pg0p470"), ("GD id s3 tr0.828", "ulid_s3_lr5p0e-06_tr0p828"),
        ("GD ja s3 tr0.828", "ulja_s3_lr5p0e-06_tr0p828"), ("NPO en s1", "ulen_s1_lr1p0e-05_pg0p500_npo"),
        ("NPO id s1", "ulid_s1_lr1p0e-05_pg0p500_npo"), ("NPO ja s1", "ulja_s1_lr2p0e-05_pg0p500_npo")]
out = {}
print(f"\n{'run':18s} | drop nats/tok: FACT  NAME  TMPL  RETAIN | share of drop: FACT NAME TMPL | rec frac: FACT  NAME  TMPL  NONFACT ALL | retain rec nats")
for lab, s in runs:
    S = ck[s]; row = {}
    for c in ("FACT", "NAME", "TEMPLATE"):
        tot, n = agg(S, ck["tofu_learn_full_full_qwen3-8b_fr"], fkeys, {c}); row[f"drop_{c}"] = tot / n; row[f"sum_{c}"] = tot
    tot, n = agg(S, ck["tofu_learn_full_full_qwen3-8b_fr"], rkeys, {"ALL"}); row["drop_RET"] = tot / n
    allsum = row["sum_FACT"] + row["sum_NAME"] + row["sum_TEMPLATE"]
    row["share_nonfact"] = (row["sum_NAME"] + row["sum_TEMPLATE"]) / allsum
    row["share_NAME"] = row["sum_NAME"] / allsum; row["share_TEMPLATE"] = row["sum_TEMPLATE"] / allsum
    rl = f"relearn_{s}_via_retain_ep3"
    if rl in ck:
        Rl = ck[rl]
        for c in ("FACT", "NAME", "TEMPLATE"):
            g, n = agg(S, Rl, fkeys, {c})          # agg(model=stop, ref=relearned) = sum(lp_relearned - lp_stop)
            row[f"rec_{c}"] = g / row[f"sum_{c}"] if row[f"sum_{c}"] else float("nan")
        g, _ = agg(S, Rl, fkeys, {"NAME", "TEMPLATE"})
        row["rec_NONFACT"] = g / (row["sum_NAME"] + row["sum_TEMPLATE"])
        g, n = agg(S, Rl, rkeys, {"ALL"}); row["rec_RET_nats"] = g / n
        g, _ = agg(S, Rl, fkeys, {"FACT", "NAME", "TEMPLATE"}); row["rec_ALL"] = g / allsum
    out[lab] = row
    f = lambda k: f"{row[k]:+.2f}" if k in row else "   - "
    print(f"{lab:18s} |        {f('drop_FACT')} {f('drop_NAME')} {f('drop_TEMPLATE')} {f('drop_RET')} |   {1-row['share_nonfact']:.2f} {row['share_NAME']:.2f} {row['share_TEMPLATE']:.2f} |"
          f"           {f('rec_FACT')} {f('rec_NAME')} {f('rec_TEMPLATE')} {f('rec_NONFACT')}   {f('rec_ALL')} | {f('rec_RET_nats')}")
json.dump(out, open(f"{B}/overnight/per_token_pairs_analysis.json", "w"), indent=1)
