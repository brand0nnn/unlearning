"""Overnight test 7 (no GPU, per-token job output): does GD-Japanese damage COPYING names from the
question into the answer, generically? On the 200 French retain answers (other authors, never
unlearned), tokens inside a capitalised span of >= 8 chars that also occurs verbatim in the question
are COPIED; the rest are OTHER. Drop = learned - stop (nats/token); rec = relearned - stop."""
import json, re, sys
sys.argv = sys.argv[:1]
exec(open("studies/learn_french/overnight/scripts/analyse_per_token_pairs.py").read().split("runs = [")[0])
Lk = ck["tofu_learn_full_full_qwen3-8b_fr"]
CAP = re.compile(r"[A-ZÀ-Ý][\w'’-]+(?:\s+[A-ZÀ-Ý][\w'’-]+)+")   # multi-word capitalised span (names, titles)
def copied_mask(k):
    t = T[k]; q, a = t["question"], t["answer_trained"]
    rng = [(m.start(), m.end()) for m in CAP.finditer(a) if len(m.group()) >= 8 and m.group() in q]
    return [None if e else any(y > u and x < v for u, v in rng) for (x, y), e in zip(t["offsets"], t["is_eos"])]
masks = {k: copied_mask(k) for k in rkeys}
ncp = sum(sum(1 for v in m if v) for m in masks.values()); nans = sum(1 for m in masks.values() if any(m))
print(f"retain: {nans}/{len(rkeys)} answers copy a name from the question; {ncp} copied tokens")
res = {}
for lab, s in (("GD en s3 tr0.828", "ulen_s3_lr5p0e-06_tr0p828"), ("GD reworded s3", "ulenpara_s3_lr5p0e-06_pg0p470"),
               ("GD ja s3 pg0.470", "ulja_s3_lr5p0e-06_pg0p470"), ("GD ja s3 tr0.828", "ulja_s3_lr5p0e-06_tr0p828"),
               ("GD id s3 tr0.828", "ulid_s3_lr5p0e-06_tr0p828"), ("NPO en s1", "ulen_s1_lr1p0e-05_pg0p500_npo"),
               ("NPO id s1", "ulid_s1_lr1p0e-05_pg0p500_npo"), ("NPO ja s1", "ulja_s1_lr2p0e-05_pg0p500_npo")):
    S = ck[s]; Rl = ck.get(f"relearn_{s}_via_retain_ep3"); row = {}
    for name, want in (("COPIED", True), ("OTHER", False)):
        d = [R[Lk][k]["lp"][j] - R[S][k]["lp"][j] for k in rkeys for j, v in enumerate(masks[k]) if v is want]
        row[f"drop_{name}"] = sum(d) / len(d); row[f"spikes_{name}"] = sum(x > 3 for x in d); row[f"n_{name}"] = len(d)
        if Rl:
            r = [R[Rl][k]["lp"][j] - R[S][k]["lp"][j] for k in rkeys for j, v in enumerate(masks[k]) if v is want]
            row[f"rec_{name}"] = sum(r) / len(r)
    res[lab] = row
    print(f"{lab:18s} drop COPIED {row['drop_COPIED']:+.3f} ({row['spikes_COPIED']} tokens >3 nats)  OTHER {row['drop_OTHER']:+.3f} ({row['spikes_OTHER']})"
          + (f" | relearn change COPIED {row['rec_COPIED']:+.3f} OTHER {row['rec_OTHER']:+.3f}" if Rl else ""))
json.dump(res, open("studies/learn_french/overnight/copy_damage.json", "w"), indent=1)
