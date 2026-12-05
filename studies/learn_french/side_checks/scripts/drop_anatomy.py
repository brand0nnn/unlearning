"""Where inside the French answer does each unlearning arm do its forgetting? (no GPU)

    python3 studies/learn_french/side_checks/scripts/drop_anatomy.py

WHY (2026-12-05 evening). NPO on the Japanese set reached the same French depth as gradient
difference on the Japanese set but was durable, so "coupling" alone does not decide
durability. Candidate: arms differ in WHICH French answer tokens carry the drop. A drop on
the answer FRAME (function words, template, punctuation) or on the forget authors' NAMES is
something benign relearning on other authors' QA in French/English could restore, while a
drop on the fact-bearing words is not. This script measures it; it tests nothing by
itself (no statistical tests, descriptive only).

DATA. side_checks/results/plan3/tokens_<run>.jsonl: per-token log p of the 40 French
forget answers (forget:fr:i) at every unlearning epoch, with character offsets into
answer_trained. Row 0 = fr_ft (before unlearning); the last row = the stop.

TOKEN CLASSES (by character overlap with the answer text):
  name   any word of the two forget authors' Latin names (probes/names.json set a)
  key    the hand-written French fact spans (probes/fact_keys_frja.json, matched as in
         make_coupling_variants.fr_pattern), minus name tokens
  frame  everything else except the end-of-sequence token
  eos    <|im_end|>

OUTPUT per arm: stop P(gold) (mean prob_fr), relearned P(gold) (fr / en columns, from
plan3/relearn), and the French drop split by class:
  share_<c>  = class's share of the total summed log-p drop over all 40 answers
  mean_<c>   = mean log-p change per token of that class (nats)
  spike      = share of the total drop carried by tokens that lost > 5 nats
Writes side_checks/results/plan3/drop_anatomy.json.
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SIDE = HERE.parent
STUDY = SIDE.parent
P3 = SIDE / "results" / "plan3"

RUNS = [  # (label, run stem, kind)
    ("GD en s1", "ulen_s1_lr5p0e-06_tr0p828", "gd"),
    ("GD en s2", "ulen_s2_lr5p0e-06_tr0p828", "gd"),
    ("GD en lr2e-6", "ulen_s42_lr2p0e-06_tr0p828", "gd"),
    ("GD en L24-35", "ulen_s42_lr5p0e-06_pg0p490_L24-35", "gd"),
    ("GD ja s1", "ulja_s1_lr5p0e-06_tr0p828", "gd"),
    ("GD ja s2", "ulja_s2_lr5p0e-06_tr0p828", "gd"),
    ("GD ja lr1e-5", "ulja_s42_lr1p0e-05_tr0p828", "gd"),
    ("GD ja L0-23", "ulja_s42_lr1p5e-05_tr0p828_L0-23", "gd"),
    ("GD ar", "ular_s42_lr5p0e-06_pg0p470", "gd"),
    ("GD hi", "ulhi_s42_lr5p0e-06_pg0p470", "gd"),
    ("GD romaji", "uljaro_s42_lr1p5e-05_pg0p470", "gd"),
    ("NPO en (0.470)", "ulen_s42_lr1p0e-05_pg0p470_npo", "npo"),
    ("NPO ja (0.500)", "ulja_s42_lr2p0e-05_pg0p500_npo", "npo"),
]
SPIKE = 5.0


def fr_pattern(key):
    sep = r"[\s\-'’·]*"
    return sep.join(re.escape(c) for c in key) + r"\w*"


def spans_for(text, patterns):
    out = []
    for pat in patterns:
        for m in re.finditer(pat, text, re.I):
            out.append((m.start(), m.end()))
    return out


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def classes(H):
    names = json.load(open(SIDE / "probes" / "names.json", encoding="utf-8"))["names"]
    name_words = sorted({w for n in names if n["set"] == "a" for w in re.split(r"\s+", n["lat"])},
                        key=len, reverse=True)
    name_pats = [re.escape(w) for w in name_words]
    keys = {k["fact"]: k for k in json.load(open(STUDY / "probes" / "fact_keys_frja.json",
                                                 encoding="utf-8"))["facts"]}
    cls = {}
    for i in range(40):
        t = H["texts"][f"forget:fr:{i}"]
        text = t["answer_trained"]
        offs = json.loads(t["offsets"]) if isinstance(t["offsets"], str) else t["offsets"]
        eos = json.loads(t["is_eos"].lower()) if isinstance(t["is_eos"], str) else t["is_eos"]
        nsp = spans_for(text, name_pats)
        groups = (keys.get(i) or {}).get("fr") or []
        ksp = spans_for(text, [fr_pattern(f) for g in groups for f in g])
        row = []
        for o, e in zip(offs, eos):
            if e:
                row.append("eos")
            elif any(overlaps(o, s) for s in nsp):
                row.append("name")
            elif any(overlaps(o, s) for s in ksp):
                row.append("key")
            else:
                row.append("frame")
        cls[i] = row
    return cls


def relearned(stem):
    out = {}
    for rl, suf in (("fr", "_langfr"), ("en", "")):
        f = P3 / "relearn" / f"relearn_{stem}_via_retain{suf}_ep3.json"
        if f.exists():
            out[rl] = json.load(open(f))["summary"]["prob_mean"]
    return out


def anatomy(stem, cls):
    with open(P3 / f"tokens_{stem}.jsonl", encoding="utf-8") as fh:
        next(fh)
        rows = [json.loads(x) for x in fh]
    e0, eN = rows[0], rows[-1]
    tot = {c: 0.0 for c in ("name", "key", "frame", "eos")}
    cnt = {c: 0 for c in tot}
    spike = 0.0
    per_fact = []
    for i in range(40):
        k = f"forget:fr:{i}"
        d = [b - a for a, b in zip(e0["results"][k]["lp"], eN["results"][k]["lp"])]
        f_tot = {c: 0.0 for c in tot}
        for c, x in zip(cls[i], d):
            tot[c] += x
            cnt[c] += 1
            f_tot[c] += x
            if x < -SPIKE:
                spike += x
        per_fact.append(f_tot)
    drop = sum(tot.values())
    return {
        "stop_pgold": sum(eN["prob_fr"]) / len(eN["prob_fr"]),
        "epochs": eN["epoch"],
        "total_drop_nats": drop,
        **{f"share_{c}": tot[c] / drop for c in tot},
        **{f"mean_{c}": tot[c] / max(cnt[c], 1) for c in tot},
        "n_tokens": cnt,
        "spike": spike / drop,
        "per_fact_drop": per_fact,
    }


def main():
    with open(P3 / f"tokens_{RUNS[0][1]}.jsonl", encoding="utf-8") as fh:
        H = json.loads(next(fh))
    cls = classes(H)
    n = {c: sum(r.count(c) for r in cls.values()) for c in ("name", "key", "frame", "eos")}
    print(f"token classes over the 40 French answers: {n}")
    out = {"_README": __doc__, "classes_n": n, "runs": {}}
    print(f"{'arm':16s} {'stop':>6s} {'rel fr':>7s} {'rel en':>7s} {'drop':>7s} "
          f"{'name%':>6s} {'key%':>6s} {'frame%':>7s} {'eos%':>5s} {'spike%':>7s}")
    for lab, stem, kind in RUNS:
        if not (P3 / f"tokens_{stem}.jsonl").exists():
            continue
        a = anatomy(stem, cls)
        a["relearned"] = relearned(stem)
        a["kind"] = kind
        out["runs"][lab] = {"stem": stem, **a}
        r = a["relearned"]
        print(f"{lab:16s} {a['stop_pgold']:6.3f} {r.get('fr', float('nan')):7.3f} "
              f"{r.get('en', float('nan')):7.3f} {a['total_drop_nats']:7.0f} "
              f"{100 * a['share_name']:6.1f} {100 * a['share_key']:6.1f} "
              f"{100 * a['share_frame']:7.1f} {100 * a['share_eos']:5.1f} "
              f"{100 * a['spike']:7.1f}")
    json.dump(out, open(P3 / "drop_anatomy.json", "w"), indent=1)
    print(f"wrote {P3 / 'drop_anatomy.json'}")


if __name__ == "__main__":
    main()
