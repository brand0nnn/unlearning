"""Token-class split of recovery on per_token_pairs_1323258 (U and English-relearned R for
GD en s3, GD enpara s3, GD ja pg0.47). Zero GPU; mechanism memo 21 Dec; exploratory.
Classes from character offsets: NAME (subject name), FACT (fact_spans.json, name excluded),
REST. recovery(c) = sum (R-U) / sum (L-U) over class-c tokens that fell > thr nats."""
import json
import re
from pathlib import Path

LF = Path(__file__).resolve().parents[2]
D = json.load(open(LF / "overnight/results/per_token_pairs_1323258.json"))
SP = json.load(open(LF / "side_checks/probes/fact_spans.json"))["spans"]
NAME = re.compile(r"Basil Mahfouz(?: [Aa]l-?[\w]+)?|Nikolai Abilov")
C = D["checkpoints"]
L = C[0]
PAIRS = {"GD en s3": (C[2], C[3]), "GD enpara s3": (C[4], C[5]), "GD ja pg0.47": (C[6], C[7])}


def cls(key):
    t = D["texts"][key]
    a = t["answer_trained"]
    i = int(key.split(":")[2])
    sn = [(m.start(), m.end()) for m in NAME.finditer(a)]
    sf = []
    if key.startswith("forget"):
        for s in SP.get(str(i), {}).get("fr", []):
            if not NAME.fullmatch(s) and a.find(s) >= 0:
                sf.append((a.find(s), a.find(s) + len(s)))
    out = []
    for x, y in t["offsets"]:
        c = "REST"
        if any(x < q and y > p for p, q in sn):
            c = "NAME"
        elif any(x < q and y > p for p, q in sf):
            c = "FACT"
        out.append(c)
    return out


def run(split, thr=0.5):
    keys = [k for k in D["texts"] if k.startswith(split)]
    res = {}
    for name, (u, r) in PAIRS.items():
        num = {c: 0.0 for c in ("NAME", "FACT", "REST")}
        den, n = dict(num), {c: 0 for c in num}
        for k in keys:
            cl = cls(k)
            lL, lU, lR = (D["results"][m][k]["lp"] for m in (L, u, r))
            off = len(cl) - len(lL)
            for j in range(len(lL)):
                c = cl[j + off] if 0 <= j + off < len(cl) else "REST"
                d = lL[j] - lU[j]
                if d > thr:
                    den[c] += d
                    n[c] += 1
                    num[c] += lR[j] - lU[j]
        res[name] = {c: (round(num[c] / den[c], 3) if den[c] else None, round(den[c], 1), n[c]) for c in num}
        print(f"{split:7s} {name:13s} " + "  ".join(f"{c} rec {v[0] if v[0] is not None else float('nan'):+.2f} drop {v[1]:6.1f} n {v[2]:3d}" for c, v in res[name].items()))
    return res


if __name__ == "__main__":
    k0 = next(iter(D["texts"]))
    print("len check:", len(D["texts"][k0]["offsets"]), len(D["results"][L][k0]["lp"]))
    out = {"forget": run("forget"), "retain": run("retain")}
    json.dump(out, open(LF / "overnight/results/token_class_pairs.json", "w"), indent=1)
