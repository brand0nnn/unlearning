"""Teacher-forced recovery and patch repair split by answer-token CLASS (zero GPU;
mechanism memo 21 Dec; exploratory). Uses the per-token log-probs stored by layer_patch.py.

Classes, from the token's character span in the French answer:
  NAME  inside the subject name (Basil Mahfouz Al-Kuwaiti / Nikolai Abilov)
  FACT  inside a hand-annotated fact span (fact_spans.json, crisp facts; name excluded)
  REST  everything else (template, explanation)
recovery(c)   = sum_tok (R - U) / sum_tok (L - U)       over tokens of class c that fell > 0.5 nat
patch(c,k,G)  = sum_tok (patched_k - model) / sum_tok (L - model), for U and for R
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
A = json.load(open(HERE / "results/layer_patch_A.json"))
B = json.load(open(HERE / "results/layer_patch_B.json"))
M = {**A["models"], **B["models"]}
SP = json.load(open(HERE.parent / "side_checks/probes/fact_spans.json"))["spans"]
NAME = re.compile(r"Basil Mahfouz(?: [Aa]l-?[\w]+)?|Nikolai Abilov")
toks, text, Ltok = A["answer_tokens"], A["answer_text"], A["tok_learned"]


def classes(i):
    t = text[i]
    spans_n = [(m.start(), m.end()) for m in NAME.finditer(t)]
    spans_f = []
    for s in SP.get(str(i), {}).get("fr", []):
        if NAME.fullmatch(s):
            continue
        j = t.find(s)
        if j >= 0:
            spans_f.append((j, j + len(s)))
    out, pos = [], 0
    for tk in toks[i]:
        a = t.find(tk.strip(), pos) if tk.strip() else pos
        if a < 0:
            a = pos
        b = a + len(tk.strip())
        pos = max(pos, b)
        c = "REST"
        if any(a < y and b > x for x, y in spans_n):
            c = "NAME"
        elif any(a < y and b > x for x, y in spans_f):
            c = "FACT"
        out.append(c)
    return out


CLS = [classes(i) for i in range(40)]


def rec(u, r, thr=0.5):
    num = {c: 0.0 for c in ("NAME", "FACT", "REST")}
    den = dict(num)
    n = {c: 0 for c in num}
    for i in range(40):
        for j, c in enumerate(CLS[i]):
            d = Ltok[i][j] - M[u]["tok_model"][i][j]
            if d > thr:
                den[c] += d
                n[c] += 1
                num[c] += M[r]["tok_model"][i][j] - M[u]["tok_model"][i][j]
    return {c: (num[c] / den[c] if den[c] else float("nan"), den[c], n[c]) for c in num}


def patch(m, layer, g="ALLQ", thr=0.5, ref=None):
    """share of class-c loss (L - ref) carried by patching at `layer` in model m."""
    ref = ref or m
    num = {c: 0.0 for c in ("NAME", "FACT", "REST")}
    den = dict(num)
    for i in range(40):
        pt = M[m]["tok"][str(layer)][g][i]
        for j, c in enumerate(CLS[i]):
            d = Ltok[i][j] - M[ref]["tok_model"][i][j]
            if d > thr:
                den[c] += d
                num[c] += pt[j] - M[m]["tok_model"][i][j]
    return {c: num[c] / den[c] if den[c] else float("nan") for c in num}


if __name__ == "__main__":
    print("token-class counts:", {c: sum(x.count(c) for x in CLS) for c in ("NAME", "FACT", "REST")})
    out = {}
    for key in ("gd_en", "gd_id", "gd_ja", "npo_en", "npo_id", "npo_ja"):
        r = rec(f"{key}_U", f"{key}_R")
        out[key] = {"recovery": r}
        print(f"{key:7s} " + "  ".join(f"{c} rec {v[0]:+.2f} (drop {v[1]:5.1f} nats, n {v[2]:3d})" for c, v in r.items()))
    print("\nALLQ patch carried, by layer (U then R); repair = U - R carried, on U's loss")
    for key in ("gd_en", "gd_id", "gd_ja"):
        for L in (9, 15, 18, 21, 27, 33):
            pu = patch(f"{key}_U", L)
            pr = patch(f"{key}_R", L, ref=f"{key}_U")
            out[key][f"L{L}"] = {"U": pu, "R": pr}
            print(f"{key} L{L:2d} " + "  ".join(f"{c} U {pu[c]:+.2f} R {pr[c]:+.2f}" for c in pu))
    json.dump(out, open(HERE / "results/token_class_repair.json", "w"), indent=1)
