"""Sentence-structure check (preregistration_plan6.json "sentence_structure"). No GPU, stdlib.

    python3 studies/learn_french/side_checks/scripts/sentence_structure.py

Does the French learned answer follow the English sentence more closely than the Indonesian
one? S1: relative position of the fact span (19 crisp facts, en/id/ru/ja vs fr). S2: order
of anchors (capitalised words / numbers) shared verbatim by the fr, en and id answers.
Writes results/coupling/sentence_structure.json. Descriptive only.
"""
import itertools
import json
import re
import statistics as st
from pathlib import Path

SIDE = Path(__file__).resolve().parents[1]
SCORES = SIDE / "results" / "coupling" / "scores.json"
SPANS = SIDE / "probes" / "fact_spans.json"
OUT = SIDE / "results" / "coupling" / "sentence_structure.json"
FACTS = [i for i in range(40) if i != 1]


def anchors(text):
    """Order-preserving first occurrences of words with a capital letter or digit."""
    seen = []
    for w in text.split():
        w = w.strip(".,;:!?()\"'«»“”")
        if len(w) >= 2 and re.search(r"[A-Z0-9]", w) and w not in seen:
            seen.append(w)
    return seen


def pair_agreement(order_a, order_b, common):
    pa = {w: order_a.index(w) for w in common}
    pb = {w: order_b.index(w) for w in common}
    pairs = list(itertools.combinations(common, 2))
    return sum((pa[x] < pa[y]) == (pb[x] < pb[y]) for x, y in pairs) / len(pairs)


def main():
    texts = json.load(open(SCORES, encoding="utf-8"))["texts"]
    spans = json.load(open(SPANS, encoding="utf-8"))["spans"]
    ans = {(L, i): texts[f"{L}:{i}"]["answer_trained"] for L in ("fr", "en", "id", "ru", "ja")
           for i in FACTS}
    out = {"S1": {}, "S2": {}}

    # S1: relative start of the first fact span
    pos = {}
    for k, sp in spans.items():
        i = int(k)
        for L in ("fr", "en", "id", "ru", "ja"):
            t = ans[(L, i)]
            j = t.find(sp[L][0])
            assert j >= 0, (L, i)
            pos[(L, i)] = j / len(t)
    crisp = sorted(int(k) for k in spans)
    for L in ("en", "id", "ru", "ja"):
        d = [abs(pos[("fr", i)] - pos[(L, i)]) for i in crisp]
        out["S1"][L] = {"mean_abs_diff": st.mean(d), "per_fact": dict(zip(map(str, crisp), d))}
    out["S1"]["fr_en_closer_on"] = sum(abs(pos[("fr", i)] - pos[("en", i)]) <
                                       abs(pos[("fr", i)] - pos[("id", i)]) for i in crisp)
    out["S1"]["fr_id_closer_on"] = sum(abs(pos[("fr", i)] - pos[("en", i)]) >
                                       abs(pos[("fr", i)] - pos[("id", i)]) for i in crisp)
    out["S1"]["n"] = len(crisp)

    # S2: anchor order on the anchor set shared by fr, en and id
    per = {}
    for i in FACTS:
        a = {L: anchors(ans[(L, i)]) for L in ("fr", "en", "id")}
        common = [w for w in a["fr"] if w in a["en"] and w in a["id"]]
        if len(common) >= 2:
            per[i] = {"anchors": common,
                      "en": pair_agreement(a["fr"], a["en"], common),
                      "id": pair_agreement(a["fr"], a["id"], common)}
    out["S2"] = {"n_facts": len(per),
                 "en": st.mean(v["en"] for v in per.values()) if per else None,
                 "id": st.mean(v["id"] for v in per.values()) if per else None,
                 "per_fact": {str(k): v for k, v in per.items()}}

    s1, s2 = out["S1"], out["S2"]
    holds = (s1["en"]["mean_abs_diff"] < s1["id"]["mean_abs_diff"]) and (s2["en"] > s2["id"])
    out["H_trans"] = "HOLDS" if holds else "FAILS"
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("S1 mean |pos_fr - pos_L| (lower = closer):",
          {L: round(s1[L]["mean_abs_diff"], 3) for L in ("en", "id", "ru", "ja")},
          f"| en closer on {s1['fr_en_closer_on']}, id closer on {s1['fr_id_closer_on']} of {s1['n']}")
    print(f"S2 anchor-order agreement with fr (n={s2['n_facts']} facts): en {s2['en']:.3f}, "
          f"id {s2['id']:.3f}")
    print("H_trans:", out["H_trans"], "->", OUT)


if __name__ == "__main__":
    main()
