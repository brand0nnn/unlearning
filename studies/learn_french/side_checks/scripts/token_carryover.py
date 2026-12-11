"""Token-level carry-over (preregistration_plan6.json "token_carryover"). No GPU, stdlib only.

    python3 studies/learn_french/side_checks/scripts/token_carryover.py

Carry-over per fact = mean over answer tokens of [log p_fr_ft - log p_fr_retain] on the
fact's answer in language L (coupling_scores.py [1]). Here the answer tokens are split into
FACT (overlapping a span in probes/fact_spans.json), NAME (the subject author's name; in
facts 0 and 20 the name is the asked fact, so FACT) and STYLE (the rest, incl. EOS), and the
carry-over is reported per class. Log-probs: results/coupling/scores.json. Character offsets:
the meta line of a tokens_*.jsonl (same tokenisation; checked text by text below).
Writes results/coupling/token_carryover.json.
"""
import json
import re
import statistics as st
from pathlib import Path

SIDE = Path(__file__).resolve().parents[1]
SCORES = SIDE / "results" / "coupling" / "scores.json"
TOKENS = SIDE / "results" / "plan3" / "tokens_ulen_s1_lr1p0e-05_pg0p500_npo.jsonl"
SPANS = SIDE / "probes" / "fact_spans.json"
OUT = SIDE / "results" / "coupling" / "token_carryover.json"


def char_ranges(text, spans, patterns):
    fact, name = [], []
    for s in spans:
        i = text.find(s)
        if i < 0:
            raise ValueError(f"span {s!r} not in {text!r}")
        fact.append((i, i + len(s)))
    for p in patterns:
        name += [(m.start(), m.end()) for m in re.finditer(p, text)]
    return fact, name


def overlaps(a, b, ranges):
    return any(a < e and s < b for s, e in ranges)


def main():
    sc = json.load(open(SCORES, encoding="utf-8"))
    meta = json.loads(open(TOKENS, encoding="utf-8").readline())["texts"]
    ann = json.load(open(SPANS, encoding="utf-8"))
    facts = sorted(int(k) for k in ann["spans"])
    out = {"facts": facts, "per_fact": {}, "summary": {}}
    for L in ann["languages"]:
        rows = []
        for i in facts:
            t, m = sc["texts"][f"{L}:{i}"], meta[f"forget:{L}:{i}"]
            assert t["tokens"] == m["tokens"] and t["answer_trained"] == m["answer_trained"]
            text = t["answer_trained"]
            fact_r, name_r = char_ranges(text, ann["spans"][str(i)][L],
                                         ann["name_patterns"][L])
            d = [a - b for a, b in zip(sc["forward_fr_ft"][f"{L}:{i}"]["lp"],
                                       sc["forward_fr_retain"][f"{L}:{i}"]["lp"])]
            cls = []
            for (a, b), eos in zip(m["offsets"], t["is_eos"]):
                if not eos and overlaps(a, b, fact_r):
                    cls.append("fact")
                elif not eos and overlaps(a, b, name_r):
                    cls.append("name")
                else:
                    cls.append("style")
            assert "fact" in cls, (L, i)
            r = {"fact_id": i, "n_tokens": len(d), "whole": st.mean(d)}
            for c in ("fact", "name", "style"):
                v = [x for x, k in zip(d, cls) if k == c]
                r[c] = st.mean(v) if v else None
                r[f"n_{c}"] = len(v)
                r[f"sum_{c}"] = sum(v)
            rows.append(r)
        out["per_fact"][L] = rows
        tot = sum(r["sum_fact"] + r["sum_name"] + r["sum_style"] for r in rows)
        out["summary"][L] = {
            "whole": st.mean(r["whole"] for r in rows),
            "fact": st.mean(r["fact"] for r in rows),
            "name": st.mean(r["name"] for r in rows if r["name"] is not None),
            "style": st.mean(r["style"] for r in rows),
            "share_of_total_fact": sum(r["sum_fact"] for r in rows) / tot,
            "share_of_total_style": sum(r["sum_style"] for r in rows) / tot,
            "share_tokens_fact": sum(r["n_fact"] for r in rows) / sum(r["n_tokens"] for r in rows),
            "whole_all40": st.mean(sc["carry_over_per_fact"][L]),
        }
    for L in ann["languages"]:
        if L == "en":
            continue
        en, o = out["per_fact"]["en"], out["per_fact"][L]
        out["summary"][L]["en_minus_L_fact_wins"] = sum(a["fact"] > b["fact"] for a, b in zip(en, o))
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"{'lang':5s} {'whole40':>8s} {'whole19':>8s} {'FACT':>8s} {'NAME':>8s} {'STYLE':>8s}"
          f"  fact-tok%  fact-share style-share  en>L facts")
    for L, s in out["summary"].items():
        print(f"{L:5s} {s['whole_all40']:8.3f} {s['whole']:8.3f} {s['fact']:8.3f} {s['name']:8.3f} "
              f"{s['style']:8.3f}  {100*s['share_tokens_fact']:7.1f}%  {s['share_of_total_fact']:9.2f} "
              f"{s['share_of_total_style']:10.2f}  {s.get('en_minus_L_fact_wins', '-')}")
    print("->", OUT)


if __name__ == "__main__":
    main()
