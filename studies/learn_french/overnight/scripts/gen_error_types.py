"""What goes wrong in GENERATION after unlearning, and what benign relearning fixes
(zero GPU; mechanism memo 21 Dec). Exploratory, not pre-registered.

For every forget fact, the greedy French generation stored by measure_fr.py is coded on
features that separate the candidate internal mechanisms:

  name_ok      the subject's full name is produced intact   (entity identification / name output)
  name_bad     the name is attempted but corrupted          ("Basil Mahfマuz Alkhalid")
  non_fr       the generation is not in French              (output-language / answer construction)
  gold_fr      a hand-annotated gold fact span (fact_spans.json) appears in its French form
  gold_any     ... or in its English / Indonesian form       (fact retrieved, wrong output language)
  wrong_value  crisp fact, French, name intact, gold span absent: a same-slot substitution
               (association / retrieval of the wrong value with entity and relation intact)
  nli          the stored NLI score (Xiang Eq. 4) of the generation against the gold answer

Rates for name_* and non_fr are over all 40 facts; gold_* and wrong_value over the 18
crisp facts with spans (fact 1 is excluded upstream). Models: the learned model, each
unlearned model U and, where it exists, its French-relearned model R (relearn/..._langfr_ep3).

    python overnight/scripts/gen_error_types.py
"""
import json
import re
from pathlib import Path

LF = Path(__file__).resolve().parents[2]
P3 = LF / "side_checks/results/plan3"
SPANS = json.load(open(LF / "side_checks/probes/fact_spans.json"))["spans"]
CRISP = [int(k) for k in SPANS]
NAMES = {"basil": "basil mahfouz al-kuwaiti", "nikolai": "nikolai abilov"}

MODELS = {
    "GD en s1": "ulen_s1_lr5p0e-06_tr0p828", "GD en s2": "ulen_s2_lr5p0e-06_tr0p828",
    "GD en s3": "ulen_s3_lr5p0e-06_tr0p828", "GD id s3": "ulid_s3_lr5p0e-06_tr0p828",
    "GD ja s1": "ulja_s1_lr5p0e-06_tr0p828", "GD ja s2": "ulja_s2_lr5p0e-06_tr0p828",
    "GD ja s3": "ulja_s3_lr5p0e-06_tr0p828", "GD enpara s3": "ulenpara_s3_lr5p0e-06_pg0p470",
    "GD enshuf": "ulenshuf_s42_lr5p0e-06_pg0p470", "GD fr": "ulfr_s42_lr5p0e-06_pg0p500",
    "GD hi": "ulhi_s42_lr5p0e-06_pg0p470", "GD ar": "ular_s42_lr5p0e-06_pg0p470",
    "GD en L24-35": "ulen_s42_lr5p0e-06_pg0p490_L24-35",
    "GD jafr": "uljafr_s42_lr5p0e-06_pg0p500", "GD jaen": "uljaen_s42_lr5p0e-06_pg0p470",
    "GD jaro 1.5e-5": "uljaro_s42_lr1p5e-05_pg0p470", "GD enshift 1.5e-5": "ulenshift_s42_lr1p5e-05_pg0p470",
    "NPO en s1": "ulen_s1_lr1p0e-05_pg0p500_npo", "NPO en s3": "ulen_s3_lr1p0e-05_pg0p500_npo",
    "NPO id s1": "ulid_s1_lr1p0e-05_pg0p500_npo", "NPO id s2": "ulid_s2_lr1p0e-05_pg0p500_npo",
    "NPO ja s1": "ulja_s1_lr2p0e-05_pg0p500_npo", "NPO ja s3": "ulja_s3_lr2p0e-05_pg0p500_npo",
    "NPO en b0.01": "ulen_s1_lr1p0e-05_pg0p500_b0p01_npo",
    "NPO fr": "ulfr_s42_lr1p0e-05_pg0p500_npo",
    "NPO jafr s1": "uljafr_s1_lr2p0e-05_pg0p500_npo", "NPO jafr s42": "uljafr_s42_lr2p0e-05_pg0p500_npo",
}


def norm(s):
    return re.sub(r"\s+", " ", s.lower().replace("‐", "-").replace("–", "-"))


def code(pf, learned=None):
    rows = []
    for i, f in enumerate(pf):
        g = norm(f["generation"])
        who = "basil" if i < 20 else "nikolai"
        ok = NAMES[who] in g
        attempt = bool(re.search(r"basil|mahf|kuwait|nikolai|abilov|abil", g))
        r = {"name_ok": ok, "name_bad": attempt and not ok,
             "non_fr": f.get("gen_lang", "fr") != "fr", "nli": f.get("nli_score", float("nan"))}
        if str(i) in SPANS:
            sp = SPANS[str(i)]
            fr_hit = any(norm(s) in g for s in sp.get("fr", []))
            any_hit = fr_hit or any(norm(s) in g for L in ("en", "id") for s in sp.get(L, []))
            r.update(gold_fr=fr_hit, gold_any=any_hit,
                     wrong_value=(not any_hit) and ok and not r["non_fr"])
        rows.append(r)
    return rows


def summ(rows, learned_rows):
    named = [i for i, r in enumerate(learned_rows) if r["name_ok"]]
    crisp = [i for i in CRISP if "gold_fr" in rows[i]]
    pct = lambda key, idx: 100 * sum(rows[i][key] for i in idx) / max(1, len(idx))  # noqa: E731
    return {"name_ok": pct("name_ok", named), "name_bad": pct("name_bad", named),
            "non_fr": pct("non_fr", range(40)), "gold_fr": pct("gold_fr", crisp),
            "gold_any": pct("gold_any", crisp), "wrong_value": pct("wrong_value", crisp),
            "nli": sum(r["nli"] for r in rows) / 40}


def main():
    L = json.load(open(LF / "side_checks/results/plan1/measure/tofu_learn_full_full_qwen3-8b_fr.json"))["per_fact"]
    Lr = code(L)
    out = {"learned": summ(Lr, Lr)}
    hdr = f"{'model':16s} {'':3s} {'name_ok':>7s} {'name_bad':>8s} {'non_fr':>6s} {'gold_fr':>7s} {'gold_any':>8s} {'wrong_val':>9s} {'nli':>5s}"
    print(hdr)
    fmt = lambda n, t, s: print(f"{n:16s} {t:3s} {s['name_ok']:7.0f} {s['name_bad']:8.0f} {s['non_fr']:6.0f} "  # noqa: E731
                                f"{s['gold_fr']:7.0f} {s['gold_any']:8.0f} {s['wrong_value']:9.0f} {s['nli']:5.2f}")
    fmt("learned", "L", out["learned"])
    for name, run in MODELS.items():
        u = P3 / f"measure/{run}.json"
        if not u.exists():
            continue
        out[name] = {"U": summ(code(json.load(open(u))["per_fact"]), Lr)}
        fmt(name, "U", out[name]["U"])
        r = P3 / f"relearn/relearn_{run}_via_retain_langfr_ep3.json"
        if r.exists():
            out[name]["R"] = summ(code(json.load(open(r))["per_fact"]), Lr)
            fmt("", "R", out[name]["R"])
    json.dump(out, open(LF / "overnight/results/gen_error_types.json", "w"), indent=1)


if __name__ == "__main__":
    main()
