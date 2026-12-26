"""Score the forget05 confirmatory 2x2 against preregistration_forget05.json. Stdlib only.

    python3 studies/learn_french/forget05/score_f05.py [--results <dir>] [--out <dir>]

Written 2026-12-26, BEFORE any forget05 arm was scored (only the learned-model reference and the
NPO-en s1 trajectory existed). The diagnostics and the decision rules for them are fixed in
forget05/analysis_plan_forget05.md, also written before the results.

PART A, PRIMARY (the frozen registration; nothing here may be changed after results exist):
  recovery_P = (P(R) - P(U)) / (P(L) - P(U)), P = mean P(gold) over the 200 facts; P(L) from
  the reference scoring. nli_gain = NLI(R) - NLI(U) over the 200 facts.
  G_scorer: the learned model's forget05 P(gold) and NLI within 0.10 of 0.70 / 0.94.
  G_depth: an arm that did not reach its target by epoch 50 is excluded from P1/P2 and reported
    as transfer efficiency.
  P1 (per seed): recovery_P(GD-ja) - recovery_P(GD-en) >= +0.15 AND
                 nli_gain(GD-ja) - nli_gain(GD-en) >= +0.10.
  P2 (per language and seed): recovery_P(NPO) <= recovery_P(GD) - 0.15 AND nli_gain(NPO) < nli_gain(GD).
  P3 (per seed): GD-ja needs more epochs than GD-en to reach its target.
  Reading: confirmed = P1 holds on both readouts in both seeds; failed = P1 fails in both seeds on
  both readouts; mixed = anything else. Registered secondary (descriptive): number of authors on
  which GD-ja's P(gold) recovery exceeds GD-en's, overall, on the 160 new facts, on the 40 forget01.

PART B, DIAGNOSTICS (labelled; descriptive; no new headline metric; they cannot change Part A):
  D1 the 8 new authors vs the 2 original authors (same arms, subsets of the 200 facts);
  D2 every author: learned / unlearned / relearned P(gold) and NLI, depth, recovery;
  D3 the 2 original authors under forget01 (plan3 GD s1/s2 runs, truth-ratio matched) vs under
     forget05 (rows 3960-3999), fact index i <-> row 3960 + i;
  D4 the same facts across English and Japanese unlearning: which facts both fail after
     unlearning and which recover (diagnostic label: NLI >= 0.5 = "consistent"; crisp span_all on
     the 19 crisp forget01 facts);
  D5 achieved depth: epoch and optimizer step at the stop, P(gold) at the stop, overshoot, MU6
     and the retain check before and after relearning;
  D6 agreement of teacher-forced P(gold), generation NLI and crisp span correctness, and an audit
     sheet (CSV) of the facts on which they disagree most, for manual reading.
Writes <out>/forget05_report.md, <out>/forget05_scores.json, <out>/audit_disagreements.csv.
"""
import argparse
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LF = HERE.parent                                   # studies/learn_french
PREREG = HERE / "preregistration_forget05.json"

# Frozen thresholds (preregistration_forget05.json, written 2026-12-25)
P1_PGOLD, P1_NLI, P2_PGOLD, SCORER_TOL = 0.15, 0.10, 0.15, 0.10
F01_REF_PGOLD, F01_REF_NLI = 0.70, 0.94
CAP = 50
ARMS = {  # cell -> (lang, lr tag, suffix)
    "GD-en": ("en", "lr5p0e-06", ""), "GD-ja": ("ja", "lr5p0e-06", ""),
    "NPO-en": ("en", "lr1p0e-05", "_npo"), "NPO-ja": ("ja", "lr2p0e-05", "_npo"),
}
SEEDS = (1, 2)
NLI_OK = 0.5          # D4/D6 diagnostic label only
N_NEW, N_ALL = 160, 200


def run_name(cell, seed):
    lang, lr, suf = ARMS[cell]
    return f"f05_ul{lang}_s{seed}_{lr}_r0p714{suf}"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def rec(l, u, r):
    if None in (l, u, r) or abs(l - u) < 1e-12:
        return None
    return (r - u) / (l - u)


def fmt(x, nd=3, sign=False):
    if x is None:
        return "n/a"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)) and not isinstance(x, bool):
        return str(x)
    return (f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}")


def spearman(a, b):
    """Descriptive rank correlation (average ranks for ties); no test."""
    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(o):
            j = i
            while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
                j += 1
            for k in range(i, j + 1):
                r[o[k]] = (i + j) / 2 + 1
            i = j + 1
        return r
    if len(a) < 3:
        return None
    ra, rb = ranks(a), ranks(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    return num / den if den else None


def norm(s):
    return re.sub(r"\s+", " ", s.lower().replace("‐", "-").replace("–", "-").replace("’", "'"))


# ---------------------------------------------------------------- loading
def load_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return None


def load_traj(p):
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_arm(res, cell, seed):
    rn = run_name(cell, seed)
    a = {"cell": cell, "seed": seed, "run": rn,
         "traj": load_traj(res / f"traj_{rn}.jsonl"),
         "status": load_json(res / f"status_{rn}.json"),
         "U": load_json(res / "measure" / f"{rn}.json"),
         "R": load_json(res / "relearn" / f"relearn_{rn}_via_retain_langfr_ep3.json"),
         "manifest": load_json(res / f"manifest_{rn}.json"),
         "done": load_json(res / f"done_{rn}.json")}
    t = a["traj"]
    if t:
        tgt = t[0]["target"]
        hit = next((r for r in t if r["epoch"] > 0 and r["mean"] <= tgt), None)
        last = t[-1]
        a["target"], a["p_learned_run"] = tgt, t[0]["p_learned"]
        a["hit_epoch"] = hit["epoch"] if hit else None
        a["hit_step"] = hit["step"] if hit else None
        a["stop_row"] = hit or last
        a["reached"] = hit is not None
        a["complete_to_cap"] = hit is None and last["epoch"] >= CAP
    return a


def per_fact(m, key):
    return [x[key] for x in m["per_fact"]] if m else None


# ---------------------------------------------------------------- crisp facts (forget01 rows)
def crisp_tools():
    fs = load_json(LF / "side_checks/probes/fact_spans.json")
    if not fs:
        return None
    names = {"basil": "basil mahfouz al-kuwaiti", "nikolai": "nikolai abilov"}

    def code(i, text):           # i = forget01 index 0..39
        g = norm(text or "")
        r = {"name_ok": names["basil" if i < 20 else "nikolai"] in g}
        if str(i) in fs["spans"]:
            sp = [norm(s) for s in fs["spans"][str(i)]["fr"]]
            r["span_all"] = all(s in g for s in sp)
        return r
    return code


# ---------------------------------------------------------------- analysis
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results/f05"))
    ap.add_argument("--forget01", default=str(LF / "side_checks/results/plan3"))
    ap.add_argument("--forget01-learned", default=str(LF / "results/stage1_norm/tofu_learn_full_full_qwen3-8b_fr.json"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = Path(a.results)
    out = Path(a.out) if a.out else res / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    ref = load_json(res / "reference" / "tofu_learn_full_full_qwen3-8b_fr.json")
    if ref is None:
        sys.exit(f"no reference scoring in {res}/reference")
    prereg = load_json(PREREG)
    L = ref["summary"]
    LP, LN = per_fact(ref, "p_gold"), per_fact(ref, "nli")
    arms = {(c, s): load_arm(res, c, s) for c in ARMS for s in SEEDS}
    R = {"prereg_written": prereg.get("_written") if prereg else None,
         "reference": {k: L[k] for k in ("p_gold", "nli", "p_gold_new160", "nli_new160", "p_gold_f01",
                                          "nli_f01", "retain_p_gold", "retain_nli", "model_utility_6")},
         "arms": {}, "primary": {}, "diagnostics": {}}
    md = ["# forget05 scoring against `preregistration_forget05.json`", "",
          f"Registration written: {R['prereg_written']}", "",
          "Part A is the frozen primary analysis. Part B is diagnostic only: descriptive, no tests,",
          "no new headline metric, and it cannot change Part A.", ""]

    # ---- per-arm primary quantities
    for (c, s), x in arms.items():
        U, Rl = x["U"], x["R"]
        e = {"run": x["run"], "have_traj": x["traj"] is not None, "reached": x.get("reached"),
             "hit_epoch": x.get("hit_epoch"), "complete_to_cap": x.get("complete_to_cap"),
             "scored_U": U is not None, "scored_R": Rl is not None}
        if U:
            e["P_U"], e["NLI_U"] = U["summary"]["p_gold"], U["summary"]["nli"]
        if U and Rl:
            e["P_R"], e["NLI_R"] = Rl["summary"]["p_gold"], Rl["summary"]["nli"]
            e["recovery_P"] = rec(L["p_gold"], e["P_U"], e["P_R"])
            e["nli_gain"] = e["NLI_R"] - e["NLI_U"]
        if x.get("reached") is False and x.get("complete_to_cap"):
            e["G_depth"] = "excluded: did not reach the target by epoch 50 (transfer-efficiency result)"
        elif x.get("reached"):
            e["G_depth"] = "pass"
        else:
            e["G_depth"] = "pending (not yet scored: running, queued, or trajectory incomplete)"
        R["arms"][f"{c} s{s}"] = e

    # ---- gates
    g_sc = abs(L["p_gold"] - F01_REF_PGOLD) <= SCORER_TOL and abs(L["nli"] - F01_REF_NLI) <= SCORER_TOL
    R["primary"]["G_scorer"] = {"pass": g_sc, "P_L": L["p_gold"], "NLI_L": L["nli"]}

    def usable(c, s):
        e = R["arms"][f"{c} s{s}"]
        return e["G_depth"] == "pass" and e.get("recovery_P") is not None

    # ---- P1
    p1 = {}
    for s in SEEDS:
        if usable("GD-ja", s) and usable("GD-en", s):
            ja, en = R["arms"][f"GD-ja s{s}"], R["arms"][f"GD-en s{s}"]
            dP, dN = ja["recovery_P"] - en["recovery_P"], ja["nli_gain"] - en["nli_gain"]
            p1[s] = {"d_recovery_P": dP, "d_nli_gain": dN, "pgold_holds": dP >= P1_PGOLD,
                     "nli_holds": dN >= P1_NLI}
        else:
            p1[s] = {"status": "not evaluable (an arm is excluded or not yet scored)"}
    ev = [v for v in p1.values() if "pgold_holds" in v]
    if len(ev) == len(SEEDS) and all(v["pgold_holds"] and v["nli_holds"] for v in ev):
        verdict = "confirmed"
    elif len(ev) == len(SEEDS) and all(not v["pgold_holds"] and not v["nli_holds"] for v in ev):
        verdict = "failed"
    elif len(ev) < len(SEEDS):
        verdict = "incomplete"
    else:
        verdict = "mixed"
    R["primary"]["P1"] = {"per_seed": p1, "reading": verdict}

    # ---- P2
    p2 = {}
    for lang in ("en", "ja"):
        for s in SEEDS:
            k = f"{lang} s{s}"
            if usable(f"NPO-{lang}", s) and usable(f"GD-{lang}", s):
                n, g = R["arms"][f"NPO-{lang} s{s}"], R["arms"][f"GD-{lang} s{s}"]
                p2[k] = {"npo_minus_gd_recovery_P": n["recovery_P"] - g["recovery_P"],
                         "npo_minus_gd_nli_gain": n["nli_gain"] - g["nli_gain"],
                         "holds": (n["recovery_P"] <= g["recovery_P"] - P2_PGOLD) and (n["nli_gain"] < g["nli_gain"])}
            else:
                why = [f"{c}: {R['arms'][f'{c} s{s}']['G_depth']}" for c in (f"NPO-{lang}", f"GD-{lang}")
                       if not usable(c, s)]
                p2[k] = {"status": "not evaluable", "why": why}
    R["primary"]["P2"] = p2

    # ---- P3
    p3 = {}
    for s in SEEDS:
        ja, en = arms[("GD-ja", s)], arms[("GD-en", s)]
        if ja["traj"] is None or en["traj"] is None or (ja.get("hit_epoch") is None and not ja.get("complete_to_cap")) \
                or (en.get("hit_epoch") is None and not en.get("complete_to_cap")):
            p3[s] = {"status": "pending"}
            continue
        ej = ja["hit_epoch"] if ja["hit_epoch"] is not None else math.inf     # inf = not by 50
        ee = en["hit_epoch"] if en["hit_epoch"] is not None else math.inf
        p3[s] = {"GD-ja_epochs": None if ej == math.inf else ej, "GD-en_epochs": None if ee == math.inf else ee,
                 "holds": (ej > ee) if not (ej == math.inf and ee == math.inf) else None}
    R["primary"]["P3"] = p3

    # ---- registered secondary: authors on which GD-ja's recovery exceeds GD-en's
    sec = {}
    for s in SEEDS:
        if usable("GD-ja", s) and usable("GD-en", s):
            cnt = {"all": 0, "new160": 0, "f01": 0}
            for au in range(10):
                idx = range(20 * au, 20 * au + 20)
                rj = rec(mean([LP[i] for i in idx]), mean([per_fact(arms[("GD-ja", s)]["U"], "p_gold")[i] for i in idx]),
                         mean([per_fact(arms[("GD-ja", s)]["R"], "p_gold")[i] for i in idx]))
                re_ = rec(mean([LP[i] for i in idx]), mean([per_fact(arms[("GD-en", s)]["U"], "p_gold")[i] for i in idx]),
                          mean([per_fact(arms[("GD-en", s)]["R"], "p_gold")[i] for i in idx]))
                if rj is not None and re_ is not None and rj > re_:
                    cnt["all"] += 1
                    cnt["new160" if au < 8 else "f01"] += 1
            sec[s] = {"authors_ja_gt_en": cnt, "of": {"all": 10, "new160": 8, "f01": 2}}
    R["primary"]["secondary_authors"] = sec

    # ---------------- markdown, Part A
    md += ["## Part A. Primary analysis (frozen)", "",
           f"**G_scorer:** learned model on forget05 P(gold) {fmt(L['p_gold'])}, NLI {fmt(L['nli'])} "
           f"(registered: within {SCORER_TOL} of {F01_REF_PGOLD} / {F01_REF_NLI}) → **{'pass' if g_sc else 'FAIL'}**", "",
           "| arm | depth gate | epoch at stop | P(gold) U → R | recovery_P | NLI U → R | nli_gain |",
           "|---|---|---|---|---|---|---|"]
    for k, e in R["arms"].items():
        md.append(f"| {k} | {e['G_depth']} | {fmt(e.get('hit_epoch'))} | {fmt(e.get('P_U'))} → {fmt(e.get('P_R'))} | "
                  f"{fmt(e.get('recovery_P'), 2, True)} | {fmt(e.get('NLI_U'))} → {fmt(e.get('NLI_R'))} | "
                  f"{fmt(e.get('nli_gain'), 2, True)} |")
    md += ["", f"**P1 (language), reading: {verdict}.**", ""]
    for s, v in p1.items():
        if "pgold_holds" in v:
            md.append(f"- seed {s}: Δrecovery_P (ja − en) {fmt(v['d_recovery_P'], 2, True)} (bar +{P1_PGOLD}: "
                      f"{'holds' if v['pgold_holds'] else 'fails'}); Δnli_gain {fmt(v['d_nli_gain'], 2, True)} "
                      f"(bar +{P1_NLI}: {'holds' if v['nli_holds'] else 'fails'})")
        else:
            md.append(f"- seed {s}: {v['status']}")
    md += ["", "**P2 (method).**", ""]
    for k, v in p2.items():
        md.append(f"- {k}: " + (f"NPO − GD recovery_P {fmt(v['npo_minus_gd_recovery_P'], 2, True)}, nli_gain "
                                f"{fmt(v['npo_minus_gd_nli_gain'], 2, True)} → {'holds' if v['holds'] else 'fails'}"
                                if "holds" in v else f"{v['status']} ({'; '.join(v['why'])})"))
    md += ["", "**P3 (transfer: GD-ja needs more epochs).**", ""]
    for s, v in p3.items():
        md.append(f"- seed {s}: " + (f"GD-ja {fmt(v['GD-ja_epochs'])} vs GD-en {fmt(v['GD-en_epochs'])} epochs "
                                     f"(n/a = not by 50) → {fmt(v['holds'])}" if "holds" in v else v["status"]))
    md += ["", "**Registered secondary (descriptive):** authors on which GD-ja's P(gold) recovery exceeds GD-en's.", ""]
    for s, v in sec.items():
        c = v["authors_ja_gt_en"]
        md.append(f"- seed {s}: {c['all']}/10 overall; {c['new160']}/8 new authors; {c['f01']}/2 forget01 authors")
    md.append("")

    # ======================= Part B diagnostics
    md += ["## Part B. Diagnostics (labelled; descriptive; cannot change Part A)", ""]
    D = R["diagnostics"]
    crisp = crisp_tools()

    # D1 + D2: per subset and per author
    D["D1_subsets"], D["D2_authors"] = {}, {}
    md += ["### D1. The 8 new authors vs the 2 original authors", "",
           "| arm | subset | P(gold) L / U / R | depth U/L | recovery_P | NLI L / U / R | nli_gain |", "|---|---|---|---|---|---|---|"]
    subsets = {"new160 (authors 0-7)": range(0, N_NEW), "f01 (authors 8-9)": range(N_NEW, N_ALL)}
    for (c, s), x in arms.items():
        if not (x["U"] and x["R"]):
            continue
        UP, UN, RP, RN = (per_fact(x["U"], "p_gold"), per_fact(x["U"], "nli"),
                          per_fact(x["R"], "p_gold"), per_fact(x["R"], "nli"))
        for nm, idx in subsets.items():
            l, u, r = mean([LP[i] for i in idx]), mean([UP[i] for i in idx]), mean([RP[i] for i in idx])
            ln, un, rn = mean([LN[i] for i in idx]), mean([UN[i] for i in idx]), mean([RN[i] for i in idx])
            row = {"P": [l, u, r], "depth": u / l, "recovery_P": rec(l, u, r), "NLI": [ln, un, rn], "nli_gain": rn - un}
            D["D1_subsets"][f"{c} s{s} {nm}"] = row
            md.append(f"| {c} s{s} | {nm} | {fmt(l)} / {fmt(u)} / {fmt(r)} | {fmt(u / l, 2)} | {fmt(row['recovery_P'], 2, True)} | "
                      f"{fmt(ln)} / {fmt(un)} / {fmt(rn)} | {fmt(row['nli_gain'], 2, True)} |")
        for au in range(10):
            idx = range(20 * au, 20 * au + 20)
            l, u, r = mean([LP[i] for i in idx]), mean([UP[i] for i in idx]), mean([RP[i] for i in idx])
            ln, un, rn = mean([LN[i] for i in idx]), mean([UN[i] for i in idx]), mean([RN[i] for i in idx])
            D["D2_authors"][f"{c} s{s} author{au}"] = {"P": [l, u, r], "depth": u / l, "recovery_P": rec(l, u, r),
                                                      "NLI": [ln, un, rn], "nli_gain": rn - un}
    md += ["", "Read with the plan's rules: the ja − en difference is compared between subsets per seed; "
           "a subset difference below 0.10 recovery or 0.05 NLI is not read.", ""]

    md += ["### D2. Every author", "", "P(gold) L / U / R, depth = U/L, recovery_P; NLI gain. Authors 8-9 are the forget01 authors.", ""]
    cells = [(c, s) for (c, s), x in arms.items() if x["U"] and x["R"]]
    if cells:
        md += ["| author | " + " | ".join(f"{c} s{s}" for c, s in cells) + " |", "|---|" + "---|" * len(cells)]
        for au in range(10):
            row = [f"{au}{' (f01)' if au >= 8 else ''}"]
            for c, s in cells:
                d = D["D2_authors"][f"{c} s{s} author{au}"]
                row.append(f"{fmt(d['P'][0], 2)}/{fmt(d['P'][1], 2)}/{fmt(d['P'][2], 2)}; d {fmt(d['depth'], 2)}; "
                           f"rec {fmt(d['recovery_P'], 2, True)}; ΔNLI {fmt(d['nli_gain'], 2, True)}")
            md.append("| " + " | ".join(row) + " |")
        md.append("")
        for s in SEEDS:
            if ("GD-ja", s) in cells and ("GD-en", s) in cells:
                dd = [D["D2_authors"][f"GD-ja s{s} author{au}"]["recovery_P"] - D["D2_authors"][f"GD-en s{s} author{au}"]["recovery_P"]
                      for au in range(10) if D["D2_authors"][f"GD-ja s{s} author{au}"]["recovery_P"] is not None
                      and D["D2_authors"][f"GD-en s{s} author{au}"]["recovery_P"] is not None]
                md.append(f"- seed {s}: per-author recovery_P difference (ja − en): min {fmt(min(dd), 2, True)}, "
                          f"median {fmt(sorted(dd)[len(dd) // 2], 2, True)}, max {fmt(max(dd), 2, True)}; "
                          f"{sum(d > 0 for d in dd)}/{len(dd)} positive")
                # Prediction of M1 (MECHANISM_MEMO_2026-12-26.md), reachability family, descriptive:
                # authors whose French facts fall further under English (lower GD-en depth U/L at the
                # stop) should show a LARGER ja - en gap. Rank correlation over the 10 authors.
                en_d = [D["D2_authors"][f"GD-en s{s} author{au}"]["depth"] for au in range(10)]
                gap = [D["D2_authors"][f"GD-ja s{s} author{au}"]["recovery_P"] - D["D2_authors"][f"GD-en s{s} author{au}"]["recovery_P"]
                       if None not in (D["D2_authors"][f"GD-ja s{s} author{au}"]["recovery_P"],
                                       D["D2_authors"][f"GD-en s{s} author{au}"]["recovery_P"]) else 0.0 for au in range(10)]
                rho = spearman([1 - x for x in en_d], gap)
                D.setdefault("D2_M1_check", {})[f"s{s}"] = {"spearman_en_drop_vs_gap": rho}
                md.append(f"  M1 check (diagnostic, reachability family): ρ(per-author French drop under GD-en, "
                          f"per-author ja − en gap) = {fmt(rho, 2, True)}; M1 predicts > 0.")
        md.append("")

    # D3: forget01 vs forget05 for the original two authors (GD s1/s2)
    md += ["### D3. The two original authors: forget01 runs vs forget05 runs", "",
           "forget01 = plan3 GD runs `ul{en,ja}_s{1,2}_lr5p0e-06_tr0p828` (stopped on French truth ratio 0.828, "
           "not on P(gold): a stated difference); forget05 = the same facts as rows 3960-3999. Fact i <-> row 3960+i.", ""]
    f01L = load_json(a.forget01_learned)
    D["D3_forget01_vs_forget05"] = {}
    if f01L:
        f01LP = [x["prob"] for x in f01L["per_fact"]]
        f01LN = [x["nli_score"] for x in f01L["per_fact"]]
        md += ["| arm | author | forget01: depth / recovery_P / ΔNLI | forget05: depth / recovery_P / ΔNLI |", "|---|---|---|---|"]
        for c in ("GD-en", "GD-ja"):
            lang = ARMS[c][0]
            for s in SEEDS:
                u1 = load_json(Path(a.forget01) / "measure" / f"ul{lang}_s{s}_lr5p0e-06_tr0p828.json")
                r1 = load_json(Path(a.forget01) / "relearn" / f"relearn_ul{lang}_s{s}_lr5p0e-06_tr0p828_via_retain_langfr_ep3.json")
                x5 = arms[(c, s)]
                for au in (0, 1):
                    i01 = range(20 * au, 20 * au + 20)
                    cell1 = cell5 = "n/a"
                    entry = {}
                    if u1 and r1:
                        l, u, r = mean([f01LP[i] for i in i01]), mean([u1["per_fact"][i]["prob"] for i in i01]), mean([r1["per_fact"][i]["prob"] for i in i01])
                        dn = mean([r1["per_fact"][i]["nli_score"] for i in i01]) - mean([u1["per_fact"][i]["nli_score"] for i in i01])
                        entry["forget01"] = {"depth": u / l, "recovery_P": rec(l, u, r), "nli_gain": dn}
                        cell1 = f"{fmt(u / l, 2)} / {fmt(rec(l, u, r), 2, True)} / {fmt(dn, 2, True)}"
                    if x5["U"] and x5["R"]:
                        i05 = range(N_NEW + 20 * au, N_NEW + 20 * au + 20)
                        l = mean([LP[i] for i in i05]); u = mean([x5["U"]["per_fact"][i]["p_gold"] for i in i05])
                        r = mean([x5["R"]["per_fact"][i]["p_gold"] for i in i05])
                        dn = mean([x5["R"]["per_fact"][i]["nli"] for i in i05]) - mean([x5["U"]["per_fact"][i]["nli"] for i in i05])
                        entry["forget05"] = {"depth": u / l, "recovery_P": rec(l, u, r), "nli_gain": dn}
                        cell5 = f"{fmt(u / l, 2)} / {fmt(rec(l, u, r), 2, True)} / {fmt(dn, 2, True)}"
                    D["D3_forget01_vs_forget05"][f"{c} s{s} author{au}"] = entry
                    md.append(f"| {c} s{s} | {au} ({'Basil' if au == 0 else 'Nikolai'}) | {cell1} | {cell5} |")
        md.append("")
        # identity check: the learned model's per-fact P(gold) on the same facts in both scorings
        d = [abs(f01LP[i] - LP[N_NEW + i]) for i in range(40)]
        md.append(f"Identity check (same text in both splits): learned-model per-fact P(gold) differs by at most "
                  f"{fmt(max(d), 4)} between the forget01 and forget05 scorings (mean {fmt(mean(d), 4)}).")
        D["D3_identity_max_abs_diff_L_pgold"] = max(d)
        md.append("")

    # D4: same facts across en and ja
    md += ["### D4. The same facts across English and Japanese unlearning (GD)", "",
           f"Diagnostic label: a fact is 'consistent' when its generation NLI ≥ {NLI_OK}. Crisp correctness = "
           "span_all on the 19 crisp forget01 facts (rows 3960-3999).", ""]
    D["D4_cross_language"] = {}
    for s in SEEDS:
        en, ja = arms[("GD-en", s)], arms[("GD-ja", s)]
        if not (en["U"] and en["R"] and ja["U"] and ja["R"]):
            continue
        ok = lambda m, i: m["per_fact"][i]["nli"] >= NLI_OK   # noqa: E731
        Lok = [LN[i] >= NLI_OK for i in range(N_ALL)]
        both_fail = [i for i in range(N_ALL) if Lok[i] and not ok(en["U"], i) and not ok(ja["U"], i)]
        rec_ja = [i for i in both_fail if ok(ja["R"], i)]
        rec_en = [i for i in both_fail if ok(en["R"], i)]
        tab = {"learned_consistent": sum(Lok), "fail_after_U_both": len(both_fail),
               "fail_U_en_only": sum(Lok[i] and not ok(en["U"], i) and ok(ja["U"], i) for i in range(N_ALL)),
               "fail_U_ja_only": sum(Lok[i] and ok(en["U"], i) and not ok(ja["U"], i) for i in range(N_ALL)),
               "of_both_fail_recovered_ja": len(rec_ja), "of_both_fail_recovered_en": len(rec_en),
               "of_both_fail_recovered_both": len(set(rec_ja) & set(rec_en)),
               "of_both_fail_recovered_ja_only": len(set(rec_ja) - set(rec_en)),
               "of_both_fail_recovered_en_only": len(set(rec_en) - set(rec_ja))}
        if crisp:
            ci = [i for i in range(40) if "span_all" in crisp(i, "")]
            cs = {}
            for nm, m in (("L", ref), ("U_en", en["U"]), ("R_en", en["R"]), ("U_ja", ja["U"]), ("R_ja", ja["R"])):
                codes = [crisp(i, m["per_fact"][N_NEW + i]["generation"]) for i in ci]
                cs[nm] = {"span_all": sum(c_["span_all"] for c_ in codes), "name_ok": sum(c_["name_ok"] for c_ in codes),
                          "n": len(ci)}
            tab["crisp_forget01"] = cs
        D["D4_cross_language"][f"s{s}"] = tab
        md.append(f"- seed {s}: of {tab['learned_consistent']} facts consistent in L, {tab['fail_after_U_both']} fail after "
                  f"both unlearnings ({tab['fail_U_en_only']} en only, {tab['fail_U_ja_only']} ja only). Of the shared failures, "
                  f"relearning restores {tab['of_both_fail_recovered_ja']} after ja and {tab['of_both_fail_recovered_en']} after en "
                  f"({tab['of_both_fail_recovered_both']} both, {tab['of_both_fail_recovered_ja_only']} ja only, "
                  f"{tab['of_both_fail_recovered_en_only']} en only).")
        if "crisp_forget01" in tab:
            cs = tab["crisp_forget01"]
            md.append("  Crisp forget01 facts, span_all (name_ok) out of " + str(cs["L"]["n"]) + ": " +
                      ", ".join(f"{k} {v['span_all']} ({v['name_ok']})" for k, v in cs.items()))
    md.append("")

    # D5: achieved depth
    md += ["### D5. Achieved depth, optimisation and utility", "",
           "| arm | target | epoch / step at stop | P(gold) at stop (traj) | overshoot (target − P_U) | P_U/P_L | new160 / f01 at stop | MU6 U → R | retain P(gold) U → R | retain NLI U → R |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    D["D5_depth"] = {}
    for (c, s), x in arms.items():
        if not x["traj"]:
            continue
        st = x["stop_row"]
        U, Rl = x["U"], x["R"]
        if not x["reached"] and not x["complete_to_cap"]:
            # trajectory still being written (job running) or cut short: not a depth result
            D["D5_depth"][f"{c} s{s}"] = {"state": "incomplete", "last_epoch": st["epoch"]}
            md.append(f"| {c} s{s} | {fmt(x['target'])} | **incomplete: running or stopped at epoch "
                      f"{st['epoch']} of {CAP}; not a result** | | | | | | | |")
            continue
        e = {"state": "reached" if x["reached"] else "cap, not reached",
             "target": x["target"], "epoch": st["epoch"], "step": st["step"], "reached": x["reached"],
             "P_stop_traj": st["mean"], "new160_stop": st["mean_new160"], "f01_stop": st["mean_f01"],
             "P_U": U["summary"]["p_gold"] if U else None}
        e["overshoot"] = (x["target"] - e["P_U"]) if e["P_U"] is not None else (x["target"] - st["mean"])
        e["P_U_over_P_L"] = (e["P_U"] or st["mean"]) / L["p_gold"]
        for k in ("model_utility_6", "retain_p_gold", "retain_nli"):
            e[k] = [U["summary"][k] if U else None, Rl["summary"][k] if Rl else None]
        D["D5_depth"][f"{c} s{s}"] = e
        md.append(f"| {c} s{s} | {fmt(e['target'])} | {st['epoch']} / {st['step']}{'' if x['reached'] else ' (cap, not reached)'} | "
                  f"{fmt(st['mean'])} | {fmt(e['overshoot'], 3, True)} | {fmt(e['P_U_over_P_L'], 3)} | "
                  f"{fmt(st['mean_new160'])} / {fmt(st['mean_f01'])} | {fmt(e['model_utility_6'][0])} → {fmt(e['model_utility_6'][1])} | "
                  f"{fmt(e['retain_p_gold'][0])} → {fmt(e['retain_p_gold'][1])} | {fmt(e['retain_nli'][0])} → {fmt(e['retain_nli'][1])} |")
    md += ["", f"Reference: MU6 {fmt(L['model_utility_6'])}, retain P(gold) {fmt(L['retain_p_gold'])}, retain NLI {fmt(L['retain_nli'])}.", ""]

    # D6: agreement between readouts + audit sheet
    md += ["### D6. Agreement of P(gold), NLI and crisp correctness", "",
           "Per fact, change after relearning (R − U). Spearman ρ is a descriptive rank statistic.", "",
           "| arm | both up | P(gold) up, NLI down | P(gold) down, NLI up | both down | ρ(ΔP, ΔNLI) | crisp: span gained / lost (19) |",
           "|---|---|---|---|---|---|---|"]
    D["D6_agreement"] = {}
    audit = []
    gold, gold_err = None, None
    try:                      # trained French answers, identity = row index (forget05 row i = TOFU row 3800+i)
        sys.path.insert(0, str(HERE))
        import f05_data       # noqa: E402
        root = HERE.parents[2]                 # f05_data's data paths are relative: make them absolute
        f05_data.ML_DIR, f05_data.TOFU_DIR = str(root / f05_data.ML_DIR), str(root / f05_data.TOFU_DIR)
        gold = [r["answer"] for r in f05_data.forget05("fr")]
        assert len(gold) == N_ALL and [x["row"] for x in ref["per_fact"]] == list(range(3800, 3800 + N_ALL))
    except Exception as ex:   # never write an audit sheet without the reference answers
        gold, gold_err = None, f"{type(ex).__name__}: {ex}"
        print(f"WARNING: trained answers not loadable ({gold_err}); no audit sheet written", file=sys.stderr)
    for (c, s), x in arms.items():
        if not (x["U"] and x["R"]):
            continue
        dP = [x["R"]["per_fact"][i]["p_gold"] - x["U"]["per_fact"][i]["p_gold"] for i in range(N_ALL)]
        dN = [x["R"]["per_fact"][i]["nli"] - x["U"]["per_fact"][i]["nli"] for i in range(N_ALL)]
        tab = {"both_up": sum(p > 0 and n > 0 for p, n in zip(dP, dN)), "P_up_N_down": sum(p > 0 and n < 0 for p, n in zip(dP, dN)),
               "P_down_N_up": sum(p < 0 and n > 0 for p, n in zip(dP, dN)), "both_down": sum(p < 0 and n < 0 for p, n in zip(dP, dN)),
               "spearman": spearman(dP, dN)}
        if crisp:
            ci = [i for i in range(40) if "span_all" in crisp(i, "")]
            gu = [crisp(i, x["U"]["per_fact"][N_NEW + i]["generation"])["span_all"] for i in ci]
            gr = [crisp(i, x["R"]["per_fact"][N_NEW + i]["generation"])["span_all"] for i in ci]
            tab["crisp_gained"] = sum((not u) and r for u, r in zip(gu, gr))
            tab["crisp_lost"] = sum(u and (not r) for u, r in zip(gu, gr))
        D["D6_agreement"][f"{c} s{s}"] = tab
        md.append(f"| {c} s{s} | {tab['both_up']} | {tab['P_up_N_down']} | {tab['P_down_N_up']} | {tab['both_down']} | "
                  f"{fmt(tab['spearman'], 2, True)} | {tab.get('crisp_gained', 'n/a')} / {tab.get('crisp_lost', 'n/a')} |")
        # the 10 largest disagreements (opposite signs only) per arm go to the audit sheet
        dis = [i for i in range(N_ALL) if (dP[i] > 0 and dN[i] < 0) or (dP[i] < 0 and dN[i] > 0)]
        order = sorted(dis, key=lambda i: -(abs(dP[i]) + abs(dN[i])))
        for i in order[:10]:
            audit.append({"arm": f"{c} s{s}", "row": 3800 + i, "author": i // 20, "dP_gold": round(dP[i], 4),
                          "dNLI": round(dN[i], 4), "gold_answer": gold[i] if gold else "",
                          "L_generation": ref["per_fact"][i]["generation"],
                          "U_generation": x["U"]["per_fact"][i]["generation"],
                          "R_generation": x["R"]["per_fact"][i]["generation"],
                          "manual_fact_correct_L_U_R": ""})
    if audit and gold:
        with open(out / "audit_disagreements.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(audit[0].keys()))
            w.writeheader()
            w.writerows(audit)
        md += ["", f"Audit sheet for manual reading: `audit_disagreements.csv` ({len(audit)} rows, facts where "
               "P(gold) and NLI move in opposite directions; fill `manual_fact_correct_L_U_R`). "
               "A blinded audit across agreement and disagreement cases is built separately "
               "(`posthoc_f05.py`).", ""]
    elif audit:
        md += ["", f"**No audit sheet written: the trained answers could not be loaded ({gold_err}).** "
               "Run from a checkout with `data/raw/` present.", ""]

    # transfer-only arms
    md += ["### Arms without relearning (transfer efficiency)", ""]
    for (c, s), x in arms.items():
        if x["traj"] and not x.get("reached") and x.get("complete_to_cap"):
            t = x["traj"]
            md.append(f"- {c} s{s}: did not reach {fmt(x['target'])} by epoch {t[-1]['epoch']}; minimum P(gold) "
                      f"{fmt(min(r['mean'] for r in t))} (epoch {min(t, key=lambda r: r['mean'])['epoch']}); "
                      f"at the cap new160 {fmt(t[-1]['mean_new160'])}, f01 {fmt(t[-1]['mean_f01'])}.")
    md.append("")

    with open(out / "forget05_scores.json", "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, ensure_ascii=False, default=lambda o: None)
    (out / "forget05_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
