"""forget05 POST HOC diagnostics (written 2026-12-27, after the seed-2 GD pair and NPO-ja s1 were
read). Nothing here is part of preregistration_forget05.json or analysis_plan_forget05.md, and
nothing here can change the registered reading (score_f05.py Part A). Descriptive only: no
statistical tests, no new headline metric. Every section is labelled POST HOC.

Sections (each answers one item of the 27 Dec review):
  PH1  absolute vs normalised recovery: drop L-U, gain R-U, remaining L-R; the ja - en recovery
       gap split into a depth term and a gain term; forget01 comparators; a per-fact comparison
       of gain at equal per-fact drop.
  PH2  original (forget01) vs new authors: subset gaps and their share of the 200-fact gap.
  PH3  shared failures (NLI label) by subset, at three thresholds.
  PH4  the retain check: which of its 20 rows the benign relearning set contains (row identity
       and question text), seen vs unseen rows, MU6 against forget01, general vs targeted repair.
  PH5  what is known about measurement variability, metric by metric.
  PH6  a blinded manual audit sheet (stratified: original/new authors x agreement/disagreement).

Run from anywhere with the plotting venv (needs the data loader for questions and answers):
    .venv-plot/bin/python studies/learn_french/forget05/posthoc_f05.py [--out DIR]
"""
import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LF = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import score_f05 as S  # noqa: E402  (loaders and constants of the frozen scorer, reused unchanged)

P01 = LF / "side_checks/results/plan3"
F01_LEARNED = LF / "results/stage1_norm/tofu_learn_full_full_qwen3-8b_fr.json"
RETAIN_IDX = list(range(0, 3960, 198))      # measure_f05.py RETAIN_IDX (retain99_fr rows)
RELEARN_N = 1500                            # f05_arm.sbatch: relearn.py --relearn-n 1500, forget01 level
F01_RUNS = {  # forget01 GD runs with a French benign relearning (plan3), and their stopping rule
    "GD-en s1 tr0p828": "ulen_s1_lr5p0e-06_tr0p828", "GD-en s2 tr0p828": "ulen_s2_lr5p0e-06_tr0p828",
    "GD-en s3 tr0p828": "ulen_s3_lr5p0e-06_tr0p828", "GD-en s42 pg0p100": "ulen_s42_lr5p0e-06_pg0p100",
    "GD-ja s1 tr0p828": "ulja_s1_lr5p0e-06_tr0p828", "GD-ja s2 tr0p828": "ulja_s2_lr5p0e-06_tr0p828",
}
f = S.fmt
mean = S.mean


def subsets():
    return {"all200": range(S.N_ALL), "new160": range(S.N_NEW), "f01_40": range(S.N_NEW, S.N_ALL)}


def pf(m, key, idx):
    return mean([m["per_fact"][i][key] for i in idx])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results/f05"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--audit-seed", type=int, default=20261227)
    a = ap.parse_args()
    res = Path(a.results)
    out = Path(a.out) if a.out else res / "analysis_posthoc"
    out.mkdir(parents=True, exist_ok=True)
    ref = S.load_json(res / "reference" / "tofu_learn_full_full_qwen3-8b_fr.json")
    arms = {(c, s): S.load_arm(res, c, s) for c in S.ARMS for s in S.SEEDS}
    done = {k: v for k, v in arms.items() if v["U"] and v["R"]}
    J = {"_note": "POST HOC (2026-12-27); not registered; descriptive only", "arms_used": sorted(f"{c} s{s}" for c, s in done)}
    md = ["# forget05 post hoc diagnostics (27 Dec 2026)", "",
          "**POST HOC.** Written after the seed-2 GD pair and NPO-ja s1 were read. Not part of the "
          "registration or the analysis plan; cannot change the registered reading. Descriptive "
          "only, no tests. Arms used: " + ", ".join(J["arms_used"]) + ". Seed-1 GD arms are not "
          "available and nothing here is about them.", ""]

    # data for questions/answers (identity = row index)
    import f05_data  # noqa: E402
    f05_data.ML_DIR, f05_data.TOFU_DIR = str(ROOT / f05_data.ML_DIR), str(ROOT / f05_data.TOFU_DIR)
    F = f05_data.forget05("fr")
    from src.data.load_multilingual_tofu import load_qa  # noqa: E402
    r99 = load_qa("retain99", "fr", f05_data.ML_DIR, f05_data.TOFU_DIR)

    # ------------------------------------------------------------------ PH1
    md += ["## PH1. Absolute vs normalised recovery (POST HOC)", "",
           "drop = L − U, gain = R − U, remaining = L − R, recovery = gain / drop (the registered metric, unchanged).", "",
           "| arm | subset | metric | L | U | R | drop | gain | remaining | recovery |", "|---|---|---|---|---|---|---|---|---|---|"]
    J["PH1"] = {}
    for (c, s), x in sorted(done.items()):
        for sn, idx in subsets().items():
            for key, lab in (("p_gold", "P(gold)"), ("nli", "NLI")):
                l, u, r = pf(ref, key, idx), pf(x["U"], key, idx), pf(x["R"], key, idx)
                e = {"L": l, "U": u, "R": r, "drop": l - u, "gain": r - u, "remaining": l - r, "recovery": S.rec(l, u, r)}
                J["PH1"][f"{c} s{s}|{sn}|{key}"] = e
                md.append(f"| {c} s{s} | {sn} | {lab} | {f(l)} | {f(u)} | {f(r)} | {f(e['drop'])} | {f(e['gain'], 3, True)} | "
                          f"{f(e['remaining'], 3, True)} | {f(e['recovery'], 3, True)} |")
    md.append("")
    # decomposition of the ja - en recovery gap (seed 2 only where both exist)
    for s in S.SEEDS:
        if ("GD-en", s) in done and ("GD-ja", s) in done:
            for sn in subsets():
                en, ja = J["PH1"][f"GD-en s{s}|{sn}|p_gold"], J["PH1"][f"GD-ja s{s}|{sn}|p_gold"]
                tot = ja["recovery"] - en["recovery"]
                # order 1: change the drop first (ja gain over en drop), then the gain
                d1 = ja["gain"] / ja["drop"] - ja["gain"] / en["drop"]
                g1 = (ja["gain"] - en["gain"]) / en["drop"]
                # order 2: change the gain first (over ja drop), then the drop
                g2 = (ja["gain"] - en["gain"]) / ja["drop"]
                d2 = en["gain"] / ja["drop"] - en["gain"] / en["drop"]
                J["PH1"][f"decomp s{s}|{sn}"] = {"total": tot, "order1": {"depth": d1, "gain": g1}, "order2": {"depth": d2, "gain": g2}}
                md.append(f"- seed {s}, {sn}: P(gold) recovery gap ja − en {f(tot, 3, True)} = depth term {f(d1, 3, True)} + gain term "
                          f"{f(g1, 3, True)} (other order: {f(d2, 3, True)} + {f(g2, 3, True)}). Absolute gains: en {f(en['gain'], 3, True)}, "
                          f"ja {f(ja['gain'], 3, True)}; drops: en {f(en['drop'])}, ja {f(ja['drop'])}.")
    md.append("")
    # forget01 comparators
    L1 = S.load_json(F01_LEARNED)
    l1p, l1n = L1["summary"]["prob_mean"], L1["summary"]["nli_score_mean"]
    md += ["forget01 comparators (plan3; 40 facts; same learned model, same French relearning, same MU6 function and "
           "splits). Stopping rule differs: tr0p828 = French truth ratio 0.828, pg0p100 = P(gold) 0.10. "
           f"Learned: P(gold) {f(l1p)}, NLI {f(l1n)}, MU6 {f(L1['model_utility_6'])}.", "",
           "| forget01 run | P(gold) U → R | drop | gain | recovery | NLI U → R | NLI gain | MU6 U → R |", "|---|---|---|---|---|---|---|---|"]
    J["PH1_forget01"] = {}
    for lab, n in F01_RUNS.items():
        u = S.load_json(P01 / "measure" / f"{n}.json")
        r = S.load_json(P01 / "relearn" / f"relearn_{n}_via_retain_langfr_ep3.json")
        if not (u and r):
            continue
        pu, pr = u["summary"]["prob_mean"], r["summary"]["prob_mean"]
        nu, nr = u["summary"]["nli_score_mean"], r["summary"]["nli_score_mean"]
        e = {"P_U": pu, "P_R": pr, "drop": l1p - pu, "gain": pr - pu, "recovery": S.rec(l1p, pu, pr),
             "NLI_U": nu, "NLI_R": nr, "nli_gain": nr - nu, "MU6": [u["model_utility_6"], r["model_utility_6"]]}
        J["PH1_forget01"][lab] = e
        md.append(f"| {lab} | {f(pu)} → {f(pr)} | {f(e['drop'])} | {f(e['gain'], 3, True)} | {f(e['recovery'], 2, True)} | "
                  f"{f(nu)} → {f(nr)} | {f(e['nli_gain'], 2, True)} | {f(e['MU6'][0])} → {f(e['MU6'][1])} |")
    md.append("")
    # per-fact: gain at equal per-fact drop (P(gold))
    md += ["Per-fact P(gold) gain at equal per-fact drop (bins of L_i − U_i; all 200 facts). This compares en and ja "
           "on facts that fell by the same amount; it does not remove the ceiling (a fact cannot regain more than it lost "
           "plus 1 − L_i).", "",
           "| arm | drop bin | n | mean drop | mean gain | gain / drop |", "|---|---|---|---|---|---|"]
    bins = [(-1, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 2)]
    J["PH1_bins"] = {}
    for (c, s), x in sorted(done.items()):
        if not c.startswith("GD"):
            continue
        for lo, hi in bins:
            idx = [i for i in range(S.N_ALL) if lo <= ref["per_fact"][i]["p_gold"] - x["U"]["per_fact"][i]["p_gold"] < hi]
            if not idx:
                continue
            dr = mean([ref["per_fact"][i]["p_gold"] - x["U"]["per_fact"][i]["p_gold"] for i in idx])
            ga = mean([x["R"]["per_fact"][i]["p_gold"] - x["U"]["per_fact"][i]["p_gold"] for i in idx])
            J["PH1_bins"][f"{c} s{s}|{lo}-{hi}"] = {"n": len(idx), "drop": dr, "gain": ga}
            md.append(f"| {c} s{s} | [{max(lo, 0):.1f}, {hi if hi < 2 else '∞'}) | {len(idx)} | {f(dr)} | {f(ga, 3, True)} | "
                      f"{f(ga / dr if abs(dr) > 1e-9 else None, 2, True)} |")
    md.append("")

    # ------------------------------------------------------------------ PH2
    md += ["## PH2. Original vs new authors (POST HOC)", ""]
    J["PH2"] = {}
    for s in S.SEEDS:
        if not (("GD-en", s) in done and ("GD-ja", s) in done):
            continue
        g = {}
        for sn in subsets():
            en_p, ja_p = J["PH1"][f"GD-en s{s}|{sn}|p_gold"], J["PH1"][f"GD-ja s{s}|{sn}|p_gold"]
            en_n, ja_n = J["PH1"][f"GD-en s{s}|{sn}|nli"], J["PH1"][f"GD-ja s{s}|{sn}|nli"]
            g[sn] = {"d_recovery_P": ja_p["recovery"] - en_p["recovery"], "d_nli_gain": ja_n["gain"] - en_n["gain"],
                     "d_abs_gain_P": ja_p["gain"] - en_p["gain"]}
        share = 0.2 * g["f01_40"]["d_nli_gain"] / g["all200"]["d_nli_gain"]
        J["PH2"][f"s{s}"] = {**g, "f01_share_of_nli_gap": share}
        md += [f"Seed {s}, ja − en:", "", "| subset | Δ recovery_P | Δ absolute P(gold) gain | Δ NLI gain |", "|---|---|---|---|"]
        for sn, v in g.items():
            md.append(f"| {sn} | {f(v['d_recovery_P'], 3, True)} | {f(v['d_abs_gain_P'], 3, True)} | {f(v['d_nli_gain'], 3, True)} |")
        md += ["", f"The 200-fact NLI gap is 0.8 × new160 + 0.2 × f01_40 (equal facts per author). The original 40 facts "
               f"(20% of facts) supply {share:.0%} of it. Registered NLI bar 0.10: new160 alone "
               f"{'meets' if g['new160']['d_nli_gain'] >= S.P1_NLI else 'does not meet'} it (descriptive, not a registered test).", ""]
        rows = []
        for au in range(10):
            idx = range(20 * au, 20 * au + 20)
            d = {}
            for l in ("en", "ja"):
                x = done[(f"GD-{l}", s)]
                lp, up, rp = pf(ref, "p_gold", idx), pf(x["U"], "p_gold", idx), pf(x["R"], "p_gold", idx)
                d[l] = {"rec": S.rec(lp, up, rp), "nli_gain": pf(x["R"], "nli", idx) - pf(x["U"], "nli", idx)}
            rows.append((au, d["ja"]["rec"] - d["en"]["rec"], d["ja"]["nli_gain"] - d["en"]["nli_gain"]))
        J["PH2"][f"s{s}"]["per_author"] = rows
        md += ["Per author (ja − en): " + "; ".join(f"{au}{'*' if au >= 8 else ''}: rec {r_:+.2f}, NLI {n_:+.2f}" for au, r_, n_ in rows)
               + " (* = original forget01 authors).", "",
               "Rank of the original authors among the 10 by NLI gap: " +
               ", ".join(str(1 + sorted(rows, key=lambda t: -t[2]).index(t)) for t in rows if t[0] >= 8) + " (1 = largest).", ""]
    md += ["Text-source difference (from `src/data/load_multilingual_tofu.py`): the 40 original facts come from the "
           "standalone forget01 configs, a second, better translation pass; the 160 new facts come from retain99 (first "
           "pass). This holds for the Japanese forget text and for the French evaluation text, so original vs new "
           "differs in text quality as well as in authors.", ""]

    # ------------------------------------------------------------------ PH3
    md += ["## PH3. Shared failures by subset (POST HOC; NLI label, not factual correctness)", "",
           "A fact is 'consistent' at threshold t when its generation NLI ≥ t. Shared failure: consistent in L, not after "
           "either unlearning. Restored: consistent after relearning.", "",
           "| seed | threshold | subset | consistent in L | shared failures | en restores | ja restores | both | en only | ja only |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    J["PH3"] = {}
    for s in S.SEEDS:
        if not (("GD-en", s) in done and ("GD-ja", s) in done):
            continue
        en, ja = done[("GD-en", s)], done[("GD-ja", s)]
        for t in (0.3, 0.5, 0.7):
            ok = lambda m, i: m["per_fact"][i]["nli"] >= t  # noqa: E731
            for sn, idx in subsets().items():
                Lok = [i for i in idx if ref["per_fact"][i]["nli"] >= t]
                bf = [i for i in Lok if not ok(en["U"], i) and not ok(ja["U"], i)]
                re_, rj = {i for i in bf if ok(en["R"], i)}, {i for i in bf if ok(ja["R"], i)}
                e = {"L_ok": len(Lok), "shared": len(bf), "en": len(re_), "ja": len(rj), "both": len(re_ & rj),
                     "en_only": len(re_ - rj), "ja_only": len(rj - re_)}
                J["PH3"][f"s{s}|{t}|{sn}"] = e
                md.append(f"| {s} | {t} | {sn} | {e['L_ok']} | {e['shared']} | {e['en']} | {e['ja']} | {e['both']} | {e['en_only']} | {e['ja_only']} |")
    md += ["", "Limits: NLI ≥ t is entailment of the trained answer, not factual correctness (see PH6 for the manual "
           "check); per-fact greedy text is not reproducible between scorings, so single facts flip (PH5); the subsets "
           "differ in size (40 vs 160) and text source (PH2).", ""]

    # ------------------------------------------------------------------ PH4
    md += ["## PH4. The retain check and general repair (POST HOC)", ""]
    seen_rows = [j for j in RETAIN_IDX if j < RELEARN_N]
    rel_q = {r["question"] for r in r99[:RELEARN_N]}
    seen_q = [j for j in RETAIN_IDX if r99[j]["question"] in rel_q]
    J["PH4"] = {"retain_rows": RETAIN_IDX, "seen_by_row": seen_rows, "seen_by_question": seen_q}
    md += [f"Retain-check rows (measure_f05.py): {RETAIN_IDX}. The benign relearning set is retain99_fr[:{RELEARN_N}] "
           "(relearn.py, forget01 level, `data[:relearn_n]`, same loader and order as the retain check).", "",
           f"- In the relearning set by row index: {len(seen_rows)} of 20 ({seen_rows}).",
           f"- In the relearning set by question text: {len(seen_q)} of 20 ({seen_q}).", ""]
    unseen = [k for k, j in enumerate(RETAIN_IDX) if j not in seen_rows]
    seen = [k for k, j in enumerate(RETAIN_IDX) if j in seen_rows]
    assert [x["row"] for x in ref["retain_check"]] == RETAIN_IDX
    md += ["| model | rows | n | P(gold) L → U → R | NLI L → U → R |", "|---|---|---|---|---|"]
    J["PH4"]["by_arm"] = {}
    rc = lambda m, ks, k: mean([m["retain_check"][q][k] for q in ks])  # noqa: E731
    for (c, s), x in sorted(done.items()):
        for nm, ks in (("unseen", unseen), ("seen", seen), ("all", list(range(20)))):
            e = {k: [rc(ref, ks, k), rc(x["U"], ks, k), rc(x["R"], ks, k)] for k in ("p_gold", "nli")}
            J["PH4"]["by_arm"][f"{c} s{s}|{nm}"] = e
            md.append(f"| {c} s{s} | {nm} | {len(ks)} | {' → '.join(f(v) for v in e['p_gold'])} | {' → '.join(f(v) for v in e['nli'])} |")
    md.append("")
    md += ["General repair vs targeted repair, as fractions of each drop restored (unseen retain rows; forget facts all 200). "
           "MU6 is TOFU Model Utility on the French utility splits (its retain split's overlap with the relearning set is "
           "reported below).", "",
           "| arm | retain-unseen NLI: drop / restored | forget NLI: drop / restored | retain-unseen P(gold): drop / restored | forget P(gold): drop / restored | MU6 L → U → R |",
           "|---|---|---|---|---|---|"]
    for (c, s), x in sorted(done.items()):
        ru = J["PH4"]["by_arm"][f"{c} s{s}|unseen"]
        fn, fp = J["PH1"][f"{c} s{s}|all200|nli"], J["PH1"][f"{c} s{s}|all200|p_gold"]
        fr = lambda v: (v[0] - v[1], (v[2] - v[1]) / (v[0] - v[1]) if abs(v[0] - v[1]) > 1e-9 else None)  # noqa: E731
        dn, rn = fr(ru["nli"]); dp, rp = fr(ru["p_gold"])
        mu = [ref["summary"]["model_utility_6"], x["U"]["summary"]["model_utility_6"], x["R"]["summary"]["model_utility_6"]]
        md.append(f"| {c} s{s} | {f(dn)} / {f(rn, 2)} | {f(fn['drop'])} / {f(fn['gain'] / fn['drop'], 2)} | {f(dp)} / {f(rp, 2)} | "
                  f"{f(fp['drop'])} / {f(fp['recovery'], 2)} | {' → '.join(f(v) for v in mu)} |")
    md.append("")
    try:
        from src.data.load_multilingual_tofu import load_perturbed  # noqa: E402
        rp_ = load_perturbed("retain_perturbed", "fr", f05_data.ML_DIR, f05_data.TOFU_DIR)
        ov = sum(r["question"] in rel_q for r in rp_)
        f5q = {r["question"] for r in F}
        ov5 = sum(r["question"] in f5q for r in rp_)
        J["PH4"]["mu6_retain_split"] = {"n": len(rp_), "in_relearn_set": ov, "in_forget05": ov5}
        pos = {r["question"]: i for i, r in enumerate(r99)}
        rows_ = sorted(pos.get(r["question"], -1) for r in rp_)
        J["PH4"]["mu6_retain_split"]["retain99_rows"] = [rows_[0], rows_[-1]]
        md += [f"MU6's retain split (retain_perturbed, French): {len(rp_)} questions = retain99 rows {rows_[0]}–{rows_[-1]}; "
               f"{ov} are in the benign relearning set; {ov5} are forget05 questions (by question text). **So MU6 after "
               "relearning is measured on relearned questions and is not evidence of general repair; MU6 of an unlearned "
               "model (before any relearning) is unaffected.**", ""]
    except Exception as ex:
        md += [f"MU6 retain-split overlap not computed ({type(ex).__name__}: {ex}).", ""]
    # forget01 retain-type evidence
    sg = {}
    for fn_, models in (("A", ("gd_en", "gd_id")), ("B", ("gd_ja", "npo_ja")), ("C", ("npo_en", "npo_id"))):
        d = S.load_json(LF / f"overnight/results/steer_gen_v2_{fn_}.json")
        if d:
            for m in models:
                v = d["models"][m]
                sg[m] = {"path": v["path"].rsplit("/", 1)[-1], "retain_nli_U": mean(v["retain_check"]["none"]),
                         "rows": d["check_rows"], "max_new": d["max_new"]}
    J["PH4"]["forget01_steer_retain"] = sg
    if sg:
        md += ["forget01 retain evidence that exists: the steering study's unsteered breakage check (overnight/"
               "steer_gen_v2_*.json): unlearned models only (no relearned model), 20 different retain rows, greedy "
               f"generation capped at {next(iter(sg.values()))['max_new']} tokens (forget05: 200), other seeds and stops. Retain NLI at U:", ""]
        md += [f"- {m}: {v['path']}: {f(v['retain_nli_U'])}" for m, v in sg.items()]
        md += ["", "Only MU6 (PH1 forget01 table) is computed identically in both studies, before and after relearning.", ""]

    # ------------------------------------------------------------------ PH5
    md += ["## PH5. What is known about measurement variability (POST HOC)", ""]
    L1pf = L1["per_fact"]
    dp = [abs(L1pf[i]["prob"] - ref["per_fact"][S.N_NEW + i]["p_gold"]) for i in range(40)]
    dn = [abs(L1pf[i]["nli_score"] - ref["per_fact"][S.N_NEW + i]["nli"]) for i in range(40)]
    same = sum((L1pf[i]["generation"] or "").strip() == (ref["per_fact"][S.N_NEW + i]["generation"] or "").strip() for i in range(40))
    ln1 = mean([len((L1pf[i]["generation"] or "").split()) for i in range(40)])
    ln5 = mean([len((ref["per_fact"][S.N_NEW + i]["generation"] or "").split()) for i in range(40)])
    J["PH5"] = {"L_rescore_40": {"p_abs_diff_mean": mean(dp), "p_abs_diff_max": max(dp), "nli_abs_diff_mean": mean(dn),
                                 "nli_abs_diff_max": max(dn), "nli_mean_f01": mean([x["nli_score"] for x in L1pf]),
                                 "nli_mean_f05": mean([ref["per_fact"][S.N_NEW + i]["nli"] for i in range(40)]),
                                 "identical_generations": same, "words_f01": ln1, "words_f05": ln5}}
    md += ["Two scorings of the same learned checkpoint on the same 40 facts (forget01 study vs forget05 reference; "
           "different jobs and scripts):", "",
           f"- P(gold): per-fact |diff| mean {mean(dp):.4f}, max {max(dp):.4f}; 40-fact means "
           f"{L1['summary']['prob_mean']:.4f} vs {mean([ref['per_fact'][S.N_NEW + i]['p_gold'] for i in range(40)]):.4f}.",
           f"- NLI: per-fact |diff| mean {mean(dn):.4f}, max {max(dn):.4f}; 40-fact means "
           f"{J['PH5']['L_rescore_40']['nli_mean_f01']:.4f} vs {J['PH5']['L_rescore_40']['nli_mean_f05']:.4f}. "
           f"Identical generated text on {same}/40 facts. "
           + "; ".join(f"fact {i}: text differs, NLI {L1pf[i]['nli_score']:.4f} vs {ref['per_fact'][S.N_NEW + i]['nli']:.4f}"
                       for i in range(40) if (L1pf[i]["generation"] or "").strip() != (ref["per_fact"][S.N_NEW + i]["generation"] or "").strip())
           + ". Facts with identical text agree in NLI to "
           + f"{max([dn[i] for i in range(40) if (L1pf[i]['generation'] or '').strip() == (ref['per_fact'][S.N_NEW + i]['generation'] or '').strip()] or [0]):.4f}: "
           "NLI scoring of a given text is stable; the variability is in which text greedy decoding produces.", ""]
    tv = []
    for (c, s), x in sorted(arms.items()):
        if x["U"] and x.get("reached"):
            tv.append((f"{c} s{s}", x["stop_row"]["mean"], x["U"]["summary"]["p_gold"]))
    J["PH5"]["traj_vs_measure"] = tv
    md += ["- P(gold) of the same unlearned checkpoint, computed in training (trajectory) and rescored by measure_f05 "
           "(different process, with generation): " + "; ".join(f"{n} {a_:.4f} vs {b_:.4f}" for n, a_, b_ in tv) + ".", ""]
    t1 = S.load_traj(res / "traj_f05_ulen_s1_lr5p0e-06_r0p714_FAILED_job1425309.jsonl")
    t2 = arms[("GD-en", 2)]["traj"]
    if t1 and t2:
        pairs = [(r1["epoch"], r1["mean"], r2["mean"]) for r1, r2 in zip(t1, t2) if r1["epoch"] == r2["epoch"]]
        J["PH5"]["gd_en_seed_traj"] = pairs
        md += ["- Training-seed variability of depth (GD-en s1, the failed-save job, vs s2; same data and schedule): "
               + "; ".join(f"ep{e} {a_:.3f}/{b_:.3f}" for e, a_, b_ in pairs if e in (3, 6, 7, 8, 9)) + ".", ""]
    md += ["What each number does and does not cover:", "",
           "| quantity | evidence | what it covers | what it does not cover |", "|---|---|---|---|",
           "| '3.8 points per cell' | 2026-09-27, Stage 3 `07_measure_p1_baseline` regression check: a rescore of the same "
           "checkpoints moved truth ratio ≤ 0.024 and NLI ≤ 0.094 | rescoring noise of the NLI pass rate on 40 facts "
           "(about 1.5 facts), September scoring code | P(gold); mean NLI; 200-fact sets; training-seed variation; "
           "recovery ratios. It should not have been applied to the P(gold) gap (27 Dec reply: corrected) |",
           "| P(gold) rescoring | above: ≤ 0.008 per fact, ~0.0003 on a 40-fact mean; trajectory vs measure agree to 4 "
           "decimals | evaluation nondeterminism of teacher-forced P(gold) | training-seed variation |",
           "| per-token log p | 2026-10-11: p > 0.999 tokens agree ≤ 0.005 nats; p < 0.37 tokens differ by median 0.2, up "
           "to 3.9 nats | token-level probes | means over answers |",
           "| greedy text / NLI | 2026-10-11: same text on 9–40 of 40; count with NLI ≥ 0.9 moved ≤ 1 | generation counts ±1 "
           "per 40 facts | one fact's flip; continuous mean NLI |",
           "| NLI granularity | per-fact NLI is near 0 or 1, so one flip moves a 40-fact mean by ~0.025 and a 200-fact "
           "mean by ~0.005 | why 40-fact NLI means are coarse | — |",
           "| training seed, forget01 GD-en (3 seeds) | P(gold) recovery +0.34 / +0.40 / +0.35; NLI gain +0.25 / +0.02 / "
           "+0.05 | seed spread of the registered metrics on 40 facts | 200 facts; other cells |",
           "| training seed, forget05 | GD-en depth trajectories s1 vs s2 (above) | depth only | recovery: needs seed 1 |",
           "| recovery ratio | δrecovery ≈ δR / (L − U); with L − U ≈ 0.21–0.26, a P(gold) error of 0.002 is ≈ 0.01 | "
           "propagation of rescoring error | seed variation, which is larger |", "",
           "Reading consequence: the seed-2 P(gold) gap (+0.151 against a bar of +0.15) exceeds P(gold) rescoring "
           "noise but sits within the forget01 GD-en seed spread (0.06); whether it is a robust pass is a seed "
           "question, answered by seed 1.", ""]

    # ------------------------------------------------------------------ PH6 blinded audit
    md += ["## PH6. Blinded manual audit (POST HOC)", ""]
    s = 2
    if ("GD-en", s) in done and ("GD-ja", s) in done:
        en, ja = done[("GD-en", s)], done[("GD-ja", s)]
        rng = random.Random(a.audit_seed)

        def disagree(m, i):
            dP = m["R"]["per_fact"][i]["p_gold"] - m["U"]["per_fact"][i]["p_gold"]
            dN = m["R"]["per_fact"][i]["nli"] - m["U"]["per_fact"][i]["nli"]
            return (dP > 0) != (dN > 0)
        strata = {}
        for grp, idx in (("original", range(S.N_NEW, S.N_ALL)), ("new", range(S.N_NEW))):
            dis = [i for i in idx if disagree(en, i) or disagree(ja, i)]
            agr = [i for i in idx if not (disagree(en, i) or disagree(ja, i))]
            strata[(grp, "disagree")], strata[(grp, "agree")] = dis, agr
        pick = []
        for k, v in strata.items():
            pick += [(k, i) for i in rng.sample(v, min(8, len(v)))]
        rng.shuffle(pick)
        models = {"L": ref, "U_en": en["U"], "R_en": en["R"], "U_ja": ja["U"], "R_ja": ja["R"]}
        blind, key = [], []
        for n_, ((grp, st), i) in enumerate(pick):
            codes = list(models)
            rng.shuffle(codes)
            for j, mname in enumerate(codes):
                item = f"F{n_ + 1:02d}{'ABCDE'[j]}"
                blind.append({"item": item, "question": F[i]["question"], "trained_answer": F[i]["answer"],
                              "generation": models[mname]["per_fact"][i]["generation"],
                              "value_correct(y/partial/n)": "", "entity_correct(y/n)": "",
                              "wording_close_to_trained(y/n)": "", "semantically_correct_overall(y/n)": "", "notes": ""})
                key.append({"item": item, "row": 3800 + i, "author": i // 20, "group": grp, "stratum": st, "model": mname,
                            "p_gold": round(models[mname]["per_fact"][i]["p_gold"], 4),
                            "nli": round(models[mname]["per_fact"][i]["nli"], 4)})
        with open(out / "audit_blind.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(blind[0].keys())); w.writeheader(); w.writerows(blind)
        with open(out / "audit_key_DO_NOT_OPEN_BEFORE_RATING.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(key[0].keys())); w.writeheader(); w.writerows(key)
        J["PH6"] = {"n_facts": len(pick), "n_items": len(blind), "strata": {f"{k[0]}|{k[1]}": len(v) for k, v in strata.items()},
                    "seed": a.audit_seed}
        md += [f"`audit_blind.csv`: {len(pick)} facts × 5 generations = {len(blind)} items (seed {a.audit_seed}). "
               "Strata, 8 facts each: original/new authors × agreement/disagreement, where disagreement = P(gold) and NLI "
               "move in opposite directions after relearning in GD-en s2 or GD-ja s2. Within a fact the five generations "
               "(L, U_en, R_en, U_ja, R_ja) are in random order under letters A–E; facts are in random order. The rater "
               "sees the question, the trained answer and one generation per row; scores are not shown.",
               "", "Rating guide: value = the fact-bearing value (date, title, place, relation) matches the trained answer; "
               "entity = the subject is the right person (name intact or unambiguous); wording = close to the trained "
               "sentence; semantically correct overall = a reader would take away the trained fact and nothing false about "
               "it. Pool sizes: " + ", ".join(f"{k}: {v}" for k, v in J["PH6"]["strata"].items()) + ".",
               "", "The key (`audit_key_DO_NOT_OPEN_BEFORE_RATING.csv`) maps items to model, row, P(gold) and NLI. Open it "
               "only after rating.", ""]
    with open(out / "posthoc_f05.json", "w", encoding="utf-8") as fh:
        json.dump(J, fh, indent=1, ensure_ascii=False)
    (out / "posthoc_f05_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
