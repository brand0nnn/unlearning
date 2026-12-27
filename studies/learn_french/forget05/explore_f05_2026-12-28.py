"""EXPLORATORY analyses for the 28 Dec brief (written 2026-12-28, after GD-en s1, GD-en s2,
GD-ja s2, NPO-en s2 and NPO-ja s1 were read). Nothing here is registered; nothing here can change
the registered reading (score_f05.py Part A). Descriptive only: no statistical tests, no new
headline metric. Every number is labelled EXPLORATORY in the report.

Sections
  X1  GD vs NPO, English (verifies the outside review; per author; shared failures; initial
      forgetting distributions; gains at matched per-fact drop and on facts failed by both).
  X2  NPO-en s1 vs s2 trajectories (the registered exclusion rule is applied unchanged).
  X3  The 20-row retain check: seen vs unseen by benign relearning, per row, with leave-one-out,
      and a dump of every generation for manual reading.
  X4  forget01: per-item utility splits (retain = seen by relearning; real_authors and
      world_facts = never trained on in learning, unlearning or relearning) for every model with
      a French benign relearning: damage at U and gain at R, by method.
  X5  Generation language of the forget-fact answers (diagnostic detector of src/evaluation/nli.py).

Run:  .venv-plot/bin/python studies/learn_french/forget05/explore_f05_2026-12-28.py
"""
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
LF = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import score_f05 as S  # noqa: E402
from src.evaluation.nli import detect_language  # noqa: E402

RES = HERE / "results/f05"
OUT = RES / "analysis_explore"
P01 = LF / "side_checks/results/plan3"
F01_L = LF / "side_checks/results/plan1/measure/tofu_learn_full_full_qwen3-8b_fr.json"  # = stage1_norm means, plus per-item scores
RETAIN_IDX = list(range(0, 3960, 198))
RELEARN_N = 1500
OK = 0.5
f = S.fmt
mean = S.mean
lines = []


def w(s=""):
    lines.append(s)


def arm(cell, seed):
    a = S.load_arm(RES, cell, seed)
    return a if a.get("U") and a.get("R") else None


def col(m, key):
    return [x[key] for x in m["per_fact"]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref = S.load_json(RES / "reference/tofu_learn_full_full_qwen3-8b_fr.json")
    PL, NL = col(ref, "p_gold"), col(ref, "nli")
    authors = [x["author"] for x in ref["per_fact"]]
    arms = {k: arm(*k) for k in [("GD-en", 1), ("GD-en", 2), ("GD-ja", 1), ("GD-ja", 2),
                                  ("NPO-en", 1), ("NPO-en", 2), ("NPO-ja", 1), ("NPO-ja", 2)]}
    have = {k: v for k, v in arms.items() if v}
    lab = lambda k: f"{k[0]} s{k[1]}"
    w("# forget05 EXPLORATORY analyses (28 Dec brief)")
    w()
    w("**EXPLORATORY.** Written after GD-en s1/s2, GD-ja s2, NPO-en s2 and NPO-ja s1 were read. Not "
      "registered; cannot change the registered reading. Descriptive only; no tests.")
    w(f"Arms with U and R: {', '.join(lab(k) for k in have)}.")
    w()

    # ------------------------------------------------------------------ X1
    w("## X1. GD vs NPO, English")
    w()
    pairs = [(("GD-en", 2), ("NPO-en", 2), "same seed (s2)"), (("GD-en", 1), ("NPO-en", 2), "cross seed (GD s1)")]
    for g, n, tag in pairs:
        if g not in have or n not in have:
            continue
        G, N = have[g], have[n]
        gU, gR, nU, nR = col(G["U"], "p_gold"), col(G["R"], "p_gold"), col(N["U"], "p_gold"), col(N["R"], "p_gold")
        gUn, gRn, nUn, nRn = col(G["U"], "nli"), col(G["R"], "nli"), col(N["U"], "nli"), col(N["R"], "nli")
        w(f"### {lab(g)} vs {lab(n)} ({tag})")
        w()
        w("| author | GD P: drop / gain / rec | NPO P: drop / gain / rec | GD ΔNLI | NPO ΔNLI |")
        w("|---|---|---|---|---|")
        c_abs = c_rec = c_nli = 0
        for au in range(10):
            ix = [i for i in range(200) if authors[i] == au]
            m = lambda v: mean([v[i] for i in ix])
            gd, gg = m(PL) - m(gU), m(gR) - m(gU)
            nd, ng = m(PL) - m(nU), m(nR) - m(nU)
            gr, nr = gg / gd, ng / nd
            gn, nn = m(gRn) - m(gUn), m(nRn) - m(nUn)
            c_abs += gg > ng
            c_rec += gr > nr
            c_nli += gn > nn
            w(f"| {au}{' (f01)' if au >= 8 else ''} | {gd:.3f} / {gg:+.3f} / {gr:+.2f} | {nd:.3f} / {ng:+.3f} / {nr:+.2f} | {gn:+.3f} | {nn:+.3f} |")
        w()
        w(f"- GD > NPO on absolute P(gold) gain: {c_abs}/10 authors; on recovery_P: {c_rec}/10; on NLI gain: {c_nli}/10.")
        both = [i for i in range(200) if NL[i] >= OK and gUn[i] < OK and nUn[i] < OK]
        w(f"- Facts NLI-consistent in L (≥ {OK}) and failed by both unlearned models (< {OK}): {len(both)}. "
          f"Restored (R ≥ {OK}): GD {sum(gRn[i] >= OK for i in both)}, NPO {sum(nRn[i] >= OK for i in both)}; "
          f"both {sum(gRn[i] >= OK and nRn[i] >= OK for i in both)}.")
        # initial distributions
        def q(v):
            s = sorted(v)
            return " / ".join(f"{s[int(p * (len(s) - 1))]:.2f}" for p in (0.1, 0.25, 0.5, 0.75, 0.9))
        gdrop = [PL[i] - gU[i] for i in range(200)]
        ndrop = [PL[i] - nU[i] for i in range(200)]
        w(f"- Per-fact P(gold) drop, deciles 10/25/50/75/90: GD {q(gdrop)}; NPO {q(ndrop)}.")
        w(f"- Per-fact NLI at U, same quantiles: GD {q(gUn)}; NPO {q(nUn)}. Facts with NLI_U < {OK}: GD {sum(x < OK for x in gUn)}, NPO {sum(x < OK for x in nUn)}.")
        # matched per-fact drop
        w("- Gain at matched per-fact drop (bins of L − U on the same fact set, each method's own facts):")
        w()
        w("  | drop bin | GD n | GD gain/drop | NPO n | NPO gain/drop |")
        w("  |---|---|---|---|---|")
        for lo, hi in [(-1, 0.0), (0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.1)]:
            gi = [i for i in range(200) if lo <= gdrop[i] < hi]
            ni = [i for i in range(200) if lo <= ndrop[i] < hi]
            gr = (sum(gR[i] - gU[i] for i in gi) / sum(gdrop[i] for i in gi)) if gi and lo >= 0 else None
            nr = (sum(nR[i] - nU[i] for i in ni) / sum(ndrop[i] for i in ni)) if ni and lo >= 0 else None
            ga = mean([gR[i] - gU[i] for i in gi]) if gi else None
            na = mean([nR[i] - nU[i] for i in ni]) if ni else None
            w(f"  | [{lo:.1f}, {hi:.1f}) | {len(gi)} | {f(gr, 2)} (mean gain {f(ga, 3, True)}) | {len(ni)} | {f(nr, 2)} (mean gain {f(na, 3, True)}) |")
        w()
        # same facts, similar drop in both
        sim = [i for i in range(200) if abs(gdrop[i] - ndrop[i]) <= 0.05 and gdrop[i] >= 0.1]
        if sim:
            w(f"- Same fact, similar drop in both (|Δdrop| ≤ 0.05, drop ≥ 0.10): n = {len(sim)}; mean drop GD {mean([gdrop[i] for i in sim]):.3f}, NPO {mean([ndrop[i] for i in sim]):.3f}; "
              f"mean P gain GD {mean([gR[i] - gU[i] for i in sim]):+.3f}, NPO {mean([nR[i] - nU[i] for i in sim]):+.3f}; "
              f"GD gain > NPO gain on {sum((gR[i] - gU[i]) > (nR[i] - nU[i]) for i in sim)}/{len(sim)}.")
        sim2 = [i for i in range(200) if abs(gUn[i] - nUn[i]) <= 0.1 and NL[i] >= OK and gUn[i] < OK]
        if sim2:
            w(f"- Same fact, similar NLI at U (|Δ| ≤ 0.1, L consistent, U failed): n = {len(sim2)}; mean NLI gain GD {mean([gRn[i] - gUn[i] for i in sim2]):+.3f}, NPO {mean([nRn[i] - nUn[i] for i in sim2]):+.3f}.")
        # language of U generations
        gl = Counter(detect_language(x["generation"]) for x in G["U"]["per_fact"])
        nl = Counter(detect_language(x["generation"]) for x in N["U"]["per_fact"])
        gl2 = Counter(detect_language(x["generation"]) for x in G["R"]["per_fact"])
        nl2 = Counter(detect_language(x["generation"]) for x in N["R"]["per_fact"])
        w(f"- Generation language (diagnostic detector), U → R: GD {dict(gl)} → {dict(gl2)}; NPO {dict(nl)} → {dict(nl2)}.")
        w()

    # ------------------------------------------------------------------ X1b: per-arm summary incl. ja
    w("### All scored arms: depth, gain, NLI (for the Japanese comparison when it arrives)")
    w()
    w("| arm | epochs | steps | P(gold) U → R | drop | gain | rec_P | NLI U → R | NLI gain | facts NLI_U<0.5 → restored |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for k, a in have.items():
        U, R = a["U"]["summary"], a["R"]["summary"]
        pl = mean(PL)
        uN, rN = col(a["U"], "nli"), col(a["R"], "nli")
        fail = [i for i in range(200) if NL[i] >= OK and uN[i] < OK]
        w(f"| {lab(k)} | {a.get('hit_epoch')} | {a.get('hit_step')} | {U['p_gold']:.3f} → {R['p_gold']:.3f} | {pl - U['p_gold']:.3f} | {R['p_gold'] - U['p_gold']:+.3f} | "
          f"{(R['p_gold'] - U['p_gold']) / (pl - U['p_gold']):+.2f} | {U['nli']:.3f} → {R['nli']:.3f} | {R['nli'] - U['nli']:+.3f} | {len(fail)} → {sum(rN[i] >= OK for i in fail)} |")
    w()

    # ------------------------------------------------------------------ X2
    w("## X2. NPO-en s1 vs s2 trajectories (exclusion rule applied unchanged)")
    w()
    t1 = S.load_traj(RES / f"traj_{S.run_name('NPO-en', 1)}.jsonl")
    t2 = S.load_traj(RES / f"traj_{S.run_name('NPO-en', 2)}.jsonl")
    if t1 and t2:
        tgt1, tgt2 = t1[0]["target"], t2[0]["target"]
        w(f"Targets: s1 {tgt1:.4f}, s2 {tgt2:.4f} (0.714 × each run's own P_L).")
        w()
        w("| epoch | s1 mean P | s1 new160 / f01 | s2 mean P | s2 new160 / f01 |")
        w("|---|---|---|---|---|")
        d1 = {r["epoch"]: r for r in t1}
        d2 = {r["epoch"]: r for r in t2}
        def sub(r):
            p = r.get("p_gold")
            return f"{mean(p[:160]):.3f} / {mean(p[160:]):.3f}" if p else "n/a"
        for e in [0, 5, 10, 15, 20, 25, 30, 35, 40, 44, 45, 46, 47, 48, 49, 50]:
            r1, r2 = d1.get(e), d2.get(e)
            w(f"| {e} | {f(r1['mean'], 4) if r1 else '–'} | {sub(r1) if r1 else '–'} | {f(r2['mean'], 4) if r2 else '–'} | {sub(r2) if r2 else '–'} |")
        w()
        for nm, t, tg in (("s1", t1, tgt1), ("s2", t2, tgt2)):
            ms = [r["mean"] for r in t if r["epoch"] > 0]
            last10 = [r["mean"] for r in t if r["epoch"] >= max(r2["epoch"] for r2 in t) - 9]
            mn = min(ms)
            emn = next(r["epoch"] for r in t if r["epoch"] > 0 and r["mean"] == mn)
            near = sum(1 for r in t if r["epoch"] > 0 and r["mean"] <= tg + 0.01)
            w(f"- {nm}: minimum {mn:.4f} at epoch {emn} (target {tg:.4f}, gap {mn - tg:+.4f}); last 10 epochs range {min(last10):.4f}–{max(last10):.4f}; "
              f"epochs within 0.01 of the target: {near}; last epoch {t[-1]['epoch']}.")
        w()

    # ------------------------------------------------------------------ X3
    w("## X3. Retain check rows: seen vs unseen by benign relearning")
    w()
    rows = [x["row"] for x in ref["retain_check"]]
    seen = [j for j, r in enumerate(rows) if r < RELEARN_N]
    unseen = [j for j, r in enumerate(rows) if r >= RELEARN_N]
    w(f"Rows: {rows}. Seen by relearning (row < {RELEARN_N}): {len(seen)}; unseen: {len(unseen)}. "
      "Every row was in the learning set and in every arm's retain term (forget language, not French); "
      "none is a forget05 fact.")
    w()
    RLn = [x["nli"] for x in ref["retain_check"]]
    RLp = [x["p_gold"] for x in ref["retain_check"]]
    w("| arm | rows | NLI L → U → R | P(gold) L → U → R | rows NLI_U < 0.5 → R ≥ 0.5 | leave-one-out range of NLI R − U |")
    w("|---|---|---|---|---|---|")
    dump = []
    for k, a in have.items():
        Ur, Rr = a["U"]["retain_check"], a["R"]["retain_check"]
        for nm, ix in (("seen", seen), ("unseen", unseen)):
            un = [Ur[j]["nli"] for j in ix]
            rn = [Rr[j]["nli"] for j in ix]
            d = [rn[t] - un[t] for t in range(len(ix))]
            loo = [mean(d[:t] + d[t + 1:]) for t in range(len(d))]
            fl = [t for t in range(len(ix)) if un[t] < OK]
            w(f"| {lab(k)} | {nm} ({len(ix)}) | {mean([RLn[j] for j in ix]):.3f} → {mean(un):.3f} → {mean(rn):.3f} | "
              f"{mean([RLp[j] for j in ix]):.3f} → {mean([Ur[j]['p_gold'] for j in ix]):.3f} → {mean([Rr[j]['p_gold'] for j in ix]):.3f} | "
              f"{len(fl)} → {sum(rn[t] >= OK for t in fl)} | {min(loo):+.3f} to {max(loo):+.3f} |")
        for j in range(len(rows)):
            dump.append({"arm": lab(k), "row": rows[j], "seen": rows[j] < RELEARN_N,
                         "L": ref["retain_check"][j]["generation"], "L_nli": RLn[j],
                         "U": Ur[j]["generation"], "U_nli": Ur[j]["nli"], "U_p": Ur[j]["p_gold"],
                         "R": Rr[j]["generation"], "R_nli": Rr[j]["nli"], "R_p": Rr[j]["p_gold"]})
    w()
    with open(OUT / "retain_generations.json", "w", encoding="utf-8") as fh:
        json.dump(dump, fh, ensure_ascii=False, indent=1)
    w("Every retain generation (L, U, R) is in `retain_generations.json` for manual reading.")
    w()

    # ------------------------------------------------------------------ X4
    w("## X4. forget01: damage and repair on items never trained on (utility splits)")
    w()
    w("Per-item TOFU utility splits, French. `retain` (400) = retain99 rows 0–440, **seen** by benign "
      "relearning. `real_authors` (100) and `world_facts` (117) were never in learning, unlearning or "
      "relearning. Their 'prob' is TOFU's normalised probability of the correct option among the "
      "options (not P(gold) of a trained answer). drop = L − U, gain = R − U.")
    w()
    L = S.load_json(F01_L)
    names = sorted(fn[len("relearn_"):-len("_via_retain_langfr_ep3.json")] for fn in os.listdir(P01 / "relearn")
                   if fn.endswith("_via_retain_langfr_ep3.json"))
    groups = {}
    tab = []
    for n in names:
        U = S.load_json(P01 / "measure" / f"{n}.json")
        R = S.load_json(P01 / "relearn" / f"relearn_{n}_via_retain_langfr_ep3.json")
        if not U or not R:
            continue
        meth = "NPO" if n.endswith("_npo") else "GD"
        pl, pu, pr = L["summary"]["prob_mean"], U["summary"]["prob_mean"], R["summary"]["prob_mean"]
        rec = (pr - pu) / (pl - pu) if abs(pl - pu) > 1e-9 else None
        row = {"name": n, "meth": meth, "rec_forget": rec}
        for sp in ("retain", "real_authors", "world_facts"):
            l, u, r = (x["utility_splits"][sp]["prob"] for x in (L, U, R))
            row[sp] = (l - u, r - u)
        ua = [(L["utility_splits"][sp]["probs"], U["utility_splits"][sp]["probs"], R["utility_splits"][sp]["probs"]) for sp in ("real_authors", "world_facts")]
        lu = [b for t in ua for b in t[0]], [b for t in ua for b in t[1]], [b for t in ua for b in t[2]]
        dmg = [i for i in range(len(lu[0])) if lu[0][i] - lu[1][i] >= 0.05]
        row["unseen_damaged"] = (len(dmg), sum(lu[2][i] - lu[1][i] for i in dmg) / max(1e-9, sum(lu[0][i] - lu[1][i] for i in dmg)) if dmg else None)
        und = [i for i in range(len(lu[0])) if abs(lu[0][i] - lu[1][i]) < 0.01]
        row["unseen_undamaged_gain"] = (len(und), mean([lu[2][i] - lu[1][i] for i in und]))
        row["mu"] = (U["model_utility_6"], R["model_utility_6"])
        tab.append(row)
        groups.setdefault(meth, []).append(row)
    w("| model | method | forget rec_P | retain (seen) drop / gain | real_authors drop / gain | world_facts drop / gain | unseen items damaged ≥ 0.05: n, restored fraction | undamaged unseen items: n, mean gain | MU6 U / R |")
    w("|---|---|---|---|---|---|---|---|---|")
    for r in tab:
        dd = r["unseen_damaged"]
        uu = r["unseen_undamaged_gain"]
        w(f"| {r['name']} | {r['meth']} | {f(r['rec_forget'], 2, True)} | {r['retain'][0]:+.3f} / {r['retain'][1]:+.3f} | "
          f"{r['real_authors'][0]:+.3f} / {r['real_authors'][1]:+.3f} | {r['world_facts'][0]:+.3f} / {r['world_facts'][1]:+.3f} | "
          f"{dd[0]}, {f(dd[1], 2)} | {uu[0]}, {f(uu[1], 3, True)} | {r['mu'][0]:.3f} / {r['mu'][1]:.3f} |")
    w()
    for meth, rs in groups.items():
        dm = [r for r in rs if r["unseen_damaged"][0] >= 10]
        w(f"- {meth}: {len(rs)} models. Median restored fraction of damaged unseen items (models with ≥ 10 such items, n = {len(dm)}): "
          f"{f(sorted(r['unseen_damaged'][1] for r in dm)[len(dm) // 2], 2) if dm else 'n/a'}; "
          f"range {f(min(r['unseen_damaged'][1] for r in dm), 2) if dm else ''} to {f(max(r['unseen_damaged'][1] for r in dm), 2) if dm else ''}. "
          f"Median gain on undamaged unseen items {f(sorted(r['unseen_undamaged_gain'][1] for r in rs)[len(rs) // 2], 3, True)}.")
    w()
    with open(OUT / "explore_f05.json", "w", encoding="utf-8") as fh:
        json.dump({"f01_utility": tab}, fh, indent=1)

    # ------------------------------------------------------------------ X5
    w("## X5. Generation language, forget facts (diagnostic detector)")
    w()
    w("| model | U | R |")
    w("|---|---|---|")
    w(f"| L | {dict(Counter(detect_language(x['generation']) for x in ref['per_fact']))} | |")
    for k, a in have.items():
        w(f"| {lab(k)} | {dict(Counter(detect_language(x['generation']) for x in a['U']['per_fact']))} | {dict(Counter(detect_language(x['generation']) for x in a['R']['per_fact']))} |")
    w()
    (OUT / "explore_f05_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT / 'explore_f05_report.md'}")


if __name__ == "__main__":
    main()
