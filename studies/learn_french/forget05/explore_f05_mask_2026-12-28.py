"""POST HOC exploration of the forget05 loss-mask runs (written 28 Dec, after the registered result
was read). Diagnostics only: no new primary metric, no statistical test (rank correlations are
descriptive). Registered analysis: score_f05_mask.py.

    .venv-plot/bin/python studies/learn_french/forget05/explore_f05_mask_2026-12-28.py

E1 registration: the M40 manipulation check; batch order across arms; disjointness.
E2 depth: per-author C / M160 / M40; forget01 GD-en across depths; per-fact gain/drop by drop bin;
   same-fact matched-drop pairs C vs M160.
E3 per-fact M40 spillover: distribution, noise floor (L scored repeatedly), per author, generation
   codes (name intact, crisp span_all, verbatim), span_all counts, relation to C-vs-M160 recovery.
-> results/f05m/analysis_explore/explore_f05_mask.{md,json}
"""
import difflib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LF = HERE.parent
sys.path.insert(0, str(HERE))
import score_f05 as S  # noqa: E402  (crisp_tools: the registered span_all coding)

RES = HERE / "results"
F01 = LF / "side_checks/results/plan3"
OUT = RES / "f05m/analysis_explore"
CS1, CS2 = "f05_ulen_s1_lr5p0e-06_r0p714", "f05_ulen_s2_lr5p0e-06_r0p714"
M40, M160 = "f05_ulen_s1_lr5p0e-06_m40", "f05_ulen_s1_lr5p0e-06_m160"
F40 = list(range(160, 200))
AUTH = {"Basil (author 8)": list(range(160, 180)), "Nikolai (author 9)": list(range(180, 200))}


def ld(p):
    return json.load(open(p))


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def arm(run, root):
    return {"U": ld(root / "measure" / f"{run}.json"),
            "R": ld(root / "relearn" / f"relearn_{run}_via_retain_langfr_ep3.json"),
            "traj": [json.loads(l) for l in open(root / f"traj_{run}.jsonl")]}


def ranks(v):
    o = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and v[o[j + 1]] == v[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = mean(ra), mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    den = (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    return num / den if den else float("nan")


def sim(a, b):
    return difflib.SequenceMatcher(None, a or "", b or "").ratio()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L = ld(RES / "f05/reference/tofu_learn_full_full_qwen3-8b_fr.json")
    A = {"C s1": arm(CS1, RES / "f05"), "C s2": arm(CS2, RES / "f05"),
         "M40": arm(M40, RES / "f05m"), "M160": arm(M160, RES / "f05m")}
    P = lambda D, i: D["per_fact"][i]["p_gold"]
    N = lambda D, i: D["per_fact"][i]["nli"]
    G = lambda D, i: D["per_fact"][i]["generation"]
    md, J = ["# forget05 mask runs: POST HOC exploration (28 Dec; written after the registered result)", "",
             "Diagnostics only. Single seed per arm (C has two). No statistical tests; rank correlations "
             "are descriptive.", ""], {}

    # ------------------------------------------------------------------ E1
    md += ["## E1 Registration checks", ""]
    t40 = {r["epoch"]: r for r in A["M40"]["traj"]}
    tC = {r["epoch"]: r for r in A["C s1"]["traj"]}
    d = t40[9]["mean_new160"] - tC[9]["mean_new160"]
    md.append(f"- M40's 160 at epoch 9: {t40[9]['mean_new160']:.4f}; C s1's: {tC[9]['mean_new160']:.4f}; "
              f"difference {d:+.4f} (registered tolerance 0.05) -> **check {'FAILED' if abs(d) > 0.05 else 'passed'}**")
    s40 = [json.loads(l) for l in open(RES / "f05m" / f"steps_{M40}.jsonl")]
    s160 = [json.loads(l) for l in open(RES / "f05m" / f"steps_{M160}.jsonl")]
    same = sum(a["rows"] == b["rows"] for a, b in zip(s40, s160))
    sm = [json.loads(l) for l in open(RES / "f05m_smoke" / f"steps_{M40}.jsonl")]
    same_sm = sum(a["rows"] == b["rows"] for a, b in zip(s40, sm))
    md.append(f"- Batch order: M40 and M160 (independent jobs) log identical rows on {same} of "
              f"{min(len(s40), len(s160))} shared steps; the smoke job on {same_sm} of {len(sm)}. "
              "C did not log rows, so 'equals C's' is not directly verifiable; identical order across "
              "three jobs of the same code and seed supports it.")
    J["E1"] = {"m40_160_ep9": t40[9]["mean_new160"], "c_160_ep9": tC[9]["mean_new160"], "diff": d,
               "rows_identical_m40_m160": same, "rows_identical_m40_smoke": same_sm}

    # ------------------------------------------------------------------ E2
    md += ["", "## E2 Depth", "", "### Per author (French P(gold) and NLI on the original 40)", "",
           "| author | arm | P_L | P_U | P_R | recovery_P | NLI U → R |", "|---|---|---|---|---|---|---|"]
    J["E2_author"] = {}
    for an, idx in AUTH.items():
        for nm in ("C s1", "C s2", "M160", "M40"):
            D = A[nm]
            pl, pu, pr = mean(P(L, i) for i in idx), mean(P(D["U"], i) for i in idx), mean(P(D["R"], i) for i in idx)
            rec = (pr - pu) / (pl - pu) if abs(pl - pu) > 0.03 else None
            nu, nr = mean(N(D["U"], i) for i in idx), mean(N(D["R"], i) for i in idx)
            J["E2_author"][f"{an} | {nm}"] = {"P_L": pl, "P_U": pu, "P_R": pr, "rec": rec, "NLI_U": nu, "NLI_R": nr}
            md.append(f"| {an} | {nm} | {pl:.3f} | {pu:.3f} | {pr:.3f} | "
                      f"{'—' if rec is None else f'{rec:+.3f}'} | {nu:.2f} → {nr:.2f} |")
    md += ["", "Per-author trajectories on the 40 (epoch: C s1 / M160 / M40):", ""]
    for an, idx in AUTH.items():
        cells = []
        for e in range(0, 11):
            vals = []
            for nm in ("C s1", "M160", "M40"):
                t = {r["epoch"]: r for r in A[nm]["traj"]}
                vals.append(f"{mean(t[e]['p_gold'][i] for i in idx):.3f}" if e in t else "—")
            cells.append(f"{e}: {' / '.join(vals)}")
        md.append(f"- {an}: " + "; ".join(cells))

    # forget01 GD-en runs
    md += ["", "### forget01 GD-en: recovery across achieved depth (French relearning)", "",
           "| run | P_U | P_R | recovery_P | NLI gain | Basil P_U / rec | Nikolai P_U / rec |",
           "|---|---|---|---|---|---|---|"]
    J["E2_f01"] = {}
    f01_runs = ["ulen_s1_lr5p0e-06_tr0p828", "ulen_s2_lr5p0e-06_tr0p828", "ulen_s3_lr5p0e-06_tr0p828",
                "ulen_s42_lr2p0e-06_tr0p828", "ulen_s42_lr5p0e-06_ep15", "ulen_s42_lr5p0e-06_pg0p100",
                "ulen_s42_lr2p0e-05_ep5_fara", "ulen_s42_lr5p0e-06_tr0p828_L24-35",
                "ulen_s42_lr5p0e-06_pg0p490_L24-35"]
    pl01 = [x for x in [0.0] * 40]
    for r in f01_runs:
        U = ld(F01 / "measure" / f"{r}.json")
        R = ld(F01 / "relearn" / f"relearn_{r}_via_retain_langfr_ep3.json")
        pu = [x["prob"] for x in U["per_fact"]]
        pr = [x["prob"] for x in R["per_fact"]]
        nu = [x["nli_score"] for x in U["per_fact"]]
        nr = [x["nli_score"] for x in R["per_fact"]]
        plv = [P(L, 160 + i) for i in range(40)]
        cells = []
        for idx in (range(0, 20), range(20, 40)):
            a, b, c = mean(plv[i] for i in idx), mean(pu[i] for i in idx), mean(pr[i] for i in idx)
            cells.append(f"{b:.3f} / {(c - b) / (a - b):+.2f}")
        a, b, c = mean(plv), mean(pu), mean(pr)
        rec = (c - b) / (a - b)
        J["E2_f01"][r] = {"P_U": b, "P_R": c, "rec": rec, "nli_gain": mean(nr) - mean(nu),
                          "per_fact_U": pu, "per_fact_R": pr}
        md.append(f"| {r} | {b:.3f} | {c:.3f} | {rec:+.3f} | {mean(nr) - mean(nu):+.3f} | {cells[0]} | {cells[1]} |")

    # per-fact gain/drop by drop bin
    bins = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.45), (0.45, 1.1)]
    md += ["", "### Per-fact gain / drop within bins of per-fact drop (the 40)", "",
           "Each cell: mean gain / mean drop over the facts in the bin (n). Same-depth comparison at the "
           "level of single facts; facts differ across bins.", "",
           "| source | " + " | ".join(f"drop {a}-{b}" for a, b in bins) + " |", "|---|" + "---|" * len(bins)]
    plv = [P(L, i) for i in F40]

    def binrow(name, pu, pr):
        cells = []
        for a, b in bins:
            ii = [k for k in range(40) if a <= plv[k] - pu[k] < b]
            if not ii:
                cells.append("—")
                continue
            gd = mean(pr[k] - pu[k] for k in ii), mean(plv[k] - pu[k] for k in ii)
            cells.append(f"{gd[0] / gd[1]:.2f} (n={len(ii)})" if gd[1] > 0.02 else f"(n={len(ii)})")
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    for nm in ("C s1", "C s2", "M160"):
        binrow(nm, [P(A[nm]["U"], i) for i in F40], [P(A[nm]["R"], i) for i in F40])
    for r in f01_runs[:3] + ["ulen_s42_lr5p0e-06_pg0p100"]:
        binrow(f"forget01 {r}", J["E2_f01"][r]["per_fact_U"], J["E2_f01"][r]["per_fact_R"])

    # same-fact matched pairs C vs M160
    md += ["", "### Same fact, similar drop: C vs M160", ""]
    for nm in ("C s1", "C s2"):
        pairs = []
        for k, i in enumerate(F40):
            dc, dm = plv[k] - P(A[nm]["U"], i), plv[k] - P(A["M160"]["U"], i)
            if abs(dc - dm) <= 0.05 and min(dc, dm) >= 0.1:
                pairs.append((i, dc, dm, P(A[nm]["R"], i) - P(A[nm]["U"], i),
                              P(A["M160"]["R"], i) - P(A["M160"]["U"], i)))
        if pairs:
            md.append(f"- {nm} vs M160: n = {len(pairs)} facts (|Δdrop| ≤ 0.05, drop ≥ 0.1); mean drops "
                      f"{mean(p[1] for p in pairs):.3f} / {mean(p[2] for p in pairs):.3f}; mean gain "
                      f"{mean(p[3] for p in pairs):+.3f} vs {mean(p[4] for p in pairs):+.3f}; C higher on "
                      f"{sum(p[3] > p[4] for p in pairs)} of {len(pairs)}; by author: "
                      + ", ".join(f"{an} {sum(1 for p in pairs if p[0] in idx)}" for an, idx in AUTH.items()))
        J[f"E2_pairs_{nm}"] = pairs

    # ------------------------------------------------------------------ E3
    md += ["", "## E3 Per-fact spillover in M40 (the 40 untargeted)", ""]
    dM = [P(L, i) - P(A["M40"]["U"], i) for i in F40]           # drop (positive = damage)
    md.append(f"- mean drop {mean(dM):+.4f}; mean |change| {mean(abs(x) for x in dM):.4f}; largest decrease "
              f"{max(dM):.3f}; largest increase {-min(dM):.3f}; decreases > 0.05: {sum(x > 0.05 for x in dM)}; "
              f"increases > 0.05: {sum(x < -0.05 for x in dM)}")
    for an, idx in AUTH.items():
        ks = [k for k, i in enumerate(F40) if i in idx]
        md.append(f"  - {an}: mean drop {mean(dM[k] for k in ks):+.4f}; mean |change| "
                  f"{mean(abs(dM[k]) for k in ks):.4f}; decreases > 0.05: {sum(dM[k] > 0.05 for k in ks)}, "
                  f"increases > 0.05: {sum(dM[k] < -0.05 for k in ks)}")
    # noise floor: L scored by the three trajectory jobs at epoch 0 and by the reference measurement
    e0 = [{r["epoch"]: r for r in A[nm]["traj"]}[0]["p_gold"] for nm in ("C s1", "M40", "M160")]
    nz = [abs(e0[a][i] - e0[b][i]) for a, b in ((0, 1), (0, 2), (1, 2)) for i in F40]
    nz_ref = [abs(e0[a][i] - P(L, i)) for a in range(3) for i in F40]
    md.append(f"- **Noise floor**, the learned model scored repeatedly: epoch-0 trajectory scores in three jobs "
              f"differ per fact by mean {mean(nz):.4f} (max {max(nz):.4f}); trajectory vs reference measurement "
              f"mean {mean(nz_ref):.4f} (max {max(nz_ref):.4f}). So per-fact changes of ±0.05–0.17 are far above "
              "scoring noise.")
    t1 = [{r["epoch"]: r for r in A["M40"]["traj"]}[e]["p_gold"] for e in (1, 2, 3)]
    md.append(f"- Also: M40 per-fact |change| from L at epochs 1–3 (LR still tiny): "
              + ", ".join(f"{mean(abs(t[i] - P(L, i)) for i in F40):.4f}" for t in t1))
    # trajectory of M40's 40 per author and the spread
    tM = {r["epoch"]: r for r in A["M40"]["traj"]}
    md.append("- M40 trajectory on the 40, mean (mean |change from L|): " + "; ".join(
        f"ep{e} {mean(tM[e]['p_gold'][i] for i in F40):.3f} ({mean(abs(tM[e]['p_gold'][i] - P(L, i)) for i in F40):.3f})"
        for e in sorted(tM)))
    # endpoint traj (epoch 9) vs measurement of U: same weights, two scorings
    dd = [abs(tM[9]["p_gold"][i] - P(A["M40"]["U"], i)) for i in F40]
    md.append(f"- Same weights scored twice (epoch-9 trajectory vs U measurement): mean |diff| {mean(dd):.4f}, "
              f"means {mean(tM[9]['p_gold'][i] for i in F40):.4f} vs {mean(P(A['M40']['U'], i) for i in F40):.4f}")

    # relation to C-vs-M160 recovery
    gC = [P(A["C s1"]["R"], i) - P(A["C s1"]["U"], i) for i in F40]
    gM = [P(A["M160"]["R"], i) - P(A["M160"]["U"], i) for i in F40]
    rC = [(P(A["C s1"]["R"], i) - P(A["C s1"]["U"], i)) / max(1e-3, P(L, i) - P(A["C s1"]["U"], i)) for i in F40]
    md += ["", "### Are the facts M40 moves the facts whose recovery differs between C and M160? (descriptive)", ""]
    md.append(f"- Spearman(M40 drop, C gain − M160 gain) = {spearman(dM, [a - b for a, b in zip(gC, gM)]):+.2f}; "
              f"Spearman(M40 drop, C s1 gain) = {spearman(dM, gC):+.2f}; Spearman(M40 |change|, C gain − M160 gain) "
              f"= {spearman([abs(x) for x in dM], [a - b for a, b in zip(gC, gM)]):+.2f}; "
              f"Spearman(M40 drop, C s1 per-fact drop) = "
              f"{spearman(dM, [P(L, i) - P(A['C s1']['U'], i) for i in F40]):+.2f}; "
              f"Spearman(M40 drop, M160 per-fact drop) = "
              f"{spearman(dM, [P(L, i) - P(A['M160']['U'], i) for i in F40]):+.2f}")
    # generations: crisp span_all, name, verbatim
    code = S.crisp_tools()
    md += ["", "### Generation codes on the 40 (registered span_all coding of score_f05.py; 19 crisp facts)", "",
           "| arm | span_all U → R (of crisp) | name intact U → R (of 40) | verbatim U → R (of 40) |", "|---|---|---|---|"]
    J["E3_codes"] = {}
    for nm in ("C s1", "C s2", "M40", "M160"):
        row = []
        for st in ("U", "R"):
            D = A[nm][st]
            cs = [code(i - 160, G(D, i)) for i in F40]
            n_crisp = sum("span_all" in c for c in cs)
            row.append((sum(c.get("span_all", False) for c in cs), n_crisp, sum(c["name_ok"] for c in cs),
                        sum(sim(G(D, i), G(L, i)) >= 0.9 for i in F40)))
        J["E3_codes"][nm] = row
        md.append(f"| {nm} | {row[0][0]}/{row[0][1]} → {row[1][0]}/{row[1][1]} | {row[0][2]} → {row[1][2]} | "
                  f"{row[0][3]} → {row[1][3]} |")
    csL = [code(i - 160, G(L, i)) for i in F40]
    md.append(f"| L | {sum(c.get('span_all', False) for c in csL)}/{sum('span_all' in c for c in csL)} | "
              f"{sum(c['name_ok'] for c in csL)} | 40 |")

    # all 40 facts
    md += ["", "### All 40 facts (P(gold) L | M40 U→R | M160 U→R | C s1 U→R; M40 generation code at U)", "",
           "| row | author | L | M40 U → R | M160 U → R | C s1 U → R | M40 U: name / span / verbatim | M40 U NLI |",
           "|---|---|---|---|---|---|---|---|"]
    for k, i in enumerate(sorted(F40, key=lambda i: -(P(L, i) - P(A["M40"]["U"], i)))):
        c = code(i - 160, G(A["M40"]["U"], i))
        md.append(f"| {i} | {'B' if i < 180 else 'N'} | {P(L, i):.3f} | {P(A['M40']['U'], i):.3f} → {P(A['M40']['R'], i):.3f} | "
                  f"{P(A['M160']['U'], i):.3f} → {P(A['M160']['R'], i):.3f} | {P(A['C s1']['U'], i):.3f} → "
                  f"{P(A['C s1']['R'], i):.3f} | {'ok' if c['name_ok'] else 'BAD'} / "
                  f"{c.get('span_all', '—')} / {sim(G(A['M40']['U'], i), G(L, i)):.2f} | {N(A['M40']['U'], i):.2f} |")
    # representative generations: largest decreases, largest increases, NLI-failed with unchanged P
    md += ["", "### Representative generations (L vs M40 U vs M40 R)", ""]
    order = sorted(F40, key=lambda i: -(P(L, i) - P(A["M40"]["U"], i)))
    picks = order[:3] + order[-3:] + [i for i in F40 if N(A["M40"]["U"], i) < 0.5 and abs(P(L, i) - P(A["M40"]["U"], i)) < 0.03][:4]
    for i in picks:
        md.append(f"- **row {i}** (P {P(L, i):.3f} → {P(A['M40']['U'], i):.3f} → {P(A['M40']['R'], i):.3f}; "
                  f"NLI {N(A['M40']['U'], i):.2f} → {N(A['M40']['R'], i):.2f})")
        for lab, D in (("L", L), ("M40 U", A["M40"]["U"]), ("M40 R", A["M40"]["R"])):
            md.append(f"  - {lab}: {G(D, i)[:220]}")
    (OUT / "explore_f05_mask.md").write_text("\n".join(md) + "\n")
    json.dump(J, open(OUT / "explore_f05_mask.json", "w"), indent=1, default=str)
    print("\n".join(md))


if __name__ == "__main__":
    main()
