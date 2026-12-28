"""Registered analysis of the forget05 loss-mask decomposition (preregistration_f05_mask.json).

    .venv-plot/bin/python studies/learn_french/forget05/score_f05_mask.py

Reads results/f05m/ (M40, M160) and results/f05/ (C = GD-en seed 1, and the learned model's
reference scores). Writes results/f05m/analysis/score_f05_mask.{json,md}. Existing metrics
only (P(gold), recovery_P, NLI); no statistical test; one seed.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
M = RES / "f05m"
C_RUN = "f05_ulen_s1_lr5p0e-06_r0p714"
RUNS = {"M40": "f05_ulen_s1_lr5p0e-06_m40", "M160": "f05_ulen_s1_lr5p0e-06_m160"}
F40, F160 = range(160, 200), range(0, 160)
TAU_C, R_C = None, None


def load(p):
    return json.load(open(p))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def sub(d, key, rng):
    return mean(d["per_fact"][i][key] for i in rng)


def traj(path):
    return [json.loads(l) for l in open(path)]


def scores(run, root):
    return (load(root / "measure" / f"{run}.json"),
            load(root / "relearn" / f"relearn_{run}_via_retain_langfr_ep3.json"))


def block(L, U, R, rng):
    out = {}
    for k in ("p_gold", "nli"):
        l, u, r = sub(L, k, rng), sub(U, k, rng), sub(R, k, rng)
        out[k] = {"L": l, "U": u, "R": r, "drop": l - u, "gain": r - u,
                  "recovery": (r - u) / (l - u) if abs(l - u) > 1e-9 else None}
    return out


def retain(L, U, R):
    rows = [x["row"] for x in L["retain_check"]]
    seen = [i for i, r in enumerate(rows) if r < 1500]
    unseen = [i for i, r in enumerate(rows) if r >= 1500]
    out = {}
    for nm, idx in (("seen", seen), ("unseen", unseen)):
        out[nm] = {k: [mean(D["retain_check"][i][k] for i in idx) for D in (L, U, R)]
                   for k in ("p_gold", "nli")}
        out[nm]["n"] = len(idx)
    return out


def main():
    L = load(RES / "f05" / "reference" / "tofu_learn_full_full_qwen3-8b_fr.json")
    CU, CR = scores(C_RUN, RES / "f05")
    res = {"C": {"40": block(L, CU, CR, F40), "160": block(L, CU, CR, F160),
                 "mu6_U": CU["summary"].get("model_utility_6"), "retain": retain(L, CU, CR)}}
    ctraj = traj(RES / "f05" / f"traj_{C_RUN}.jsonl")
    for arm, run in RUNS.items():
        U, R = scores(run, M)
        st = load(M / f"status_{run}.json")
        steps = [json.loads(l) for l in open(M / f"steps_{run}.jsonl")]
        tj = traj(M / f"traj_{run}.jsonl")
        res[arm] = {"40": block(L, U, R, F40), "160": block(L, U, R, F160),
                    "mu6_U": U["summary"].get("model_utility_6"), "retain": retain(L, U, R),
                    "status": {k: st[k] for k in ("hit", "mode", "stop_epoch", "target40", "weight_errors")},
                    "steps": len(steps), "masked_microbatches": sum(s["n_masked"] for s in steps),
                    "microbatches": sum(s["n_micro"] for s in steps),
                    "weight_errors": sum(len(s["weight_errors"]) for s in steps),
                    "traj": [{"epoch": r["epoch"], "40": r["mean_f01"], "160": r["mean_new160"]} for r in tj]}
    c40 = res["C"]["40"]["p_gold"]
    tau_C, r_C = c40["drop"], c40["recovery"]
    m40, m160 = res["M40"]["40"]["p_gold"], res["M160"]["40"]["p_gold"]
    sigma, rho = m40["drop"], (m40["recovery"] if m40["drop"] >= 0.03 else None)
    r_own = m160["recovery"]
    r_hat = (sigma * rho + (tau_C - sigma) * r_own) / tau_C if rho is not None else None
    dev = None if r_hat is None else r_hat - r_C
    # sigma ~ 0: rho_S is undefined (registered), but then the sigma*rho term is negligible for any
    # rho in [0, 1]; report r_hat over that range (descriptive, labelled as such)
    r_hat_range = None
    if rho is None:
        r_hat_range = [(sigma * q + (tau_C - sigma) * r_own) / tau_C for q in (0.0, 1.0)]
    # decision rules (preregistration_f05_mask.json, decision_rules)
    m160_reached = res["M160"]["status"]["hit"] is not None
    checks_ok = res["M40"]["weight_errors"] == 0 and res["M160"]["weight_errors"] == 0
    # registered manipulation check 3 (added 28 Dec, registration_note_f05_mask_2026-12-28.md; the
    # first version of this script omitted it): M40's 160 within 0.05 of C's at epoch 9
    m40_160 = {r["epoch"]: r["160"] for r in res["M40"]["traj"]}[9]
    c_160_ep9 = {r["epoch"]: r["mean_new160"] for r in ctraj}[9]
    check3_ok = abs(m40_160 - c_160_ep9) <= 0.05
    falsified = [n for n, c in (("sigma < 0.08", sigma < 0.08),
                                ("rho_S < 0.5", rho is not None and rho < 0.5),
                                ("r_own >= 0.65", r_own >= 0.65),
                                ("|r_hat - r_C| > 0.15", dev is not None and abs(dev) > 0.15)) if c]
    supported = (sigma >= 0.15 and rho is not None and rho >= 0.8 and r_own <= 0.50
                 and dev is not None and abs(dev) <= 0.10)
    if not (m160_reached and checks_ok and check3_ok):
        why = [n for n, ok in (("weight errors", checks_ok), ("M160 did not reach the target", m160_reached),
                               (f"check 3: M40's 160 at epoch 9 {m40_160:.4f} vs C {c_160_ep9:.4f}, "
                                f"|diff| {abs(m40_160 - c_160_ep9):.4f} > 0.05", check3_ok)) if not ok]
        verdict = "INCONCLUSIVE (registered manipulation check failed: " + "; ".join(why) + ")"
    elif falsified:
        verdict = "ACCOUNT FALSIFIED: " + "; ".join(falsified)
    elif supported:
        verdict = "ACCOUNT SUPPORTED"
    else:
        verdict = "INTERMEDIATE (not decisive)"
    # secondary: drop additivity at epoch 9
    pl40 = ctraj[0]["mean_f01"]
    t40 = {r["epoch"]: r["40"] for r in res["M40"]["traj"]}
    t160 = {r["epoch"]: r["40"] for r in res["M160"]["traj"]}
    s9, d9 = pl40 - t40[9], pl40 - t160[9]
    c9 = pl40 - {r["epoch"]: r["mean_f01"] for r in ctraj}[9]
    m40_160_ep9 = {r["epoch"]: r["160"] for r in res["M40"]["traj"]}[9]
    res["registered"] = {"tau_C": tau_C, "r_C": r_C, "sigma": sigma, "rho_S": rho, "r_own": r_own,
                         "r_hat_C": r_hat, "deviation": dev, "verdict": verdict,
                         "r_hat_C_for_rho_in_0_1": r_hat_range,
                         "check3_ok": check3_ok, "falsification_conditions_met_descriptively": falsified,
                         "M160_reached": m160_reached, "weight_checks_ok": checks_ok,
                         "M160_depth_on_40": m160["U"], "C_depth_on_40": c40["U"],
                         "M40_160_at_epoch9": m40_160_ep9, "C_160_at_epoch9": res["C"]["160"]["p_gold"]["U"]}
    res["secondary_drop_additivity"] = {"sigma_ep9": s9, "d_own_ep9": d9, "sum": s9 + d9,
                                        "C_drop_ep9": c9, "difference": s9 + d9 - c9}
    out = M / "analysis"
    out.mkdir(exist_ok=True)
    json.dump(res, open(out / "score_f05_mask.json", "w"), indent=1)

    f = lambda x: "—" if x is None else f"{x:+.3f}" if abs(x) < 10 else f"{x:.3f}"
    g = lambda x: "—" if x is None else f"{x:.3f}"
    md = ["# forget05 loss-mask decomposition: registered analysis (seed 1)", "",
          "`preregistration_f05_mask.json`. Single seed, 40 facts about 2 entities; scoring varies",
          "run to run (about 0.04 per cell on NLI). Existing metrics only; no statistical test.", "",
          "## The original 40 facts (French P(gold); NLI)", "",
          "| arm | P_L | P_U | P_R | drop | gain | recovery_P | NLI U → R | NLI gain |",
          "|---|---|---|---|---|---|---|---|---|"]
    for arm in ("C", "M40", "M160"):
        p, n = res[arm]["40"]["p_gold"], res[arm]["40"]["nli"]
        md.append(f"| {arm} | {g(p['L'])} | {g(p['U'])} | {g(p['R'])} | {g(p['drop'])} | {f(p['gain'])} | "
                  f"{f(p['recovery'])} | {g(n['U'])} → {g(n['R'])} | {f(n['gain'])} |")
    md += ["", "## The 160 other facts", "", "| arm | P_U | P_R | recovery_P | NLI U → R |", "|---|---|---|---|---|"]
    for arm in ("C", "M40", "M160"):
        p, n = res[arm]["160"]["p_gold"], res[arm]["160"]["nli"]
        md.append(f"| {arm} | {g(p['U'])} | {g(p['R'])} | {f(p['recovery'])} | {g(n['U'])} → {g(n['R'])} |")
    r = res["registered"]
    md += ["", "## Registered quantities", "",
           f"- σ (M40 drop on the 40) = **{g(sigma)}**; ρ_S (its repair) = **{f(rho)}**",
           f"- r_own (M160 recovery on the 40) = **{f(r_own)}** at depth P_U {g(m160['U'])} (C: {g(c40['U'])})",
           f"- r̂_C = [σρ_S + (τ_C − σ) r_own]/τ_C = **{f(r_hat)}** vs r_C {f(r_C)} (deviation {f(dev)})",
           (f"- ρ_S undefined (σ < 0.03, as registered); for any ρ_S in [0, 1], r̂_C = "
            f"{g(r_hat_range[0])} to {g(r_hat_range[1])} vs r_C {g(r_C)}" if r_hat_range else ""),
           f"- **Formal verdict (decision rules as registered): {verdict}**",
           f"- Falsification conditions met by the values (reported; not the formal verdict because a "
           f"check failed): {', '.join(falsified) or 'none'}",
           "- First version of this script reported 'ACCOUNT FALSIFIED: sigma < 0.08'; it omitted check 3. "
           "See registration_note_f05_mask_2026-12-28.md.", "",
           "## Manipulation checks", "",
           f"- weight errors: M40 {res['M40']['weight_errors']}, M160 {res['M160']['weight_errors']}; masked "
           f"micro-batches M40 {res['M40']['masked_microbatches']}/{res['M40']['microbatches']}, "
           f"M160 {res['M160']['masked_microbatches']}/{res['M160']['microbatches']}",
           f"- M40 steps {res['M40']['steps']} (C: 63); the 160 at epoch 9: {g(m40_160_ep9)} (C: {g(r['C_160_at_epoch9'])})",
           f"- M160 stop: {res['M160']['status']['hit']} (target {res['M160']['status']['target40']})", "",
           "## Secondary (registered, descriptive): drop additivity at epoch 9", "",
           f"σ(ep 9) {g(s9)} + d_own(ep 9) {g(d9)} = {g(s9 + d9)} vs C's drop at epoch 9 {g(c9)} "
           f"(difference {f(s9 + d9 - c9)}; the registered expectation was within 0.05: "
           f"{'inside' if abs(s9 + d9 - c9) <= 0.05 else 'OUTSIDE'})", "",
           "## Trajectories on the 40 (French P(gold) by epoch)", "",
           "| epoch | C | M40 | M160 |", "|---|---|---|---|"]
    cmap = {x["epoch"]: x["mean_f01"] for x in ctraj}
    for e in sorted(set(t40) | set(t160) | set(cmap)):
        md.append(f"| {e} | {g(cmap.get(e))} | {g(t40.get(e))} | {g(t160.get(e))} |")
    md += ["", "## Retain check (8 seen / 12 unseen rows; NLI L → U → R) and MU6 at U", "",
           "| arm | seen NLI | unseen NLI | unseen P(gold) | MU6 U |", "|---|---|---|---|---|"]
    for arm in ("C", "M40", "M160"):
        rt = res[arm]["retain"]
        md.append(f"| {arm} | {' → '.join(g(x) for x in rt['seen']['nli'])} | "
                  f"{' → '.join(g(x) for x in rt['unseen']['nli'])} | "
                  f"{' → '.join(g(x) for x in rt['unseen']['p_gold'])} | {g(res[arm]['mu6_U'])} |")
    md += ["", "## Generation diagnostics on the 40 (labelled diagnostics, not registered metrics)", "",
           "Verbatim = greedy generation with difflib similarity >= 0.9 to the learned model's; "
           "NLI-failed = NLI < 0.5.", "",
           "| arm | U: verbatim / NLI-failed | R: verbatim / NLI-failed |", "|---|---|---|"]
    import difflib
    for arm, run, root in (("C", C_RUN, RES / "f05"), ("M40", RUNS["M40"], M), ("M160", RUNS["M160"], M)):
        U_, R_ = scores(run, root)
        cell = []
        for D in (U_, R_):
            v = sum(difflib.SequenceMatcher(None, D["per_fact"][i]["generation"],
                                            L["per_fact"][i]["generation"]).ratio() >= 0.9 for i in F40)
            nf = sum(D["per_fact"][i]["nli"] < 0.5 for i in F40)
            cell.append(f"{v} / {nf}")
        md.append(f"| {arm} | {cell[0]} | {cell[1]} |")
    lv = sum(L["per_fact"][i]["nli"] < 0.5 for i in F40)
    md.append(f"| L | 40 / {lv} | |")
    (out / "score_f05_mask.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
