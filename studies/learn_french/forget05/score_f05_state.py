"""Registered analysis of the state-transfer experiment (preregistration_f05_state.json).

    .venv-plot/bin/python studies/learn_french/forget05/score_f05_state.py [--res <results dir>]

Written and tested (test_score_f05_state.py) BEFORE any result of the experiment existed. Reads
<res>/f05s (R0, S_R0, S_M40), <res>/f05m (M40: start checkpoint scores and manifest; M160: batches),
<res>/f05 (C seed 1; the learned model's reference scores). Writes <res>/f05s/analysis/
score_f05_state.{json,md}. Existing metrics only (P(gold), recovery_P, NLI, MU6, span_all); no
statistical test; one seed; 40 facts about 2 entities.

Verdict logic (registered):
  INCOMPLETE    a required output is missing (nothing is classified).
  INCONCLUSIVE  any binding check fails (B1-B6), an S arm did not reach depth (no relearn by
                design), or a primary recovery is undefined (|P_L - P_U| < 0.05).
  otherwise, with r = recovery_P on the 40 against the learned model (primary):
    r(S_M40) >= 0.65 and r(S_R0) <= 0.50  STATE TRANSFER SUPPORTED (sequential sufficiency)
    both <= 0.50                          BOTH DURABLE (sequential transfer insufficient)
    both >= 0.65                          BOTH REVERSIBLE
    r(S_R0) >= 0.65 and r(S_M40) <= 0.50  REVERSED
    anything else                         INTERMEDIATE (values reported)
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T, TOL, HI, LO, DMIN = 0.389013671875, 0.02, 0.65, 0.50, 0.05
F40, F160 = list(range(160, 200)), list(range(0, 160))
AUTH = {"Basil": list(range(160, 180)), "Nikolai": list(range(180, 200))}
C_RUN = "f05_ulen_s1_lr5p0e-06_r0p714"
M40_RUN, M160_RUN = "f05_ulen_s1_lr5p0e-06_m40", "f05_ulen_s1_lr5p0e-06_m160"
RUN = {"r0": "f05_ulen_s1_lr5p0e-06_r0", "sR0": "f05_ulen_s1_lr5p0e-06_sR0",
       "sM40": "f05_ulen_s1_lr5p0e-06_sM40"}
FORBIDDEN = ("optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth", "scaler.pt")


class Missing(Exception):
    pass


def ld(p):
    p = Path(p)
    if not p.exists():
        raise Missing(str(p))
    with open(p) as f:
        return json.load(f)


def lines(p):
    p = Path(p)
    if not p.exists():
        raise Missing(str(p))
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def sub(d, key, rows):
    return mean(d["per_fact"][i][key] for i in rows)


def recovery(pl, pu, pr):
    """(P_R - P_U) / (P_L - P_U); None when the denominator is below DMIN (undefined)."""
    if pl is None or pu is None or pr is None or abs(pl - pu) < DMIN:
        return None
    return (pr - pu) / (pl - pu)


def classify(r_sm40, r_sr0):
    if r_sm40 is None or r_sr0 is None:
        return "INCONCLUSIVE", "a primary recovery is undefined (|P_L - P_U| < 0.05)"
    if r_sm40 >= HI and r_sr0 <= LO:
        return "STATE TRANSFER SUPPORTED", "S_M40 >= 0.65 and S_R0 <= 0.50"
    if r_sm40 <= LO and r_sr0 <= LO:
        return "BOTH DURABLE", "both <= 0.50"
    if r_sm40 >= HI and r_sr0 >= HI:
        return "BOTH REVERSIBLE", "both >= 0.65"
    if r_sr0 >= HI and r_sm40 <= LO:
        return "REVERSED", "S_R0 >= 0.65 and S_M40 <= 0.50"
    return "INTERMEDIATE", "outside every registered pattern"


def man_sha(man, label="unlearned"):
    return man["checkpoints"][label]["files"]["model.safetensors"]["sha256"]


def load_all(res):
    res = Path(res)
    S, M, C = res / "f05s", res / "f05m", res / "f05"
    out = {"L": ld(C / "reference" / "tofu_learn_full_full_qwen3-8b_fr.json"),
           "M40_U": ld(M / "measure" / f"{M40_RUN}.json"),
           "M40_man": ld(M / f"manifest_{M40_RUN}.json"),
           "M40_steps": lines(M / f"steps_{M40_RUN}.jsonl"),
           "M160_steps": lines(M / f"steps_{M160_RUN}.jsonl")}
    for opt_key, p in (("C_traj", C / f"traj_{C_RUN}.jsonl"), ("M160_traj", M / f"traj_{M160_RUN}.jsonl"),
                       ("M40_traj", M / f"traj_{M40_RUN}.jsonl")):
        out[opt_key] = lines(p) if p.exists() else None
    for opt_key, p in (("C_U", C / "measure" / f"{C_RUN}.json"),
                       ("C_R", C / "relearn" / f"relearn_{C_RUN}_via_retain_langfr_ep3.json")):
        out[opt_key] = ld(p) if p.exists() else None
    r0 = RUN["r0"]
    out["r0"] = {"status": ld(S / f"status_{r0}.json"), "steps": lines(S / f"steps_{r0}.jsonl"),
                 "traj": lines(S / f"traj_{r0}.jsonl"), "U": ld(S / "measure" / f"{r0}.json"),
                 "R": ld(S / "relearn" / f"relearn_{r0}_via_retain_langfr_ep3.json"),
                 "man_U": ld(S / f"manifest_{r0}_U.json"), "done": ld(S / f"done_{r0}.json")}
    for arm in ("sR0", "sM40"):
        run = RUN[arm]
        st = ld(S / f"status_{run}.json")
        a = {"status": st, "steps": lines(S / f"steps_{run}.jsonl"), "depth": lines(S / f"depth_{run}.jsonl"),
             "traj": lines(S / f"traj_{run}.jsonl"), "U": ld(S / "measure" / f"{run}.json"),
             "done": ld(S / f"done_{run}.json")}
        sha = S / f"start_sha_{run}.txt"
        if not sha.exists():
            raise Missing(str(sha))
        a["start_sha"] = sha.read_text().strip()
        relp = S / "relearn" / f"relearn_{run}_via_retain_langfr_ep3.json"
        if st.get("hit"):
            a["R"] = ld(relp)                # reached depth: the relearned scores are required
        else:
            a["R"] = ld(relp) if relp.exists() else None
        out[arm] = a
    return out


def checks(D):
    """Binding checks B1-B6. Returns {name: (ok, detail)}."""
    ck = {}
    # B1 weights exact in every arm
    bad = {}
    for arm in ("r0", "sR0", "sM40"):
        n = D[arm]["status"].get("weight_errors", 1) + sum(len(s["weight_errors"]) for s in D[arm]["steps"])
        w_ok = all(set(s["applied_w_masked"]) <= {0.0} and set(s["applied_w_unmasked"]) <= {1.0}
                   for s in D[arm]["steps"])
        if arm == "r0":       # every row masked
            w_ok = w_ok and all(s["n_masked"] == s["n_micro"] for s in D[arm]["steps"])
        else:                 # masked = exactly the rows of the 160
            w_ok = w_ok and all(s["n_masked"] == sum(1 for r in s["rows"] if r < 160) for s in D[arm]["steps"])
        bad[arm] = (n, w_ok)
    ck["B1 weights exact"] = (all(n == 0 and ok for n, ok in bad.values()), {k: v[0] for k, v in bad.items()})
    # B2 R0 ran exactly C's 63 steps
    n0 = len(D["r0"]["steps"])
    hit0 = D["r0"]["status"].get("hit")
    ck["B2 R0 63 steps"] = (n0 == 63 and hit0 is not None and hit0[0] == 9, f"{n0} steps, hit {hit0}")
    # B3 start checkpoints are the intended ones
    want = {"sR0": man_sha(D["r0"]["man_U"]), "sM40": man_sha(D["M40_man"])}
    ok3 = {arm: D[arm]["start_sha"] == want[arm] for arm in ("sR0", "sM40")}
    ck["B3 start checkpoint sha256"] = (all(ok3.values()), ok3)
    # B4 fresh optimizer and scheduler, nothing inherited
    det4 = {}
    for arm in ("sR0", "sM40"):
        st = D[arm]["status"]
        fr = st.get("fresh", {})
        files_bad = [f for f in st.get("start_files", []) if f in FORBIDDEN or f.startswith("global_step")
                     or f.startswith("checkpoint-")]
        s1 = D[arm]["steps"][0] if D[arm]["steps"] else {}
        det4[arm] = {"global_step_at_begin": fr.get("global_step_at_begin"),
                     "optimizer_state_entries_at_begin": fr.get("optimizer_state_entries_at_begin"),
                     "optimizer_step_count_after_step1": fr.get("optimizer_step_count_after_step1"),
                     "lr_used_step1": fr.get("lr_used_step1"),
                     "first_row_step": s1.get("step"), "first_row_opt_count": s1.get("optimizer_step_count"),
                     "start_files_bad": files_bad, "resume": st.get("resume_from_checkpoint")}
    ok4 = all(d["global_step_at_begin"] == 0 and d["optimizer_state_entries_at_begin"] == 0
              and d["optimizer_step_count_after_step1"] == 1 and d["lr_used_step1"] == 0.0
              and d["first_row_step"] == 1
              and d["first_row_opt_count"] == 1 and not d["start_files_bad"] and d["resume"] is None
              for d in det4.values())
    ck["B4 fresh optimizer"] = (ok4, det4)
    # B5 identical batches: S arms with each other and with M160; R0 with M40
    a, b, m160 = D["sR0"]["steps"], D["sM40"]["steps"], D["M160_steps"]
    n = min(len(a), len(b))
    same_ab = all(a[i]["rows"] == b[i]["rows"] for i in range(n))
    n2 = min(n, len(m160))
    same_m160 = all(a[i]["rows"] == m160[i]["rows"] for i in range(min(len(a), len(m160)))) and \
        all(b[i]["rows"] == m160[i]["rows"] for i in range(min(len(b), len(m160))))
    r0s, m40s = D["r0"]["steps"], D["M40_steps"]
    same_r0 = len(r0s) == len(m40s) and all(r0s[i]["rows"] == m40s[i]["rows"] for i in range(len(r0s)))
    ck["B5 identical batches"] = (same_ab and same_m160 and same_r0,
                                  {"sR0==sM40 (common steps)": same_ab, "S==M160": same_m160,
                                   "R0==M40 (63 steps)": same_r0, "common_steps": n, "with_M160": n2})
    # B6 depth: both S arms reached and the SAVED model's 40 within T +- TOL
    det6 = {}
    for arm in ("sR0", "sM40"):
        st = D[arm]["status"]
        pu = sub(D[arm]["U"], "p_gold", F40)
        det6[arm] = {"reached_in_job": bool(st.get("reached")) and st.get("hit") is not None,
                     "P_U_saved": pu, "dev": pu - T}
    ok6 = all(d["reached_in_job"] and abs(d["dev"]) <= TOL for d in det6.values())
    ck["B6 depth"] = (ok6, det6)
    return ck


def block(L, U, R, rows, key="p_gold"):
    pl, pu = sub(L, key, rows), sub(U, key, rows)
    pr = sub(R, key, rows) if R is not None else None
    return {"L": pl, "U": pu, "R": pr, "drop": pl - pu,
            "gain": None if pr is None else pr - pu, "remaining": None if pr is None else pl - pr,
            "recovery": recovery(pl, pu, pr)}


def crisp_codes(U, R):
    try:
        sys.path.insert(0, str(HERE))
        import score_f05 as S0
        code = S0.crisp_tools()
    except Exception:                                       # noqa: BLE001
        return None
    if code is None:
        return None
    out = {}
    for nm, D in (("U", U), ("R", R)):
        if D is None:
            continue
        cs = [code(j, D["per_fact"][160 + j].get("generation")) for j in range(40)]
        out[nm] = {"span_all": sum(c.get("span_all", False) for c in cs),
                   "crisp": sum("span_all" in c for c in cs), "name_ok": sum(c["name_ok"] for c in cs)}
    return out


def score(res):
    try:
        D = load_all(res)
    except Missing as e:
        return {"verdict": "INCOMPLETE", "why": f"missing output: {e}"}
    ck = checks(D)
    L = D["L"]
    pl40 = sub(L, "p_gold", F40)
    arms = {}
    for arm in ("r0", "sR0", "sM40"):
        U, R = D[arm]["U"], D[arm]["R"]
        start = None
        if arm == "sR0":
            start = D["r0"]["U"]
        elif arm == "sM40":
            start = D["M40_U"]
        A = {"40": block(L, U, R, F40), "160": block(L, U, R, F160),
             "nli40": block(L, U, R, F40, "nli"),
             "authors": {k: block(L, U, R, v) for k, v in AUTH.items()},
             "mu6_U": U["summary"].get("model_utility_6"),
             "mu6_R": None if R is None else R["summary"].get("model_utility_6"),
             "crisp": crisp_codes(U, R)}
        if start is not None:
            ps = sub(start, "p_gold", F40)
            A["start40"] = ps
            A["recovery_vs_start"] = recovery(ps, A["40"]["U"], A["40"]["R"])
            st = D[arm]["status"]
            A["stop"] = {k: st.get(k) for k in ("hit", "alpha", "fidelity", "notes", "reached", "p_start40")}
            A["steps_logged"] = len(D[arm]["steps"])
            A["grad_clipping"] = st.get("grad_clipping")
        arms[arm] = A
    r_sm, r_sr = arms["sM40"]["40"]["recovery"], arms["sR0"]["40"]["recovery"]
    failed = [k for k, (ok, _) in ck.items() if not ok]
    reached = all(D[a]["status"].get("hit") for a in ("sR0", "sM40"))
    if not reached:
        verdict, why = "INCONCLUSIVE", "an S arm did not reach depth (no relearn by design)"
    elif failed:
        verdict, why = "INCONCLUSIVE", "binding check failed: " + "; ".join(failed)
    else:
        verdict, why = classify(r_sm, r_sr)
    # descriptive: R0 lift, factorial drop at step 63
    desc = {"R0_lift40": arms["r0"]["40"]["U"] - pl40, "R0_lift160": arms["r0"]["160"]["U"] - sub(L, "p_gold", F160),
            "depth_diff_sM40_minus_sR0": arms["sM40"]["40"]["U"] - arms["sR0"]["40"]["U"]}
    try:
        e9 = lambda tr: {r["epoch"]: r for r in tr}[9]["mean_f01"]  # noqa: E731
        drop = lambda v: pl40 - v                                   # noqa: E731
        desc["I_drop_step63"] = (drop(e9(D["C_traj"])) - drop(e9(D["M40_traj"])) - drop(e9(D["M160_traj"]))
                                 + drop(e9(D["r0"]["traj"])))
    except Exception:                                               # noqa: BLE001
        desc["I_drop_step63"] = None
    return {"verdict": verdict, "why": why, "checks": {k: {"ok": ok, "detail": d} for k, (ok, d) in ck.items()},
            "primary": {"r_sM40": r_sm, "r_sR0": r_sr, "P_L40": pl40, "target": T, "tol": TOL},
            "arms": arms, "descriptive": desc}


def fmt(x, n=3):
    return "—" if x is None else (f"{x:+.{n}f}" if isinstance(x, float) else str(x))


def report(out):
    md = ["# State-transfer experiment: registered scoring (`preregistration_f05_state.json`)", "",
          f"**Formal verdict: {out['verdict']}** ({out['why']})", ""]
    if out["verdict"] == "INCOMPLETE":
        return "\n".join(md)
    p = out["primary"]
    md += [f"Primary: recovery_P on the 40 vs the learned model (P_L = {p['P_L40']:.4f}): "
           f"S_M40 {fmt(p['r_sM40'])}, S_R0 {fmt(p['r_sR0'])}.", "", "## Binding checks", ""]
    for k, v in out["checks"].items():
        md.append(f"- {'PASS' if v['ok'] else 'FAIL'} {k}: `{json.dumps(v['detail'], default=str)[:400]}`")
    md += ["", "## Arms (the 40 unless stated)", "",
           "| arm | start | P_U | P_R | gain | remaining | r (vs L) | r (vs start) | NLI U→R | span_all U→R |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for arm, A in out["arms"].items():
        b, nl, cr = A["40"], A["nli40"], A.get("crisp") or {}
        sp = (f"{cr['U']['span_all']}→{cr['R']['span_all']} of {cr['U']['crisp']}"
              if cr.get("U") and cr.get("R") else "—")
        md.append(f"| {arm} | {fmt(A.get('start40'))} | {fmt(b['U'])} | {fmt(b['R'])} | {fmt(b['gain'])} | "
                  f"{fmt(b['remaining'])} | {fmt(b['recovery'])} | {fmt(A.get('recovery_vs_start'))} | "
                  f"{fmt(nl['U'])}→{fmt(nl['R'])} | {sp} |")
    md += ["", "The 160 and the authors:", ""]
    for arm, A in out["arms"].items():
        md.append(f"- {arm}: the 160 U {fmt(A['160']['U'])} R {fmt(A['160']['R'])} r {fmt(A['160']['recovery'])}; "
                  + "; ".join(f"{k} U {fmt(v['U'])} r {fmt(v['recovery'])}" for k, v in A["authors"].items())
                  + f"; MU6 U {fmt(A['mu6_U'])}")
    md += ["", "Descriptive: " + json.dumps(out["descriptive"], default=str)]
    for arm in ("sR0", "sM40"):
        md.append(f"- {arm} stop: `{json.dumps(out['arms'][arm].get('stop'), default=str)[:600]}`")
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(HERE / "results"))
    a = ap.parse_args()
    out = score(a.res)
    od = Path(a.res) / "f05s" / "analysis"
    od.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(od / "score_f05_state.json", "w"), indent=1, default=str)
    (od / "score_f05_state.md").write_text(report(out))
    print(report(out))


if __name__ == "__main__":
    main()
