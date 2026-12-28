"""Registered D0-D3 DIAGNOSTICS of the state-transfer experiment (preregistration_f05_state.json,
"diagnostics"), CPU only. Mechanism diagnostics, NOT primary metrics; they never enter the
behavioural verdict, which is score_f05_state.py's alone (that file is not changed by this one).

    .venv-plot/bin/python studies/learn_french/forget05/diag_f05_state.py [--res <results dir>]
      -> <res>/f05s/analysis/diag_f05_state.{json,md}

Written 28 Dec 2026 (SET-06), BEFORE any output of the experiment existed. The registration placed the
D3 sketch geometry "in the scorer"; the scorer as submitted computes only the behavioural verdict, so
the registered D3 quantities are computed here instead, with the registered definitions (location
changed, definitions not; registration_note_f05_state_2026-12-28.md).

Definitions (sketches: k = 64 random projections per weight matrix, diag_state.py; inner products
of differences of sketched checkpoints are unbiased estimates of the exact ones):
  Delta_160   = theta(M40U) - theta(R0U)          the 160's push, net of the shared retain stage
  Delta_R0    = theta(R0U)  - theta(L)            the retain stage alone (63 steps)
  Delta_C     = theta(C_U)  - theta(L)            C's whole unlearning update
  Delta_S(a)  = theta(U_a)  - theta(start_a)      the S stage of arm a (start: R0U for S_R0, M40U for S_M40)
  Delta_rel(a)= theta(R_a)  - theta(U_a)          the relearning update after arm a
  gbar(s)     = mean over the 40 of the gradient of the English forget NLL at state s (sketch; D2)
  undo(a)     = -<Delta_rel(a), Delta_S(a)> / ||Delta_S(a)||^2     (1 = relearning moves back along the
                S update by its full length; 0 = orthogonal; < 0 = further along it)
  registered D3: cos(Delta_S, Delta_160); undo; cos(Delta_S(S_M40), Delta_S(S_R0)); per-layer
                ||Delta_S||; cos(Delta_S, Delta_C); cos(Delta_S(a), gbar(start_a)).
  Also reported (descriptive): every pairwise cosine of the available updates, per layer group and
  whole model; absolute norms, norms relative to ||theta(L)|| per group, and ||Delta_S|| per unit of
  P(gold) drop on the 40 (absolute vs normalised change).
Undefined values are None: a cosine or ratio whose denominator is 0, or an update whose sketch is
below the fp32 resolution floor (relative size < RES_FLOOR of the sketched weights: a difference of
two fp32 sketches of nearly equal weights is then rounding noise; validated in
test_diag_f05_state.py).
D1 and D2 come from the in-job readouts (d1_start_readouts.json, d2_start_gradients.json): exact
gradient norms and inner products with Delta_160 (computed in bf16 on the GPU), sketch-estimated
paired cosines between the two states.
"""
import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

F40, F160 = list(range(160, 200)), list(range(0, 160))
RUN = {"r0": "f05_ulen_s1_lr5p0e-06_r0", "sR0": "f05_ulen_s1_lr5p0e-06_sR0",
       "sM40": "f05_ulen_s1_lr5p0e-06_sM40"}
M40_RUN = "f05_ulen_s1_lr5p0e-06_m40"
RES_FLOOR = 1e-5          # relative resolution of an update estimated from two fp32 checkpoint sketches


def group(name):          # identical to diag_state.group (kept stdlib so D0-D2 run without torch)
    if name.startswith("model.layers."):
        return "L%02d" % int(name.split(".")[2])
    if "embed_tokens" in name:
        return "embed"
    if name.startswith("lm_head"):
        return "head"
    return "other"


def ld(p):
    with open(p) as f:
        return json.load(f)


def lines(p):
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


def safe_cos(d, a, b):
    if a is None or b is None or d is None or a <= 0 or b <= 0:
        return None
    return d / math.sqrt(a * b)


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ------------------------------------------------------------------------------------------ D3
UPDATES = {               # label: (plus, minus); minus None = the vector itself (a gradient sketch)
    "Delta_160": ("M40U", "R0U"), "Delta_R0": ("R0U", "L"), "Delta_C": ("CU", "L"),
    "Delta_S_sR0": ("sR0_U", "R0U"), "Delta_S_sM40": ("sM40_U", "M40U"),
    "Delta_rel_sR0": ("sR0_R", "sR0_U"), "Delta_rel_sM40": ("sM40_R", "sM40_U"),
    "Delta_rel_r0": ("r0_R", "R0U"), "Delta_M40": ("M40U", "L"),
    "gbar_R0": ("meangrad_R0", None), "gbar_M40": ("meangrad_M40", None),
}


def sketch_paths(res):
    S = Path(res) / "f05s"
    return {"L": S / "sketch_fixed" / "L.pt", "M40U": S / "sketch_fixed" / "M40U.pt",
            "CU": S / "sketch_fixed" / "CU.pt", "R0U": S / "sketch" / "R0U.pt", "r0_R": S / "sketch" / "r0_R.pt",
            "sR0_U": S / "sketch" / "sR0_U.pt", "sR0_R": S / "sketch" / "sR0_R.pt",
            "sM40_U": S / "sketch" / "sM40_U.pt", "sM40_R": S / "sketch" / "sM40_R.pt",
            "meangrad_R0": S / "diag" / "meangrad40_R0.pt", "meangrad_M40": S / "diag" / "meangrad40_M40.pt"}


def gram(sk):
    """sk: {label: {tensor name: tensor}} (torch). Returns per-group Gram entries of every available
    update in UPDATES, the per-group squared norms of the sketched weights behind each difference
    (resolution floor), and the list of updates available."""
    import torch
    avail = [u for u, (p, m) in UPDATES.items() if p in sk and (m is None or m in sk)]
    names = None
    for lab in {x for u in avail for x in UPDATES[u] if x}:
        ks = set(sk[lab])
        names = ks if names is None else names & ks
    for lab in {x for u in avail for x in UPDATES[u] if x}:
        extra = set(sk[lab]) - names
        if extra:
            raise ValueError(f"sketch {lab} has tensors absent elsewhere: {sorted(extra)[:3]}")
    G, base = {}, {}
    for n in sorted(names or []):
        gp = group(n)
        vec = {}
        for u in avail:
            p, m = UPDATES[u]
            x = sk[p][n].double().reshape(-1)
            if m is not None:
                y = sk[m][n].double().reshape(-1)
                b = base.setdefault(gp, {}).setdefault(u, 0.0)
                base[gp][u] = b + float(x.pow(2).sum() + y.pow(2).sum())
                x = x - y
            vec[u] = x
        g = G.setdefault(gp, {})
        for i, u in enumerate(avail):
            for v in avail[i:]:
                key = (u, v)
                g[key] = g.get(key, 0.0) + float(torch.dot(vec[u], vec[v]))
    return G, base, avail


def total(G):
    T = {}
    for g in G.values():
        for k, v in g.items():
            T[k] = T.get(k, 0.0) + v
    return T


def geometry(G, base, avail):
    """Cosines per group and whole model; None where undefined or unresolved."""
    T = total(G)
    Tb = {}
    for g in base.values():
        for u, v in g.items():
            Tb[u] = Tb.get(u, 0.0) + v

    def n2(D, u):
        return D.get((u, u))

    def resolved(u, D, B):
        if UPDATES[u][1] is None:
            return True
        x, b = n2(D, u), B.get(u)
        return x is not None and b and math.sqrt(x / b) >= RES_FLOOR

    def get(D, u, v):
        return D.get((u, v), D.get((v, u)))

    def block(D, B):
        out = {"norm": {}, "rel_size": {}, "cos": {}}
        for u in avail:
            x = n2(D, u)
            ok = resolved(u, D, B)
            out["norm"][u] = math.sqrt(x) if (x is not None and x >= 0 and ok) else None
            if UPDATES[u][1] is not None and B.get(u):
                out["rel_size"][u] = math.sqrt(max(x, 0.0) / B[u])
        for i, u in enumerate(avail):
            for v in avail[i + 1:]:
                ok = resolved(u, D, B) and resolved(v, D, B)
                out["cos"][f"{u}|{v}"] = safe_cos(get(D, u, v), n2(D, u), n2(D, v)) if ok else None
        for a in ("sR0", "sM40"):
            s, r = f"Delta_S_{a}", f"Delta_rel_{a}"
            if s in avail and r in avail and resolved(s, D, B) and resolved(r, D, B) and n2(D, s) > 0:
                out.setdefault("undo", {})[a] = -get(D, r, s) / n2(D, s)
            else:
                out.setdefault("undo", {})[a] = None
        return out
    per = {gp: block(G[gp], base.get(gp, {})) for gp in sorted(G)}
    return {"whole": block(T, Tb), "per_group": per}


def registered_d3(geo, p_drop=None):
    w = geo["whole"]
    c = w["cos"]

    def cs(u, v):
        return c.get(f"{u}|{v}", c.get(f"{v}|{u}"))
    out = {}
    for a, start in (("sR0", "R0"), ("sM40", "M40")):
        s = f"Delta_S_{a}"
        out[a] = {"cos_DeltaS_Delta160": cs(s, "Delta_160"), "undo": w["undo"].get(a),
                  "cos_DeltaS_DeltaC": cs(s, "Delta_C"), "cos_DeltaS_gbar_start": cs(s, f"gbar_{start}"),
                  "norm_DeltaS": w["norm"].get(s),
                  "per_group_norm_DeltaS": {g: b["norm"].get(s) for g, b in geo["per_group"].items()},
                  "per_group_cos_DeltaS_Delta160": {g: b["cos"].get(f"Delta_160|{s}", b["cos"].get(f"{s}|Delta_160"))
                                                    for g, b in geo["per_group"].items()},
                  "per_group_undo": {g: b["undo"].get(a) for g, b in geo["per_group"].items()}}
        if p_drop and p_drop.get(a) and out[a]["norm_DeltaS"] is not None and p_drop[a] > 0:
            out[a]["norm_DeltaS_per_unit_drop40"] = out[a]["norm_DeltaS"] / p_drop[a]
        else:
            out[a]["norm_DeltaS_per_unit_drop40"] = None
    out["cos_DeltaS_sM40_DeltaS_sR0"] = cs("Delta_S_sM40", "Delta_S_sR0")
    return out


# ------------------------------------------------------------------------------------------ D0
def d0(S):
    out = {}
    for arm, run in RUN.items():
        p = S / f"steps_{run}.jsonl"
        if not p.exists():
            out[arm] = {"status": "missing", "file": str(p)}
            continue
        rows = lines(p)
        st_p = S / f"status_{run}.json"
        sts = ld(st_p) if st_p.exists() else {}
        lr = [r.get("lr_used") for r in rows]
        first = rows[0] if rows else {}
        last = rows[-1] if rows else {}
        out[arm] = {"steps": len(rows), "lr_step1": first.get("lr_used"), "lr_last": last.get("lr_used"),
                    "lr_sum": sum(x for x in lr if x is not None),
                    "opt_step_count_consistent": all(r.get("optimizer_step_count") == r.get("step") for r in rows),
                    "grad_clipping": sts.get("grad_clipping"),
                    "grad_norm_median": med([r.get("grad_norm") for r in rows]),
                    "forget_nll_unmasked_first_last": [first.get("forget_nll_unmasked"), last.get("forget_nll_unmasked")],
                    "forget_nll_masked_first_last": [first.get("forget_nll_masked"), last.get("forget_nll_masked")],
                    "retain_nll_first_last": [first.get("retain_nll"), last.get("retain_nll")],
                    "weight_errors": sts.get("weight_errors")}
        if arm != "r0":
            h = sts.get("hit") or {}
            out[arm].update(steps_to_depth=h.get("steps_to_depth"), alpha=h.get("alpha"),
                            effective_last_lr=h.get("effective_last_lr"), p_start40=sts.get("p_start40"),
                            mean40_final=h.get("mean40_final"), reached=sts.get("reached"),
                            partial_step_fidelity=sts.get("fidelity"), notes=sts.get("notes"))
    return out


# ------------------------------------------------------------------------------------------ D1
def d1(S):
    p = S / "diag" / "d1_start_readouts.json"
    if not p.exists():
        return {"status": "missing", "file": str(p)}
    D = ld(p)
    per = {}
    for nm, recs in D["d1"].items():
        by = {r["row"]: r for r in recs}
        per[nm] = by
    summ = {}

    def row_stats(r):
        lp, mg = r["fr_lp"], r["fr_margin"]
        return {"en_nll": r["en_nll"], "lp_mean": mean(lp), "lp_first": lp[0] if lp else None,
                "lp_nonfirst": mean(lp[1:]), "margin_nonfirst": mean(mg[1:]),
                "n_tokens": len(lp), "n_not_top1": sum(1 for m in mg if m < 0),
                "margin_min": min(mg) if mg else None}
    for nm, by in per.items():
        for lab, rows in (("the40", F40), ("the160", F160)):
            rs = [row_stats(by[i]) for i in rows if i in by]
            if rs:
                summ.setdefault(nm, {})[lab] = {k: mean([r[k] for r in rs]) for k in rs[0]}
                summ[nm][lab]["n_rows"] = len(rs)
    paired = {}
    if "R0" in per and "M40" in per:
        for lab, rows in (("the40", F40), ("the160", F160)):
            ds = []
            for i in rows:
                if i in per["R0"] and i in per["M40"]:
                    a, b = row_stats(per["R0"][i]), row_stats(per["M40"][i])
                    ds.append({k: (b[k] - a[k]) if (a[k] is not None and b[k] is not None) else None
                               for k in ("en_nll", "lp_mean", "lp_nonfirst", "margin_nonfirst", "n_not_top1")})
            if ds:
                paired[lab] = {k: {"mean": mean([d[k] for d in ds]), "median": med([d[k] for d in ds]),
                                   "n_M40_lower": sum(1 for d in ds if d[k] is not None and d[k] < 0),
                                   "n_M40_higher": sum(1 for d in ds if d[k] is not None and d[k] > 0),
                                   "n": len(ds)} for k in ds[0]}
    return {"summary": summ, "paired_M40_minus_R0": paired,
            "registered_H6_reading": "H6 predicted: M40U lower French gold log-prob on non-first tokens "
            "(lp_nonfirst, margin_nonfirst < 0) or higher English NLL (en_nll > 0) than R0U on the 40, with P40 equal."}


# ------------------------------------------------------------------------------------------ D2
def d2(S):
    p = S / "diag" / "d2_start_gradients.json"
    if not p.exists():
        return {"status": "missing", "file": str(p)}
    D = ld(p)
    sa, sb = D["pair"]
    dn2 = D["delta160_n2"]
    dn2_tot = sum(dn2.values())
    top = sorted(dn2, key=lambda g: -dn2[g])[:5]
    rows = {}
    for nm in (sa, sb):
        for r in D["per_state"][nm]:
            rec = rows.setdefault(r["row"], {})
            rec[nm] = {"cos_delta160": safe_cos(sum(r["dot_delta160"].values()), sum(r["n2"].values()), dn2_tot),
                       "n2": sum(r["n2"].values()),
                       "cos_delta160_top": {g: safe_cos(r["dot_delta160"].get(g), r["n2"].get(g), dn2[g]) for g in top},
                       "en_nll": r["en_nll"]}
    for pr in D["paired_sketch"]:
        rows[pr["row"]]["paired_cos_sketch"] = safe_cos(sum(pr["dot"].values()), sum(pr["n2a"].values()),
                                                        sum(pr["n2b"].values()))
        rows[pr["row"]]["paired_cos_sketch_top"] = {g: safe_cos(pr["dot"].get(g), pr["n2a"].get(g), pr["n2b"].get(g))
                                                    for g in top}
    diffs = [rows[i][sb]["cos_delta160"] - rows[i][sa]["cos_delta160"] for i in rows
             if rows[i][sa]["cos_delta160"] is not None and rows[i][sb]["cos_delta160"] is not None]
    nr = [rows[i][sb]["n2"] / rows[i][sa]["n2"] for i in rows if rows[i][sa]["n2"] > 0]
    return {"pair": [sa, sb], "top_groups_by_delta160": top,
            "delta160_share_top5": sum(dn2[g] for g in top) / dn2_tot if dn2_tot else None,
            "cos_delta160_median": {nm: med([rows[i][nm]["cos_delta160"] for i in rows]) for nm in (sa, sb)},
            "cos_delta160_diff_median": med(diffs), "n_rows_higher_in_second": sum(1 for d in diffs if d > 0),
            "n_rows": len(diffs), "grad_norm2_ratio_median": med(nr),
            "paired_cos_sketch_median": med([rows[i].get("paired_cos_sketch") for i in rows]),
            "paired_cos_sketch_top_median": {g: med([rows[i].get("paired_cos_sketch_top", {}).get(g) for i in rows])
                                             for g in top},
            "per_row": rows,
            "registered_H2_reading": "H2 predicted: cos(g at M40U, Delta_160) > cos(g at R0U, Delta_160) and the paired "
            "cosine clearly below 1 in the layers M40 changed most (no numeric threshold was registered)."}


# ------------------------------------------------------------------------------------------ validation
def validation(S):
    p = S / "diag" / "validate.json"
    if not p.exists():
        return {"status": "missing", "file": str(p)}
    V = ld(p)
    ex, sk = V["exact"], V["sketch"]
    tot = lambda d: [sum(v[i] for v in d.values()) for i in range(3)]  # noqa: E731
    e, s = tot(ex), tot(sk)
    per = {g: {"cos_exact": safe_cos(*ex[g]), "cos_sketch": safe_cos(*sk[g]),
               "n2a_rel_err": (sk[g][1] - ex[g][1]) / ex[g][1] if ex[g][1] else None} for g in ex}
    return {"names": V.get("names"), "whole": {"cos_exact": safe_cos(*e), "cos_sketch": safe_cos(*s),
            "n2a_rel_err": (s[1] - e[1]) / e[1] if e[1] else None, "n2b_rel_err": (s[2] - e[2]) / e[2] if e[2] else None},
            "per_group": per,
            "max_abs_cos_err_per_group": max((abs(v["cos_sketch"] - v["cos_exact"]) for v in per.values()
                                              if v["cos_sketch"] is not None and v["cos_exact"] is not None), default=None)}


# ------------------------------------------------------------------------------------------ main
def p_drops(res):
    S = Path(res) / "f05s"
    out = {}
    for a in ("sR0", "sM40"):
        try:
            stt = ld(S / f"status_{RUN[a]}.json")
            m = ld(S / "measure" / f"{RUN[a]}.json")
            pu = mean(m["per_fact"][i]["p_gold"] for i in F40)
            out[a] = stt["p_start40"] - pu if stt.get("p_start40") is not None else None
        except (FileNotFoundError, KeyError):
            out[a] = None
    return out


def run(res):
    S = Path(res) / "f05s"
    out = {"label": "MECHANISM DIAGNOSTICS (not primary metrics; no bearing on the registered verdict)",
           "D0": d0(S), "D1": d1(S), "D2": d2(S), "sketch_validation": validation(S)}
    paths = sketch_paths(res)
    have = {k: p for k, p in paths.items() if p.exists()}
    out["D3_files"] = {k: ("present" if k in have else "missing") for k in paths}
    if have:
        import torch
        sk = {k: torch.load(p, map_location="cpu", weights_only=False)["sk"] for k, p in have.items()}
        G, base, avail = gram(sk)
        geo = geometry(G, base, avail)
        out["D3"] = {"available_updates": avail, "registered": registered_d3(geo, p_drops(res)),
                     "whole": geo["whole"], "per_group": geo["per_group"]}
    else:
        out["D3"] = {"status": "missing", "files": {k: str(p) for k, p in paths.items()}}
    return out


def fmt(x):
    return "—" if x is None else (f"{x:+.3f}" if isinstance(x, float) else str(x))


def report(o):
    md = ["# SET-04 mechanism diagnostics (D0–D3)", "", f"**{o['label']}.** Registered definitions: "
          "`preregistration_f05_state.json` → diagnostics; script `diag_f05_state.py`.", ""]
    md.append("## D0 per-step logs")
    for a, v in o["D0"].items():
        md.append(f"- {a}: `{json.dumps(v, default=str)[:500]}`")
    md += ["", "## D1 start-state readouts (M40U − R0U, paired by row)"]
    md.append(f"`{json.dumps(o['D1'].get('paired_M40_minus_R0', o['D1']), default=str)[:1500]}`")
    md += ["", "## D2 the 40's English ascent gradients at R0U and M40U"]
    d = {k: v for k, v in o["D2"].items() if k != "per_row"}
    md.append(f"`{json.dumps(d, default=str)[:1500]}`")
    md += ["", "## Sketch validation (exact vs sketch)", f"`{json.dumps(o['sketch_validation'], default=str)[:800]}`"]
    md += ["", "## D3 update geometry (registered quantities)"]
    if "registered" in o["D3"]:
        r = o["D3"]["registered"]
        md += ["| arm | cos(ΔS, Δ160) | undo | cos(ΔS, ΔC) | cos(ΔS, ḡ start) | ‖ΔS‖ | ‖ΔS‖ per unit drop |",
               "|---|---|---|---|---|---|---|"]
        for a in ("sR0", "sM40"):
            x = r[a]
            md.append(f"| {a} | {fmt(x['cos_DeltaS_Delta160'])} | {fmt(x['undo'])} | {fmt(x['cos_DeltaS_DeltaC'])} | "
                      f"{fmt(x['cos_DeltaS_gbar_start'])} | {fmt(x['norm_DeltaS'])} | {fmt(x['norm_DeltaS_per_unit_drop40'])} |")
        md.append(f"\ncos(ΔS(S_M40), ΔS(S_R0)) = {fmt(r['cos_DeltaS_sM40_DeltaS_sR0'])}")
    md.append(f"\nFiles: `{json.dumps(o['D3_files'])}`")
    return "\n".join(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(HERE / "results"))
    a = ap.parse_args()
    o = run(a.res)
    od = Path(a.res) / "f05s" / "analysis"
    od.mkdir(parents=True, exist_ok=True)
    with open(od / "diag_f05_state.json", "w") as f:
        json.dump(o, f, indent=1, default=str)
    (od / "diag_f05_state.md").write_text(report(o))
    print(report(o))


if __name__ == "__main__":
    main()
