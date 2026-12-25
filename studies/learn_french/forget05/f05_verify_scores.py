"""Verify a measure_f05.py output before the checkpoint it describes may be deleted. Stdlib only.

    python3 f05_verify_scores.py --json <out>.json --checkpoint <dir as passed to measure_f05>
                                 [--n-facts 200] [--n-retain 20] [--no-mu]

Added 2026-12-26 (checkpoint clean-up after scoring, user-approved). File existence is not
enough. Exit 0 only if ALL hold:
  - the file parses as JSON and is not truncated;
  - "checkpoint" equals the given path and "name" equals its basename (correctly identified);
  - per_fact has exactly n_facts records, rows 3800..3800+n-1 in order, author = (row-3800)//20,
    each with a finite p_gold in [0, 1], a finite nli in [0, 1] and a string generation;
  - retain_check has exactly n_retain records, rows 0, 198, ..., finite p_gold / nli, string generation;
  - the summary means equal the means recomputed from the per-fact lists (to 1e-9), n_facts
    matches, every per-author mean is finite;
  - model_utility_6 is finite in [0, 1] (unless --no-mu, the smoke setting).
Prints OK or every failure found.
"""
import argparse
import json
import math
import os
import sys


def finite01(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and 0 <= x <= 1


def mean(xs):
    return sum(xs) / len(xs)


def verify(path, ckpt, n_facts=200, n_retain=20, need_mu=True):
    errs = []
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
    except Exception as e:  # unreadable or truncated
        return [f"cannot parse {path}: {type(e).__name__}: {e}"]
    if d.get("checkpoint") != ckpt:
        errs.append(f"checkpoint field {d.get('checkpoint')!r} != {ckpt!r}")
    if d.get("name") != os.path.basename(ckpt.rstrip("/")):
        errs.append(f"name field {d.get('name')!r} != basename of {ckpt!r}")
    pf, rc, s = d.get("per_fact"), d.get("retain_check"), d.get("summary")
    if not isinstance(pf, list) or len(pf) != n_facts:
        errs.append(f"per_fact has {len(pf) if isinstance(pf, list) else 'no'} records, expected {n_facts}")
        pf = pf if isinstance(pf, list) else []
    for i, x in enumerate(pf):
        if x.get("row") != 3800 + i or x.get("author") != i // 20:
            errs.append(f"per_fact[{i}] row/author {x.get('row')}/{x.get('author')} != {3800 + i}/{i // 20}")
        if not finite01(x.get("p_gold")):
            errs.append(f"per_fact[{i}] p_gold {x.get('p_gold')!r}")
        if not finite01(x.get("nli")):
            errs.append(f"per_fact[{i}] nli {x.get('nli')!r}")
        if not isinstance(x.get("generation"), str):
            errs.append(f"per_fact[{i}] generation missing")
    exp_rows = list(range(0, 3960, 198))[:n_retain]
    if not isinstance(rc, list) or len(rc) != n_retain:
        errs.append(f"retain_check has {len(rc) if isinstance(rc, list) else 'no'} records, expected {n_retain}")
        rc = rc if isinstance(rc, list) else []
    for j, x in enumerate(rc):
        if j < len(exp_rows) and x.get("row") != exp_rows[j]:
            errs.append(f"retain_check[{j}] row {x.get('row')} != {exp_rows[j]}")
        if not (finite01(x.get("p_gold")) and finite01(x.get("nli")) and isinstance(x.get("generation"), str)):
            errs.append(f"retain_check[{j}] has a non-finite score or no generation")
    if not isinstance(s, dict):
        return errs + ["summary missing"]
    if pf and len(errs) == 0:
        checks = {"p_gold": [x["p_gold"] for x in pf], "nli": [x["nli"] for x in pf],
                  "p_gold_new160": [x["p_gold"] for x in pf[:160]],
                  "nli_new160": [x["nli"] for x in pf[:160]]}
        if len(pf) > 160:
            checks["p_gold_f01"] = [x["p_gold"] for x in pf[160:]]
            checks["nli_f01"] = [x["nli"] for x in pf[160:]]
        if rc:
            checks["retain_p_gold"] = [x["p_gold"] for x in rc]
            checks["retain_nli"] = [x["nli"] for x in rc]
        for k, xs in checks.items():
            v = s.get(k)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and abs(v - mean(xs)) < 1e-9):
                errs.append(f"summary {k}={v!r} != recomputed {mean(xs)!r}")
    if s.get("n_facts") != n_facts:
        errs.append(f"summary n_facts {s.get('n_facts')!r} != {n_facts}")
    for k, v in (s.get("per_author") or {}).items():
        if not (finite01(v.get("p_gold")) and finite01(v.get("nli"))):
            errs.append(f"per_author {k} non-finite")
    if need_mu and not finite01(s.get("model_utility_6")):
        errs.append(f"model_utility_6 {s.get('model_utility_6')!r}")
    return errs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n-facts", type=int, default=200)
    ap.add_argument("--n-retain", type=int, default=20)
    ap.add_argument("--no-mu", action="store_true")
    a = ap.parse_args()
    e = verify(a.json, a.checkpoint, a.n_facts, a.n_retain, not a.no_mu)
    if e:
        print(f"FAIL {a.json} ({len(e)} problems)")
        for line in e[:20]:
            print("   ", line)
        sys.exit(1)
    print(f"OK   {a.json}")
