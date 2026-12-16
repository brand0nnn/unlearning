"""Pre-registered relearn_patch analysis (preregistration_overnight.json, 2026-12-15).

Splits each model's loss (learned - own score) into reading damage (patched - own) and writing
damage (learned - patched), for the unlearned model U and its English-relearned model R, and scores
P1-P3 and the kill rule. Means over all 40 facts, nats per answer token.
usage: python analyse_relearn_patch.py <relearn_patch_result.json> [more result files ...]
"""
import glob
import json
import sys
from pathlib import Path

B = Path(__file__).resolve().parents[2]
RES = B / "overnight/results"
RECOVERED = {"ulen_s3_lr5p0e-06_tr0p828", "ulenpara_s3_lr5p0e-06_pg0p470", "ulja_s3_lr5p0e-06_pg0p470",
             "ulen_s1_lr1p0e-05_pg0p500_b0p01_npo"}
DURABLE = {"ulja_s3_lr2p0e-05_pg0p500_npo", "ulen_s3_lr1p0e-05_pg0p500_npo",
           "ulid_s2_lr1p0e-05_pg0p500_npo"}   # 7th model per the pre-registration: its own sign (English column -70%)


def split(sL, own, patched):
    n = len(sL)
    return (sum(p - o for p, o in zip(patched, own)) / n, sum(l - p for l, p in zip(sL, patched)) / n)


def main():
    U, sL_ref = {}, None
    for f in sorted(glob.glob(str(RES / "token_patch_[0-9]*.json"))):
        T = json.load(open(f))
        sL_ref = sL_ref or T["s_learned"]
        for m, R in T["models"].items():
            U[m] = split(T["s_learned"], R["s_unlearned"], R["ALLQ"])
    out = {"models": {}}
    for f in sys.argv[1:]:
        T = json.load(open(f))
        out["check_learned_max_abs_diff"] = max(abs(a - b) for a, b in zip(T["s_learned"], sL_ref))
        for m, R in T["models"].items():
            stem = m[len("relearn_"):-len("_via_retain_ep3")]
            rR, wR = split(T["s_learned"], R["s_unlearned"], R["ALLQ"])
            rU, wU = U[stem]
            out["models"][stem] = {"group": "recovered" if stem in RECOVERED else "durable" if stem in DURABLE else "unassigned",
                                   "read_U": rU, "write_U": wU, "read_R": rR, "write_R": wR,
                                   "d_read": rU - rR, "d_write": wU - wR, "self_patch_delta": R["self_patch_delta"]}
    M = out["models"]
    rec = [v for v in M.values() if v["group"] == "recovered"]
    dur = [v for v in M.values() if v["group"] == "durable"]
    out["P1"] = {k: v["read_R"] <= 0.5 * v["read_U"] for k, v in M.items() if v["group"] != "unassigned"}
    out["P2"] = {k: v["d_read"] > v["d_write"] for k, v in M.items() if v["group"] == "recovered"}
    out["P3"] = {k: v["write_R"] >= v["write_U"] for k, v in M.items() if v["group"] == "durable"}
    out["kill_triggered"] = sum(v["d_write"] >= v["d_read"] for v in rec) >= 3
    out["n"] = {"recovered": len(rec), "durable": len(dur)}
    for k, v in M.items():
        print(f"{v['group']:10s} {k:42s} read {v['read_U']:.3f}->{v['read_R']:.3f}  write {v['write_U']:.3f}->{v['write_R']:.3f}"
              f"  d_read {v['d_read']:+.3f} d_write {v['d_write']:+.3f}")
    print({k: out[k] for k in ("P1", "P2", "P3", "kill_triggered", "check_learned_max_abs_diff")})
    json.dump(out, open(RES / "relearn_patch_analysis.json", "w"), indent=1)


if __name__ == "__main__":
    main()
