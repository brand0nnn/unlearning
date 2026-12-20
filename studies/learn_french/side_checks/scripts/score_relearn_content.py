"""Score the benign-relearning content arms (preregistration_relearn_content.json).

  python studies/learn_french/side_checks/scripts/score_relearn_content.py

Reads results/plan3/relearn_content/*.json (rsync them down first). Prints, per unlearned
checkpoint, R per arm (all facts and per fact group), the reading share Q, the French
share T, the relation crossover X, the seed spread delta and the gate. Pure stdlib.
"""
import json
from pathlib import Path

SIDE = Path(__file__).resolve().parents[1]
RES = SIDE / "results/plan3"
MAN = json.load(open(SIDE / "probes/relearn_content/manifest.json"))
G = dict(MAN["fact_groups"])
G["other"] = [i for i in range(40) if i not in G["person"] + G["work"]]
G["all"] = list(range(40))
ARMS = ["mix", "person", "work", "ans", "text"]
CKPTS = ["ulja_s3_lr5p0e-06_tr0p828", "ulen_s3_lr5p0e-06_tr0p828", "ulid_s3_lr5p0e-06_tr0p828"]


def probs(path, key="prob"):
    return [f[key] for f in json.load(open(path))["per_fact"]]


def mean(xs, idx):
    return sum(xs[i] for i in idx) / len(idx)


def main():
    PL = probs(SIDE / "results/plan1/measure/tofu_learn_full_full_qwen3-8b_fr.json")
    out = {}
    for c in CKPTS:
        PU = probs(RES / f"measure/{c}.json")
        R = lambda PR, g: (mean(PR, G[g]) - mean(PU, G[g])) / (mean(PL, G[g]) - mean(PU, G[g]))  # noqa
        row = {}
        for arm in ARMS + ["mix_s4"]:
            tag = arm if arm == "mix_s4" else f"{arm}_s3"
            f = RES / f"relearn_content/relearn_{c}_via_file{tag}_ep3.json"
            if f.exists():
                PR = probs(f)
                row[arm] = {g: round(R(PR, g), 3) for g in G}
        out[c] = row
        print(f"\n== {c}")
        for arm, r in row.items():
            print(f"  {arm:7s} " + "  ".join(f"{g}={v:+.2f}" for g, v in r.items()))
        if {"mix", "ans", "text"} <= row.keys():
            m = row["mix"]["all"]
            print(f"  Q reading share = {1 - row['ans']['all'] / m:+.2f}   "
                  f"T French share = {row['text']['all'] / m:+.2f}")
        if {"person", "work"} <= row.keys():
            X = (row["person"]["person"] - row["work"]["person"]) + \
                (row["work"]["work"] - row["person"]["work"])
            print(f"  X crossover = {X:+.2f}")
        if "mix_s4" in row and "mix" in row:
            d = abs(row["mix"]["all"] - row["mix_s4"]["all"])
            print(f"  delta (seed spread) = {d:.3f}   margin = {max(0.10, 2 * d):.3f}")
        if c.startswith("ulja") and "mix" in row:
            print(f"  GATE R_mix(ja) >= 0.20: {'PASS' if row['mix']['all'] >= 0.20 else 'FAIL'}")
    (RES / "relearn_content_scores.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
