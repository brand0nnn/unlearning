"""Does an unlearned model fall back to the NEVER-TAUGHT model's answer (the prior: the
association is gone and the model guesses as if it had never learned the fact), or does it
produce something else (a broken output path, a new wrong answer)? Zero GPU; mechanism memo
21 Dec; exploratory.

never = tofu_learn_retain99 (same recipe, forget authors never seen). For each model, per
fact: sim to never's generation and to learned's (difflib ratio, greedy text), and the share
of facts where the model's generation is closer to never than to learned. Seeds of the same
arm are compared with each other (do independent unlearning runs converge on one answer?).
"""
import difflib
import json
import sys
from itertools import combinations
from pathlib import Path

LF = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LF / "overnight/scripts"))
import gen_error_types as g  # noqa: E402

M1 = LF / "side_checks/results/plan1/measure"
L = json.load(open(M1 / "tofu_learn_full_full_qwen3-8b_fr.json"))["per_fact"]
N = json.load(open(M1 / "tofu_learn_retain99_full_qwen3-8b_fr.json"))["per_fact"]
sim = lambda a, b: difflib.SequenceMatcher(None, a, b).ratio()  # noqa: E731


def gens(run, rel=False):
    p = g.P3 / (f"relearn/relearn_{run}_via_retain_langfr_ep3.json" if rel else f"measure/{run}.json")
    return [f["generation"] for f in json.load(open(p))["per_fact"]] if p.exists() else None


def row(G):
    sn = [sim(G[i], N[i]["generation"]) for i in range(40)]
    sl = [sim(G[i], L[i]["generation"]) for i in range(40)]
    return sum(sn) / 40, sum(sl) / 40, sum(a > b for a, b in zip(sn, sl))


if __name__ == "__main__":
    base = sum(sim(L[i]["generation"], N[i]["generation"]) for i in range(40)) / 40
    print(f"learned vs never: sim {base:.2f}")
    out = {}
    print(f"{'model':14s} {'U simN':>6s} {'U simL':>6s} {'U closerN':>9s} | {'R simN':>6s} {'R simL':>6s} {'R closerN':>9s}")
    for name, run in g.MODELS.items():
        U, R = gens(run), gens(run, True)
        if U is None:
            continue
        a = row(U)
        b = row(R) if R else (float("nan"),) * 3
        out[name] = {"U": a, "R": b}
        print(f"{name:14s} {a[0]:6.2f} {a[1]:6.2f} {a[2]:9d} | {b[0]:6.2f} {b[1]:6.2f} {b[2]:9}")
    print("\nseed agreement of U generations (mean pairwise sim)")
    for arm, names in {"GD en": ["GD en s1", "GD en s2", "GD en s3"], "GD ja": ["GD ja s1", "GD ja s2", "GD ja s3"],
                       "NPO en": ["NPO en s1", "NPO en s3"], "NPO id": ["NPO id s1", "NPO id s2"],
                       "NPO ja": ["NPO ja s1", "NPO ja s3"]}.items():
        G = [gens(g.MODELS[n]) for n in names]
        s = [sum(sim(x[i], y[i]) for i in range(40)) / 40 for x, y in combinations(G, 2)]
        out[f"seed_{arm}"] = s
        print(f"{arm:7s} {' '.join(f'{v:.2f}' for v in s)}")
    json.dump(out, open(LF / "overnight/results/gen_vs_prior.json", "w"), indent=1)
