"""Recovery measured two ways for every model with a French-relearned partner (zero GPU;
mechanism memo 21 Dec): teacher-forced P(gold) (the study's metric) and generation NLI
(Xiang Eq. 4 score stored by measure_fr.py). Both as (R - U) / (L - U)."""
import json
import sys
from pathlib import Path

LF = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LF / "overnight/scripts"))
import gen_error_types as g  # noqa: E402

L = json.load(open(LF / "side_checks/results/plan1/measure/tofu_learn_full_full_qwen3-8b_fr.json"))["per_fact"]
mean = lambda pf, k: sum(f[k] for f in pf) / len(pf)  # noqa: E731
PL, NL = mean(L, "prob"), mean(L, "nli_score")
out = {}
print(f"learned P(gold) {PL:.3f}  NLI {NL:.3f}")
print(f"{'model':14s} {'P_U':>5s} {'P rec':>6s} {'NLI_U':>6s} {'NLI rec':>7s} {'gold span U->R':>15s}")
for name, run in g.MODELS.items():
    u, r = g.P3 / f"measure/{run}.json", g.P3 / f"relearn/relearn_{run}_via_retain_langfr_ep3.json"
    if not (u.exists() and r.exists()):
        continue
    U, R = json.load(open(u))["per_fact"], json.load(open(r))["per_fact"]
    pu, pr, nu, nr = mean(U, "prob"), mean(R, "prob"), mean(U, "nli_score"), mean(R, "nli_score")
    cu, cr = g.summ(g.code(U), g.code(L)), g.summ(g.code(R), g.code(L))
    out[name] = {"P_U": pu, "P_rec": (pr - pu) / (PL - pu), "NLI_U": nu, "NLI_rec": (nr - nu) / (NL - nu),
                 "gold_U": cu["gold_fr"], "gold_R": cr["gold_fr"]}
    o = out[name]
    print(f"{name:14s} {pu:5.3f} {o['P_rec']:+6.2f} {nu:6.3f} {o['NLI_rec']:+7.2f} {cu['gold_fr']:7.0f} -> {cr['gold_fr']:3.0f}%")
json.dump(out, open(LF / "overnight/results/pgold_vs_gen_recovery.json", "w"), indent=1)
