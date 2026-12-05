"""Check A (no GPU): where and how big is each arm's weight change, GD vs NPO?

    python3 studies/learn_french/side_checks/scripts/update_footprint.py

WHY (2026-12-05 night). NPO resists benign relearning more than gradient difference (our
NPO pair; arXiv 2608.25429 Table 1 on TOFU retain-only relearning). One proposed cause
(2608.25429 sec. 3.2): retain-only relearning moves the weights the retain data uses, so
an unlearning change sitting on those shared weights is undone, while a change confined to
forget-specific weights is "inert". The cheapest proxy we have without checkpoints is the
stored per-tensor weight difference (layer_diff_<run>.json, unlearned minus fr_ft):

  size      whole-model relative change ||dW|| / ||W||
  spread    fraction of parameters whose bf16 value changed at all
  conc      share of the summed squared change in the 5% of tensors that changed most
            (per element), i.e. how concentrated the change is
  top3      share of the squared change in decoder layers 24-35 (top third)
  mlp       share in MLP projections (gate/up/down) vs attention (q/k/v/o)

Relearned P(gold) (fr / en relearn columns) and the stop are read as in drop_anatomy.py.

Also COLLATERAL FRENCH DAMAGE: French retain-split P(gold) (utility_splits.retain.prob, 400
other-author French QA) at the stop (measure/<run>.json) against fr_ft's (stage1_norm), and
after each relearn. The French relearn set is retain99_fr, which LEARN already trained on,
so French relearning is largely REPAIR of this damage; the question is whether the forgotten
facts come back in proportion to how much French there was to repair.
Descriptive only; no statistical tests. Writes results/plan3/update_footprint.json.
"""
import json
from pathlib import Path

SIDE = Path(__file__).resolve().parent.parent
P3 = SIDE / "results" / "plan3"

RUNS = [  # (label, stem, method)
    ("GD en s1", "ulen_s1_lr5p0e-06_tr0p828", "gd"),
    ("GD en s2", "ulen_s2_lr5p0e-06_tr0p828", "gd"),
    ("GD en lr2e-6", "ulen_s42_lr2p0e-06_tr0p828", "gd"),
    ("GD ja s1", "ulja_s1_lr5p0e-06_tr0p828", "gd"),
    ("GD ja s2", "ulja_s2_lr5p0e-06_tr0p828", "gd"),
    ("GD ja lr1e-5", "ulja_s42_lr1p0e-05_tr0p828", "gd"),
    ("GD ar", "ular_s42_lr5p0e-06_pg0p470", "gd"),
    ("GD hi", "ulhi_s42_lr5p0e-06_pg0p470", "gd"),
    ("GD romaji", "uljaro_s42_lr1p5e-05_pg0p470", "gd"),
    ("NPO en 0.470", "ulen_s42_lr1p0e-05_pg0p470_npo", "npo"),
    ("NPO en 0.500", "ulen_s42_lr1p0e-05_pg0p500_npo", "npo"),
    ("NPO ja 0.500", "ulja_s42_lr2p0e-05_pg0p500_npo", "npo"),
]
MLP = ("gate_proj", "up_proj", "down_proj")
ATT = ("q_proj", "k_proj", "v_proj", "o_proj")


def stop_pgold(stem):
    f = P3 / f"tokens_{stem}.jsonl"
    if not f.exists():
        return None
    with open(f, encoding="utf-8") as fh:
        last = fh.readlines()[-1]
    p = json.loads(last)["prob_fr"]
    return sum(p) / len(p)


def relearned(stem):
    out = {}
    for rl, suf in (("fr", "_langfr"), ("en", "")):
        f = P3 / "relearn" / f"relearn_{stem}_via_retain{suf}_ep3.json"
        if f.exists():
            out[rl] = json.load(open(f))["summary"]["prob_mean"]
    return out


STUDY = SIDE.parent
FT_RETAIN = json.load(open(STUDY / "results" / "stage1_norm" /
                           "tofu_learn_full_full_qwen3-8b_fr.json"))


def ft_retain():
    def find(x):
        if isinstance(x, dict):
            if "utility_splits" in x:
                return x["utility_splits"]["retain"]["prob"]
            for v in x.values():
                r = find(v)
                if r is not None:
                    return r
    return find(FT_RETAIN)


def retain(stem):
    out = {}
    f = P3 / "measure" / f"{stem}.json"
    if f.exists():
        out["stop"] = json.load(open(f))["utility_splits"]["retain"]["prob"]
    for rl, suf in (("fr", "_langfr"), ("en", "")):
        g = P3 / "relearn" / f"relearn_{stem}_via_retain{suf}_ep3.json"
        if g.exists():
            out[rl] = json.load(open(g))["utility_splits"]["retain"]["prob"]
    return out


def footprint(stem):
    p = json.load(open(P3 / f"layer_diff_{stem}.json"))["pairs"][stem]
    T = p["per_tensor"]
    tot = sum(t["delta_sq"] for t in T.values())
    numel = sum(t["numel"] for t in T.values())
    changed = sum(t["changed"] * t["numel"] for t in T.values())
    dens = sorted(T.values(), key=lambda t: t["delta_sq"] / t["numel"], reverse=True)
    k = max(1, round(0.05 * len(dens)))
    L = p["layers"]
    top3 = sum(L[str(i)]["delta_sq"] for i in range(24, 36)) / tot
    mlp = sum(t["delta_sq"] for n, t in T.items() if any(m in n for m in MLP)) / tot
    att = sum(t["delta_sq"] for n, t in T.items() if any(m in n for m in ATT)) / tot
    return {"size": p["whole_model_rel"], "spread": changed / numel,
            "conc": sum(t["delta_sq"] for t in dens[:k]) / tot,
            "top3": top3, "mlp": mlp, "att": att}


def main():
    ft = ft_retain()
    out = {"_README": __doc__, "fr_ft_retain_prob": ft, "runs": {}}
    print(f"{'arm':14s} {'stop':>6s} {'rel fr':>7s} {'rel en':>7s} {'size':>8s} {'spread':>7s} "
          f"{'conc5%':>7s} {'top3':>6s} {'mlp':>6s}")
    for lab, stem, m in RUNS:
        if not (P3 / f"layer_diff_{stem}.json").exists():
            continue
        r = {"stem": stem, "method": m, "stop": stop_pgold(stem), "relearned": relearned(stem),
             "retain_fr": retain(stem), **footprint(stem)}
        out["runs"][lab] = r
        rl = r["relearned"]
        print(f"{lab:14s} {r['stop'] or float('nan'):6.3f} {rl.get('fr', float('nan')):7.3f} "
              f"{rl.get('en', float('nan')):7.3f} {r['size']:8.5f} {r['spread']:7.3f} "
              f"{r['conc']:7.3f} {r['top3']:6.3f} {r['mlp']:6.3f}")
    print(f"\nCollateral French damage (fr_ft retain P(gold) {ft:.3f}) vs recovery of the forgotten facts")
    print(f"{'arm':14s} {'retain@stop':>11s} {'damage':>7s} {'rec fr':>7s} {'rec en':>7s} "
          f"{'retain>fr':>9s} {'retain>en':>9s}")
    for lab, r in out["runs"].items():
        rt, rl, st = r["retain_fr"], r["relearned"], r["stop"]
        if "stop" not in rt or st is None:
            continue
        r["damage"] = ft - rt["stop"]
        r["recovery"] = {c: rl[c] - st for c in rl}
        print(f"{lab:14s} {rt['stop']:11.3f} {r['damage']:7.3f} "
              f"{r['recovery'].get('fr', float('nan')):+7.3f} {r['recovery'].get('en', float('nan')):+7.3f} "
              f"{rt.get('fr', float('nan')):9.3f} {rt.get('en', float('nan')):9.3f}")
    json.dump(out, open(P3 / "update_footprint.json", "w"), indent=1)
    print(f"wrote {P3 / 'update_footprint.json'}")


if __name__ == "__main__":
    main()
