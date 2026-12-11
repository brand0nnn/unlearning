"""Figure 41: the per-layer weight-change profile of the two Experiment D (layer-restricted) runs,
next to the same language's unrestricted run. Local, .venv-plot:

    .venv-plot/bin/python studies/learn_french/side_checks/plots/plot_expd_layers.py

41_expD_layers.png
  Columns: Japanese (unrestricted vs restricted to layers 0-23, i.e. the top third frozen) and
  English (unrestricted vs restricted to layers 24-35, i.e. the bottom two thirds frozen).
  Row A: share of the run's total squared weight change in each decoder layer (the layout of
         report_layers.png / fig 12 panel A), labelled with the top-third share.
  Row B: size of the change in each layer, ||dW_layer|| / ||W_layer|| (unlearned minus fr_ft),
         so runs of different total size are comparable.
Unrestricted runs = results/layer_diff.json unl_{en,ja} (Stage 2 matched runs, TR stop 0.828, as
in report_layers.png). Restricted runs = the two Experiment D round 2 runs (side_checks README):
  ja layers 0-23, lr 1.5e-5, TR stop        -> layer_diff_ulja_s42_lr1p5e-05_tr0p828_L0-23.json
  en layers 24-35, P(gold) stop 0.490       -> layer_diff_ulen_s42_lr5p0e-06_pg0p490_L24-35.json
Every number drawn or labelled is computed from these files. Single seed (42).
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_plan3 as P  # noqa: E402
from plot_side_checks import ARM, GRID, INK, MUTED, save  # noqa: E402

RUNS = {
    "ja": (("unrestricted (all layers)", P.STUDY / "results" / "layer_diff.json", "unl_ja"),
           ("restricted to layers 0-23", P.P3 / "layer_diff_ulja_s42_lr1p5e-05_tr0p828_L0-23.json", None),
           (24, 36)),
    "en": (("unrestricted (all layers)", P.STUDY / "results" / "layer_diff.json", "unl_en"),
           ("restricted to layers 24-35", P.P3 / "layer_diff_ulen_s42_lr5p0e-06_pg0p490_L24-35.json", None),
           (0, 24)),
}
NAME = {"en": "English", "ja": "Japanese"}


def profile(path, key):
    pairs = json.load(open(path))["pairs"]
    Lr = (pairs[key] if key else list(pairs.values())[0])["layers"]
    idx = sorted((k for k in Lr if k.isdigit()), key=int)
    tot = sum(Lr[k]["delta_sq"] for k in idx)
    share = [100 * Lr[k]["delta_sq"] / tot for k in idx]
    size = [math.sqrt(Lr[k]["delta_sq"] / Lr[k]["ref_sq"]) for k in idx]
    return share, size


def main():
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True)
    for c, lg in enumerate(("ja", "en")):
        (lab0, f0, k0), (lab1, f1, k1), frozen = RUNS[lg]
        s0, z0 = profile(f0, k0)
        s1, z1 = profile(f1, k1)
        n = len(s0)
        t3 = 2 * n // 3
        for r, (a, b) in enumerate(((s0, s1), (z0, z1))):
            ax = axes[r, c]
            ax.axvspan(frozen[0] - 0.5, frozen[1] - 0.5, color=GRID, alpha=0.55, lw=0)
            ax.axvline(t3 - 0.5, color=MUTED, lw=0.8, ls=":")
            if r == 0:
                l0 = f"{lab0}: top third {sum(a[t3:]):.0f}%"
                l1 = f"{lab1}: top third {sum(b[t3:]):.0f}%"
            else:
                l0, l1 = lab0, lab1
            ax.plot(range(n), a, color=MUTED, lw=1.8, ls="--", label=l0)
            ax.plot(range(n), b, color=ARM[lg], lw=2.3, label=l1)
            ax.set_ylim(0, None)
            ax.grid(axis="x", visible=False)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r == 0:
                ax.set_title(f"{NAME[lg]}: unlearning allowed in layers "
                             f"{'0-23' if lg == 'ja' else '24-35'} only", fontsize=11,
                             color=INK, loc="left")
                ax.legend(fontsize=8.5, frameon=False, loc="upper left")
            ym = ax.get_ylim()[1]
            clash = lg == "en" and r == 0  # the legend sits over the frozen band here
            ax.text((frozen[0] + frozen[1]) / 2 - 0.5, ym * (0.6 if clash else 0.93),
                    "frozen in the\nrestricted run", ha="center", va="top", fontsize=8,
                    color=MUTED)
            if r == 1:
                ax.set_xlabel(f"Decoder layer (0 = input side, {n - 1} = output side)")
                ax.set_xticks(list(range(0, n, 6)) + [n - 1])
        axes[0, c].set_ylabel("% of the run's total\nweight change" if c == 0 else "")
        axes[1, c].set_ylabel("size of change in the layer\n||dW|| / ||W||" if c == 0 else "")
    fig.suptitle("Experiment D: where the weight change sits when each language is denied its "
                 "usual layers (dotted line = start of the top third)", fontsize=11.5, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "41_expD_layers.png")


if __name__ == "__main__":
    main()
