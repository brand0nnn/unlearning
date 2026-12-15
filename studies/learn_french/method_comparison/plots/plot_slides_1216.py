"""Slide figures for the 2026-12-16 supervisor update (wide, few words, deck colours).
Local, .venv-plot:

    python studies/learn_french/method_comparison/plots/plot_slides_1216.py

Figures -> studies/learn_french/figures/slides_1216/
  s1216_gd_vs_npo        every forget-set language, GD vs NPO side by side, both relearn columns
                         (same runs and formula as mc13)
  s1216_not_carryover    came back (English column) against fact-token carry-over (mc03),
                         GD and NPO: same carry-over, different outcome; same language, opposite sign
  s1216_relearn_patch    reading and writing damage before vs after benign relearning, 6 models
                         (overnight/results/relearn_patch_analysis.json, pre-registered relearn_patch)
Every number drawn or labelled is computed from the result files (through mc13's / mc03's loaders).
"""
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plot_method_comparison as M  # noqa: E402  (its main block is guarded)

OUT = M.STUDY / "figures" / "slides_1216"
GD_C, NPO_C = "#2A6EBB", "#E8772E"          # the deck's method colours
INK, INK2, GRID = "#1A1A1A", "#595959", "#D9D9D9"
LANGS = ["en", "id", "ru", "ja", "fr"]       # fixed order: matched-depth sets first

plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.labelcolor": INK2, "axes.facecolor": "white",
                     "figure.facecolor": "white", "axes.unicode_minus": True})


def sgn(v):
    return f"{v:+.0f}".replace("-", "\u2212")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)
    print("->", OUT / name)


def points(L, meth, rl):
    return [y for _, y in M.five_points(L, meth, rl)]


def fig_gd_vs_npo():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    lo = 0
    for ax, rl in zip(axes, ("fr", "en")):
        for x, L in enumerate(LANGS):
            for meth, off, c in (("GD", -0.2, GD_C), ("NPO", 0.2, NPO_C)):
                ys = points(L, meth, rl)
                m = st.mean(ys)
                lo = min(lo, min(ys))
                ax.bar(x + off, m, 0.38, color=c, zorder=2)
                ax.scatter([x + off] * len(ys), ys, s=16, color="white", edgecolor=INK, lw=0.8,
                           zorder=3)
                y = max(m, max(ys)) + 3 if m >= 0 else min(m, min(ys)) - 3
                ax.text(x + off, y, sgn(m), ha="center",
                        va="bottom" if m >= 0 else "top", fontsize=11, color=INK)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_xticks(range(len(LANGS)), [M.LANG_NAME[L] for L in LANGS])
        ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
        ax.set_title(f"relearn in {'French' if rl == 'fr' else 'English'}", fontsize=14,
                     color=INK, loc="left")
        ax.set_xlabel("forget-set language", fontsize=12)
    axes[0].set_ylabel("came back after relearning (%)")
    axes[0].set_ylim(lo - 14, 100)
    axes[0].legend(handles=[Patch(color=GD_C, label="GD"), Patch(color=NPO_C, label="NPO"),
                            Line2D([], [], ls="", marker="o", ms=5, mfc="white", mec=INK, label="one seed")],
                   frameon=False, loc="upper left", ncol=3, fontsize=12)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.13, wspace=0.06)
    save(fig, "s1216_gd_vs_npo.png")


def fig_not_carryover():
    S = json.load(open(M.SIDE / "results" / "coupling" / "token_carryover.json"))["summary"]
    langs = ["en", "id", "ru", "ja"]
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    for L in langs:
        ax.plot([S[L]["fact"]] * 2, [st.mean(points(L, m, "en")) for m in ("GD", "NPO")],
                color=INK2, lw=1, ls=":", zorder=1)
    for meth, c, mk in (("GD", GD_C, "o"), ("NPO", NPO_C, "s")):
        xs = [S[L]["fact"] for L in langs]
        ys = [st.mean(points(L, meth, "en")) for L in langs]
        ax.scatter(xs, ys, s=110, color=c, marker=mk, zorder=3, label=meth)
        for L, x, y in zip(langs, xs, ys):
            dx = -0.08 if L == "en" else 0.08
            ax.annotate(M.LANG_NAME[L], (x, y), xytext=(dx * 120, 0), textcoords="offset points",
                        ha="right" if L == "en" else "left", va="center", fontsize=11, color=INK)
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlim(0, 3.4)
    ax.set_xlabel("carry-over from French learning (nats per fact token)")
    ax.set_ylabel("came back after relearning (%)")
    ax.grid(color=GRID, lw=0.7, zorder=0)
    ax.legend(frameon=False, loc="lower left", fontsize=12)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.97, bottom=0.13)
    save(fig, "s1216_not_carryover.png")


NAMES = {"ulen_s3_lr5p0e-06_tr0p828": "GD\nEnglish", "ulenpara_s3_lr5p0e-06_pg0p470": "GD\nreworded",
         "ulja_s3_lr5p0e-06_pg0p470": "GD\nJapanese", "ulen_s1_lr1p0e-05_pg0p500_b0p01_npo": "NPO\n\u03b2 = 0.01",
         "ulja_s3_lr2p0e-05_pg0p500_npo": "NPO\nJapanese", "ulen_s3_lr1p0e-05_pg0p500_npo": "NPO\nEnglish"}


def fig_relearn_patch():
    A = json.load(open(M.STUDY / "overnight" / "results" / "relearn_patch_analysis.json"))["models"]
    ks = [k for k in NAMES if A[k]["group"] == "recovered"] + [k for k in NAMES if A[k]["group"] == "durable"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, part in zip(axes, ("read", "write")):
        for x, k in enumerate(ks):
            for off, when, c in ((-0.19, "U", "#BFBFBF"), (0.19, "R", "#1F3A8C")):
                v = A[k][f"{part}_{when}"]
                ax.bar(x + off, v, 0.36, color=c, zorder=2)
                ax.text(x + off, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=10, color=INK)
        nrec = sum(A[k]["group"] == "recovered" for k in ks)
        ax.axvline(nrec - 0.5, color=INK2, lw=1, ls="--")
        ax.text((nrec - 1) / 2, 0.47, "came back", ha="center", fontsize=12, color=INK)
        ax.text(nrec + (len(ks) - nrec - 1) / 2, 0.47, "stayed forgotten", ha="center", fontsize=12, color=INK)
        ax.set_xticks(range(len(ks)), [NAMES[k] for k in ks], fontsize=11)
        for t, k in zip(ax.get_xticklabels(), ks):
            t.set_color(GD_C if NAMES[k].startswith("GD") else NPO_C)
        ax.set_title("damage in the " + ("reading" if part == "read" else "writing"), loc="left",
                     fontsize=14, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.7, zorder=0)
        ax.set_ylim(0, 0.5)
    axes[0].set_ylabel("damage (nats per answer token)")
    axes[0].legend(handles=[Patch(color="#BFBFBF", label="after unlearning"),
                            Patch(color="#1F3A8C", label="after benign relearning")],
                   frameon=False, loc="upper left", bbox_to_anchor=(0, 0.93), fontsize=11)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.92, bottom=0.15, wspace=0.06)
    save(fig, "s1216_relearn_patch.png")


if __name__ == "__main__":
    fig_gd_vs_npo()
    fig_not_carryover()
    fig_relearn_patch()
