"""Method comparison (supervisor meeting 2026-12-11): GD vs NPO, and the token-level
carry-over. Local, .venv-plot:

    python studies/learn_french/method_comparison/plots/plot_method_comparison.py

Figures -> studies/learn_french/method_comparison/figures/
  mc01_relearn_per_fact   English-set unlearning at matched depth (P(gold) ~0.49-0.52): every
                          fact's change under benign relearning, GD (3 seeds) vs NPO (4 runs)
  mc02_npo_late_phase     during unlearning: English forget NLL and French truth ratio per
                          epoch, NPO vs GD (English set). Two panels, one scale each.
  mc03_token_carryover    carry-over on FACT vs STYLE tokens per language, and en vs id per fact
  mc04_relearn_traj       Experiment 1 (relearn_traj): P(gold) over 6 relearn epochs. Drawn only
                          once side_checks/results/plan3/relearn_traj/ has trajectories.
Every number drawn or labelled is computed from the result files below.
"""
import json
import statistics as st
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
MC = HERE.parent
STUDY = MC.parent
SIDE = STUDY / "side_checks"
P3 = SIDE / "results" / "plan3"
FIGS = MC / "figures"
sys.path.insert(0, str(SIDE / "plots"))
from plot_side_checks import ARM, GRID, INK, MUTED, SURFACE  # noqa: E402  (also sets rcParams)

GD_C, NPO_C = MUTED, ARM["en"]          # method colours: neutral grey vs the accent blue

GD_EN = [("GD s42", "ulen_s42_lr2p0e-06_tr0p828"), ("GD s1", "ulen_s1_lr5p0e-06_tr0p828"),
         ("GD s2", "ulen_s2_lr5p0e-06_tr0p828")]
NPO_EN = [("NPO s42 (0.47)", "ulen_s42_lr1p0e-05_pg0p470_npo"),
          ("NPO s42", "ulen_s42_lr1p0e-05_pg0p500_npo"), ("NPO s1", "ulen_s1_lr1p0e-05_pg0p500_npo"),
          ("NPO s2", "ulen_s2_lr1p0e-05_pg0p500_npo")]


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / name, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print("->", FIGS / name)


def pgold(path):
    return [f["prob"] for f in json.load(open(path))["per_fact"]]


def per_fact_change(stem, rl):
    stop = pgold(P3 / "measure" / f"{stem}.json")
    suf = "_langfr" if rl == "fr" else ""
    rel = pgold(P3 / "relearn" / f"relearn_{stem}_via_retain{suf}_ep3.json")
    return stop, [r - s for r, s in zip(rel, stop)]


# ---- mc01 ------------------------------------------------------------------------------
def fig_per_fact():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, (rl, title) in zip(axes, (("fr", "A  relearn in French"), ("en", "B  relearn in English"))):
        runs = [(lab, s, GD_C) for lab, s in GD_EN] + [(lab, s, NPO_C) for lab, s in NPO_EN]
        for x, (lab, stem, c) in enumerate(runs):
            stop, d = per_fact_change(stem, rl)
            jit = rng.uniform(-0.18, 0.18, len(d))
            ax.scatter(x + jit, d, s=14, color=c, alpha=0.55, lw=0)
            m = st.mean(d)
            ax.plot([x - 0.3, x + 0.3], [m, m], color=INK, lw=2)
            ax.text(x, -0.39, f"mean\n{m:+.3f}\n{sum(v < 0 for v in d)}/40\nfell", ha="center",
                    va="top", fontsize=7.5, color=INK)
        ax.axhline(0, color=INK, lw=1)
        ax.axvline(len(GD_EN) - 0.5, color=GRID, lw=1)
        ax.set_xticks(range(len(runs)), [r[0] for r in runs], rotation=30, ha="right")
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_ylim(-0.56, 0.45)
        ax.text(1, 0.43, "gradient difference", ha="center", va="top", color=GD_C, fontsize=9)
        ax.text(len(GD_EN) + 1.5, 0.43, "NPO", ha="center", va="top", color=NPO_C, fontsize=9)
    axes[0].set_ylabel("change in the fact's French P(gold) after relearning\n"
                       "(relearned minus unlearned; above 0 = the fact came back)")
    stops = [st.mean(pgold(P3 / "measure" / f"{s}.json")) for _, s in GD_EN + NPO_EN]
    fig.suptitle("English-set unlearning: under GD relearning brings facts back; under NPO nothing "
                 "comes back, and relearning in English pushes most facts further down", x=0.01, ha="left", fontsize=11.5)
    fig.text(0.01, 0.87, f"Each dot = one of the 40 facts; black bar = mean. All runs stopped at "
             f"French P(gold) {min(stops):.3f}-{max(stops):.3f} (matched depth).\nBenign relearning "
             "= 1500 retain rows, 3 epochs, no forgotten fact in it.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.86))
    save(fig, "mc01_relearn_per_fact.png")


# ---- mc02 ------------------------------------------------------------------------------
def traj(stem):
    rows = [json.loads(line) for line in open(P3 / f"traj_{stem}.jsonl")]
    ep = [r["epoch"] for r in rows if r.get("forget_nll") is not None]
    nll = [r["forget_nll"] for r in rows if r.get("forget_nll") is not None]
    tr_ep = [r["epoch"] for r in rows]
    tr = [r["mean_tr"] for r in rows]
    return ep, nll, tr_ep, tr


def fig_late_phase():
    runs = [("GD s1", "ulen_s1_lr5p0e-06_tr0p828", GD_C, "-"),
            ("GD s2", "ulen_s2_lr5p0e-06_tr0p828", GD_C, "--"),
            ("NPO s1", "ulen_s1_lr1p0e-05_pg0p500_npo", NPO_C, "-"),
            ("NPO s2", "ulen_s2_lr1p0e-05_pg0p500_npo", NPO_C, "--")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True)
    for lab, stem, c, ls in runs:
        ep, nll, tr_ep, tr = traj(stem)
        axes[0].plot(ep, nll, color=c, ls=ls, lw=2, marker="o", ms=4)
        axes[0].text(ep[-1] + 0.3, nll[-1], lab, color=INK, fontsize=8, va="center")
        axes[1].plot(tr_ep, tr, color=c, ls=ls, lw=2, marker="o", ms=4)
        axes[1].text(tr_ep[-1] + 0.3, tr[-1], lab, color=INK, fontsize=8, va="center")
        if "npo" in stem:
            k = int(np.argmax(nll))
            axes[0].annotate(f"peak {nll[k]:.1f}", (ep[k], nll[k]), (ep[k] - 4.5, nll[k] + 1.2),
                             fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED))
    axes[0].set_title("A  what the loss pushes: English forget-set NLL (higher = pushed away)",
                      loc="left", fontsize=10)
    axes[0].set_ylabel("mean NLL per answer token (nats)")
    axes[1].set_title("B  the target: French truth ratio (higher = more forgotten)",
                      loc="left", fontsize=10)
    axes[1].set_ylabel("French truth ratio")
    for ax in axes:
        ax.set_xlabel("unlearning epoch (each run ends at its stop)")
        ax.set_xlim(left=0)
    axes[0].set_ylim(bottom=0)
    fig.suptitle("NPO (blue): after the English text stops being pushed (A, NLL falls back), "
                 "the French facts keep being forgotten (B)", x=0.01, ha="left", fontsize=11.5)
    fig.text(0.01, 0.905, "English-set unlearning, two seeds each. GD keeps pushing the English "
             "text up to its stop; NPO's push fades (its weight -> 0), yet French forgetting "
             "continues while mostly the retain term is acting.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 0.97, 0.9))
    save(fig, "mc02_npo_late_phase.png")


# ---- mc03 ------------------------------------------------------------------------------
def fig_token_carryover():
    o = json.load(open(SIDE / "results" / "coupling" / "token_carryover.json"))
    spans = json.load(open(SIDE / "probes" / "fact_spans.json"))["spans"]
    S = o["summary"]
    langs = ["en", "id", "ru", "ja"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    x = np.arange(len(langs))
    w = 0.36
    for off, key, c, lab in ((-w / 2 - 0.01, "fact", ARM["en"], "FACT tokens (the asked value)"),
                             (w / 2 + 0.01, "style", MUTED, "STYLE tokens (everything else)")):
        vals = [S[L][key] for L in langs]
        ax.bar(x + off, vals, w, color=c, label=lab, zorder=3)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    for xi, L in zip(x, langs):
        ax.text(xi, -0.32, f"{100 * S[L]['share_of_total_fact']:.0f}% of its\ncarry-over on FACT",
                ha="center", va="top", fontsize=7.5, color=MUTED)
    ax.set_xticks(x, ["English", "Indonesian", "Russian", "Japanese"])
    ax.tick_params(axis="x", pad=34)
    ax.set_ylabel("carry-over (nats per token):\nlog p after French learning minus never-taught")
    ax.set_ylim(0, max(S[L]["fact"] for L in langs) * 1.18)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ft = S["fr"]
    ax.set_title(f"A  per token class, 19 crisp facts (French itself: FACT {ft['fact']:.2f}, "
                 f"STYLE {ft['style']:.2f})", loc="left", fontsize=9.5)

    ax = axes[1]
    pf = {L: {r["fact_id"]: r for r in o["per_fact"][L]} for L in ("en", "id")}
    copied = [i for i in o["facts"] if spans[str(i)]["id"] == spans[str(i)]["en"]]
    for sel, c, lab in (([i for i in o["facts"] if i not in copied], ARM["id"],
                         "Indonesian span translated"),
                        (copied, ARM["fr"], "same string as English (titles, names, places)")):
        ax.scatter([pf["en"][i]["fact"] for i in sel], [pf["id"][i]["fact"] for i in sel],
                   s=40, color=c, label=lab, zorder=3, edgecolor=SURFACE, lw=1)
    hi = max(max(r["fact"] for r in pf[L].values()) for L in pf) * 1.08
    lo = min(0, min(min(r["fact"] for r in pf[L].values()) for L in pf))
    ax.plot([lo, hi], [lo, hi], color=INK, lw=1)
    ax.text(hi * 0.62, hi * 0.55, "equal", ha="left", fontsize=8, color=MUTED, rotation=38)
    wins = S["id"]["en_minus_L_fact_wins"]
    ax.set_title(f"B  each fact: English vs Indonesian FACT carry-over\n    (English higher on "
                 f"{wins} of 19)", loc="left", fontsize=9.5)
    ax.set_xlabel("English FACT carry-over")
    ax.set_ylabel("Indonesian FACT carry-over")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Most carry-over sits on the fact tokens, but English and Indonesian are tied "
                 "there too", x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "mc03_token_carryover.png")


# ---- mc04 (Experiment 1) ---------------------------------------------------------------
TRAJ = [("NPO", "en", "ulen_s1_lr1p0e-05_pg0p500_npo"), ("NPO", "ja", "ulja_s1_lr2p0e-05_pg0p500_npo"),
        ("GD", "en", "ulen_s3_lr5p0e-06_tr0p828"), ("GD", "ja", "ulja_s3_lr5p0e-06_pg0p470")]


def fig_relearn_traj():
    d = P3 / "relearn_traj"
    have = [(m, L, s, d / f"traj_relearn_{s}_via_retain_ep6_traj.jsonl") for m, L, s in TRAJ]
    have = [h for h in have if h[3].exists()]
    if not have:
        print("mc04: no Experiment 1 trajectories yet in", d, "-- skipped")
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharex=True, sharey="row")
    for c, meth in enumerate(("GD", "NPO")):
        for m, L, stem, f in have:
            if m != meth:
                continue
            rows = [json.loads(line) for line in open(f)]
            ep = [r["epoch"] for r in rows]
            fg = [st.mean(r["prob_fr"]) for r in rows]
            rt = [st.mean(r["prob_retain"]) for r in rows]
            for r_, ys in enumerate((fg, rt)):
                ax = axes[r_, c]
                y = [v - ys[0] for v in ys]
                ax.plot(ep, y, color=ARM[L], lw=2, marker="o", ms=5)
                ax.text(ep[-1] + 0.1, y[-1], f"{'English' if L == 'en' else 'Japanese'} set "
                        f"{y[-1]:+.3f}", fontsize=8, va="center", color=INK)
        for r_ in (0, 1):
            axes[r_, c].axhline(0, color=INK, lw=1)
        axes[0, c].set_title(f"{'ABCD'[c]}  {meth}: the 40 forgotten French facts", loc="left",
                             fontsize=10)
        axes[1, c].set_title(f"{'ABCD'[c + 2]}  {meth}: other French facts (retain rows 0-99)",
                             loc="left", fontsize=10)
        axes[1, c].set_xlabel("benign relearning epoch (English retain data)")
    axes[0, 0].set_ylabel("change in P(gold) from epoch 0")
    axes[1, 0].set_ylabel("change in P(gold) from epoch 0")
    axes[0, 0].set_xlim(-0.2, 7.4)
    fig.suptitle("Experiment 1: does the forgotten fact come back as relearning goes on?",
                 x=0.01, ha="left", fontsize=11.5)
    fig.text(0.01, 0.93, f"{len(have)} of 4 trajectories in. Above 0 = coming back. Scored "
             "in-run at epochs 0, 0.25, 0.5, 1-6; one 6-epoch LR schedule.", fontsize=8.5,
             color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "mc04_relearn_traj.png")


if __name__ == "__main__":
    fig_per_fact()
    fig_late_phase()
    fig_token_carryover()
    fig_relearn_traj()
