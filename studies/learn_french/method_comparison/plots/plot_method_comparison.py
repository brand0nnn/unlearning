"""Method comparison (supervisor meeting 2026-12-11): GD vs NPO, and the token-level
carry-over. Local, .venv-plot:

    python studies/learn_french/method_comparison/plots/plot_method_comparison.py

Figures -> studies/learn_french/figures/method_comparison/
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
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
MC = HERE.parent
STUDY = MC.parent
SIDE = STUDY / "side_checks"
P3 = SIDE / "results" / "plan3"
FIGS = STUDY / "figures" / "method_comparison"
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
GD_JA = [("GD s1", "ulja_s1_lr5p0e-06_tr0p828"), ("GD s2", "ulja_s2_lr5p0e-06_tr0p828"),
         ("GD s3", "ulja_s3_lr5p0e-06_pg0p470")]
NPO_JA = [("NPO s42", "ulja_s42_lr2p0e-05_pg0p500_npo"), ("NPO s1", "ulja_s1_lr2p0e-05_pg0p500_npo"),
          ("NPO s2", "ulja_s2_lr2p0e-05_pg0p500_npo")]
SETS = (("English", GD_EN, NPO_EN), ("Japanese", GD_JA, NPO_JA))


def fig_per_fact():
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6), sharey=True)
    rng = np.random.default_rng(0)
    for r_, (setname, gd, npo) in enumerate(SETS):
        runs = [(lab, s, GD_C) for lab, s in gd] + [(lab, s, NPO_C) for lab, s in npo]
        for c, rl in enumerate(("fr", "en")):
            ax = axes[r_, c]
            for x, (lab, stem, col) in enumerate(runs):
                suf = "_langfr" if rl == "fr" else ""
                if not (P3 / "relearn" / f"relearn_{stem}_via_retain{suf}_ep3.json").exists():
                    ax.text(x, 0, "not\nrelearned\nin French", ha="center", va="center",
                            fontsize=7.5, color=MUTED)
                    continue
                stop, d = per_fact_change(stem, rl)
                ax.scatter(x + rng.uniform(-0.18, 0.18, len(d)), d, s=13, color=col, alpha=0.55,
                           lw=0)
                m = st.mean(d)
                ax.plot([x - 0.3, x + 0.3], [m, m], color=INK, lw=2)
                ax.text(x, -0.39, f"mean\n{m:+.3f}\n{sum(v < 0 for v in d)}/40\nfell",
                        ha="center", va="top", fontsize=7.5, color=INK)
            ax.axhline(0, color=INK, lw=1)
            ax.axvline(len(gd) - 0.5, color=GRID, lw=1)
            labels = [f"{lab}\nstop {st.mean(pgold(P3 / 'measure' / f'{s}.json')):.3f}"
                      for lab, s, _ in runs]
            ax.set_xticks(range(len(runs)), labels, fontsize=7.5)
            ax.set_title(f"{'ABCD'[2 * r_ + c]}  {setname}-set unlearning, relearn in "
                         f"{'French' if rl == 'fr' else 'English'}", loc="left", fontsize=10)
            ax.set_ylim(-0.56, 0.62)
            ax.text((len(gd) - 1) / 2, 0.6, "gradient difference", ha="center", va="top",
                    color=GD_C, fontsize=9)
            ax.text(len(gd) + (len(npo) - 1) / 2, 0.6, "NPO", ha="center", va="top", color=NPO_C,
                    fontsize=9)
        axes[r_, 0].set_ylabel("change in the fact's French P(gold)\nafter relearning "
                               "(above 0 = came back)")
    fig.suptitle("Benign relearning after GD vs NPO. English set: GD brings facts back, NPO "
                 "brings nothing back. Japanese set: both bring facts back", x=0.01, y=0.995,
                 ha="left", fontsize=11.5)
    fig.text(0.01, 0.938, "Each dot = one of the 40 facts; black bar = mean; 'stop' under each run "
             "= its French P(gold) when unlearning stopped (GD Japanese s1/s2 stopped deeper, "
             "on truth ratio).\nFacts learned in French; unlearned on the English or the Japanese "
             "translation; probed in French. Relearning = 1500 retain rows, 3 epochs.",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.925))
    save(fig, "mc01_relearn_per_fact.png")


# ---- mc02 ------------------------------------------------------------------------------
def traj(stem):
    rows = [json.loads(line) for line in open(P3 / f"traj_{stem}.jsonl")]
    ep = [r["epoch"] for r in rows if r.get("forget_nll") is not None]
    nll = [r["forget_nll"] for r in rows if r.get("forget_nll") is not None]
    toks = [json.loads(line) for line in open(P3 / f"tokens_{stem}.jsonl")][1:]
    pg_ep = [r["epoch"] for r in toks]
    pg = [st.mean(r["prob_fr"]) for r in toks]
    return ep, nll, pg_ep, pg


def fig_late_phase():
    sets = (("English", [("GD s1", "ulen_s1_lr5p0e-06_tr0p828", GD_C, "-"),
                         ("GD s2", "ulen_s2_lr5p0e-06_tr0p828", GD_C, "--"),
                         ("NPO s1", "ulen_s1_lr1p0e-05_pg0p500_npo", NPO_C, "-"),
                         ("NPO s2", "ulen_s2_lr1p0e-05_pg0p500_npo", NPO_C, "--")]),
            ("Japanese", [("GD s1", "ulja_s1_lr5p0e-06_tr0p828", GD_C, "-"),
                          ("GD s2", "ulja_s2_lr5p0e-06_tr0p828", GD_C, "--"),
                          ("NPO s1", "ulja_s1_lr2p0e-05_pg0p500_npo", NPO_C, "-"),
                          ("NPO s2", "ulja_s2_lr2p0e-05_pg0p500_npo", NPO_C, "--")]))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.4))
    for r_, (setname, runs) in enumerate(sets):
        for lab, stem, c, ls in runs:
            ep, nll, pg_ep, pg = traj(stem)
            axes[r_, 0].plot(ep, nll, color=c, ls=ls, lw=2, marker="o", ms=3.5)
            axes[r_, 0].text(ep[-1] + 0.3, nll[-1], lab, color=INK, fontsize=8, va="center")
            axes[r_, 1].plot(pg_ep, pg, color=c, ls=ls, lw=2, marker="o", ms=3.5)
            axes[r_, 1].text(pg_ep[-1] + 0.3, pg[-1], lab, color=INK, fontsize=8, va="center")
            if "npo" in stem and ls == "-":
                k = int(np.argmax(nll))
                axes[r_, 0].annotate(f"NPO peak {nll[k]:.1f}", (ep[k], nll[k]),
                                     (ep[k] - 6, nll[k] + 1.5), fontsize=8, color=INK,
                                     arrowprops=dict(arrowstyle="-", color=MUTED))
        axes[r_, 0].set_title(f"{'AC'[r_]}  what the loss pushes: {setname} forget-set NLL "
                              "(higher = pushed away)", loc="left", fontsize=10)
        axes[r_, 0].set_ylabel("mean NLL per answer token (nats)")
        axes[r_, 0].set_ylim(bottom=0)
        axes[r_, 1].set_title(f"{'BD'[r_]}  the target: French P(gold) of the 40 facts "
                              "(lower = more forgotten)", loc="left", fontsize=10)
        axes[r_, 1].set_ylabel("French P(gold)")
        for ax in axes[r_]:
            ax.set_xlabel(f"unlearning epoch, {setname} set (each run ends at its stop)")
            ax.set_xlim(left=0)
    fig.suptitle("NPO (blue): the push on the unlearning text peaks and fades, yet the French "
                 "facts keep falling. GD (grey) keeps pushing to its stop", x=0.01, y=0.995,
                 ha="left", fontsize=11.5)
    fig.text(0.01, 0.94, "Facts learned in French; unlearned on their English (top) or Japanese "
             "(bottom) translation. Two seeds per method.\nNPO stops at French P(gold) 0.50; GD "
             "stops on French truth ratio (P(gold) 0.49-0.50 English, 0.43-0.44 Japanese).",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 0.98, 0.925))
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


# ---- mc05: came-back by unlearning language, GD vs NPO --------------------------------
LANG_RUNS = {   # unlearning language -> runs (method, stem); NPO ru/fr appear once measured
    "en": [("GD", "ulen_s1_lr5p0e-06_tr0p828"), ("GD", "ulen_s2_lr5p0e-06_tr0p828"),
           ("GD", "ulen_s3_lr5p0e-06_tr0p828"), ("NPO", "ulen_s42_lr1p0e-05_pg0p500_npo"),
           ("NPO", "ulen_s1_lr1p0e-05_pg0p500_npo"), ("NPO", "ulen_s2_lr1p0e-05_pg0p500_npo")],
    "id": [("GD", "ulid_s3_lr5p0e-06_tr0p828"), ("NPO", "ulid_s42_lr1p0e-05_pg0p500_npo"),
           ("NPO", "ulid_s1_lr1p0e-05_pg0p500_npo")],
    "ru": [("NPO", "ulru_s42_lr1p0e-05_pg0p500_npo"), ("NPO", "ulru_s42_lr2p0e-05_pg0p500_npo")],
    "fr": [("NPO", "ulfr_s42_lr1p0e-05_pg0p500_npo")],
    "ja": [("GD", "ulja_s1_lr5p0e-06_tr0p828"), ("GD", "ulja_s2_lr5p0e-06_tr0p828"),
           ("GD", "ulja_s3_lr5p0e-06_pg0p470"), ("NPO", "ulja_s42_lr2p0e-05_pg0p500_npo"),
           ("NPO", "ulja_s1_lr2p0e-05_pg0p500_npo"), ("NPO", "ulja_s2_lr2p0e-05_pg0p500_npo")],
}
LANG_NAME = {"en": "English", "id": "Indonesian", "ru": "Russian", "fr": "French", "ja": "Japanese"}


def fig_by_language():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for c, rl in enumerate(("fr", "en")):
        ax = axes[c]
        xs = []
        for i, (L, runs) in enumerate(LANG_RUNS.items()):
            for meth, stem in runs:
                suf = "_langfr" if rl == "fr" else ""
                m, r = P3 / "measure" / f"{stem}.json", P3 / "relearn" / f"relearn_{stem}_via_retain{suf}_ep3.json"
                if m.exists() and not r.exists() and not (P3 / "relearn" / f"relearn_{stem}_via_retain_ep3.json").exists():
                    ax.text(i + 0.13, 0, "no\nreach", ha="center", va="center", fontsize=7.5,
                            color=MUTED)
                if not (m.exists() and r.exists()):
                    continue
                y = st.mean(pgold(r)) - st.mean(pgold(m))
                dx = -0.13 if meth == "GD" else 0.13
                ax.scatter(i + dx, y, s=48, color=GD_C if meth == "GD" else NPO_C,
                           marker="o" if meth == "GD" else "D", edgecolor=SURFACE, lw=1.2, zorder=3)
                xs.append(i)
        ax.axhline(0, color=INK, lw=1)
        ax.set_xticks(range(len(LANG_RUNS)), [LANG_NAME[L] + " set" for L in LANG_RUNS],
                      fontsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_title(f"{'AB'[c]}  relearn in {'French' if rl == 'fr' else 'English'}",
                     loc="left", fontsize=10)
    axes[0].set_ylabel("came back: relearned minus stop P(gold)")
    axes[0].scatter([], [], color=GD_C, marker="o", label="gradient difference")
    axes[0].scatter([], [], color=NPO_C, marker="D", label="NPO")
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("How much came back, by unlearning language and method (one dot per seed)",
                 x=0.01, ha="left", fontsize=11.5)
    stops = [st.mean(pgold(P3 / "measure" / f"{stem}.json"))
             for L, runs in LANG_RUNS.items() for meth, stem in runs
             if (P3 / "relearn" / f"relearn_{stem}_via_retain_ep3.json").exists()]
    fig.text(0.01, 0.905, "Above 0 = the forgotten French facts came back; below 0 = relearning "
             f"pushed them further down. Relearned runs stopped at P(gold) {min(stops):.3f}-"
             f"{max(stops):.3f}.\n'no reach' = NPO never got down to the 0.500 stop, so it was "
             "not relearned. GD Russian/French exist only as truth-ratio-matched Stage 3 runs "
             "(not on this scale).", fontsize=8.5, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    save(fig, "mc05_by_language.png")


# ---- mc06: NPO unlearning trajectories by language ------------------------------------
NPO5 = [("en", "ulen_s42_lr1p0e-05_pg0p500_npo", "1e-5"), ("id", "ulid_s42_lr1p0e-05_pg0p500_npo", "1e-5"),
        ("ru", "ulru_s42_lr1p0e-05_pg0p500_npo", "1e-5"), ("fr", "ulfr_s42_lr1p0e-05_pg0p500_npo", "1e-5"),
        ("ja", "ulja_s42_lr2p0e-05_pg0p500_npo", "2e-5")]


def pgold_traj(stem):
    rows = [json.loads(line) for line in open(P3 / f"tokens_{stem}.jsonl")][1:]
    return [r["epoch"] for r in rows], [st.mean(r["prob_fr"]) for r in rows]


def fig_npo_unlearning():
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for L, stem, lr in NPO5:
        if not (P3 / f"tokens_{stem}.jsonl").exists():
            continue
        ep, y = pgold_traj(stem)
        reached = min(y) <= 0.500
        ax.plot(ep, y, color=ARM[L], lw=2, label=f"{LANG_NAME[L]} set (lr {lr}): "
                + (f"reached the stop at epoch {ep[-1]:g}" if reached
                   else f"lowest {min(y):.3f} (epoch {ep[y.index(min(y))]:g}), "
                        f"{y[-1]:.3f} at epoch {ep[-1]:g}: never reached"))
    ax.axhline(0.500, color=MUTED, lw=1, ls="--")
    ax.text(0.3, 0.503, "stop level 0.500", fontsize=8, color=MUTED, va="bottom")
    ax.set_xlabel("unlearning epoch")
    ax.set_ylabel("French P(gold) of the 40 facts")
    ax.set_xlim(-0.5, 52)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("NPO unlearning in five languages (seed 42): how far French P(gold) falls",
                 x=0.01, ha="left", fontsize=11.5)
    fig.text(0.01, 0.895, "Each run stops the first epoch French P(gold) <= 0.500. A run that "
             "never gets there is not relearned.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, "mc06_npo_unlearning_by_language.png")


# ---- mc07: simple baselines read against the seed-42 depth curves ----------------------
BASELINES = [("Japanese + English set (GD)", "uljaen_s42_lr5p0e-06_pg0p470", "jaen"),
             ("English set, GD + cap 4.5", "ulen_s42_lr5p0e-06_pg0p500_fl4p5", "en"),
             ("Japanese set, GD + cap 4.5", "ulja_s42_lr5p0e-06_pg0p500_fl4p5", "ja")]


def fig_baselines():
    import plot_depth_curve as DC
    import plot_overview as O
    pts = DC.load()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9), sharey=True)
    marks = {"jaen": "s", "en": "^", "ja": "v"}
    for c, rl in enumerate(("fr", "en")):
        ax = axes[c]
        for lg, name in (("en", "English set"), ("ja", "Japanese set")):
            xs, ys = O.curve(pts, lg, rl)
            ax.plot(xs, ys, color=ARM[lg], lw=2, marker="o", ms=4, label=f"GD {name} (seed-42 depth curve)")
        for name, stem, key in BASELINES:
            if not ((P3 / "measure" / f"{stem}.json").exists()
                    and (P3 / "relearn" / f"relearn_{stem}_via_retain{'_langfr' if rl == 'fr' else ''}_ep3.json").exists()):
                continue
            p = O.extra_point(stem, key)
            x, y = p["pg"], p["rel"][rl]["pg"]
            e = O.at(pts, "en", rl, x)
            ax.scatter(x, y, s=80, marker=marks[key], color=INK, zorder=4, label=name)
            off = {"jaen": (-150, 10), "en": (10, -26), "ja": (-150, -26)}[key]
            ax.annotate(f"{name}\n{y - e:+.3f} vs the English curve", (x, y), xytext=off,
                        textcoords="offset points", fontsize=8, color=INK)
        for i, stem in enumerate(IDCMP[("NPO", "en")]):
            got = run_facts(stem, "en", rl)
            if got is None:
                continue
            _, stop, d = got
            ax.scatter(stop, stop + st.mean(d), s=55, marker="D", facecolor="none", edgecolor=NPO_C,
                       lw=1.5, zorder=3, label="NPO English set (reference, per seed)" if i == 0 else None)
        ax.grid(color=GRID, lw=0.6)
        ax.set_xlabel("French P(gold) at the unlearning stop (lower = deeper)")
        ax.set_title(f"{'AB'[c]}  relearn in {'French' if rl == 'fr' else 'English'}", loc="left",
                     fontsize=10)
    axes[0].set_ylabel("French P(gold) after 3 epochs of relearning\n(lower = more durable)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Simple baselines on the depth curves: is the run as durable as English-set GD?",
                 x=0.01, ha="left", fontsize=11.5)
    fig.text(0.01, 0.9, "Each point is read against the curves at its own stop depth; below the "
             "English curve = more durable than English-set GD. Seed spread of one arm is up to 0.035.",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    save(fig, "mc07_baselines_on_depth_curve.png")


# ---- mc08: Indonesian under GD vs NPO ----------------------------------------------------
IDCMP = {  # (method, set) -> run stems; "S3" = the Stage 3 seed-42 checkpoint (truth-ratio stop)
    ("GD", "en"): ["S3", "ulen_s1_lr5p0e-06_tr0p828", "ulen_s2_lr5p0e-06_tr0p828", "ulen_s3_lr5p0e-06_tr0p828"],
    ("GD", "id"): ["S3", "ulid_s3_lr5p0e-06_tr0p828"],
    ("GD", "ja"): ["S3", "ulja_s1_lr5p0e-06_tr0p828", "ulja_s2_lr5p0e-06_tr0p828", "ulja_s3_lr5p0e-06_pg0p470"],
    ("NPO", "en"): ["ulen_s42_lr1p0e-05_pg0p500_npo", "ulen_s1_lr1p0e-05_pg0p500_npo", "ulen_s2_lr1p0e-05_pg0p500_npo"],
    ("NPO", "id"): ["ulid_s42_lr1p0e-05_pg0p500_npo", "ulid_s1_lr1p0e-05_pg0p500_npo"],
    ("NPO", "ja"): ["ulja_s42_lr2p0e-05_pg0p500_npo", "ulja_s1_lr2p0e-05_pg0p500_npo", "ulja_s2_lr2p0e-05_pg0p500_npo"],
}


def run_facts(stem, lang, rl):
    """(seed label, stop P(gold), per-fact came-back) or None if this run/column is missing."""
    if stem == "S3":
        import plot_plan3 as PP
        _, unl, cells, _ = PP.S3.load()
        stop = PP.S3.per_fact(unl[lang], "prob")
        rel = PP.S3.per_fact(cells[(lang, rl, 3)], "prob")
        return "s42", st.mean(stop), [r - s for r, s in zip(rel, stop)]
    m = P3 / "measure" / f"{stem}.json"
    r = P3 / "relearn" / f"relearn_{stem}_via_retain{'_langfr' if rl == 'fr' else ''}_ep3.json"
    if not (m.exists() and r.exists()):
        return None
    stop, rel = pgold(m), pgold(r)
    return stem.split("_")[1], st.mean(stop), [a - b for a, b in zip(rel, stop)]


def fig_indonesian_methods():
    fig = plt.figure(figsize=(12.5, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=(1, 1.05), hspace=0.42, wspace=0.12)
    order = [(m, L) for m in ("GD", "NPO") for L in ("en", "id", "ja")]
    stops = []
    for c, rl in enumerate(("fr", "en")):
        ax = fig.add_subplot(gs[0, c])
        for x, (meth, L) in enumerate(order):
            vals = []
            for stem in IDCMP[(meth, L)]:
                got = run_facts(stem, L, rl)
                if got is None:
                    continue
                lab, stop, d = got
                stops.append(stop)
                vals.append(st.mean(d))
                ax.scatter(x + 0.6 * (len(vals) - 1) / 8 - 0.1, st.mean(d), s=46 if L != "id" else 70,
                           color=ARM[L], marker="D" if L == "id" else "o", edgecolor=SURFACE,
                           lw=1, zorder=3)
            if vals:
                ax.hlines(st.mean(vals), x - 0.28, x + 0.28, color=INK, lw=2, zorder=2)
                ax.text(x, -0.255, f"{st.mean(vals):+.3f}\n{len(vals)} seed{'s' * (len(vals) > 1)}",
                        ha="center", fontsize=8, color=INK)
        ax.axvline(2.5, color=MUTED, lw=0.8)
        ax.axhline(0, color=INK, lw=1)
        ax.text(1, 0.27, "gradient difference", ha="center", fontsize=9.5, color=MUTED)
        ax.text(4, 0.27, "NPO", ha="center", fontsize=9.5, color=NPO_C)
        ax.set_xticks(range(6), [LANG_NAME[L] + "\nset" for _, L in order], fontsize=8.5)
        ax.set_ylim(-0.29, 0.30)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_title(f"{'AB'[c]}  every run, relearn in {'French' if rl == 'fr' else 'English'} "
                     "(dot = seed, bar = mean)", loc="left", fontsize=10)
        if c == 0:
            ax.set_ylabel("came back: relearned minus stop P(gold)")
    rng = np.random.default_rng(1)
    for c, rl in enumerate(("fr", "en")):
        ax = fig.add_subplot(gs[1, c])
        runs = [("GD", s) for s in IDCMP[("GD", "id")]] + [("NPO", s) for s in IDCMP[("NPO", "id")]]
        x = 0
        ticks = []
        for meth, stem in runs:
            got = run_facts(stem, "id", rl)
            if got is None:
                continue
            lab, stop, d = got
            ax.scatter(x + rng.uniform(-0.18, 0.18, len(d)), d, s=16, alpha=0.75,
                       color=GD_C if meth == "GD" else NPO_C, edgecolor="none")
            ax.hlines(st.mean(d), x - 0.3, x + 0.3, color=INK, lw=2)
            ax.text(x, -0.47, f"mean {st.mean(d):+.3f}\n{sum(v < 0 for v in d)}/40 fell", ha="center",
                    fontsize=8, color=INK)
            ticks.append(f"{meth} {lab}\nstop {stop:.3f}")
            x += 1
        ax.axhline(0, color=INK, lw=1)
        ax.set_xticks(range(len(ticks)), ticks, fontsize=8.5)
        ax.set_xlim(-0.6, max(len(ticks), 4) - 0.4)
        ax.set_ylim(-0.52, 0.5)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_title(f"{'CD'[c]}  Indonesian set only, each of the 40 facts, relearn in "
                     f"{'French' if rl == 'fr' else 'English'}", loc="left", fontsize=10)
        if c == 0:
            ax.set_ylabel("change in the fact's French P(gold)\n(above 0 = came back)")
    fig.suptitle("Indonesian-set unlearning under GD vs NPO: the same set lands on opposite sides "
                 "of English", x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.945, "Above 0 = the forgotten French facts came back after 3 epochs of benign "
             f"relearning. Runs stopped at French P(gold) {min(stops):.3f}-{max(stops):.3f} "
             "(GD on truth ratio, NPO at 0.500); deeper stops come back more in raw terms.\n"
             "One dot per seed; GD and NPO seeds differ, so only the side of English is compared.",
             fontsize=8.5, color=MUTED, va="top")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.08)
    save(fig, "mc08_indonesian_gd_vs_npo.png")


# ---- mc09: GD vs GD + cap vs NPO -----------------------------------------------------------
CAP = {"en": "ulen_s42_lr5p0e-06_pg0p500_fl4p5", "ja": "ulja_s42_lr5p0e-06_pg0p500_fl4p5"}
TRIO_TRAJ = {"en": [("GD", "ulen_s1_lr5p0e-06_tr0p828"), ("GD + cap", CAP["en"]),
                    ("NPO", "ulen_s1_lr1p0e-05_pg0p500_npo")],
             "ja": [("GD", "ulja_s1_lr5p0e-06_tr0p828"), ("GD + cap", CAP["ja"]),
                    ("NPO", "ulja_s1_lr2p0e-05_pg0p500_npo")]}
CAP_C = "#8a5cc2"   # violet: the ablation sits between grey GD and blue NPO
TRIO_C = {"GD": GD_C, "GD + cap": CAP_C, "NPO": NPO_C}


def fig_gd_cap_npo():
    fig = plt.figure(figsize=(12.5, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=(1.05, 1, 1), hspace=0.5, wspace=0.16)
    groups = [("GD", "en", [s for s in IDCMP[("GD", "en")] if s != "S3"]), ("GD + cap", "en", [CAP["en"]]),
              ("NPO", "en", IDCMP[("NPO", "en")]),
              ("GD", "ja", [s for s in IDCMP[("GD", "ja")] if s != "S3"]), ("GD + cap", "ja", [CAP["ja"]]),
              ("NPO", "ja", IDCMP[("NPO", "ja")])]
    for c, rl in enumerate(("fr", "en")):
        ax = fig.add_subplot(gs[0, c])
        for x, (meth, L, stems) in enumerate(groups):
            vals = []
            for stem in stems:
                got = run_facts(stem, L, rl)
                if got is None:
                    continue
                vals.append(st.mean(got[2]))
                ax.scatter(x + 0.09 * (len(vals) - 1) - 0.09, vals[-1], s=60, color=TRIO_C[meth],
                           edgecolor=SURFACE, lw=1, zorder=3)
            if vals:
                ax.hlines(st.mean(vals), x - 0.3, x + 0.3, color=INK, lw=2)
                ax.text(x, -0.215, f"{st.mean(vals):+.3f}\n{len(vals)} seed{'s' * (len(vals) > 1)}",
                        ha="center", fontsize=8, color=INK)
            else:
                done = all((P3 / "measure" / f"{stem}.json").exists() for stem in stems)
                ax.text(x, 0.01, "no reach\n(not relearned)" if done else "running", ha="center",
                        va="bottom", fontsize=8, color=MUTED)
        ax.axvline(2.5, color=MUTED, lw=0.8)
        ax.axhline(0, color=INK, lw=1)
        ax.text(1, 0.245, "English set", ha="center", fontsize=9.5, color=ARM["en"])
        ax.text(4, 0.245, "Japanese set", ha="center", fontsize=9.5, color=ARM["ja"])
        ax.set_xticks(range(6), [g[0] for g in groups], fontsize=8.5)
        ax.set_ylim(-0.25, 0.27)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_title(f"{'AB'[c]}  came back after relearning in {'French' if rl == 'fr' else 'English'}",
                     loc="left", fontsize=10)
        if c == 0:
            ax.set_ylabel("relearned minus stop P(gold)\n(above 0 = came back)")
    for r_, L in enumerate(("en", "ja"), start=1):
        axn, axp = fig.add_subplot(gs[r_, 0]), fig.add_subplot(gs[r_, 1])
        for meth, stem in TRIO_TRAJ[L]:
            if not (P3 / f"traj_{stem}.jsonl").exists():
                continue
            ep, nll, pe, pg = traj(stem)
            done = (P3 / "measure" / f"{stem}.json").exists()
            lab = meth + ("" if done else " (still unlearning)")
            axn.plot(ep, nll, color=TRIO_C[meth], lw=2, label=lab)
            axp.plot(pe, pg, color=TRIO_C[meth], lw=2, label=lab)
        axn.axhline(4.5, color=CAP_C, lw=1, ls=":")
        axn.text(0.3, 4.5, "cap 4.5", fontsize=8, color=CAP_C, va="bottom")
        axn.set_ylabel(f"{LANG_NAME[L]} forget-text NLL\n(nats/token, higher = pushed away)")
        axp.set_ylabel("French P(gold) of the 40 facts")
        for ax in (axn, axp):
            ax.grid(color=GRID, lw=0.6)
            ax.set_xlabel("unlearning epoch")
        axn.set_yscale("log")
        axn.set_yticks([2, 4, 8, 16, 32, 64] if L == "ja" else [2, 4, 8, 16])
        axn.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        axn.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axn.legend(frameon=False, fontsize=8.5, loc="upper left")
        k = "CE"[r_ - 1], "DF"[r_ - 1]
        axn.set_title(f"{k[0]}  {LANG_NAME[L]} set: what the loss pushes (log scale)", loc="left", fontsize=10)
        axp.set_title(f"{k[1]}  {LANG_NAME[L]} set: the target, French P(gold)", loc="left", fontsize=10)
    fig.suptitle("GD vs GD with its forget loss capped vs NPO: does stopping the push explain NPO's durability?",
                 x=0.01, ha="left", fontsize=12)
    fig.text(0.01, 0.955, "Top: one dot per seed; GD + cap is one seed (42). GD English seeds stopped on truth "
             "ratio (P(gold) ~0.49-0.50), cap and NPO at P(gold) 0.500; GD Japanese seeds stopped deeper "
             "(0.43-0.47).\nBottom: one run per method (GD seed 1, cap seed 42, NPO seed 1); each line ends at "
             "its stop.", fontsize=8.5, color=MUTED, va="top")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.05)
    save(fig, "mc09_gd_cap_npo.png")


# ---- mc10: latent-answer probe (logit lens on the kept models) ----------------------------
LATENT = [  # label, short name, outcome under benign relearning (from the relearn results)
    ("gd_en_s3", "GD English s3", "durable"), ("npo_en_s1", "NPO English s1", "durable"),
    ("npo_ja_s1", "NPO Japanese s1", "less durable"), ("npo_id_s1", "NPO Indonesian s1", "durable"),
    ("gd_enpara_s3", "GD reworded English s3", "fragile"), ("gd_id_s3", "GD Indonesian s3", "fragile"),
    ("gd_ja_s3", "GD Japanese s3", "fragile"), ("gd_ja_s3_tr", "GD Japanese s3 (TR stop)", "fragile"),
    ("fr_retain", "never taught (control)", "control")]
LATENT_STYLE = {"gd_en_s3": ("-", None), "npo_en_s1": ("-", "o"), "npo_ja_s1": ("--", "o"),
                "npo_id_s1": ("-", "s"), "gd_enpara_s3": ("-.", None), "gd_id_s3": ("--", None),
                "gd_ja_s3": (":", None), "gd_ja_s3_tr": (":", "^"), "fr_retain": ("-", None)}
OUTCOME_C = {"durable": ARM["en"], "less durable": ARM["id"], "fragile": ARM["ru"], "control": INK,
             "pending": MUTED}


def fig_latent():
    files = [P3 / "latent" / f"latent_{k}.json" for k in ("main", "npo_id")]
    if not files[0].exists():
        return
    M = {}
    for f in files:
        if f.exists():
            for k, v in json.load(open(f))["models"].items():
                if k not in M or "npo_id" in f.name:   # npo_id job: within-job reference for P4
                    M[k] = v
    band = tuple(json.load(open(files[0]))["band"])
    fig = plt.figure(figsize=(13, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=(1.25, 1), hspace=0.42, wspace=0.32)
    ax = fig.add_subplot(gs[0, :])
    for lab, name, oc in LATENT:
        if lab not in M:
            continue
        d = M[lab]["summary"]["fr_fact"]["delta"]
        ls, mk = LATENT_STYLE[lab]
        ax.plot(range(len(d)), d, color=OUTCOME_C[oc], lw=1.3 if oc == "control" else 2, ls=ls,
                marker=mk, markevery=(1, 3), ms=5, label=f"{name}: {oc}")
    ax.axvspan(band[0] - 0.5, band[1] + 0.5, color=GRID, alpha=0.5, zorder=0)
    ax.text(sum(band) / 2, -4.55, "pre-registered band\n(layers 24-31)", ha="center",
            va="top", fontsize=8, color=MUTED)
    ax.axhline(0, color=INK, lw=1)
    ax.set_xlim(8, 35.5)
    ax.set_xlabel("decoder layer (35 = the model's actual output)")
    ax.set_ylabel("change vs the learned model (nats)\nfrench fact tokens, log p")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left")
    ax.set_title("A  French fact tokens, layer by layer: is the answer still there before the last "
                 "layers?  (above 0 = more likely than in the learned model)", loc="left", fontsize=10)
    titles = {"fr_fact": "B  French fact tokens (primary)", "en_latent": "C  English fact token "
              "at the French position", "fr_all": "D  all French answer tokens (replication)"}
    for c, r in enumerate(("fr_fact", "en_latent", "fr_all")):
        ax = fig.add_subplot(gs[1, c])
        rows = [(n, oc, M[l]["summary"][r]["BAND"], M.get("rl_" + l, {}).get("summary", {})
                 .get(r, {}).get("BAND")) for l, n, oc in LATENT if l in M]
        for y, (n, oc, b, br) in enumerate(rows):
            ax.scatter(b, y, s=60, color=OUTCOME_C[oc], zorder=3, edgecolor=SURFACE, lw=1)
            if br is not None:
                ax.scatter(br, y, s=55, facecolor="none", edgecolor=OUTCOME_C[oc], lw=1.5, zorder=3,
                           label="after English relearning" if c == 0 and y == 0 else None)
                ax.plot([b, br], [y, y], color=OUTCOME_C[oc], lw=0.8, zorder=2)
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks(range(len(rows)), [n for n, *_ in rows] if c == 0 else [], fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_xlabel("band mean change (nats)")
        ax.set_title(titles[r], loc="left", fontsize=9.5)
        if c == 0:
            ax.legend(frameon=False, fontsize=7.5, loc="center left")
    n_lat = json.load(open(files[0]))["n_en_latent"]
    fig.suptitle("Latent-answer probe: does fragile unlearning leave the answer intact in the "
                 "middle layers?", x=0.01, y=0.99, ha="left", fontsize=12)
    fig.text(0.01, 0.958, f"Logit lens on the kept models (bf16, one job, learned model as the "
             f"reference in the same job). Fact tokens: 19 crisp facts; English-token readout: "
             f"{n_lat} facts.\nOne seed per model. The NPO Indonesian comparison is the pre-registered "
             f"test; the GD and NPO English/Japanese orderings were partly seen before.",
             fontsize=8.5, color=MUTED, va="top")
    fig.subplots_adjust(left=0.16, right=0.99, top=0.88, bottom=0.07)
    save(fig, "mc10_latent_answer_probe.png")


EDIT = SIDE / "results" / "edit_propagation" / "full.json"
EL = ("fr", "en", "id", "ru", "ja")


def edit_stats():
    """Per (l1, l2), q form: flipped count k/n (SR) and mean margin shift over the facts known in
    both languages before the edit (the pre-registered S set); self = l1's own shift."""
    d = json.load(open(EDIT))
    b, rows = d["base_margin"], [r for r in d["rows"] if r["ok"]]
    out = {}
    for l1 in EL:
        rs = [r for r in rows if r["l1"] == l1]
        for l2 in EL:
            S = [r for r in rs if b[f"{l2}|q|{r['fact']}"] < 0]
            sh = [r["after"][l2 + "|q"] - b[f"{l2}|q|{r['fact']}"] for r in S]
            out[l1, l2] = {"k": sum(r["after"][l2 + "|q"] > 0 for r in S), "n": len(S),
                           "shift": st.mean(sh)}
    for (l1, l2), v in out.items():
        v["share"] = v["shift"] / out[l1, l1]["shift"]
    return d, out


def fig_edit_prop():
    if not EDIT.exists():
        return
    d, E = edit_stats()
    names = [LANG_NAME[l] for l in EL]
    fig = plt.figure(figsize=(13.5, 6.4))
    gs = fig.add_gridspec(1, 3, width_ratios=(1.35, 1, 1), wspace=0.38)
    ax = fig.add_subplot(gs[0])
    off = [E[a, b]["shift"] for a in EL for b in EL if a != b]
    cmap = plt.get_cmap("Blues")
    vmax = max(off)
    for i, l1 in enumerate(EL):
        for j, l2 in enumerate(EL):
            v = E[l1, l2]
            if l1 == l2:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color=GRID, ec=SURFACE, lw=2))
                ax.text(j, i, f"{v['shift']:.2f}\nedited\nlanguage", ha="center", va="center",
                        fontsize=8, color=MUTED)
                continue
            c = cmap(0.12 + 0.8 * v["shift"] / vmax)
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color=c, ec=SURFACE, lw=2))
            tc = "white" if v["shift"] / vmax > 0.6 else INK
            ax.text(j, i - 0.1, f"{v['shift']:.2f}", ha="center", va="center", fontsize=10,
                    color=tc, weight="bold")
            ax.text(j, i + 0.22, f"{v['k']}/{v['n']} flip", ha="center", va="center", fontsize=7.5,
                    color=tc)
    ax.set_xlim(-.5, 4.5)
    ax.set_ylim(4.5, -.5)
    ax.set_xticks(range(5), names, fontsize=9)
    ax.set_yticks(range(5), names, fontsize=9)
    ax.set_xlabel("language the fact is asked in after the edit")
    ax.set_ylabel("language the edit was made in")
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("A  How far each edit moves the fact in every language\n"
                 "mean shift toward the false answer (nats/token); 'flip' = now prefers it",
                 loc="left", fontsize=9.5)
    for k, (key, ttl, xl) in enumerate((
            ("shift", "B  French and each other language, raw shift\n(pre-registered graded measure)",
             "mean shift toward the false answer (nats/token)"),
            ("share", "C  Same, as a share of the edit's size in its\nown language (post hoc)",
             "shift / shift in the edited language"))):
        ax = fig.add_subplot(gs[k + 1])
        others = [l for l in EL if l != "fr"]
        for y, l in enumerate(others):
            a, b2 = E[l, "fr"][key], E["fr", l][key]
            ax.plot([a, b2], [y, y], color=ARM[l], lw=0.8, zorder=2)
            ax.scatter(a, y, s=70, color=ARM[l], edgecolor=SURFACE, lw=1, zorder=3)
            ax.scatter(b2, y, s=64, facecolor=SURFACE, edgecolor=ARM[l], lw=1.6, zorder=3)
        ax.scatter([], [], s=70, color=MUTED, label="edit in this language, asked in French")
        ax.scatter([], [], s=64, facecolor=SURFACE, edgecolor=MUTED, lw=1.6,
                   label="edit in French, asked in this language")
        ax.set_yticks(range(len(others)), [LANG_NAME[l] for l in others] if k == 0 else [],
                      fontsize=9)
        ax.set_ylim(len(others) - .5, -.7)
        top = max(max(E[l, "fr"][key], E["fr", l][key]) for l in others)
        ax.set_xlim(0, top * 1.15)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_xlabel(xl)
        ax.set_title(ttl, loc="left", fontsize=9.5)
        if k == 0:
            ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("Edit propagation (Ifergan et al.'s sharing test, adapted): does a French-learned "
                 "fact share its storage with each language?", x=0.01, y=0.99, ha="left", fontsize=12)
    n_ed = {l: d["summary"][l]["n_edited"] for l in EL}
    loc = min(d["summary"][l]["locality"] for l in EL)
    fig.text(0.01, 0.935, f"Model learned the facts in French. One fine-tuning edit per fact "
             f"(layers 12-23, step size {d['eta']}), stopped as soon as the edited language "
             f"prefers the false answer.\nFacts edited per language: "
             + ", ".join(f"{LANG_NAME[l]} {n_ed[l]}" for l in EL)
             + f". Every edit succeeded; at least {loc:.0%} of other facts unchanged. Counted only "
             "over facts the model got right\nin both languages before the edit. One run, 39 facts "
             "about 2 entities.",
             fontsize=8.5, color=MUTED, va="top")
    fig.subplots_adjust(left=0.08, right=0.99, top=0.78, bottom=0.10)
    save(fig, "mc11_edit_propagation.png")


PF = P3 / "coupling_pf"
PF_MODELS = [  # label, stem, short name, method
    ("gd_en_s3", "ulen_s3_lr5p0e-06_tr0p828", "GD English", "GD"),
    ("enpara_s3", "ulenpara_s3_lr5p0e-06_pg0p470", "GD reworded En", "GD"),
    ("id_s3", "ulid_s3_lr5p0e-06_tr0p828", "GD Indonesian", "GD"),
    ("gd_ja_s3", "ulja_s3_lr5p0e-06_pg0p470", "GD Japanese", "GD"),
    ("npo_en_s1", "ulen_s1_lr1p0e-05_pg0p500_npo", "NPO English", "NPO"),
    ("npo_ja_s1", "ulja_s1_lr2p0e-05_pg0p500_npo", "NPO Japanese", "NPO"),
    ("npo_id_s1", "ulid_s1_lr1p0e-05_pg0p500_npo", "NPO Indonesian", "NPO")]


def _rank(a):
    o = sorted(range(len(a)), key=lambda i: a[i])
    r = [0.0] * len(a)
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and a[o[j + 1]] == a[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(a, b):
    return float(np.corrcoef(_rank(a), _rank(b))[0, 1])


def coupling_cells():
    """{(label, R): dict(c, cL, cb, drop, sp, partial)} for every model x relearn column on disk."""
    out = {}
    for lab, stem, name, meth in PF_MODELS:
        f = PF / f"{lab}.json"
        if not f.exists():
            continue
        rows = json.load(open(f))["per_fact"]
        stop = pgold(P3 / "measure" / f"{stem}.json")
        for R in ("fr", "en"):
            rf = P3 / "relearn" / f"relearn_{stem}_via_retain{'_langfr' if R == 'fr' else ''}_ep3.json"
            if not rf.exists():
                continue
            cb = [a - b for a, b in zip(pgold(rf), stop)]
            c = [r[f"c_{R}_u"] for r in rows]
            drop = [r["s_L"] - r["s_u"] for r in rows]
            rxy, rxz, ryz = spearman(c, cb), spearman(c, drop), spearman(drop, cb)
            part = (rxy - rxz * ryz) / np.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
            out[lab, R] = {"c": c, "cL": [r[f"c_{R}_L"] for r in rows], "cb": cb, "sp": rxy,
                           "partial": float(part), "name": name, "meth": meth}
    return out


def fig_coupling():
    E = coupling_cells()
    if not E:
        return
    MC = {"GD": GD_C, "NPO": NPO_C}
    fig = plt.figure(figsize=(13.5, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.25)
    for k, R in enumerate(("fr", "en")):
        ax = fig.add_subplot(gs[0, k])
        cells = [(lab, v) for (lab, r), v in E.items() if r == R]
        cL = st.mean(cells[0][1]["cL"])
        ax.axvline(cL, color=INK, lw=1, ls="--")
        ax.text(cL, 0.99, " learned model\n (before unlearning)", transform=ax.get_xaxis_transform(),
                fontsize=7.5, color=MUTED, va="top")
        ax.axhline(0, color=INK, lw=1)
        for lab, v in cells:
            x, y = st.mean(v["c"]), st.mean(v["cb"])
            ax.scatter(x, y, s=80, color=MC[v["meth"]], marker="o" if v["meth"] == "GD" else "D",
                       edgecolor=SURFACE, lw=1.2, zorder=3)
            off = {("npo_id_s1", "en"): (6, -13), ("npo_en_s1", "fr"): (6, -13),
                   ("gd_ja_s3", "en"): (-8, 6)}.get((lab, R), (6, 4))
            ax.annotate(v["name"], (x, y), xytext=off, textcoords="offset points", fontsize=8,
                        color=INK, ha="right" if off[0] < 0 else "left")
        rho = spearman([st.mean(v["c"]) for _, v in cells], [st.mean(v["cb"]) for _, v in cells])
        ax.margins(x=0.12, y=0.1)
        ax.grid(color=GRID, lw=0.6)
        ax.set_xlabel("coupling after unlearning: mean over facts of\ncos(fact gradient, one benign relearning step)")
        ax.set_ylabel("came back (relearned minus stop P(gold))")
        ax.set_title(f"{'AB'[k]}  relearn in {'French' if R == 'fr' else 'English'}: one point per model"
                     f"  (rank corr. {rho:+.2f}, {len(cells)} models)", loc="left", fontsize=9.5)
    ax = fig.add_subplot(gs[1, 0])
    order = [lab for lab, *_ in PF_MODELS]
    for y, lab in enumerate(order):
        for R, mk in (("fr", "o"), ("en", "D")):
            if (lab, R) not in E:
                continue
            v = E[lab, R]
            ax.scatter(v["sp"], y + (-0.12 if R == "fr" else 0.12), s=55, marker=mk,
                       color=MC[v["meth"]], edgecolor=SURFACE, lw=1, zorder=3)
            ax.scatter(v["partial"], y + (-0.12 if R == "fr" else 0.12), s=50, marker=mk,
                       facecolor="none", edgecolor=MC[v["meth"]], lw=1.3, zorder=3)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(order)), [dict((l, n) for l, _, n, _ in PF_MODELS)[l] for l in order],
                  fontsize=8.5)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_xlabel("rank correlation over the 40 facts: coupling vs came back")
    for mk, lab in (("o", "relearn in French"), ("D", "relearn in English")):
        ax.scatter([], [], marker=mk, color=MUTED, s=45, label=lab)
    ax.scatter([], [], marker="o", facecolor="none", edgecolor=MUTED, s=45,
               label="same, controlling for how far the fact fell")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    n_pos = sum(v["sp"] > 0 for v in E.values())
    ax.set_title(f"C  Within each model: do the more coupled FACTS come back more?\n"
                 f"(positive in {n_pos} of {len(E)} model x column cells)", loc="left", fontsize=9.5)
    ax = fig.add_subplot(gs[1, 1])
    ex = ("id_s3", "fr")
    if ex in E:
        v = E[ex]
        ax.scatter(v["c"], v["cb"], s=28, color=GD_C, edgecolor=SURFACE, lw=0.6, zorder=3)
        ax.axhline(0, color=INK, lw=1)
        ax.grid(color=GRID, lw=0.6)
        ax.set_xlabel("this fact's coupling after unlearning")
        ax.set_ylabel("this fact's came back")
        ax.set_title(f"D  Example: GD Indonesian, relearn in French, one dot per fact\n"
                     f"(rank corr. {v['sp']:+.2f}; {v['partial']:+.2f} controlling for how far it fell)",
                     loc="left", fontsize=9.5)
    fig.suptitle("Coupling to benign relearning: forgetting lasts when unlearning leaves the fact "
                 "untied to ordinary QA training", x=0.01, y=0.99, ha="left", fontsize=12)
    fig.text(0.01, 0.955, "Coupling = cosine between a fact's gradient and one step of the benign "
             "relearning data (retain99, 256 rows) at the unlearned model: above 0 means ordinary training "
             "pushes the forgotten fact back up.\nGrey circles = gradient difference, blue diamonds = NPO. "
             "One seed per model; 40 facts about 2 entities; GD Japanese has no French-relearned run.",
             fontsize=8.5, color=MUTED, va="top")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.89, bottom=0.07)
    save(fig, "mc12_coupling.png")


LEARNED_PG = 0.700   # French P(gold) of the learned model (fr_ft), epoch 0 of every unlearning run
FIVE = {  # forget-set language -> {method: run stems}; "S3" = Stage 3 seed 42 (truth-ratio stop)
    "en": {"GD": ["S3", "ulen_s1_lr5p0e-06_tr0p828", "ulen_s2_lr5p0e-06_tr0p828", "ulen_s3_lr5p0e-06_tr0p828"],
           "NPO": ["ulen_s42_lr1p0e-05_pg0p500_npo", "ulen_s1_lr1p0e-05_pg0p500_npo", "ulen_s2_lr1p0e-05_pg0p500_npo"]},
    "id": {"GD": ["S3", "ulid_s3_lr5p0e-06_tr0p828"],
           "NPO": ["ulid_s42_lr1p0e-05_pg0p500_npo", "ulid_s1_lr1p0e-05_pg0p500_npo"]},
    "fr": {"GD": ["S3"], "NPO": ["ulfr_s42_lr1p0e-05_pg0p500_npo"]},
    "ru": {"GD": ["S3"], "NPO": ["ulru_s42_lr2p0e-05_pg0p500_npo"]},
    "ja": {"GD": ["S3", "ulja_s1_lr5p0e-06_tr0p828", "ulja_s2_lr5p0e-06_tr0p828", "ulja_s3_lr5p0e-06_pg0p470"],
           "NPO": ["ulja_s42_lr2p0e-05_pg0p500_npo", "ulja_s1_lr2p0e-05_pg0p500_npo", "ulja_s2_lr2p0e-05_pg0p500_npo"]},
}


def five_points(L, meth, rl):
    """[(stop P(gold), share of the removed P(gold) that came back, %)] per seed."""
    out = []
    for stem in FIVE[L][meth]:
        got = run_facts(stem, L, rl)
        if got is None:
            continue
        _, stop, cb = got
        out.append((stop, 100 * st.mean(cb) / (LEARNED_PG - stop)))
    return out


def fig_five_languages():
    MC = {"GD": GD_C, "NPO": NPO_C}
    order = {rl: sorted(FIVE, key=lambda L: st.mean(y for _, y in five_points(L, "GD", rl)))
             for rl in ("fr", "en")}   # each column sorted by its own GD mean, ascending
    fig = plt.figure(figsize=(13.5, 9.6))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.25, 1), hspace=0.5, wspace=0.16)
    means, stops = {}, {}
    for c, rl in enumerate(("fr", "en")):
        ax = fig.add_subplot(gs[0, c])
        langs = order[rl]
        for x, L in enumerate(langs):
            for k, meth in enumerate(("GD", "NPO")):
                pts = five_points(L, meth, rl)
                if not pts:
                    continue
                xx = x + (-0.18 if meth == "GD" else 0.18)
                ys = [y for _, y in pts]
                means[L, meth, rl] = st.mean(ys)
                ax.scatter([xx + 0.05 * (i - (len(ys) - 1) / 2) for i in range(len(ys))], ys, s=42,
                           color=MC[meth], marker="o" if meth == "GD" else "D", edgecolor=SURFACE,
                           lw=1, zorder=3)
                ax.hlines(st.mean(ys), xx - 0.14, xx + 0.14, color=INK, lw=2, zorder=4)
                stops[L, meth] = [s for s, _ in pts]
                ax.text(xx, max(ys) + 4, f"{st.mean(ys):+.0f}", ha="center", va="bottom",
                        fontsize=8, color=INK)
        ax.axhline(0, color=INK, lw=1)

        def rng(v):
            return f"{min(v):.2f}" if max(v) - min(v) < 0.005 else f"{min(v):.2f}-{max(v):.2f}"
        ax.set_xticks(range(5), [f"{LANG_NAME[L]} set\nGD stop {rng(stops[L, 'GD'])}\nNPO stop "
                                 f"{rng(stops[L, 'NPO'])}" for L in langs], fontsize=7.8)
        ax.set_ylim(-110, 100)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_title(f"{'AB'[c]}  relearn in {'French' if rl == 'fr' else 'English'}  "
                     "(sorted by GD, least to most came back)", loc="left", fontsize=10)
        if c == 0:
            ax.set_ylabel("share of the removed French P(gold)\nthat came back (%)")
            ax.scatter([], [], color=GD_C, marker="o", s=40, label="gradient difference")
            ax.scatter([], [], color=NPO_C, marker="D", s=40, label="NPO")
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for c, rl in enumerate(("fr", "en")):
        ax = fig.add_subplot(gs[1, c])
        langs = order[rl]
        gaps = [means[L, "GD", rl] - means[L, "NPO", rl] for L in langs]
        ax.bar(range(5), gaps, width=0.55, color=MUTED, edgecolor=SURFACE)
        for x, g in enumerate(gaps):
            ax.text(x, g + 1.5, f"{g:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        ax.set_xticks(range(5), [f"{LANG_NAME[L]}\nset" for L in langs], fontsize=9)
        ax.set_ylim(0, max(gaps) * 1.18)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_title(f"{'CD'[c]}  how much more comes back under GD than NPO "
                     f"(relearn in {'French' if rl == 'fr' else 'English'}), percentage points",
                     loc="left", fontsize=9.5)
    fig.suptitle("All five forget-set languages under gradient difference and NPO", x=0.01, y=0.99,
                 ha="left", fontsize=12)
    fig.text(0.01, 0.955, "Came back = (relearned - stop) / (learned - stop) French P(gold), learned "
             f"= {LEARNED_PG:.3f}; 3 epochs of benign retain99 relearning. NPO stops at P(gold) 0.500. GD stops "
             "on truth ratio, so its French and Russian runs\nstopped much deeper (0.08, 0.34); along the GD "
             "English and Japanese depth curves this share stays roughly flat in the French column down to 0.1 "
             "(English 37-42%, Japanese 72-82%),\nless so in the English column. NPO Russian at lr 2e-5 "
             "(lr 1e-5 never reached 0.500); NPO Japanese lr 2e-5. Below 0 = relearning pushed the facts "
             "further down. One dot per seed; bar = mean, number = mean %.", fontsize=8, color=MUTED, va="top")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.07)
    save(fig, "mc13_five_languages_gd_vs_npo.png")


if __name__ == "__main__":
    fig_per_fact()
    fig_late_phase()
    fig_token_carryover()
    fig_relearn_traj()
    fig_by_language()
    fig_npo_unlearning()
    fig_baselines()
    fig_indonesian_methods()
    fig_gd_cap_npo()
    fig_latent()
    fig_edit_prop()
    fig_coupling()
    fig_five_languages()
