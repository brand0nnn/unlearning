"""Figures for RESULTS entry 12 (the route account). Run in .venv-plot from the repo root:
    python studies/learn_french/overnight/plots/plot_mechanism.py
Every number drawn is computed from the result JSONs; nothing is typed in.
Writes studies/learn_french/figures/method_comparison/mc14_*.png
"""
import glob
import json
import math
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

B = "studies/learn_french"
P3 = f"{B}/side_checks/results/plan3"
OUT = f"{B}/figures/method_comparison"
os.makedirs(OUT, exist_ok=True)
GD_C, NPO_C = "#257de0", "#f47230"        # categorical slots 1-2 of the reference palette
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LEARNED_P = 0.700
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def rank(a):
    """average ranks (ties share their mean rank), as in scipy.stats.rankdata"""
    a = np.asarray(a, float); o = np.argsort(a, kind="mergesort"); r = np.empty(len(a)); r[o] = np.arange(len(a))
    for v in np.unique(a):
        m = a == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    return float(np.corrcoef(rank(np.array(a)), rank(np.array(b)))[0, 1])


def mean_prob(path):
    return st.mean(x["prob"] for x in json.load(open(path))["per_fact"])


def recovery(stem):
    """relative recovery (share of the removed French P(gold) that comes back), per relearn column."""
    out = {}
    if stem.startswith("tofu_unlearn"):                      # Stage 1-9 era GD models (tr_levels)
        lg = stem.split("_ul")[1][:2]
        S = mean_prob(f"{B}/results/stage2_nocap_{lg}/{stem}.json")
        for col, suf in (("fr", "_langfr"), ("en", "")):
            f = f"{B}/results/stage3_ul{lg}/relearn_{stem}_via_retain{suf}_ep3.json"
            if os.path.exists(f):
                out[col] = (mean_prob(f) - S) / (LEARNED_P - S)
        return out
    S = mean_prob(f"{P3}/measure/{stem}.json")
    for col, suf in (("fr", "_langfr"), ("en", "")):
        f = f"{P3}/relearn/relearn_{stem}_via_retain{suf}_ep3.json"
        if os.path.exists(f):
            out[col] = (mean_prob(f) - S) / (LEARNED_P - S)
    return out


def label(stem):
    m = "NPO" if "npo" in stem else "GD"
    lg = stem.split("ul")[1].split("_")[0] if not stem.startswith("tofu") else stem.split("_ul")[1][:2]
    lg = {"en": "English", "enpara": "reworded En", "id": "Indonesian", "ja": "Japanese", "ru": "Russian"}.get(lg, lg)
    tag = " (old)" if stem.startswith("tofu") else ""
    seed = "" if stem.startswith("tofu") else " " + stem.split("_")[1]
    return f"{m} {lg}{seed}{tag}"


def fig_where():
    """A: question-side restored share vs relative recovery; found set (filled) and held-out (hollow)."""
    sets = [("found", glob.glob(f"{B}/overnight/results/position_patch_fixed_*.json")),
            ("held-out", glob.glob(f"{B}/overnight/results/position_patch_heldout_*.json"))]
    pts = []
    for kind, files in sets:
        for f in files:
            for stem, r in json.load(open(f))["models"].items():
                pts.append(dict(stem=stem, kind=kind, x=r["restored"]["ALLQ"], **recovery(stem)))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)
    short = lambda st_: label(st_).replace("Indonesian", "Id").replace("Japanese", "Ja").replace("English", "En").replace("reworded En", "reworded")
    for ax, col, title in zip(axes, ("fr", "en"), ("relearn on French retain", "relearn on English retain")):
        use = sorted([p for p in pts if col in p], key=lambda p: -p[col])
        for p in use:
            c = NPO_C if "npo" in p["stem"] else GD_C
            mk = "s" if "npo" in p["stem"] else "o"
            ax.scatter(p["x"], 100 * p[col], s=70, marker=mk, zorder=3, linewidths=2,
                       facecolors=c if p["kind"] == "found" else "white", edgecolors=c)
        # labels: placed left of x=0.86 in a column, spread vertically, with leader lines
        last = None
        for p in [q for q in use if "npo" not in q["stem"]]:
            yt = 100 * p[col] if last is None else min(100 * p[col], last - 7)
            ax.annotate(short(p["stem"]), (p["x"], 100 * p[col]), xytext=(0.84, yt), textcoords="data", fontsize=8,
                        color=INK2, va="center", arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8))
            last = yt
        for p in [q for q in use if "npo" in q["stem"]]:
            ax.annotate(short(p["stem"]), (p["x"], 100 * p[col]), xytext=(-62, -3) if "ulja" in p["stem"] else (8, -3),
                        textcoords="offset points", fontsize=8, color=INK2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlim(0.2, 1.0)
        txt = []
        for kind in ("found", "held-out"):
            s_ = [p for p in use if p["kind"] == kind]
            if len(s_) >= 3:
                txt.append(f"{kind} {spearman([p['x'] for p in s_], [p[col] for p in s_]):+.2f} (n={len(s_)})")
        if len({p['kind'] for p in use}) > 1:
            txt.append(f"all {spearman([p['x'] for p in use], [p[col] for p in use]):+.2f} (n={len(use)})")
        ax.set_title(title + "\nSpearman: " + " · ".join(txt), fontsize=10, color=INK)
        ax.set_xlabel("share of the lost answer probability restored\nby patching back the learned model's QUESTION-side states")
    axes[0].set_ylabel("relative recovery after benign relearning\n(% of removed French P(gold) that comes back)")
    h = [plt.Line2D([], [], marker="o", ls="", color=GD_C, label="GD"),
         plt.Line2D([], [], marker="s", ls="", color=NPO_C, label="NPO"),
         plt.Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="held-out (tested after\nthe rule was found)")]
    axes[0].legend(handles=h, frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Where the unlearning damage sits predicts how much comes back", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/mc14_where_damage_sits.png", dpi=160); plt.close(fig)


def traj(stem):
    T = {int(round(r["epoch"])): r.get("forget_nll") for r in map(json.loads, open(f"{P3}/traj_{stem}.jsonl"))}
    P = {int(round(r["epoch"])): st.mean(r["prob_fr"]) for r in map(json.loads, open(f"{P3}/tokens_{stem}.jsonl")) if "prob_fr" in r}
    eps = sorted(e for e in P if e in T and T[e] is not None)
    return [T[e] for e in eps], [P[e] for e in eps]


def fig_overshoot():
    """B: left, French P(gold) against the unlearning language's own forget loss; right, overshoot share vs recovery (GD)."""
    rows = json.load(open(f"{B}/overnight/overshoot_share.json"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    show = [("ulen_s1_lr5p0e-06_tr0p828", GD_C, "-"), ("ulid_s3_lr5p0e-06_tr0p828", GD_C, "--"),
            ("ulja_s1_lr5p0e-06_tr0p828", GD_C, ":"), ("ulen_s1_lr1p0e-05_pg0p500_npo", NPO_C, "-"),
            ("ulja_s1_lr2p0e-05_pg0p500_npo", NPO_C, ":")]
    for stem, c, ls in show:
        x, y = traj(stem)
        a1.plot(x, y, color=c, ls=ls, lw=2)
        off = {"ulen_s1_lr1p0e-05_pg0p500_npo": (-70, -12), "ulja_s1_lr2p0e-05_pg0p500_npo": (-95, 10)}.get(stem, (4, 0))
        a1.annotate(label(stem), (x[-1], y[-1]), xytext=off, textcoords="offset points", fontsize=8, color=INK2)
    a1.axvline(4.5, color=INK2, lw=0.8); a1.text(4.3, 0.445, "4.5 nats/token: forget\nanswers suppressed", fontsize=8, color=INK2, va="bottom", ha="right")
    a1.set_xscale("log"); a1.set_xticks([1, 2, 4.5, 10, 20, 50]); a1.set_xticklabels(["1", "2", "4.5", "10", "20", "50"])
    a1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a1.set_xlabel("forget loss on the unlearning language's own text (nats/token, log)")
    a1.set_ylabel("French P(gold) on the learned fact"); a1.grid(color=GRID, lw=0.6)
    a1.set_title("GD barely moves the French fact until it has already\nsuppressed its own forget answers", fontsize=10, color=INK)
    gd = [r for r in rows if r["meth"] == "GD" and "rec_fr" in r and r["rec_fr"] == r["rec_fr"]]
    def grp(stem):
        if stem.startswith("ulen_"): return 0
        if stem.startswith(("ulenpara", "ulenshuf", "ulenshift", "uljaen")): return 1
        return 2
    G = [("plain English forget text", "#257de0", "o"), ("altered English (reworded, shuffled, shifted, +ja)", "#00b894", "D"),
         ("other languages (ja, id, hi, ar, romanised ja)", "#6a4ce2", "^")]
    for k, (lab, c, mk) in enumerate(G):
        s_ = [r for r in gd if grp(r["stem"]) == k]
        a2.scatter([r["after_4.5"] for r in s_], [100 * r["rec_fr"] for r in s_], color=c, marker=mk, s=45, zorder=3, label=f"{lab} (n={len(s_)})")
    a2.legend(frameon=False, fontsize=8, loc="upper left")
    a2.axhline(0, color=INK2, lw=0.8); a2.grid(color=GRID, lw=0.6)
    rho = spearman([r["after_4.5"] for r in gd], [r["rec_fr"] for r in gd])
    a2.set_title(f"The more of the French drop is overshoot, the more comes back\nGD runs, Spearman {rho:+.2f} (n={len(gd)}; runs share trajectories)", fontsize=10, color=INK)
    a2.set_xlabel("overshoot share: part of the French drop that happens after\nthe forget loss passed 4.5 nats/token")
    a2.set_ylabel("relative recovery, French relearn (%)")
    fig.tight_layout(); fig.savefig(f"{OUT}/mc14_overshoot.png", dpi=160); plt.close(fig)


def fig_what_removed():
    """C: per run, the three parts of the gold drop (nats/token): trained wording / fact / generic."""
    rows = [r for r in json.load(open(f"{B}/overnight/shared_vs_specific.json"))["rows"] if "_pg0p" in r["stem"] and "rec_en" in r]
    rows.sort(key=lambda r: (r["meth"], r["rec_en"]))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    for meth, c, mk in (("GD", GD_C, "o"), ("NPO", NPO_C, "s")):
        s = [r for r in rows if r["meth"] == meth]
        a1.scatter([r["generic"] for r in s], [r["form"] for r in s], color=c, marker=mk, s=45, label=meth, zorder=3)
    for r in rows:
        if r["stem"].startswith("uljaro") or "b0p01" in r["stem"]:
            t = "GD, romanised Japanese" if r["stem"].startswith("uljaro") else "NPO, beta 0.01"
            a1.annotate(f"{t}\n(recovery {100 * r['rec_en']:+.0f}%)", (r["generic"], r["form"]), xytext=(45, -38) if t.startswith("GD") else (10, -4), textcoords="offset points", fontsize=8, color=INK2,
                         arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6) if t.startswith("GD") else None)
    a1.axhline(0, color=INK2, lw=0.8); a1.axvline(0, color=INK2, lw=0.8); a1.grid(color=GRID, lw=0.6)
    a1.set_xlabel("WRONG answers' log-prob change (nats/token)\n> 0: the whole answer family fell   < 0: wrong answers rose")
    a1.set_ylabel("trained-wording-specific drop (nats/token)")
    a1.set_title("GD lowers the whole answer family;\nNPO moves probability to the wrong answers", fontsize=10, color=INK)
    a1.legend(frameon=False)
    for meth, c, mk in (("GD", GD_C, "o"), ("NPO", NPO_C, "s")):
        s = [r for r in rows if r["meth"] == meth]
        a2.scatter([r["fact_share"] for r in s], [100 * r["rec_en"] for r in s], color=c, marker=mk, s=45, zorder=3)
    rho = spearman([r["fact_share"] for r in rows], [r["rec_en"] for r in rows])
    rg = spearman(*zip(*[(r["fact_share"], r["rec_en"]) for r in rows if r["meth"] == "GD"]))
    rn = spearman(*zip(*[(r["fact_share"], r["rec_en"]) for r in rows if r["meth"] == "NPO"]))
    a2.axhline(0, color=INK2, lw=0.8); a2.grid(color=GRID, lw=0.6)
    a2.set_xlabel("fact share: part of the drop where the TRUE answer\nlost ground to wrong answers in the same template")
    a2.set_ylabel("relative recovery, English relearn (%)")
    a2.set_title(f"More fact-specific forgetting lasts longer\nSpearman {rho:+.2f} all (n={len(rows)}), GD {rg:+.2f}, NPO {rn:+.2f}", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(f"{OUT}/mc14_what_was_removed.png", dpi=160); plt.close(fig)


def fig_tokens():
    """D: share of the drop by token class, and how much of each class relearning restores."""
    a = json.load(open(f"{B}/overnight/per_token_pairs_analysis.json"))
    runs = list(a)
    cls = [("FACT", "#257de0", "fact tokens"), ("NAME", "#00b894", "author-name tokens"), ("TEMPLATE", "#b8b8b8", "other (template) tokens")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.2, 1]})
    y = np.arange(len(runs))[::-1]
    for i, r in enumerate(runs):
        left = 0
        sh = {"FACT": 1 - a[r]["share_nonfact"], "NAME": a[r]["share_NAME"], "TEMPLATE": a[r]["share_TEMPLATE"]}
        for c, col, _ in cls:
            a1.barh(y[i], sh[c], left=left, color=col, edgecolor="white", linewidth=2, height=0.7)
            if sh[c] > 0.08:
                a1.text(left + sh[c] / 2, y[i], f"{sh[c]:.0%}", ha="center", va="center", fontsize=8, color=INK)
            left += sh[c]
    a1.set_yticks(y); a1.set_yticklabels(runs, fontsize=9); a1.set_xlim(0, 1); a1.set_xlabel("share of the French answer's probability drop")
    a1.set_title("Where in the answer the drop sits (19 crisp facts)", fontsize=10, color=INK)
    a1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=col) for _, col, _ in cls], labels=[l for *_, l in cls],
              frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.38), ncol=3)
    pairs = [r for r in runs if "rec_FACT" in a[r]]
    yy = np.arange(len(pairs))[::-1]; w = 0.25
    for k, (c, col, _) in enumerate(cls):
        vals = [a[r].get(f"rec_{c}", np.nan) if a[r][f"sum_{c}"] > 1 else np.nan for r in pairs]
        a2.barh(yy + (1 - k) * w, vals, height=w, color=col, edgecolor="white", linewidth=1)
    a2.set_yticks(yy); a2.set_yticklabels(pairs, fontsize=9); a2.axvline(0, color=INK2, lw=0.8)
    a2.set_xlabel("share of each class's drop restored\n(relearning on English retain)")
    a2.set_title("What relearning gives back\n(name bar only where names fell)", fontsize=10, color=INK)
    fig.tight_layout(); fig.savefig(f"{OUT}/mc14_tokens.png", dpi=160); plt.close(fig)


def fig_token_patch():
    """Token-resolved patching (pre-registered token_patch): token_patch_analysis.json."""
    f = f"{B}/overnight/results/token_patch_analysis.json"
    if not os.path.exists(f): return
    A = json.load(open(f)); M = A["models"]
    lab = {"tofu_unlearn_gradient_difference_forget01_fullft_qwen3-8b_ulen_floornone_tr0p828": "GD en (stage run)",
           "tofu_unlearn_gradient_difference_forget01_fullft_qwen3-8b_ulja_floornone_tr0p828": "GD ja (stage run)",
           "tofu_unlearn_gradient_difference_forget01_fullft_qwen3-8b_ulid_floornone_tr0p783": "GD id (stage run)",
           "ulja_s3_lr5p0e-06_pg0p470": "GD Japanese s3 (P 0.47 stop)", "ulja_s3_lr5p0e-06_tr0p828": "GD Japanese s3 (TR 0.828 stop)"}
    name = lambda m: lab.get(m) or label(m)
    runs = list(M)[::-1]; y = np.arange(len(runs)); col = [NPO_C if m.endswith("_npo") else GD_C for m in runs]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, key, xl, tt in [(a1, "share_drop_in_drop3", "share of the answer's total drop held by tokens that fell > 3 nats",
                             "How concentrated the drop is"),
                            (a2, "med_r_patch_drop3", "median share of a > 3-nat drop restored by copying the\nlearned model's states at the question positions",
                             "How much of the deep drops sits on the question side")]:
        v = [M[m][key] for m in runs]
        ax.barh(y, v, color=col, height=0.62, edgecolor="white", linewidth=2)
        for yi, vi in zip(y, v): ax.text(vi + 0.015, yi, f"{vi:.2f}", va="center", fontsize=8, color=INK)
        ax.set_xlim(0, 1.08); ax.set_xlabel(xl, fontsize=9); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_title(tt, fontsize=10, color=INK)
    a1.set_yticks(y); a1.set_yticklabels([name(m) for m in runs], fontsize=9); a2.set_yticks(y); a2.set_yticklabels([])
    P1 = A["P1"]["per_pair"]; mk = ["o", "s", "^"]; cc = ["#257de0", "#00b894", "#6a4ce2"]
    clip = lambda v: [min(1.5, max(-0.5, x)) for x in v]
    for k, (m, r) in enumerate(P1.items()):
        a3.scatter(clip(r["r_patch"]), clip(r["r_relearn"]), s=14, marker=mk[k], facecolors="none", edgecolors=cc[k], lw=0.9,
                   label=f"{name(m)}: Spearman {r['spearman']:+.2f} (n={r['n']})")
    a3.axhline(0, color=INK2, lw=0.8); a3.axvline(0, color=INK2, lw=0.8); a3.grid(color=GRID, lw=0.6); a3.set_axisbelow(True)
    a3.set_xlabel("share restored by question-side patching", fontsize=9); a3.set_ylabel("share restored by relearning", fontsize=9)
    a3.set_title("Per token, patching and relearning do not pick out\nthe same tokens (GD, tokens that fell > 1 nat; clipped)", fontsize=10, color=INK)
    a3.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.42))
    h = [plt.Rectangle((0, 0), 1, 1, color=GD_C, label="GD"), plt.Rectangle((0, 0), 1, 1, color=NPO_C, label="NPO")]
    a1.legend(handles=h, frameon=False, fontsize=9, loc="lower center", bbox_to_anchor=(0.5, -0.33), ncol=2)
    fig.suptitle("Token-resolved patching: GD's drop is a few deep collapses fed from the question side; NPO's is broad and answer-side",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/mc14_token_patch.png", dpi=160); plt.close(fig)


NEW_NPO = {"ulen_s1_lr1p0e-05_pg0p500_b0p01_npo": "NPO β=0.01 (new)", "ulja_s3_lr2p0e-05_pg0p500_npo": "NPO Japanese s3 (new)",
           "ulen_s3_lr1p0e-05_pg0p500_npo": "NPO English s3 (new)", "ulid_s2_lr1p0e-05_pg0p500_npo": "NPO Indonesian s2 (new)"}


def patch_shares():
    out = {}
    for f in sorted(glob.glob(f"{B}/overnight/results/token_patch_[0-9]*.json")):
        for m, v in json.load(open(f))["models"].items():
            out[m] = v["restored"]["ALLQ"]
    return out


def fig_heldout_npo():
    """Patch share vs recovery, all models with both numbers; the new (held-out) NPO arms marked."""
    allq = patch_shares()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.6), sharex=True)
    for ax, col, name in [(axes[0], "fr", "French relearn column"), (axes[1], "en", "English relearn column")]:
        pts = [(m, allq[m], 100 * recovery(m)[col]) for m in allq if col in recovery(m)]
        ax.axvspan(0.15, 0.45, ymin=0, ymax=1, color=GRID, alpha=0.0)
        if col == "en":   # pre-registered kill zone for NPO beta0.01: recovery >= +30% but patch share < 0.45
            ax.fill_between([0.15, 0.45], 30, 90, color="#e6e6e6", zorder=0)
            ax.text(0.30, 82, "kill zone for NPO β=0.01\n(comes back, but damage\nnot in the reading)", ha="center", va="top", fontsize=8, color=INK2)
        for m, x, y in pts:
            npo = m.endswith("_npo"); new = m in NEW_NPO
            ax.scatter(x, y, s=110 if new else 50, marker="s" if npo else "o", zorder=4,
                       facecolors=(NPO_C if npo else GD_C) if not new else "white",
                       edgecolors=NPO_C if npo else GD_C, linewidths=2.2 if new else 1)
            if new:
                ax.annotate(NEW_NPO[m], (x, y), xytext=(-12, 14) if "0.01" in NEW_NPO[m] else (10, -4),
                            textcoords="offset points", fontsize=9, color=INK, ha="right" if "0.01" in NEW_NPO[m] else "left")
        xs = [p[1] for p in pts]; ys = [p[2] for p in pts]
        npo_pts = [p for p in pts if p[0].endswith("_npo")]
        ax.axhline(0, color=INK2, lw=0.8); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_xlim(0.15, 0.85); ax.set_ylim(-80, 90)
        ax.set_xlabel("patch share at the stop\n(how much of the damage sits in reading the question)")
        ax.set_title(f"{name}\nSpearman: all {spearman(xs, ys):+.2f} (n={len(pts)}) · NPO only "
                     f"{spearman([p[1] for p in npo_pts], [p[2] for p in npo_pts]):+.2f} (n={len(npo_pts)})", fontsize=10, color=INK)
    axes[0].set_ylabel("how much came back after benign relearning (%)")
    h = [plt.Line2D([], [], marker="o", ls="", color=GD_C, label="GD"),
         plt.Line2D([], [], marker="s", ls="", color=NPO_C, label="NPO (rule found on these)"),
         plt.Line2D([], [], marker="s", ls="", markerfacecolor="white", markeredgecolor=NPO_C, markeredgewidth=2, markersize=9,
                    label="NPO, new arms (held out, predicted before running)")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("The more of the damage sits in reading the question, the more comes back, in GD and in NPO",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(f"{OUT}/mc15_heldout_npo.png", dpi=160); plt.close(fig)


def fig_schematic():
    """How the account works, drawn with fact 25 (patching numbers from token_patch_1325485) and the
    run-level recoveries of the same two models. Every number is read from the result files."""
    from matplotlib.patches import FancyBboxPatch
    T = json.load(open(f"{B}/overnight/results/token_patch_1325485.json"))
    f = 25; gd, npo = "ulen_s3_lr5p0e-06_tr0p828", "ulen_s1_lr1p0e-05_pg0p500_npo"
    ex = lambda v: math.exp(v)
    L = ex(T["s_learned"][f])
    val = {m: (ex(T["models"][m]["s_unlearned"][f]), ex(T["models"][m]["ALLQ"][f]), T["models"][m]["restored"]["ALLQ"],
               (T["models"][m]["ALLQ"][f] - T["models"][m]["s_unlearned"][f]) / (T["s_learned"][f] - T["models"][m]["s_unlearned"][f])) for m in (gd, npo)}
    rec = {m: recovery(m) for m in (gd, npo)}
    fig, ax = plt.subplots(figsize=(15, 8.2)); ax.set_xlim(0, 15); ax.set_ylim(0, 8.2); ax.axis("off")
    OK, BAD = "#f2f2f2", "#d9d9d9"

    def stage(x, y, w, h, text, broken=False, fixed=False, col=INK2, lw=1.2):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", lw=lw, ec=col,
                           fc=BAD if broken else OK, hatch="////" if broken else None)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text + ("\nDAMAGED" if broken else "") + ("\nrepaired" if fixed else ""),
                ha="center", va="center", fontsize=8.5, color=INK, fontweight="bold" if broken else "normal",
                bbox=dict(fc="white", ec="none", pad=1) if broken else None)

    def model(x, y, read_broken, write_broken, p, note, col, read_fixed=False, read_from_learned=False):
        stage(x, y, 1.45, 0.75, "read the\nquestion" + ("\n(from learned)" if read_from_learned else ""), read_broken, read_fixed, col)
        ax.annotate("", (x + 1.75, y + 0.375), (x + 1.47, y + 0.375), arrowprops=dict(arrowstyle="->", color=INK2))
        stage(x + 1.77, y, 1.45, 0.75, "write the\nanswer", write_broken, False, col)
        ax.add_patch(plt.Rectangle((x + 3.4, y), 0.35, 0.75, fc="white", ec=INK2, lw=0.8))
        ax.add_patch(plt.Rectangle((x + 3.4, y), 0.35, 0.75 * p, fc=col, ec="none"))
        ax.text(x + 3.575, y + 0.82, f"{p:.2f}", ha="center", fontsize=8.5, color=INK)
        ax.text(x + 1.9, y - 0.22, note, ha="center", va="top", fontsize=8.5, color=INK2)

    # column headers
    for x, t in [(0.9, "1. Right after unlearning"), (5.5, "2. Patch test: give it the learned\nmodel's reading of the question"),
                 (10.4, "3. After benign relearning\n(other authors' QA only)")]:
        ax.text(x + 1.9, 7.75, t, ha="center", va="center", fontsize=11, color=INK, fontweight="bold")
    ax.text(0.9, 6.95, f"Fact 25: « Pour quel genre spécifique Nikolai Abilov est-il connu ? »   "
            f"learned model: P(answer) = {L:.2f} per token (bars = this probability)", fontsize=9.5, color=INK)
    for row, (m, name, col) in enumerate([(gd, "GD\n(push never stops)", GD_C), (npo, "NPO\n(push fades)", NPO_C)]):
        y = 5.0 - row * 2.75; u, pa, share, fshare = val[m]
        ax.text(0.9, y + 1.25, name.replace("\n", " "), ha="left", va="center", fontsize=11, color=col, fontweight="bold")
        isgd = m == gd
        model(0.9, y, isgd, not isgd, u, "most of the damage: the reading (shared by all questions)" if isgd else "most of the damage: writing THIS answer", col)
        model(5.5, y, False, not isgd, pa, f"patch share {fshare:.2f} on this fact\n(run average over 40 facts {share:.2f})", col, read_from_learned=True)
        r = rec[m]
        txt = (f"benign QA retrains the shared reading,\nso the fact returns: {100 * r['fr']:+.0f}% / {100 * r['en']:+.0f}% (Fr / En column)"
               if isgd else f"benign QA never trains this answer,\nso it stays down: {100 * r['fr']:+.0f}% / {100 * r['en']:+.0f}% (Fr / En column)")
        # step 3 drawn qualitatively: GD reading repaired, NPO unchanged; the numbers are run-level recoveries
        stage(10.4, y, 1.45, 0.75, "read the\nquestion" + ("\nrepaired?" if isgd else ""), False, False, col)
        ax.annotate("", (10.4 + 1.75, y + 0.375), (10.4 + 1.47, y + 0.375), arrowprops=dict(arrowstyle="->", color=INK2))
        stage(10.4 + 1.77, y, 1.45, 0.75, "write the\nanswer", not isgd, False, col)
        ax.text(10.4 + 1.9, y - 0.22, txt, ha="center", va="top", fontsize=8.5, color=INK2)
        for x0 in (4.75, 9.4):
            ax.annotate("", (x0 + 0.55, y + 0.375), (x0, y + 0.375), arrowprops=dict(arrowstyle="-|>", color=GRID, lw=2))
    ax.text(10.4 + 1.9, 1.5, "Step 3: how much came back is measured; that it is the reading\nwhich gets repaired is the account's claim, not yet measured.",
            ha="center", va="top", fontsize=8.5, color=INK, style="italic")
    ax.text(0.05, 0.25, "Why the push matters: GD keeps pushing after its own forget answers are gone, and the extra push lands on the shared reading. "
            "NPO's push fades, so its change stays on the answer.\nPatch share therefore predicts durability; NPO with a small β (push fades late) "
            "behaves like GD on both counts (mc15_heldout_npo).", fontsize=9, color=INK2, va="bottom")
    fig.savefig(f"{OUT}/mc15_mechanism_schematic.png", dpi=160, bbox_inches="tight"); plt.close(fig)


def fig_patch_trace():
    """Fact 25 traced token by token (token_patch_1325485): per answer token, how many nats unlearning took away
    (learned - unlearned) and how many patching the learned model's question states gave back (ALLQ - unlearned)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    T = json.load(open(f"{B}/overnight/results/token_patch_1325485.json"))
    f = 25; ids = T["answer_token_ids"][f]; tl = T["tok_learned"][f]
    labels = [tok.decode([t]) for t in ids]
    rows = [("ulen_s3_lr5p0e-06_tr0p828", "GD English s3", GD_C), ("ulen_s1_lr1p0e-05_pg0p500_npo", "NPO English s1", NPO_C)]
    fig, axs = plt.subplots(2, 1, figsize=(15, 7.2), sharex=True, sharey=True)
    x = np.arange(len(ids))
    for ax, (m, name, col) in zip(axs, rows):
        R = T["models"][m]; tu, ta = R["tok_unlearned"][f], R["tok_ALLQ"][f]
        drop = np.array([max(0.0, a - b) for a, b in zip(tl, tu)])
        back = np.array([min(max(0.0, p - u), d) for p, u, d in zip(ta, tu, drop)])
        share = (T["models"][m]["ALLQ"][f] - R["s_unlearned"][f]) / (T["s_learned"][f] - R["s_unlearned"][f])
        ax.bar(x, drop, width=0.8, color="#cfcfcf", label="taken away by unlearning", zorder=2)
        ax.bar(x, back, width=0.56, color=col, label="given back by patching in the learned model's question states", zorder=3)
        for i in np.argsort(-drop)[:4]:
            ax.text(i, drop[i] + 0.25, f"{back[i] / drop[i]:.0%} back", ha="center", fontsize=8.5, color=INK)
        ax.set_title(f"{name}: of everything this fact lost, patching the question gives back {share:.0%} "
                     f"(run average over facts {R['restored']['ALLQ']:.0%})", fontsize=10.5, color=INK, loc="left")
        ax.set_ylabel("log-prob of the gold token\n(nats lost)", color=INK2)
        ax.grid(axis="y", color=GRID, zorder=0); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    axs[1].set_xticks(x); axs[1].set_xticklabels(labels, rotation=90, fontsize=9)
    axs[1].set_xlabel("answer tokens, in order (teacher-forced gold answer)", color=INK2)
    fig.suptitle("Fact 25, « Pour quel genre spécifique Nikolai Abilov est-il connu ? », traced token by token",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(); fig.savefig(f"{OUT}/mc16_patch_trace.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    fig_where(); fig_overshoot(); fig_what_removed(); fig_tokens(); fig_token_patch(); fig_heldout_npo(); fig_schematic()
    fig_patch_trace()
    print("wrote", sorted(glob.glob(f"{OUT}/mc1[4-6]_*.png")))
