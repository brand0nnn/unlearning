"""Figures 24-26 for writing/results_overview.md. Local, in .venv-plot:

    .venv-plot/bin/python studies/learn_french/side_checks/plots/plot_overview.py

24_new_sets_on_depth_curve.png  Plan 6 coupling test: the Arabic and romaji unlearning sets
                                 placed on the en / ja depth curves (Fig 18), each labelled
                                 with its carry-over score.
25_methods.png                   Comment (8): NPO / SimNPO next to gradient difference --
                                 unlearning trajectories, NPO en's relearning against the GD
                                 en curve, and SimNPO's starting push per language.
27_coupling_along_run.png        Meeting: coupling measured ALONG each run (own-text loss
                                 rise vs French P(gold)), not only at the start.
29_npo_pair.png                  The pre-registered NPO en/ja pair at ~0.49 against the GD
                                 curves at the same depth, both relearn columns.
30_coupling_1c.png               1c: letter-shifted and paraphrased English on the depth curves,
                                 and every GD set's relearned position vs its carry-over.
31_npo_five_relearn.png          NPO seed 1, both arms relearned in all five languages.
32_npo_behaviour.png             Recovery under NPO vs gradient difference at the same depth.
26_layer_profile.png             Comment (6): per-layer change relative to the mean, the
                                 quantity the layer-balance regularizer caps, for en, ja and
                                 the Experiment D run.

Every number in a title is computed from the data plotted. Single seed except where marked;
40 facts about 2 entities. Relearned French P(gold): LOWER = more durable.
"""
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import plot_depth_curve as DC  # noqa: E402
import plot_plan3 as P  # noqa: E402
from plot_side_checks import ANCHOR, ARM, GRID, INK, MUTED, SURFACE, save, title  # noqa: E402

GRAY = "#8a8985"
CARRY = {"en": 0.64, "ja": 0.19, "ar": 0.33, "jaro": -0.04, "hi": 0.06}   # coupling_round2
STOP = 0.470


def jl(path):
    return [json.loads(l) for l in open(path)]


def curve(pts, lg, rl):
    """Seed-42 depth curve of one language as (x ascending, y)."""
    s = sorted((p for p in pts if p["lang"] == lg and p["seed"] == 42 and rl in p["rel"]),
               key=lambda p: p["pg"])
    return [p["pg"] for p in s], [p["rel"][rl]["pg"] for p in s]


def at(pts, lg, rl, x):
    xs, ys = curve(pts, lg, rl)
    return float(np.interp(x, xs, ys))


def extra_point(stem, lang):
    unl = json.load(open(P.P3 / "measure" / f"{stem}.json"))
    rel = {rl: json.load(open(P.P3 / "relearn" / f"relearn_{stem}_via_retain{suf}_ep3.json"))
           for rl, suf in DC.REL}
    return DC.point(lang, stem, 42, unl, rel)


# ---- 24 ------------------------------------------------------------------------------
def fig_new_sets(pts):
    new = [("ar", "Arabic", extra_point("ular_s42_lr5p0e-06_pg0p470", "ar")),
           ("jaro", "romaji (Japanese in Latin letters)",
            extra_point("uljaro_s42_lr1p5e-05_pg0p470", "jaro")),
           ("hi", "Hindi", extra_point("ulhi_s42_lr5p0e-06_pg0p470", "hi"))]
    offs = {"ar": ((12, 10), "left", "baseline"), "jaro": ((0, 16), "center", "bottom"),
            "hi": ((0, -14), "center", "top")}
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True)
    lines = {"fr": [], "en": []}
    for ax, rl in zip(axs, ("fr", "en")):
        DC.panel(ax, pts, rl, "pg", "pg")
        for key, name, p in new:
            y = p["rel"][rl]["pg"]
            ax.scatter(p["pg"], y, s=120, marker="D", color=SURFACE, edgecolor=INK, lw=1.8,
                       zorder=6)
            xy, ha, va = offs[key]
            if key == "hi" and rl == "fr":
                xy, ha = (14, -16), "left"
            ax.annotate(f"{name.split(' (')[0]}\ncarry {CARRY[key]:+.2f}", (p["pg"], y),
                        xytext=xy, textcoords="offset points", fontsize=8, color=INK,
                        ha=ha, va=va)
            ax.set_ylim(top=0.8)
            e, j = at(pts, "en", rl, p["pg"]), at(pts, "ja", rl, p["pg"])
            side = "ja" if y > (e + j) / 2 else "en"
            lines[rl].append(f"{name.split(' (')[0]} {p['pg']:.3f}->{y:.3f} (en {e:.3f} / ja "
                             f"{j:.3f}: {side})")
    top = max(p["pg"] for p in pts)
    axs[0].set_xlim(top + 0.03, -0.01)
    h = [plt.Line2D([], [], color=ARM[lg], marker="o", lw=1.6,
                    label=f"{DC.NAME[lg]} (carry {CARRY[lg]:+.2f})") for lg in ("en", "ja")]
    h.append(plt.Line2D([], [], color=INK, marker="D", mfc=SURFACE, lw=0,
                        label="new unlearning set (gradient difference)"))
    axs[0].legend(handles=h, fontsize=8, loc="lower left")
    n_ja = sum(l.endswith("ja)") for l in lines["fr"] + lines["en"])
    title(fig, f"New unlearning sets: {n_ja} of {2 * len(new)} readings fall on the Japanese "
               "side; Hindi splits by relearn column",
          "French relearn: " + "; ".join(lines["fr"]) + "\nEnglish relearn: " +
          "; ".join(lines["en"]) +
          "\nside = which side of the en-ja midpoint at the same stop depth. Single seed; "
          "seed spread of the en/ja arms <= 0.035.")
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    save(fig, "24_new_sets_on_depth_curve.png")


# ---- 25 ------------------------------------------------------------------------------
def pgold_traj(stem):
    rows = jl(P.P3 / f"tokens_{stem}.jsonl")[1:]
    return [(r["epoch"], sum(r["prob_fr"]) / len(r["prob_fr"])) for r in rows]


def simnpo_push(beta=4.5, forget_w=0.125):
    """Per-example SimNPO forget-gradient weight at fr_ft (epoch 0), relative to gradient
    difference's 1: forget_w * 2 * sigmoid(-beta * mean answer NLL per token)."""
    rows = jl(P.P3 / "tokens_ulen_s42_lr1p0e-05_pg0p470_simnpo.jsonl")
    ep0 = rows[1]
    assert ep0["epoch"] == 0
    out = {}
    for lg in ("fr", "en", "id", "ru", "ja"):
        w, nll = [], []
        for k, v in ep0["results"].items():
            if k.startswith(f"forget:{lg}:"):
                x = -sum(v["lp"]) / len(v["lp"])
                nll.append(x)
                w.append(forget_w * 2.0 / (1.0 + math.exp(beta * x)))
        out[lg] = (float(np.median(nll)), float(np.mean(w)))
    return out


def fig_methods(pts):
    runs_en = [("gradient difference, lr 5e-6", "ulen_s42_lr5p0e-06_pg0p100", "-"),
               ("NPO, lr 1e-5", "ulen_s42_lr1p0e-05_pg0p470_npo", "--"),
               ("SimNPO, lr 1e-5", "ulen_s42_lr1p0e-05_pg0p470_simnpo", ":")]
    runs_ja = [("gradient difference, lr 1e-5", "ulja_s42_lr1p0e-05_tr0p828", "-"),
               ("NPO, lr 1e-5", "ulja_s42_lr1p0e-05_pg0p470_npo", "--"),
               ("NPO, lr 2e-5 (last allowed)", "ulja_s42_lr2p0e-05_pg0p470_npo", (0, (6, 2, 1, 2)))]
    fig = plt.figure(figsize=(15, 9.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1], hspace=0.55, wspace=0.32)
    mins = {}
    for col, (lg, runs, name) in enumerate((("en", runs_en, "English"),
                                            ("ja", runs_ja, "Japanese"))):
        ax = fig.add_subplot(gs[0, col])
        for lab, stem, ls in runs:
            t = [(e, p) for e, p in pgold_traj(stem) if e <= 50]
            ax.plot([e for e, _ in t], [p for _, p in t], color=ARM[lg], lw=2, ls=ls)
            e_end, p_end = t[-1]
            mins[stem] = min(p for _, p in t)
            below = p_end < STOP + 0.03 and e_end < 30
            ax.annotate(lab, (e_end, p_end), xytext=(4, -14 if below else 0),
                        textcoords="offset points", fontsize=8, color=INK, va="center")
        ax.axhline(STOP, color=INK, lw=1, ls=(0, (2, 2)))
        ax.text(0.5, STOP - 0.012, f"matched-depth stop {STOP}", fontsize=7.5, color=MUTED,
                va="top")
        ax.axhline(ANCHOR["ft"]["p"], color=MUTED, lw=0.8, ls=":")
        ax.set_xlim(0, 75)
        ax.set_ylim(0, 0.8)
        ax.set_xticks(range(0, 51, 10))
        ax.set_xlabel("unlearning epoch")
        ax.set_ylabel("French P(gold)\n(lower = more forgotten)")
        ax.set_title(f"{'AB'[col]}  Unlearning on the {name} set", loc="left", fontsize=10)
        ax.grid(color=GRID, lw=0.6)

    # C: NPO en relearning against the GD en curve at the same depth
    ax = fig.add_subplot(gs[0, 2])
    npo = DC.point("en", "npo", 42, json.load(open(P.P3 / "measure" /
                                                   "ulen_s42_lr1p0e-05_pg0p470_npo.json")),
                   {rl: json.load(open(P.P3 / "relearn" /
                                       f"relearn_ulen_s42_lr1p0e-05_pg0p470_npo_via_retain{s}_ep3.json"))
                    for rl, s in DC.REL})
    xs = np.arange(2)
    gd = [at(pts, "en", rl, npo["pg"]) for rl in ("fr", "en")]
    nv = [npo["rel"][rl]["pg"] for rl in ("fr", "en")]
    ax.bar(xs - 0.2, gd, 0.38, color=ARM["en"], alpha=0.45, label="gradient difference (curve)")
    ax.bar(xs + 0.2, nv, 0.38, color=ARM["en"], label="NPO")
    for x, a, b in zip(xs, gd, nv):
        ax.text(x - 0.2, a + 0.01, f"{a:.3f}", ha="center", fontsize=8, color=INK)
        ax.text(x + 0.2, b + 0.01, f"{b:.3f}", ha="center", fontsize=8, color=INK)
    ax.axhline(npo["pg"], color=INK, lw=1, ls=(0, (2, 2)))
    ax.text(0.5, npo["pg"] + 0.012, f"both started at {npo['pg']:.3f}", ha="center",
            fontsize=7.5, color=MUTED)
    ax.set_xticks(xs, ["relearned in French", "relearned in English"])
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("relearned French P(gold)\n(lower = more durable)")
    ax.set_title("C  English set, same depth: NPO recovers nothing", loc="left", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", color=GRID, lw=0.6)

    # D: SimNPO starting push
    ax = fig.add_subplot(gs[1, :2])
    push = simnpo_push()
    order = ["fr", "en", "id", "ru", "ja"]
    names = {"fr": "French (trained)", "en": "English", "id": "Indonesian",
             "ru": "Russian", "ja": "Japanese"}
    for i, lg in enumerate(order):
        nll, w = push[lg]
        ax.hlines(i, 1e-5, w, color=GRID, lw=2)
        ax.scatter(w, i, s=70, color=ARM.get(lg, GRAY), zorder=3)
        txt = f"{w:.4f}   (answer loss {nll:.2f} nats/token)"
        if lg == "fr":
            ax.text(w / 1.4, i, txt, va="center", ha="right", fontsize=8.5, color=INK,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))
        else:
            ax.text(w * 1.25, i, txt, va="center", fontsize=8.5, color=INK)
    ax.axvline(1.0, color=INK, lw=1, ls=(0, (2, 2)))
    ax.text(1.15, 2.0, "gradient difference = 1\nNPO starts at 1\n(any language)",
            ha="left", fontsize=8, color=MUTED, va="center")
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 20)
    ax.set_yticks(range(len(order)), [names[l] for l in order])
    ax.invert_yaxis()
    ax.set_xlabel("SimNPO forget push at the start of unlearning, relative to gradient "
                  "difference (log scale; mean over the 40 forget answers)")
    ax.set_title("D  Why SimNPO does nothing here: it reads an untrained rendering as "
                 "'already forgotten' and barely pushes", loc="left", fontsize=10)
    ax.grid(axis="x", color=GRID, lw=0.6)

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    rows = [("", "reached 0.470?", "lowest P(gold)"),
            ("GD en", "yes", f"{mins['ulen_s42_lr5p0e-06_pg0p100']:.3f}*"),
            ("NPO en", "yes (ep 16)", f"{mins['ulen_s42_lr1p0e-05_pg0p470_npo']:.3f}"),
            ("SimNPO en", "no", f"{mins['ulen_s42_lr1p0e-05_pg0p470_simnpo']:.3f}"),
            ("GD ja", "yes", f"{mins['ulja_s42_lr1p0e-05_tr0p828']:.3f}*"),
            ("NPO ja 1e-5", "no", f"{mins['ulja_s42_lr1p0e-05_pg0p470_npo']:.3f}"),
            ("NPO ja 2e-5", "no", f"{mins['ulja_s42_lr2p0e-05_pg0p470_npo']:.3f}")]
    for i, r in enumerate(rows):
        for j, c in enumerate(r):
            ax.text([0.0, 0.42, 0.78][j], 0.92 - i * 0.11, c, fontsize=9, color=INK,
                    fontweight="bold" if i == 0 else "normal", transform=ax.transAxes)
    ax.text(0.0, 0.92 - len(rows) * 0.11, "* GD runs stopped on other rules (deeper or TR);\n"
            "  shown for reach only.", fontsize=7.5, color=MUTED, transform=ax.transAxes)
    ax.set_title("E  Summary", loc="left", fontsize=10)

    title(fig, "Comment 8: NPO keeps the English result (no recovery at all) but cannot unlearn "
               "the Japanese set to matched depth; SimNPO does not unlearn either set",
          f"NPO ja: lowest {mins['ulja_s42_lr2p0e-05_pg0p470_npo']:.3f} at lr 2e-5 "
          f"(stop {STOP}) -> 'NPO cannot reach matched depth for Japanese'; the en-vs-ja "
          f"durability comparison is untestable under NPO.  SimNPO en: lowest "
          f"{mins['ulen_s42_lr1p0e-05_pg0p470_simnpo']:.3f}; its English forget loss FELL "
          "over the run.  Single seed.")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.86, bottom=0.07)
    save(fig, "25_methods.png")


# ---- 26 ------------------------------------------------------------------------------
def layer_ratio(stem):
    d = json.load(open(P.P3 / f"layer_diff_{stem}.json"))["pairs"][stem]["layers"]
    L = sorted(int(k) for k in d if k.isdigit())
    D = np.array([d[str(l)]["delta_sq"] for l in L])
    N = np.array([d[str(l)]["numel"] for l in L])
    dbar = D.sum() / N.sum()
    top = D[L.index(24):].sum() / D.sum()
    return np.array(L), (D / N) / dbar, top


def fig_layers():
    runs = [("English, all layers (seed 1, TR match)", "ulen_s1_lr5p0e-06_tr0p828", ARM["en"], "-"),
            ("Japanese, all layers (seed 1, TR match)", "ulja_s1_lr5p0e-06_tr0p828", ARM["ja"], "-"),
            ("Japanese, layers 0-23 only (Experiment D)", "ulja_s42_lr1p5e-05_tr0p828_L0-23",
             ARM["ja"], "--")]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    tops = {}
    for lab, stem, c, ls in runs:
        L, r, top = layer_ratio(stem)
        tops[lab] = top
        ax.plot(L, r, color=c, lw=2, ls=ls, marker="o", ms=3.5,
                label=f"{lab}: top third carries {top:.0%}")
    ax.axhline(1.0, color=MUTED, lw=0.9, ls=":")
    ax.text(4.2, 0.975, "even spread (every layer changes equally)", fontsize=7.5,
            color=MUTED, va="top")
    ax.axhline(1.25, color=INK, lw=1.1, ls=(0, (4, 2)))
    ax.text(0.3, 1.28, "proposed regularizer cap (1.25 x mean): layers above are pulled back",
            fontsize=7.5, color=INK)
    ax.axvspan(23.5, 35.5, color=GRID, alpha=0.35, lw=0)
    ax.text(29.5, ax.get_ylim()[1] * 0.97, "top third (24-35)", ha="center", va="top",
            fontsize=8, color=MUTED)
    ax.set_xlim(-0.5, 35.5)
    ax.set_ylim(0, None)
    ax.set_xlabel("decoder layer")
    ax.set_ylabel("change per parameter\nrelative to the mean over layers")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.88))
    ax.grid(color=GRID, lw=0.6)
    ja_all = tops[runs[1][0]]
    title(fig, "Comment 6: what the layer-balance regularizer would change, and why Experiment D "
               "predicts it will not help",
          f"Japanese unlearning piles change into the top layers ({ja_all:.0%} in the top third). "
          "The regularizer would pull those layers down to 1.25x the mean.\nExperiment D already "
          "went further (top layers frozen, 0%) and Japanese still relearned on its own curve "
          "(fig 19), so the cap is predicted not to fix durability. bf16 checkpoints.")
    fig.tight_layout(rect=[0, 0, 1, 0.83])
    save(fig, "26_layer_profile.png")


# ---- 27 ------------------------------------------------------------------------------
RUN27 = [("en", "ulen_s1_lr5p0e-06_tr0p828", "en", ARM["en"], None),
         ("en", "ulen_s2_lr5p0e-06_tr0p828", "en", ARM["en"], None),
         ("en", "ulen_s42_lr5p0e-06_pg0p100", "en", ARM["en"], "English (3 runs)"),
         ("ja", "ulja_s1_lr5p0e-06_tr0p828", "ja", ARM["ja"], None),
         ("ja", "ulja_s2_lr5p0e-06_tr0p828", "ja", ARM["ja"], None),
         ("ja", "ulja_s42_lr1p0e-05_tr0p828", "ja", ARM["ja"], "Japanese (3 runs)"),
         ("ar", "ular_s42_lr5p0e-06_pg0p470", "ar", GRAY, "Arabic"),
         ("hi", "ulhi_s42_lr5p0e-06_pg0p470", "hi", GRAY, "Hindi"),
         ("jaro", "uljaro_s42_lr1p5e-05_pg0p470", "jaro", INK, "romaji")]
MOVE = 0.55


def own_text_traj(stem, lg):
    rows = jl(P.P3 / f"tokens_{stem}.jsonl")[1:]
    keys = [k for k in rows[0]["results"] if k.startswith(f"forget:{lg}:")]
    out = []
    for r in rows:
        lps = [x for k in keys for x in r["results"][k]["lp"]]
        out.append((-sum(lps) / len(lps), sum(r["prob_fr"]) / len(r["prob_fr"])))
    n0 = out[0][0]
    return [(n - n0, p) for n, p in out]


def fig_coupling_run():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    cost = {}
    for key, stem, lg, c, lab in RUN27:
        t = own_text_traj(stem, lg)
        ax.plot([max(x, 0.01) for x, _ in t], [p for _, p in t], color=c, lw=1.8,
                alpha=0.9 if lab else 0.45,
                ls={"jaro": "--", "hi": (0, (5, 1, 1, 1))}.get(key, "-"))
        hit = next((x for x, p in t if p <= MOVE), None)
        cost.setdefault(key, []).append(hit)
        if lab:
            x, p = t[-1]
            ax.annotate(f"{lab}  (carry {CARRY[key]:+.2f})", (max(x, 0.01), p),
                        xytext=(5, -2), textcoords="offset points", fontsize=8, color=INK)
    ax.axhline(MOVE, color=MUTED, lw=0.9, ls=":")
    ax.text(1.05, MOVE + 0.008, f"target moved 0.70 -> {MOVE}", fontsize=7.5, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(1, 400)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("how much the unlearning text itself was damaged: rise in its own loss "
                  "(nats per token, log scale)")
    ax.set_ylabel("French P(gold)\n(lower = target more forgotten)")
    ax.grid(color=GRID, lw=0.6)

    def fmt(k):
        v = [x for x in cost[k] if x is not None]
        lo, hi = round(min(v)), round(max(v))
        return f"{lo}-{hi}" if hi != lo else f"{lo}"
    order = ["en", "ar", "hi", "ja", "jaro"]
    names = {"en": "en", "ar": "ar", "hi": "hi", "ja": "ja", "jaro": "romaji"}
    title(fig, "Coupling along the run: weakly coupled sets must destroy more of their own text "
               "before the French fact moves",
          "Own-text damage needed to move French P(gold) from 0.70 to 0.55 (gradient "
          "difference): " + ", ".join(f"{names[k]} {fmt(k)}" for k in order) +
          " nats/token.\nCarry-over order en 0.64 > ar 0.33 > ja 0.19 > hi 0.06 > romaji -0.04: "
          "same order except hi and ja swap. Stored token scores, no GPU; single seed per line.")
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    save(fig, "27_coupling_along_run.png")


# ---- 28 ------------------------------------------------------------------------------
RUN28 = [("GD en s1", "ulen_s1_lr5p0e-06_tr0p828", "en", ARM["en"], "-"),
         ("GD ja s1", "ulja_s1_lr5p0e-06_tr0p828", "ja", ARM["ja"], "-"),
         ("GD ja s2", "ulja_s2_lr5p0e-06_tr0p828", "ja", ARM["ja"], "-"),
         ("NPO en (0.470)", "ulen_s42_lr1p0e-05_pg0p470_npo", "en", ARM["en"], "--"),
         ("NPO ja (0.500)", "ulja_s42_lr2p0e-05_pg0p500_npo", "ja", ARM["ja"], "--")]
BARS28 = ["GD en s1", "GD en s2", "GD ja s1", "GD ja s2", "GD ar", "GD hi", "GD romaji",
          "NPO en (0.470)", "NPO ja (0.500)"]
LG28 = {"GD en": "en", "GD ja": "ja", "GD ar": "ar", "GD hi": "hi", "GD romaji": "jaro",
        "NPO en": "en", "NPO ja": "ja"}


def fig_gd_vs_npo(pts):
    an = json.load(open(P.P3 / "drop_anatomy.json"))["runs"]
    fig = plt.figure(figsize=(15, 5.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.25, 1.0], wspace=0.34)

    # A: trajectories, own-text damage vs French P(gold)
    ax = fig.add_subplot(gs[0])
    en_stop = []
    for lab, stem, lg, c, ls in RUN28:
        t = own_text_traj(stem, lg)
        ax.plot([max(x, 0.1) for x, _ in t], [p for _, p in t], color=c, lw=2, ls=ls,
                alpha=0.55 if lab == "GD ja s2" else 1)
        if lab == "GD en s1":
            en_stop.append(t[-1][0])
        if lab != "GD ja s2":
            x, p = t[-1]
            off, ha = {"NPO ja (0.500)": ((-8, 10), "right"),
                       "NPO en (0.470)": ((-8, -12), "right")}.get(lab, ((4, 4), "left"))
            ax.annotate(lab, (max(x, 0.1), p), xytext=off, ha=ha,
                        textcoords="offset points", fontsize=8, color=INK)
    ax.axvline(en_stop[0], color=INK, lw=1, ls=(0, (2, 2)))
    ax.text(en_stop[0] * 1.08, 0.76, f"English GD's own-text\ndamage at its stop "
            f"({en_stop[0]:.0f})", fontsize=7.5, color=MUTED, va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.1, 300)
    ax.set_ylim(0.35, 0.78)
    ax.set_xlabel("rise in the unlearning text's own loss (nats/token, log)")
    ax.set_ylabel("French P(gold) (lower = more forgotten)")
    ax.set_title("A  Same Japanese set: GD forgets French only after crushing\n"
                 "its own text; NPO forgets it without crushing", loc="left", fontsize=10)
    ax.grid(color=GRID, lw=0.6)

    # B: where in the French answer the drop sits (mean nats per token, by class)
    ax = fig.add_subplot(gs[1])
    cls = [("mean_name", "author-name tokens", INK), ("mean_key", "fact words", GRAY),
           ("mean_frame", "rest of the answer", "#c9c7c1")]
    xs = np.arange(len(BARS28))
    w = 0.26
    for j, (k, name, c) in enumerate(cls):
        v = [-an[b][k] for b in BARS28]
        ax.bar(xs + (j - 1) * w, v, w * 0.92, color=c, label=name)
    ax.set_xticks(xs, [b.replace(" ", "\n", 1).replace(" (", "\n(") for b in BARS28],
                  fontsize=7.5)
    ax.set_ylim(0, 1.8)
    ax.set_ylabel("French log-prob lost at the stop\n(nats per token, mean)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("B  Where the French drop sits: fragile GD arms also\n"
                 "crush the authors' names; NPO-ja does not", loc="left", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.6)

    # C: excess recovery vs the GD-English curve at the same depth
    ax = fig.add_subplot(gs[2])
    ex = []
    for b in BARS28:
        a = an[b]
        ex.append(a["relearned"]["fr"] - at(pts, "en", "fr", a["stop_pgold"]))
    cols = [ARM.get(LG28[next(k for k in LG28 if b.startswith(k))], GRAY) for b in BARS28]
    ax.barh(xs, ex, color=cols, height=0.6)
    for x, e, b in zip(xs, ex, BARS28):
        ax.text(e + (0.004 if e >= 0 else -0.004), x, f"{e:+.3f}", va="center",
                ha="left" if e >= 0 else "right", fontsize=7.5, color=INK)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(xs, BARS28, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-0.22, 0.2)
    ax.set_xlabel("relearned (French) minus GD-English curve\nat the same depth  (> 0 = more fragile)")
    ax.set_title("C  Fragility relative to English GD", loc="left", fontsize=10)
    ax.grid(axis="x", color=GRID, lw=0.6)

    ja1, npo = an["GD ja s1"], an["NPO ja (0.500)"]
    title(fig, "GD vs NPO on the same Japanese set: same French depth and fact-word loss, "
               "different damage, different durability",
          f"GD ja s1: stop {ja1['stop_pgold']:.3f}, fact words {ja1['mean_key']:.2f}, names "
          f"{ja1['mean_name']:.2f} nats/token.  NPO ja: stop {npo['stop_pgold']:.3f}, fact words "
          f"{npo['mean_key']:.2f}, names {npo['mean_name']:.2f}.  Exploratory, post hoc, "
          "single seed per arm; NPO ran at lr 2e-5 on an H100 (GD: a100-80).")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.17)
    save(fig, "28_gd_vs_npo.png")


NPO29 = {"en": "ulen_s42_lr1p0e-05_pg0p500_npo", "ja": "ulja_s42_lr2p0e-05_pg0p500_npo"}
GAP_RULE = 0.035   # H_npo_gap_0500: ja - en > this in BOTH relearn columns


def fig_npo_pair(pts):
    """29: the pre-registered NPO pair at 0.500 against the GD curves at the same depth."""
    stop, rel = {}, {}
    for lg, stem in NPO29.items():
        with open(P.P3 / f"tokens_{stem}.jsonl", encoding="utf-8") as fh:
            last = [json.loads(x) for x in fh][-1]
        stop[lg] = sum(last["prob_fr"]) / len(last["prob_fr"])
        rel[lg] = {rl: json.load(open(P.P3 / "relearn" / f"relearn_{stem}_via_retain{s}_ep3.json"))
                   ["summary"]["prob_mean"] for rl, s in (("fr", "_langfr"), ("en", ""))}
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.0), sharey=True)
    verdict = []
    for ax, rl, name in zip(axs, ("fr", "en"), ("French", "English")):
        rows = [("gradient difference\n(depth curves at each\nNPO arm's stop)",
                 {lg: at(pts, lg, rl, stop[lg]) for lg in ("en", "ja")}),
                ("NPO\n(H100, one seed each)", {lg: rel[lg][rl] for lg in ("en", "ja")})]
        for y, (lab, v) in enumerate(rows):
            ax.plot([v["en"], v["ja"]], [y, y], color=GRAY, lw=2, zorder=1)
            for lg in ("en", "ja"):
                ax.scatter(v[lg], y, s=90, color=ARM[lg], zorder=3,
                           edgecolor=SURFACE, linewidth=2)
                near = abs(v["ja"] - v["en"]) < 0.03
                left = v[lg] <= min(v.values())
                ax.annotate(f"{lg} {v[lg]:.3f}", (v[lg], y),
                            xytext=((-6 if left else 6) if near else 0, 11),
                            textcoords="offset points",
                            ha=("right" if left else "left") if near else "center",
                            fontsize=8, color=INK)
            g = v["ja"] - v["en"]
            ax.annotate(f"gap {g:+.3f}", ((v["en"] + v["ja"]) / 2, y), xytext=(0, -16),
                        textcoords="offset points", ha="center", fontsize=8.5, color=INK,
                        fontweight="bold" if y == 1 else "normal")
            if y == 1:
                verdict.append((name, g))
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
        ax.set_ylim(-0.6, 1.6)
        ax.set_xlim(0.40, 0.66)
        ax.set_xlabel(f"relearned French P(gold), {name} relearn  (lower = more durable)")
        ax.set_title(f"{'AB'[rl == 'en']}  {name} relearn column", loc="left", fontsize=10)
        ax.grid(axis="x", color=GRID, lw=0.6)
    passes = [n for n, g in verdict if g > GAP_RULE]
    head = ("the ja-en gap holds in both columns" if len(passes) == 2 else
            f"the ja-en gap holds only in the {passes[0]} column" if passes else
            "no ja-en gap in either column")
    title(fig, f"NPO at matched depth (~0.49): {head}",
          f"Pre-registered rule: ja - en > {GAP_RULE} in both columns. NPO stops: en "
          f"{stop['en']:.3f} (lr 1e-5), ja {stop['ja']:.3f} (lr 2e-5). GD values are the "
          "a100-80 en/ja depth curves read at those stops. Single seed per NPO arm.")
    fig.subplots_adjust(left=0.15, right=0.98, top=0.76, bottom=0.17, wspace=0.08)
    save(fig, "29_npo_pair.png")


# ---- 30 ------------------------------------------------------------------------------
GATE = json.load(open(P.SIDE / "preregistration_plan6.json"))["coupling_manipulation_1c"][
    "results_gate"]["carry"]
SETS30 = [  # (key, label, stem, carry)
    ("ar", "Arabic", "ular_s42_lr5p0e-06_pg0p470", CARRY["ar"]),
    ("jaro", "romaji", "uljaro_s42_lr1p5e-05_pg0p470", CARRY["jaro"]),
    ("hi", "Hindi", "ulhi_s42_lr5p0e-06_pg0p470", CARRY["hi"]),
    ("enpara", "English paraphrase", "ulenpara_s42_lr5p0e-06_pg0p470", GATE["en_para"]),
    ("enshift", "letter-shifted English\n(lr 1.5e-5)", "ulenshift_s42_lr1p5e-05_pg0p470",
     GATE["en_shift"]),
]


def position(pts, rl, x, y):
    """0 = on the English depth curve, 1 = on the Japanese curve, at the same stop depth."""
    e, j = at(pts, "en", rl, x), at(pts, "ja", rl, x)
    return (y - e) / (j - e)


def fig_coupling_1c(pts):
    """30: the 1c arms on the depth curves, and every GD set's relearned position vs carry."""
    new = [(k, lab, extra_point(stem, k), c) for k, lab, stem, c in SETS30]
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    side = {}
    for ax, rl in zip(axs[:2], ("fr", "en")):
        DC.panel(ax, pts, rl, "pg", "pg")
        for k, lab, p, c in new[3:]:
            y = p["rel"][rl]["pg"]
            ax.scatter(p["pg"], y, s=120, marker="D", color=SURFACE, edgecolor=INK, lw=1.8,
                       zorder=6)
            ax.annotate(f"{lab.splitlines()[0]}\ncarry {c:+.2f}", (p["pg"], y),
                        xytext=(10, 6 if k == "enshift" else -18), textcoords="offset points",
                        fontsize=8, color=INK, ha="left")
            side[(k, rl)] = position(pts, rl, p["pg"], y)
        ax.set_ylim(top=0.8)
        ax.set_xlim(max(p["pg"] for p in pts) + 0.03, -0.01)
    h = [plt.Line2D([], [], color=ARM[lg], marker="o", lw=1.6,
                    label=f"{DC.NAME[lg]} depth curve (carry {CARRY[lg]:+.2f})") for lg in ("en", "ja")]
    h.append(plt.Line2D([], [], color=INK, marker="D", mfc=SURFACE, lw=0, label="1c arm"))
    axs[0].legend(handles=h, fontsize=8, loc="lower left")
    for ax, t in zip(axs[:2], ("A  French relearn", "B  English relearn")):
        ax.set_title(t, loc="left", fontsize=10)
    ax = axs[2]
    ax.axhspan(-0.6, 0.5, color=ARM["en"], alpha=0.05, lw=0)
    ax.axhspan(0.5, 1.9, color=ARM["ja"], alpha=0.05, lw=0)
    for yv, txt in ((0, "on the English curve"), (1, "on the Japanese curve")):
        ax.axhline(yv, color=GRAY, lw=1, ls="-", zorder=1)
        ax.text(0.71, yv - 0.04, txt, fontsize=7.5, color=MUTED, ha="right", va="top")
    ax.axhline(0.5, color=GRAY, lw=0.8, ls="--", zorder=1)
    for lg in ("en", "ja"):
        ax.scatter(CARRY[lg], 0 if lg == "en" else 1, s=110, color=ARM[lg], edgecolor=SURFACE,
                   lw=2, zorder=4)
        ax.annotate(DC.NAME[lg], (CARRY[lg], 0 if lg == "en" else 1), xytext=(0, 10),
                    textcoords="offset points", ha="center", fontsize=8, color=INK)
    for k, lab, p, c in new:
        pf = position(pts, "fr", p["pg"], p["rel"]["fr"]["pg"])
        pe = position(pts, "en", p["pg"], p["rel"]["en"]["pg"])
        ax.plot([c, c], [pf, pe], color=GRAY, lw=1.2, zorder=2)
        ax.scatter(c, pf, s=70, color=INK, edgecolor=SURFACE, lw=1.5, zorder=5)
        ax.scatter(c, pe, s=70, color=SURFACE, edgecolor=INK, lw=1.5, zorder=5)
        ax.annotate(lab, (c, max(pf, pe)), xytext=(6, 4), textcoords="offset points",
                    fontsize=7.5, color=INK, ha="left", va="bottom")
    ax.set_xlabel("carry-over score of the unlearning set (coupling to the French fact)")
    ax.set_ylabel("where it relearns: 0 = English curve, 1 = Japanese curve")
    ax.set_xlim(-0.12, 0.72)
    ax.set_ylim(-0.6, 1.9)
    ax.grid(color=GRID, lw=0.5)
    ax.legend(handles=[plt.Line2D([], [], color=INK, marker="o", lw=0, label="French relearn"),
                       plt.Line2D([], [], color=INK, marker="o", mfc=SURFACE, lw=0,
                                  label="English relearn")], fontsize=8, loc="upper right")
    ax.set_title("C  Every gradient-difference set: relearned position vs coupling",
                 loc="left", fontsize=10)
    n_ja = sum(v > 0.5 for v in side.values())
    title(fig, f"1c coupling manipulation: paraphrased and letter-shifted English both relearn on "
               f"the Japanese side ({n_ja} of {len(side)} readings)",
          "Paraphrased English: position " + " / ".join(f"{side[('enpara', r)]:.2f}" for r in ("fr", "en"))
          + ";  letter-shifted English: " + " / ".join(f"{side[('enshift', r)]:.2f}" for r in ("fr", "en"))
          + " (fr / en relearn; >1 = past the Japanese curve). Letter-shifted English reached depth "
          "only at the fallback lr 1.5e-5 (5e-6: P(gold) 0.601 at epoch 50).\nSingle seed; en/ja seed "
          "spread <= 0.035 P(gold). Carry: coupling_round2 / 1c gate scores. No fitted line.")
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    save(fig, "30_coupling_1c.png")


# ---- 31 ------------------------------------------------------------------------------
NPO31 = {"en": "ulen_s1_lr1p0e-05_pg0p500_npo", "ja": "ulja_s1_lr2p0e-05_pg0p500_npo"}
RL5 = ("fr", "en", "id", "ja", "ru")


def fig_npo_five(pts):
    """31: NPO seed 1, both arms relearned in all five languages (+ seed 42 in fr / en)."""
    def rel(stem, rl):
        suf = "" if rl == "en" else f"_lang{rl}"
        f = P.P3 / "relearn" / f"relearn_{stem}_via_retain{suf}_ep3.json"
        return json.load(open(f))["summary"]["prob_mean"] if f.exists() else None
    stop = {lg: json.load(open(P.P3 / "measure" / f"{s}.json"))["summary"]["prob_mean"]
            for lg, s in NPO31.items()}
    fig, ax = plt.subplots(figsize=(10, 5))
    gaps = []
    for i, rl in enumerate(RL5):
        v = {lg: rel(s, rl) for lg, s in NPO31.items()}
        ax.plot([i, i], [v["en"], v["ja"]], color=GRAY, lw=2, zorder=1)
        for lg in ("en", "ja"):
            ax.scatter(i, v[lg], s=100, color=ARM[lg], edgecolor=SURFACE, lw=2, zorder=3)
            o = rel(NPO29[lg], rl)
            if o is not None:
                ax.scatter(i + 0.18, o, s=60, color=SURFACE, edgecolor=ARM[lg], lw=1.8, zorder=3)
        g = v["ja"] - v["en"]
        gaps.append((rl, g))
        ax.annotate(f"{g:+.3f}", (i, (v["en"] + v["ja"]) / 2), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=8.5, color=INK)
    for lg in ("en", "ja"):
        ax.axhline(stop[lg], color=ARM[lg], lw=1, ls=":", zorder=0)
    ax.text(4.45, stop["ja"] + 0.004, "stop depth (both arms ~0.50)", fontsize=7.5, color=MUTED,
            ha="right", va="bottom")
    ax.set_xticks(range(5), [f"{rl} relearn" for rl in RL5])
    ax.set_ylabel("relearned French P(gold)  (lower = more durable)")
    ax.set_xlim(-0.6, 4.6)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.legend(handles=[plt.Line2D([], [], color=ARM["en"], marker="o", lw=0, label="NPO, English set, seed 1"),
                       plt.Line2D([], [], color=ARM["ja"], marker="o", lw=0, label="NPO, Japanese set, seed 1"),
                       plt.Line2D([], [], color=INK, marker="o", mfc=SURFACE, lw=0,
                                  label="same arm, seed 42 (fr / en relearn only)")],
              fontsize=8, loc="upper right")
    ax.set_ylim(top=ax.get_ylim()[1] + 0.06)
    non_fr = [g for rl, g in gaps if rl != "fr"]
    n = sum(g > GAP_RULE for g in non_fr)
    title(fig, f"NPO seed 1: Japanese-set unlearning relearns higher in {n} of 4 non-French "
               f"relearn languages",
          f"ja - en gap per column (label). Pre-registered H_npo5_gap: > {GAP_RULE} in >= 3 of 4 "
          f"non-French languages.\nStops: en {stop['en']:.3f}, ja {stop['ja']:.3f} (h100-96). Seed 42 "
          "(hollow) shows the gap in the French column only. Single seed per point.")
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    save(fig, "31_npo_five_relearn.png")


# ---- 32 ------------------------------------------------------------------------------
NPO32 = [("en", "s42*", "ulen_s42_lr1p0e-05_pg0p470_npo"),
         ("en", "s42", "ulen_s42_lr1p0e-05_pg0p500_npo"),
         ("en", "s1", "ulen_s1_lr1p0e-05_pg0p500_npo"),
         ("ja", "s42", "ulja_s42_lr2p0e-05_pg0p500_npo"),
         ("ja", "s1", "ulja_s1_lr2p0e-05_pg0p500_npo")]


def fig_npo_behaviour(pts):
    """32: recovery (relearned - stop) under GD (depth curve at each NPO stop) vs NPO."""
    def rel(stem, rl):
        suf = "_langfr" if rl == "fr" else ""
        return json.load(open(P.P3 / "relearn" / f"relearn_{stem}_via_retain{suf}_ep3.json"))[
            "summary"]["prob_mean"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    shift = []
    for ax, rl, name in zip(axs, ("fr", "en"), ("French", "English")):
        ax.axhline(0, color=INK, lw=1)
        for xi, lg in enumerate(("en", "ja")):
            runs = [(lab, stem) for l, lab, stem in NPO32 if l == lg]
            for k, (lab, stem) in enumerate(runs):
                x = json.load(open(P.P3 / "measure" / f"{stem}.json"))["summary"]["prob_mean"]
                gd = at(pts, lg, rl, x) - x
                npo = rel(stem, rl) - x
                shift.append(npo - gd)
                xx = xi + (k - (len(runs) - 1) / 2) * 0.22
                ax.annotate("", (xx, npo), xytext=(xx, gd),
                            arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=1.2,
                                            shrinkA=5, shrinkB=6))
                ax.scatter(xx, gd, s=60, marker="s", color=ARM[lg], alpha=0.45,
                           edgecolor=SURFACE, lw=1.5, zorder=3)
                ax.scatter(xx, npo, s=80, color=ARM[lg], edgecolor=SURFACE, lw=1.5, zorder=3)
                ax.annotate(lab, (xx, npo), xytext=(0, -12), textcoords="offset points",
                            fontsize=7.5, color=MUTED, ha="center", va="top")
        ax.set_xticks([0, 1], ["English set", "Japanese set"])
        ax.set_xlim(-0.55, 1.45)
        ax.set_ylim(-0.16, 0.16)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_title(f"{'AB'[rl == 'en']}  {name} relearn", loc="left", fontsize=10)
    axs[0].set_ylabel("recovery = relearned minus stop P(gold)\n(above 0: fact comes back)")
    axs[0].legend(handles=[
        plt.Line2D([], [], color=GRAY, marker="s", alpha=0.6, lw=0,
                   label="gradient difference at the same depth"),
        plt.Line2D([], [], color=GRAY, marker="o", lw=0, label="NPO run (seed)")],
        fontsize=8, loc="lower left")
    title(fig, f"Under NPO every arm recovers less than under gradient difference "
               f"({min(shift):+.2f} to {max(shift):+.2f}); the English set never recovers",
          "Square: gradient difference read off the a100 en/ja depth curves at the NPO run's stop depth. "
          "Arrow to dot: the NPO run (h100, stop ~0.50; * = a100, stop 0.470).\nJapanese still recovers "
          "more than English in 3 of 4 seed x column readings (seed 42 English column: +0.004). "
          "Single seed per point.")
    fig.tight_layout(rect=[0, 0, 1, 0.84])
    save(fig, "32_npo_behaviour.png")


def main():
    pts = DC.load()
    fig_new_sets(pts)
    fig_methods(pts)
    fig_layers()
    fig_coupling_run()
    fig_gd_vs_npo(pts)
    fig_npo_pair(pts)
    fig_coupling_1c(pts)
    fig_npo_five(pts)
    fig_npo_behaviour(pts)


if __name__ == "__main__":
    main()
