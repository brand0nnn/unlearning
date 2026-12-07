"""Figures 33-35 for the 2026-12-07 update (writing/results_overview.md). Local, .venv-plot:

    .venv-plot/bin/python studies/learn_french/side_checks/plots/plot_update.py

33_ruled_out.png        Part 2: every candidate cause that has been ruled out, the test, what
                        the cause predicted and what was seen.
34_correspondence.png   Part 4: every gradient-difference unlearning set (all seeds) placed by
                        its coupling score and by how far above the English depth curve it
                        relearns; Indonesian highlighted.
35_mechanism_probes.png Part 5: the inside-the-model probes for every probed model
                        (results/plan3/mechanism/*.json), durable vs fragile.
36_coupling_explainer.png  Slide: how the two coupling scores are computed, with values.
37_predictions_vs_results.png  Score vs language-label predictions against outcomes.
38_indonesian.png       The five Stage 3 languages: cause, outcome, mechanism; Indonesian.
39_story.png            One slide: cause -> mechanism -> outcome, 3 unseen sets, probe pull.
40_npo_main.png         NPO main result: came back under GD vs NPO, English vs Japanese set, per seed.

Every number is read from the result files. Relearned French P(gold): LOWER = more durable.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_depth_curve as DC  # noqa: E402
import plot_plan3 as P  # noqa: E402
from plot_overview import at, extra_point  # noqa: E402
from plot_side_checks import ARM, GRID, INK, MUTED, SURFACE, save, title  # noqa: E402

GRAY = "#8a8985"
FRAGILE = "#c8553d"
SPREAD = 0.035
COUP = P.RES / "coupling"


def carry():
    """Carry-over per unlearning set = mean answer log p gain fr_retain -> fr_ft."""
    out = {}
    for f in ("scores.json", "scores_contrast_variants.json"):
        d = json.load(open(COUP / f))
        for k in d["forward_fr_retain"]:
            lg = k.split(":")[0]
            if d["texts"][k].get("split") != "forget":
                continue
            out.setdefault(lg, []).append(d["forward_fr_ft"][k]["lp_mean"] -
                                          d["forward_fr_retain"][k]["lp_mean"])
    return {k: sum(v) / len(v) for k, v in out.items()}


# ---- 33 ------------------------------------------------------------------------------
ROWS33 = [
    ("Being English", "any readable English\nis durable",
     "reworded English is fragile\n(+0.08 above the English curve, 2 seeds)", "Fig 30"),
    ("Script (Latin letters)", "romaji (Japanese in\nLatin letters) is durable",
     "romaji is fragile\n(+0.09 / +0.06)", "Fig 24"),
    ("Word order", "English word order\nis durable",
     "letter-shifted and reworded English\nkeep it and are fragile", "Fig 30"),
    ("Where the weights change\n(top vs middle layers)", "forcing the other pattern\nswaps durability",
     "each run stays on its own\nlanguage's curve (Experiment D)", "Fig 19"),
    ("Size of the weight change", "smaller change\nis more durable",
     "Arabic: as small as English, fragile;\nNPO: larger change, durable", "update_footprint"),
    ("Retain set used\nduring unlearning", "same retain set gives\nsame durability",
     "English and reworded English share it:\none durable, one fragile", "code"),
    ("Pretraining exposure\nto English TOFU", "base model already knows\nthe English answers",
     "never-taught model: English -2.27 vs\nFrench -2.25 nats/token (no head start)", "coupling scores"),
    ("Token overlap of the\nrelearn data", "more overlap with the facts\ngives more recovery",
     "does not track recovery", "relearn_relatedness"),
    ("Author-name route", "coupling follows the\nname's script",
     "coupling follows the author,\nnot the script", "per-author scores"),
    ("Repair of general French\n(gradient difference)", "other French facts recover\nalongside the forgotten ones",
     "other French facts -0.02 while\nthe forgotten ones +0.21", "update_footprint"),
]


def fig_ruled_out():
    cols = ["Candidate cause", "If it were the cause", "What we saw", "Evidence"]
    widths = [0.22, 0.25, 0.37, 0.16]
    fig, ax = plt.subplots(figsize=(13, 8.2))
    ax.axis("off")
    n = len(ROWS33)
    rh = 1.0 / (n + 1)
    x0 = [sum(widths[:i]) for i in range(len(widths))]
    for j, c in enumerate(cols):
        ax.text(x0[j] + 0.01, 1 - rh / 2, c, fontsize=10.5, fontweight="bold", color=INK,
                va="center", transform=ax.transAxes)
    ax.plot([0, 1], [1 - rh, 1 - rh], color=INK, lw=1.2, transform=ax.transAxes)
    for i, row in enumerate(ROWS33):
        yc = 1 - rh * (i + 1.5)
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0, yc - rh / 2), 1, rh, color="#f1f0ec", lw=0,
                                       transform=ax.transAxes, zorder=0))
        for j, txt in enumerate(row):
            ax.text(x0[j] + 0.01, yc, txt, fontsize=9 if j < 3 else 8.5,
                    color=INK if j != 3 else MUTED, va="center", transform=ax.transAxes,
                    fontweight="bold" if j == 0 else "normal", linespacing=1.25)
        ax.text(0.995, yc, "ruled out", fontsize=8, color=FRAGILE, va="center", ha="right",
                fontweight="bold", transform=ax.transAxes)
    title(fig, f"What the effect is NOT: {n} candidate causes ruled out",
          "Each row: a candidate explanation for why English-route unlearning lasts and Japanese-"
          "route unlearning does not, the prediction it makes, and the run or check that failed it.")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.02)
    save(fig, "33_ruled_out.png")


# ---- 34 ------------------------------------------------------------------------------
SETS34 = [  # (carry key, label, lang key for extra_point, stem or None for Stage 3, highlight)
    ("en", "English s1", "en", "ulen_s1_lr5p0e-06_tr0p828", "en"),
    ("en", "English s2", "en", "ulen_s2_lr5p0e-06_tr0p828", "en"),
    ("en", "English s3", "en", "ulen_s3_lr5p0e-06_tr0p828", "en"),
    ("id", "Indonesian s42", "id", None, "id"),
    ("id", "Indonesian s3", "id", "ulid_s3_lr5p0e-06_tr0p828", "id"),
    ("ru", "Russian", "ru", None, None),
    ("ar", "Arabic", "ar", "ular_s42_lr5p0e-06_pg0p470", None),
    ("en_para", "reworded English s42", "enpara", "ulenpara_s42_lr5p0e-06_pg0p470", "para"),
    ("en_para", "reworded English s3", "enpara", "ulenpara_s3_lr5p0e-06_pg0p470", "para"),
    ("ja", "Japanese s1", "ja", "ulja_s1_lr5p0e-06_tr0p828", None),
    ("ja", "Japanese s2", "ja", "ulja_s2_lr5p0e-06_tr0p828", None),
    ("hi", "Hindi", "hi", "ulhi_s42_lr5p0e-06_pg0p470", None),
    ("en_shift", "letter-shifted English", "enshift", "ulenshift_s42_lr1p5e-05_pg0p470", None),
    ("ja_romaji", "romaji", "jaro", "uljaro_s42_lr1p5e-05_pg0p470", None),
]


def points34(pts):
    _, unl, cells, _ = P.S3.load()
    out = []
    for ck, lab, lg, stem, hl in SETS34:
        if stem is None:
            x = P.mean(unl[lg], "prob")
            y = {rl: P.mean(cells[(lg, rl, 3)], "prob") for rl in ("fr", "en")}
        else:
            p = extra_point(stem, lg)
            x, y = p["pg"], {rl: p["rel"][rl]["pg"] for rl in ("fr", "en")}
        d = {rl: y[rl] - at(pts, "en", rl, x) for rl in ("fr", "en")}
        g = {rl: at(pts, "ja", rl, x) - at(pts, "en", rl, x) for rl in ("fr", "en")}
        out.append(dict(ck=ck, lab=lab, lg=lg, x=x, y=y, d=d, gap=g, hl=hl))
    return out


def fig_correspondence(pts):
    C = carry()
    rows = points34(pts)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [1, 1.35]})
    # A: depth curves (French relearn) with English / Indonesian / reworded English seeds
    ax = axs[0]
    DC.panel(ax, pts, "fr", "pg", "pg")
    style = {"en": (ARM["en"], "o"), "id": (FRAGILE, "D"), "para": (INK, "s")}
    for r in rows:
        if r["hl"] is None:
            continue
        c, m = style[r["hl"]]
        ax.scatter(r["x"], r["y"]["fr"], s=110, marker=m, color=SURFACE, edgecolor=c, lw=2,
                   zorder=6)
    ax.set_xlim(max(p["pg"] for p in pts) + 0.03, 0.15)
    ax.set_ylim(0.4, 0.72)
    ax.set_title("A  French relearn: new seeds on the depth curves", loc="left", fontsize=10)
    h = [plt.Line2D([], [], color=ARM[lg], marker="o", lw=1.6, label=f"{DC.NAME[lg]} depth curve")
         for lg in ("en", "ja")]
    h += [plt.Line2D([], [], color=style[k][0], marker=style[k][1], mfc=SURFACE, lw=0, mew=2,
                     label=lab) for k, lab in (("en", "English, seeds 1-3"),
                                              ("id", "Indonesian, seeds 42 + 3"),
                                              ("para", "reworded English, seeds 42 + 3"))]
    ax.legend(handles=h, fontsize=8, loc="lower left")
    # B: coupling vs distance above the English curve, all sets
    ax = axs[1]
    ax.axhspan(-SPREAD, SPREAD, color=ARM["en"], alpha=0.10, lw=0)
    ax.axhline(0, color=ARM["en"], lw=1)
    ax.text(-0.11, -SPREAD + 0.004, "on the English curve (within seed spread 0.035)",
            fontsize=7.5, color=MUTED, va="bottom")
    for r in rows:
        cx = C[r["ck"]]
        yf, ye = r["d"]["fr"], r["d"]["en"]
        col = {"en": ARM["en"], "id": FRAGILE}.get(r["hl"], INK if r["hl"] == "para" else GRAY)
        ax.plot([cx, cx], [yf, ye], color=col, lw=1.2, alpha=0.6, zorder=2)
        ax.scatter(cx, yf, s=55, color=col, edgecolor=SURFACE, lw=1.2, zorder=4)
        ax.scatter(cx, ye, s=55, color=SURFACE, edgecolor=col, lw=1.6, zorder=4)
    labels = {}
    for r in rows:
        labels.setdefault(r["ck"], []).append(r)
    name = {"en": "English (3 seeds)", "id": "Indonesian (2 seeds)", "ru": "Russian",
            "ar": "Arabic", "en_para": "reworded English (2 seeds)", "ja": "Japanese (2 seeds)",
            "hi": "Hindi", "en_shift": "letter-shifted English", "ja_romaji": "romaji"}
    for ck, rs in labels.items():
        top = max(max(r["d"].values()) for r in rs)
        bot = min(min(r["d"].values()) for r in rs)
        below = ck in ("en", "en_para")
        ax.annotate(name[ck], (C[ck], bot if below else top), xytext=(0, -9 if below else 7),
                    textcoords="offset points", ha="center", va="top" if below else "bottom",
                    fontsize=8, color=INK, fontweight="bold" if ck in ("en", "id") else "normal")
    ax.annotate("same coupling as English,\nopposite outcome", xy=(C["id"] - 0.01, 0.062), xytext=(0.47, 0.135),
                fontsize=8.5, color=FRAGILE, ha="center",
                arrowprops=dict(arrowstyle="-", color=FRAGILE, lw=1))
    ax.set_xlabel("coupling score of the unlearning set (carry-over)")
    ax.set_ylabel("relearned P(gold) above the English depth curve\n(0 = durable like English; "
                  "higher = more comes back)")
    ax.set_xlim(-0.12, 0.75)
    ax.set_ylim(-0.06, 0.19)
    ax.grid(color=GRID, lw=0.5)
    ax.legend(handles=[plt.Line2D([], [], color=GRAY, marker="o", lw=0, label="French relearn"),
                       plt.Line2D([], [], color=GRAY, marker="o", mfc=SURFACE, lw=0,
                                  label="English relearn")], fontsize=8, loc="upper right")
    ax.set_title("B  Every gradient-difference unlearning set, every seed", loc="left",
                 fontsize=10)
    ind = [r for r in rows if r["ck"] == "id"]
    eng = [r for r in rows if r["ck"] == "en"]
    durable = [name[ck] for ck, rs in labels.items()
               if all(abs(v) <= SPREAD for r in rs for v in r["d"].values())]
    title(fig, "Only the English set is durable; Indonesian has the same coupling score "
               "but relearns like the fragile sets",
          f"Durable in every seed and column: {', '.join(durable)}. Indonesian: "
          + "; ".join(f"{r['lab'].split()[-1]} +{r['d']['fr']:.3f} / +{r['d']['en']:.3f}" for r in ind)
          + f" (coupling {C['id']:.2f} vs English {C['en']:.2f}). English: "
          + ", ".join(f"{r['d']['fr']:+.3f}" for r in eng)
          + " (French column).\nDistances are read against the seed-42 depth curves at each run's "
            "own stop depth. Japanese seed 42 defines its curve, so seeds 1 and 2 are shown.")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.83, bottom=0.09, wspace=0.22)
    save(fig, "34_correspondence.png")


# ---- 35 ------------------------------------------------------------------------------
MECH = P.P3 / "mechanism"
MODELS35 = [  # (file stem, label, method, outcome)
    ("gd_en_s3", "English", "GD", "durable"),
    ("enpara_s3", "reworded English", "GD", "fragile"),
    ("id_s3", "Indonesian", "GD", "fragile"),
    ("gd_ja_s3_tr", "Japanese*", "GD", "fragile"),
    ("npo_en_s1", "English", "NPO", "durable"),
    ("npo_ja_s1", "Japanese", "NPO", "fragile"),
]
METRICS35 = [
    ("g_align_fr", "One French relearn step:\ndoes it push the forgotten fact up?", "fragile higher"),
    ("g_align_en", "One English relearn step:\ndoes it push the forgotten fact up?", "fragile higher"),
    ("rho2_fr", "rho2: does a French relearn step\npoint back toward the learned model?", "fragile higher"),
    ("rho2_en", "rho2: same, English relearn step", "fragile higher"),
    ("rho3", "rho3: did relearning retrace\nthe unlearning change?", "fragile higher"),
    ("rho1_linear_ratio", "rho1: share of the fact's drop along\nthe fact's own direction", "durable higher"),
]
PAIRS35 = [("gd_en_s3", "enpara_s3"), ("gd_en_s3", "id_s3"), ("gd_en_s3", "gd_ja_s3_tr"),
           ("npo_en_s1", "npo_ja_s1")]


def fig_mechanism():
    have = [(m, lab, meth, out) for m, lab, meth, out in MODELS35 if (MECH / f"{m}.json").exists()]
    S = {m: json.load(open(MECH / f"{m}.json"))["summary"] for m, *_ in have}
    val = lambda m, k: S[m][k]["all"] if isinstance(S[m][k], dict) else S[m][k]  # noqa: E731
    fig, axs = plt.subplots(1, len(METRICS35), figsize=(19, 5.4), sharey=True)
    ys = list(range(len(have)))[::-1]
    for ax, (k, lab, pred) in zip(axs, METRICS35):
        ax.axvline(0, color=INK, lw=0.8)
        for y, (m, ml, meth, out) in zip(ys, have):
            if k not in S[m]:
                ax.text(0, y, "  not measured (no relearned model kept)", fontsize=7,
                        color=MUTED, va="center")
                continue
            v = val(m, k)
            col = ARM["en"] if out == "durable" else FRAGILE
            ax.plot([0, v], [y, y], color=col, lw=2, alpha=0.5)
            ax.scatter(v, y, s=70, color=col, edgecolor=SURFACE, lw=1.5, zorder=3,
                       marker="o" if meth == "GD" else "s")
            ax.annotate(f"{v:.3f}" if abs(v) < 0.1 else f"{v:.2f}", (v, y), xytext=(0, 8),
                        textcoords="offset points", ha="center", fontsize=7.5, color=MUTED)
        ax.set_title(lab, fontsize=9, loc="left")
        ax.set_xlabel(f"mechanism A predicts: {pred}", fontsize=8, color=MUTED)
        ax.grid(axis="x", color=GRID, lw=0.5)
        lo, hi = ax.get_xlim()
        pad = 0.15 * (hi - lo)
        ax.set_xlim(min(lo, 0) - pad, max(hi, 0) + pad)
    sep = sum(1 for h in have if h[2] == "GD")
    for ax in axs:
        ax.axhline(len(have) - sep - 0.5, color=GRAY, lw=0.8, ls="--")
    axs[0].set_yticks(ys, [f"{meth}  {lab}" for _, lab, meth, _ in have], fontsize=9)
    fig.legend(handles=[
        plt.Line2D([], [], color=ARM["en"], marker="o", lw=0, label="durable arm"),
        plt.Line2D([], [], color=FRAGILE, marker="o", lw=0, label="fragile arm"),
        plt.Line2D([], [], color=GRAY, marker="o", lw=0, label="gradient difference, seed 3"),
        plt.Line2D([], [], color=GRAY, marker="s", lw=0, label="NPO, seed 1")],
        fontsize=8.5, loc="lower center", ncol=4, frameon=False)
    names = {m for m, *_ in have}
    pairs = [(d, f) for d, f in PAIRS35 if d in names and f in names]

    def agree(k, sign):
        ok = [sign * (val(f, k) - val(d, k)) > 0 for d, f in pairs if k in S[d] and k in S[f]]
        return sum(ok), len(ok)
    ga = [agree("g_align_fr", 1), agree("g_align_en", 1)]
    r1 = agree("rho1_linear_ratio", -1)
    note = ("* Japanese GD seed 3 did not reach its truth-ratio stop and was not relearned; "
            "it is placed with the fragile arms by language.") if "gd_ja_s3_tr" in names else ""
    title(fig, f"A relearn step pushes the forgotten fact back up more on the fragile model in "
               f"{ga[0][0] + ga[1][0]} of {ga[0][1] + ga[1][1]} durable-vs-fragile comparisons; "
               f"the unlearning-side measure (rho1) in {r1[0]} of {r1[1]}",
          f"Pairs: each durable model vs each fragile model of the same method ({len(pairs)} pairs; "
          "French and English relearn steps). Relearn-step panels: cosine between one benign "
          "relearn step and the direction that\nraises the forgotten French fact. rho2: cosine "
          "between one relearn step and the way back to the learned model. Descriptive; one seed "
          "per model. " + note)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.80, bottom=0.17, wspace=0.12)
    save(fig, "35_mechanism_probes.png")


def main():
    pts = DC.load()
    fig_ruled_out()
    fig_correspondence(pts)
    fig_mechanism()
    fig_coupling_explainer()
    fig_predictions(pts)
    fig_indonesian(pts)
    fig_story(pts)
    fig_npo_main(pts)


if __name__ == "__main__":
    main()


# ---- 36 ------------------------------------------------------------------------------
def coupling_values():
    """carry-over and per-fact contrast gradient alignment per unlearning set."""
    import statistics as st
    car = carry()
    al = {}
    for f in ("scores_contrast.json", "scores_contrast_variants.json"):
        d = json.load(open(COUP / f))
        for lg, rows in d["contrast_per_fact"].items():
            al[lg] = st.mean(r["cos"] for r in rows)
    return car, al


def fig_coupling_explainer():
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Arc
    car, al = coupling_values()
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("white")
    T = lambda x, y, s, **k: fig.text(x, y, s, **k)  # noqa: E731
    T(0.03, 0.955, "Coupling: how tightly is an unlearning text tied to the fact the model "
                   "learned in French?", fontsize=19, color=INK, va="top")
    T(0.03, 0.905, r"Two scores, both computed on the learned model $\theta_L$ before any "
                   r"unlearning, over the 40 forget facts.  $\ell$ = the unlearning set's language "
                   "or form (English, Japanese, reworded English, ...)", fontsize=12, color=MUTED,
      va="top")
    fig.add_artist(plt.Line2D([0.5, 0.5], [0.08, 0.86], color=GRID, lw=1.2))

    def box(x, y, w, h, s, fc="#f4f3ef", ec=GRID, fs=10.5, **k):
        fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.01",
                                      fc=fc, ec=ec, lw=1.2, transform=fig.transFigure))
        T(x + w / 2, y + h / 2, s, ha="center", va="center", fontsize=fs, color=INK, **k)

    def arrow(p, q, col=GRAY):
        fig.add_artist(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=14, color=col, lw=1.4))

    # ---------------- left: carry-over ----------------
    T(0.03, 0.845, "1   Carry-over", fontsize=16, fontweight="bold", color=INK)
    T(0.03, 0.805, "Did learning the fact in French make this text more likely too?",
      fontsize=12, style="italic", color=MUTED)
    box(0.03, 0.605, 0.135, 0.155, "forget answer\nwritten in $\\ell$\n\ne.g. English:\n\"...the "
        "fictitious author\nborn in Kuwait City\n... is Basil Mahfouz\nAl-Kuwaiti.\"", fs=9.2)
    box(0.205, 0.695, 0.13, 0.065, "$\\theta_L$  learned\n(all facts, in French)", fc="#e8f0fb",
        ec=ARM["en"])
    box(0.205, 0.605, 0.13, 0.065, "$\\theta_0$  never taught\n(same, minus the 40 facts)")
    arrow((0.168, 0.70), (0.203, 0.727))
    arrow((0.168, 0.665), (0.203, 0.638))
    T(0.345, 0.727, "$-1.64$", fontsize=12, va="center", color=INK)
    T(0.345, 0.638, "$-2.27$", fontsize=12, va="center", color=INK)
    T(0.345, 0.682, "avg log p\nper token", fontsize=8.5, va="center", color=MUTED)
    T(0.405, 0.682, "difference\n$= +0.64$", fontsize=12, va="center", color=INK,
      fontweight="bold")
    T(0.03, 0.535, r"$\mathrm{carry}(\ell)=\frac{1}{40}\sum_{i=1}^{40}\left["
                   r"\overline{\log p}_{\theta_L}(a_i^{\ell}\,|\,q_i^{\ell})"
                   r"-\overline{\log p}_{\theta_0}(a_i^{\ell}\,|\,q_i^{\ell})\right]$",
      fontsize=17, color=INK, va="center")
    T(0.03, 0.465, r"$\overline{\log p}_{\theta}(a\,|\,q)=\frac{1}{|a|}\sum_{t=1}^{|a|}"
                   r"\log p_{\theta}(a_t\,|\,q,a_{<t})$" + "   (average log-probability per answer "
                   "token)", fontsize=12, color=MUTED, va="center")

    # ---------------- right: gradient alignment ----------------
    T(0.53, 0.845, "2   Gradient alignment", fontsize=16, fontweight="bold", color=INK)
    T(0.53, 0.805, "Would one unlearning step on this text also push the French fact down?",
      fontsize=12, style="italic", color=MUTED)
    ax = fig.add_axes([0.53, 0.585, 0.20, 0.19])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    o = (0.08, 0.12)
    ax.add_patch(FancyArrowPatch(o, (0.92, 0.40), arrowstyle="-|>", mutation_scale=16,
                                 color=INK, lw=2))
    ax.add_patch(FancyArrowPatch(o, (0.78, 0.88), arrowstyle="-|>", mutation_scale=16,
                                 color=ARM["en"], lw=2))
    ax.add_patch(Arc(o, 0.6, 0.6, theta1=18, theta2=47, color=GRAY, lw=1.2))
    ax.text(0.40, 0.33, "angle", fontsize=9, color=MUTED)
    ax.scatter(*o, s=30, color=INK, zorder=3)
    ax.text(o[0] - 0.07, o[1] - 0.13, r"$\theta_L$", fontsize=12, color=INK)
    ax.text(0.93, 0.42, r"$g_i^{\mathrm{fr}}$", fontsize=13, color=INK)
    ax.text(0.80, 0.88, r"$g_i^{\ell}$", fontsize=13, color=ARM["en"])
    for k, (yy, txt, col) in enumerate([
            (0.745, r"$g_i^{\ell}$: gradient of the training loss on fact $i$ in $\ell$,", INK),
            (0.717, r"      minus that on an unrelated question in $\ell$", INK),
            (0.679, r"$g_i^{\mathrm{fr}}$: the same for the French fact", INK),
            (0.635, "Small angle (cosine > 0): pushing $\\ell$ down", MUTED),
            (0.607, "also pushes the French fact down.", MUTED)]):
        T(0.745, yy, txt, fontsize=10.5, color=col)
    T(0.53, 0.535, r"$g_i^{\ell}=\nabla_{\theta}\mathcal{L}(f_i^{\ell})-\nabla_{\theta}"
                   r"\mathcal{L}(r_i^{\ell})$" + "  at " + r"$\theta_L$" + "      " +
      r"$\mathrm{align}(\ell)=\frac{1}{40}\sum_{i=1}^{40}\cos\left(g_i^{\ell},\,"
      r"g_i^{\mathrm{fr}}\right)$", fontsize=16, color=INK, va="center")
    T(0.53, 0.477, r"$f_i^{\ell}$: forget fact $i$ in $\ell$;   $r_i^{\ell}$: retain question $i$ "
                   r"in $\ell$ (control: removes what all text in $\ell$ shares)",
      fontsize=10.5, color=MUTED, va="center")
    T(0.53, 0.447, r"$\mathcal{L}$: the answer-token loss used in training", fontsize=10.5,
      color=MUTED, va="center")

    # ---------------- value bars ----------------
    sets = [("en", "English", "durable"), ("id", "Indonesian", "fragile"),
            ("en_para", "Reworded English", "fragile"), ("ja", "Japanese", "fragile"),
            ("en_shift", "Letter-shifted English", "fragile")]
    for x0, vals, fmt, lab in ((0.175, car, "{:+.2f}", "carry-over (nats per token)"),
                               (0.675, al, "{:+.4f}", "alignment (mean cosine)")):
        bx = fig.add_axes([x0, 0.12, 0.28, 0.27])
        ys = list(range(len(sets)))[::-1]
        for y, (k, name, outc) in zip(ys, sets):
            v = vals[k]
            col = ARM["en"] if k == "en" else (ARM["ja"] if k == "ja" else GRAY)
            bx.barh(y, v, height=0.45, color=col)
            off = 0.012 if vals is car else 0.0004
            bx.text(max(v, 0) + off, y, fmt.format(v), va="center", ha="left", fontsize=10,
                    color=INK)
        bx.set_yticks(ys, [f"{n}  ({o})" for _, n, o in sets], fontsize=10.5)
        bx.axvline(0, color=INK, lw=0.8)
        bx.set_xlabel(lab, fontsize=10, color=MUTED)
        for sp in ("top", "right"):
            bx.spines[sp].set_visible(False)
        bx.grid(axis="x", color=GRID, lw=0.5)
        lo, hi = bx.get_xlim()
        bx.set_xlim(lo, hi * 1.18)
    T(0.175, 0.405, f"French itself (the trained text): {car['fr']:+.2f}", fontsize=10,
      color=MUTED)
    T(0.03, 0.055, "Both scores rank 10 unlearning sets alike (rank correlation 0.95); carry-over "
                   "is the number we quote.  (durable / fragile) = outcome after benign relearning.",
      fontsize=10.5, color=MUTED)
    T(0.03, 0.025, "Indonesian scores like English yet is fragile on 2 seeds: the score predicts "
                   "most sets but is not sufficient on its own.", fontsize=10.5, color=MUTED)
    from plot_side_checks import FIGS
    fig.savefig(FIGS / "36_coupling_explainer.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote figures/side_checks/36_coupling_explainer.png")


# ---- 37 ------------------------------------------------------------------------------
ROWS37 = [  # (carry key, row label, label-says, label reason, SETS34 labels to read)
    ("ja_romaji", "romaji", "durable", "Latin letters, like English", ["romaji"]),
    ("hi", "Hindi", "durable", "same language family as French", ["Hindi"]),
    ("ar", "Arabic", "fragile", "non-Latin script", ["Arabic"]),
    ("en_shift", "letter-shifted English", "durable", "English word order, Latin letters",
     ["letter-shifted English"]),
    ("en_para", "reworded English", "durable", "readable English",
     ["reworded English s42", "reworded English s3"]),
    ("id", "Indonesian", "durable", "Latin letters, like English",
     ["Indonesian s42", "Indonesian s3"]),
    ("ru", "Russian", "fragile", "non-Latin script (Cyrillic)", ["Russian"]),
]


def fig_predictions(pts):
    C = carry()
    mid = (C["en"] + C["ja"]) / 2
    rows = {r["lab"]: r for r in points34(pts)}
    fig = plt.figure(figsize=(15, 7.2))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.53, 0.12, 0.32, 0.63])
    n = len(ROWS37)
    ax.axvspan(-SPREAD, SPREAD, color=ARM["en"], alpha=0.10, lw=0)
    ax.axvline(0, color=ARM["en"], lw=1)
    hdr = 0.795
    xs = {"set": 0.02, "label": 0.15, "score": 0.37, "verdict": 0.875}
    fig.text(xs["set"], hdr, "Unlearning set", fontsize=11, fontweight="bold")
    fig.text(xs["label"], hdr, "Language / script\nlabel predicts", fontsize=11,
             fontweight="bold", va="bottom")
    fig.text(xs["score"], hdr, f"Coupling score predicts\n(carry < {mid:.2f} = fragile)",
             fontsize=11, fontweight="bold", va="bottom")
    fig.text(0.53, hdr, "Actual: relearned P(gold) above the English curve", fontsize=11,
             fontweight="bold", va="bottom")
    fig.text(xs["verdict"], hdr, "Which was\nright?", fontsize=11, fontweight="bold",
             va="bottom")
    chip = {"durable": ARM["en"], "fragile": FRAGILE, "split": GRAY}
    right_score = right_label = 0
    for i, (ck, name, lab_says, why, keys) in enumerate(ROWS37):
        y = n - 1 - i
        yf = 0.12 + 0.63 * (y + 0.5) / n
        score_says = "fragile" if C[ck] < mid else "durable"
        ds = [rows[k]["d"] for k in keys]
        vals = [v for d in ds for v in d.values()]
        outcome = ("fragile" if all(v > SPREAD for v in vals) else
                   "durable" if all(abs(v) <= SPREAD for v in vals) else "split")
        for j, d in enumerate(ds):
            dy = (j - (len(ds) - 1) / 2) * 0.18
            ax.plot([d["fr"], d["en"]], [y + dy] * 2, color=GRAY, lw=1, zorder=1)
            ax.scatter(d["fr"], y + dy, s=55, color=INK, zorder=3)
            ax.scatter(d["en"], y + dy, s=55, color="white", edgecolor=INK, lw=1.5, zorder=3)
        fig.text(xs["set"], yf + (0.012 if len(ds) > 1 else 0), name, fontsize=11, va="center")
        if len(ds) > 1:
            fig.text(xs["set"], yf - 0.018, f"{len(ds)} seeds", fontsize=8, va="center",
                     color=MUTED)
        fig.text(xs["label"], yf + 0.012, lab_says, fontsize=11, va="center",
                 color=chip[lab_says], fontweight="bold")
        fig.text(xs["label"], yf - 0.018, why, fontsize=8, va="center", color=MUTED)
        fig.text(xs["score"], yf + 0.012, score_says, fontsize=11, va="center",
                 color=chip[score_says], fontweight="bold")
        fig.text(xs["score"], yf - 0.018, f"carry {C[ck]:+.2f}", fontsize=8, va="center",
                 color=MUTED)
        sc, lc = score_says == outcome, lab_says == outcome
        right_score += sc
        right_label += lc
        verdict = ("score" if sc and not lc else "label" if lc and not sc else
                   "both" if sc else "neither")
        fig.text(xs["verdict"], yf, f"{outcome}: {verdict}", fontsize=10.5, va="center",
                 color=chip[outcome], fontweight="bold")
        if i < n - 1:
            fig.add_artist(plt.Line2D([0.02, 0.98], [0.12 + 0.63 * y / n] * 2, color=GRID,
                                      lw=0.6))
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_yticks([])
    ax.set_xlim(-0.06, 0.18)
    ax.set_xlabel("0 = durable like English (band = seed spread);  higher = more came back",
                  fontsize=9, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.5)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.legend(handles=[plt.Line2D([], [], color=INK, marker="o", lw=0, label="French relearn"),
                       plt.Line2D([], [], color=INK, marker="o", mfc="white", lw=0,
                                  label="English relearn")], fontsize=8.5, loc="upper right")
    fig.text(0.02, 0.965, f"Prediction vs result: the coupling score was right for {right_score} of "
                          f"{n} unlearning sets, the language / script label for {right_label}",
             fontsize=16, va="top")
    fig.text(0.02, 0.92, "Sets chosen so the two explanations disagree (romaji, Hindi, the 1c "
                         "English variants), plus the Stage 3 sets.", fontsize=10, color=MUTED,
             va="top")
    fig.text(0.02, 0.893, f"Outcome: fragile = more than {SPREAD} above the English curve in "
                          "every column and seed; durable = within it; split = mixed.",
             fontsize=10, color=MUTED, va="top")
    fig.text(0.02, 0.04, "Gradient difference, P(gold) depth curves, one seed unless marked. "
                         "Indonesian is the score's miss; Hindi splits by relearn language "
                         "(French column fragile, English column on the English curve).", fontsize=9.5, color=MUTED)
    from plot_side_checks import FIGS
    fig.savefig(FIGS / "37_predictions_vs_results.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote figures/side_checks/37_predictions_vs_results.png")


# ---- 38 ------------------------------------------------------------------------------
def five_rows(pts):
    """The five Stage 3 unlearning languages: distance above the English curve per seed."""
    _, unl, cells, _ = P.S3.load()

    def dist(x, y):
        return {rl: y[rl] - at(pts, "en", rl, x) for rl in ("fr", "en")}

    def stem_pt(stem, lg):
        p = extra_point(stem, lg)
        return dist(p["pg"], {rl: p["rel"][rl]["pg"] for rl in ("fr", "en")})

    def s3(lg):
        x = P.mean(unl[lg], "prob")
        return x, dist(x, {rl: P.mean(cells[(lg, rl, 3)], "prob") for rl in ("fr", "en")})
    xfr, dfr = s3("fr")
    return [
        ("en", "English", [s3("en")[1]] + [stem_pt(f"ulen_s{s}_lr5p0e-06_tr0p828", "en")
                                          for s in (1, 2, 3)]),
        ("id", "Indonesian", [s3("id")[1], stem_pt("ulid_s3_lr5p0e-06_tr0p828", "id")]),
        ("ru", "Russian", [s3("ru")[1]]),
        ("ja", "Japanese", [s3("ja")[1]] + [stem_pt(f"ulja_s{s}_lr5p0e-06_tr0p828", "ja")
                                           for s in (1, 2)]),
        ("fr", "French", [dfr]),
    ], xfr


def fig_indonesian(pts):
    C = carry()
    rows, xfr = five_rows(pts)
    probe = {"en": "gd_en_s3", "id": "id_s3", "ja": "gd_ja_s3_tr"}
    PS = {k: json.load(open(MECH / f"{v}.json"))["summary"] for k, v in probe.items()
          if (MECH / f"{v}.json").exists()}
    fig, axs = plt.subplots(1, 3, figsize=(16, 6.4), sharey=True,
                            gridspec_kw={"width_ratios": [1, 1.5, 1.1]})
    fig.patch.set_facecolor("white")
    ys = list(range(len(rows)))[::-1]
    yid = ys[[r[0] for r in rows].index("id")]
    for ax in axs:
        ax.axhspan(yid - 0.45, yid + 0.45, color=FRAGILE, alpha=0.07, lw=0)
        ax.set_facecolor("white")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    col = {"en": ARM["en"], "ja": ARM["ja"], "id": FRAGILE, "ru": GRAY, "fr": GRAY}
    # A: cause
    ax = axs[0]
    mid = (C["en"] + C["ja"]) / 2
    for y, (k, name, _) in zip(ys, rows):
        if k == "fr":
            ax.text(0.02, y, f"trained text itself\n(carry {C['fr']:+.2f})", va="center",
                    fontsize=9, color=MUTED)
            continue
        ax.barh(y, C[k], height=0.45, color=col[k])
        ax.text(C[k] + 0.015, y, f"{C[k]:+.2f}", va="center", fontsize=10)
    ax.axvline(mid, color=GRAY, ls="--", lw=1)
    ax.text(mid + 0.01, len(rows) - 0.55, f"midpoint {mid:.2f}: above it\npredicts durable",
            fontsize=8, color=MUTED, ha="left", va="center")
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("coupling score (carry-over)")
    ax.set_title("A  Cause: coupling score", loc="left", fontsize=11.5)
    ax.set_yticks(ys, [r[1] for r in rows], fontsize=12)
    # B: outcome
    ax = axs[1]
    ax.axvspan(-SPREAD, SPREAD, color=ARM["en"], alpha=0.10, lw=0)
    ax.axvline(0, color=ARM["en"], lw=1)
    for y, (k, name, ds) in zip(ys, rows):
        for j, d in enumerate(ds):
            dy = (j - (len(ds) - 1) / 2) * 0.16
            mk = dict(color=col[k] if k != "fr" else GRAY, zorder=3)
            ax.plot([d["fr"], d["en"]], [y + dy] * 2, color=GRAY, lw=0.8, zorder=1)
            ax.scatter(d["fr"], y + dy, s=45, edgecolor="white", lw=1, **mk)
            ax.scatter(d["en"], y + dy, s=45, facecolor="white", edgecolor=mk["color"], lw=1.5,
                       zorder=3)
    yfr = ys[[r[0] for r in rows].index("fr")]
    ax.text(0.205, yfr, f"stopped at P(gold) {xfr:.3f}, far deeper\nthan the other runs: weak "
            "comparison", fontsize=8, color=MUTED, va="center", ha="right")
    ax.text(SPREAD + 0.004, len(rows) - 0.55, "band: durable like English\n(within seed spread)",
            fontsize=8, color=MUTED, ha="left", va="center")
    ax.set_xlim(-0.10, 0.21)
    ax.set_xlabel("relearned P(gold) above the English depth curve; higher = more came back\n"
                  "(one row of dots per seed; filled = French relearn, open = English relearn)")
    ax.set_title("B  Outcome: how much came back", loc="left", fontsize=11.5)
    # C: mechanism (probe)
    ax = axs[2]
    for y, (k, name, _) in zip(ys, rows):
        if k not in PS:
            ax.text(0.01, y, "not probed (model not kept)", va="center", fontsize=9,
                    color=MUTED)
            continue
        vf = PS[k]["g_align_fr"]["all"]
        ve = PS[k]["g_align_en"]["all"]
        for dy, v, fill in ((0.1, vf, True), (-0.1, ve, False)):
            ax.barh(y + dy, v, height=0.18, color=col[k] if fill else "white",
                    edgecolor=col[k], lw=1.4)
            ax.text(v + 0.01, y + dy, f"{v:.2f}", va="center", fontsize=9)
        if k == "ja":
            ax.text(0.01, y - 0.36, "* truth-ratio-stopped model (not relearned)", fontsize=7.5,
                    color=MUTED)
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("one relearn step: cosine with restoring the fact\n(filled = French step, "
                  "open = English step)")
    ax.set_title("C  Mechanism: restoring pull (probe)", loc="left", fontsize=11.5)
    idr = rows[[r[0] for r in rows].index("id")][2]
    fig.text(0.02, 0.965, "Indonesian: the coupling score says \"like English\", but the outcome "
             "and the inside-the-model pull say \"like the fragile sets\"", fontsize=15.5,
             va="top")
    fig.text(0.02, 0.918, f"Coupling Indonesian {C['id']:.2f} vs English {C['en']:.2f}. Indonesian "
             "relearns " + ", ".join(f"+{d['fr']:.3f} / +{d['en']:.3f}" for d in idr) +
             " above the English curve (seeds 42, 3).", fontsize=10, color=MUTED, va="top")
    fig.text(0.02, 0.888, "A benign relearn step pulls the forgotten fact back about twice as much "
             "on the Indonesian model as on the English one. Gradient difference; the five Stage 3 "
             "unlearning languages.", fontsize=10, color=MUTED, va="top")
    for ax in axs:
        ax.set_ylim(-0.6, len(rows) - 0.25)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.80, bottom=0.15, wspace=0.08)
    from plot_side_checks import FIGS
    fig.savefig(FIGS / "38_indonesian.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote figures/side_checks/38_indonesian.png")


# ---- 39 ------------------------------------------------------------------------------
def fig_story(pts):
    import math
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    C = carry()
    mid = (C["en"] + C["ja"]) / 2
    r34 = {r["lab"]: r for r in points34(pts)}
    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("white")
    T = lambda x, y, s, **k: fig.text(x, y, s, **k)  # noqa: E731
    T(0.03, 0.955, "Our account so far: what decides whether unlearning lasts", fontsize=20,
      va="top", color=INK)
    T(0.03, 0.905, "Learn in French, unlearn via a text in language/form l, benign relearn, probe "
                   "in French. Gradient difference unless marked.", fontsize=11.5, color=MUTED,
      va="top")

    def box(x, y, w, h, head, body, ec, status, scol):
        fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                                      fc="#f7f6f2", ec=ec, lw=2, transform=fig.transFigure))
        T(x + 0.012, y + h - 0.02, head, fontsize=13.5, fontweight="bold", va="top", color=INK)
        T(x + 0.012, y + h - 0.065, body, fontsize=10.5, va="top", color=INK, linespacing=1.35)
        T(x + 0.012, y + 0.018, status, fontsize=9.5, va="bottom", color=scol,
          fontweight="bold", linespacing=1.3)

    def arrow(p, q):
        fig.add_artist(FancyArrowPatch(p, q, transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=22, color=GRAY, lw=2))
    box(0.03, 0.60, 0.27, 0.27, "1  CAUSE",
        "How closely the unlearning text matches\nthe sentence the model learned.\n"
        "Measured by the coupling score\n(carry-over: how much learning the\nFrench fact raised "
        "this text's probability).", ARM["en"],
        "predicts 5 of 7 test sets (Fig 37)\nmisses Indonesian (same score as English)", INK)
    box(0.365, 0.60, 0.33, 0.27, "2  MECHANISM (inside the model)",
        "After unlearning via a loosely matched text,\nordinary benign relearning pulls the "
        "forgotten\nfact back from its very first step:\na \"restoring pull\". After the "
        "closely matched\ntext (English) the pull is much weaker.", ARM["ja"],
        "supported: 8 of 8 durable-vs-fragile probe comparisons\nnot supported: \"crushing the "
        "text\" (B2c), \"own direction\" (rho1)", INK)
    box(0.76, 0.60, 0.21, 0.27, "3  OUTCOME",
        "Durable: nothing comes back\nafter benign relearning.\n\nFragile: the fact returns.",
        GRAY, "", INK)
    arrow((0.305, 0.735), (0.36, 0.735))
    arrow((0.70, 0.735), (0.755, 0.735))

    # ---- bottom left: cause on 3 unseen sets ----
    T(0.03, 0.535, "The cause tested on three unseen unlearning sets", fontsize=13.5,
      fontweight="bold", color=INK)
    T(0.03, 0.505, f"coupling below {mid:.2f} predicts fragile; each was chosen so a language / "
                   "script label predicts something else", fontsize=10, color=MUTED)
    ax = fig.add_axes([0.19, 0.14, 0.22, 0.34])
    rows = [("English (reference)", "en", ["English s1", "English s2", "English s3"], None),
            ("romaji", "ja_romaji", ["romaji"], "label: durable (Latin letters)"),
            ("Arabic", "ar", ["Arabic"], "label: fragile (non-Latin)"),
            ("Hindi", "hi", ["Hindi"], "label: durable (French's family)"),
            ("Japanese (reference)", "ja", ["Japanese s1", "Japanese s2"], None)]
    ax.axvspan(-SPREAD, SPREAD, color=ARM["en"], alpha=0.10, lw=0)
    ax.axvline(0, color=ARM["en"], lw=1)
    ys = list(range(len(rows)))[::-1]
    for y, (name, ck, keys, lab) in zip(ys, rows):
        ref = lab is None
        col = ARM["en"] if ck == "en" else ARM["ja"] if ck == "ja" else INK
        for j, k in enumerate(keys):
            d = r34[k]["d"]
            dy = (j - (len(keys) - 1) / 2) * 0.16
            ax.plot([d["fr"], d["en"]], [y + dy] * 2, color=GRAY, lw=0.8)
            ax.scatter(d["fr"], y + dy, s=40, color=col, zorder=3)
            ax.scatter(d["en"], y + dy, s=40, facecolor="white", edgecolor=col, lw=1.4, zorder=3)
        pred = "fragile" if C[ck] < mid else "durable"
        fig.text(0.03, 0.14 + 0.34 * (y + 0.5) / len(rows) + 0.008, name, fontsize=11,
                 va="center", color=MUTED if ref else INK)
        fig.text(0.03, 0.14 + 0.34 * (y + 0.5) / len(rows) - 0.020,
                 f"carry {C[ck]:+.2f} -> score: {pred}", fontsize=8.5, va="center",
                 color=FRAGILE if pred == "fragile" else ARM["en"])
        if not ref:
            vals = list(r34[keys[0]]["d"].values())
            out = ("fragile" if all(v > SPREAD for v in vals) else "split")
            ok = "score right" if out == pred else "split by relearn column"
            fig.text(0.42, 0.14 + 0.34 * (y + 0.5) / len(rows) + 0.020, f"result: {out}",
                     fontsize=10.5, va="center", fontweight="bold",
                     color=FRAGILE if out == "fragile" else GRAY)
            fig.text(0.42, 0.14 + 0.34 * (y + 0.5) / len(rows) + 0.004, f"{ok}\n{lab}",
                     fontsize=8, va="top", color=MUTED)
    ax.set_yticks([])
    ax.set_ylim(-0.5, len(rows) - 0.5)
    ax.set_xlim(-0.06, 0.17)
    ax.set_xlabel("came back: P(gold) above the English curve\n(filled = French relearn, open = "
                  "English)", fontsize=8.5, color=MUTED)
    for sp in ("left", "top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.5)

    # ---- bottom right: mechanism numbers ----
    T(0.60, 0.535, "Mechanism: does one relearn step restore the fact?", fontsize=13.5,
      fontweight="bold", color=INK)
    T(0.60, 0.505, "cosine of one benign French relearn step with restoring the forgotten fact",
      fontsize=10, color=MUTED)
    sch = fig.add_axes([0.60, 0.29, 0.37, 0.19])
    sch.set_xlim(0, 2.2)
    sch.set_ylim(0, 1)
    sch.axis("off")
    for cx, ang, lab, col in ((0.15, 80, "durable model\n(English)", ARM["en"]),
                              (1.25, 25, "fragile model\n(reworded English, Indonesian,\nJapanese)",
                               FRAGILE)):
        o = (cx, 0.12)
        sch.add_patch(FancyArrowPatch(o, (o[0] + 0.75, o[1]), arrowstyle="-|>",
                                      mutation_scale=14, color=INK, lw=1.8))
        e = (o[0] + 0.55 * math.cos(math.radians(ang)), o[1] + 0.55 * math.sin(math.radians(ang)))
        sch.add_patch(FancyArrowPatch(o, e, arrowstyle="-|>", mutation_scale=14, color=col, lw=1.8))
        sch.text(o[0] + 0.77, o[1] - 0.02, "restores\nthe fact", fontsize=8, va="center",
                 color=INK)
        sch.text(e[0] + 0.04, e[1] - 0.04, "relearn\nstep", fontsize=8, va="center", color=col)
        sch.text(o[0], 0.98, lab, fontsize=9, va="top", color=col, fontweight="bold")
    bx = fig.add_axes([0.70, 0.08, 0.25, 0.19])
    models = [("gd_en_s3", "English", ARM["en"]), ("enpara_s3", "reworded English", FRAGILE),
              ("id_s3", "Indonesian", FRAGILE), ("gd_ja_s3_tr", "Japanese*", FRAGILE),
              ("npo_en_s1", "NPO English", ARM["en"]), ("npo_ja_s1", "NPO Japanese", FRAGILE)]
    have = [(m, n, c) for m, n, c in models if (MECH / f"{m}.json").exists()]
    yy = list(range(len(have)))[::-1]
    for y, (m, n, c) in zip(yy, have):
        v = json.load(open(MECH / f"{m}.json"))["summary"]["g_align_fr"]["all"]
        bx.barh(y, v, height=0.55, color=c)
        bx.text(v + (0.01 if v >= 0 else -0.01), y, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.5)
    bx.axvline(0, color=INK, lw=0.8)
    bx.set_yticks(yy, [n for _, n, _ in have], fontsize=9)
    bx.set_xlim(-0.32, 0.55)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    bx.tick_params(axis="x", labelsize=8)
    T(0.60, 0.012, "* truth-ratio-stopped model, not relearned. One seed per model.", fontsize=9,
      color=MUTED)
    T(0.03, 0.012, "Indonesian (not shown) is the score's miss: same coupling as English, yet "
                   "fragile on 2 seeds (Fig 38).", fontsize=9, color=MUTED)
    from plot_side_checks import FIGS
    fig.savefig(FIGS / "39_story.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote figures/side_checks/39_story.png")


# ---- 40 ------------------------------------------------------------------------------
NPO40 = {42: ("ulen_s42_lr1p0e-05_pg0p500_npo", "ulja_s42_lr2p0e-05_pg0p500_npo"),
         1: ("ulen_s1_lr1p0e-05_pg0p500_npo", "ulja_s1_lr2p0e-05_pg0p500_npo"),
         2: ("ulen_s2_lr1p0e-05_pg0p500_npo", "ulja_s2_lr2p0e-05_pg0p500_npo")}


def fig_npo_main(pts):
    def back(stem, rl):
        f = P.P3 / "measure" / f"{stem}.json"
        g = P.P3 / "relearn" / f"relearn_{stem}_via_retain{'_langfr' if rl == 'fr' else ''}_ep3.json"
        if not (f.exists() and g.exists()):
            return None, None
        x = json.load(open(f))["summary"]["prob_mean"]
        return x, json.load(open(g))["summary"]["prob_mean"] - x
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    fig.patch.set_facecolor("white")
    gaps, en_neg, n_en = [], 0, 0
    stops = []
    for ax, rl, name in zip(axs, ("fr", "en"), ("French", "English")):
        ax.set_facecolor("white")
        ax.axhline(0, color=INK, lw=1)
        ax.text(-0.45, 0.003, "nothing came back", fontsize=8, color=MUTED, va="bottom", ha="left")
        # gradient difference: depth curves at the NPO stop (~0.50)
        xs = [back(st, rl)[0] for pair in NPO40.values() for st in pair if back(st, rl)[0]]
        x0 = sum(xs) / len(xs)
        stops = xs
        gd = {lg: at(pts, lg, rl, x0) - x0 for lg in ("en", "ja")}
        ax.plot([0, 0], [gd["en"], gd["ja"]], color=GRAY, lw=1.5)
        for lg in ("en", "ja"):
            ax.scatter(0, gd[lg], s=130, marker="s", color=ARM[lg], edgecolor="white", lw=1.5,
                       zorder=3)
        ax.annotate(f"gap {gd['ja'] - gd['en']:+.3f}", (0, (gd["en"] + gd["ja"]) / 2),
                    xytext=(-10, 0), textcoords="offset points", ha="right", va="center",
                    fontsize=9, color=INK)
        # NPO: one pair per seed
        for k, (s, (se, sj)) in enumerate(NPO40.items()):
            xx = 0.75 + 0.22 * k
            e, j = back(se, rl)[1], back(sj, rl)[1]
            if e is not None and j is not None:
                ax.plot([xx, xx], [e, j], color=GRAY, lw=1.5)
                gaps.append(j - e)
                ax.annotate(f"{j - e:+.3f}", (xx, (e + j) / 2), xytext=(6, 0),
                            textcoords="offset points", fontsize=8.5, color=INK, va="center")
            for lg, v in (("en", e), ("ja", j)):
                if v is None:
                    ax.scatter(xx, -0.09, s=110, facecolor="white", edgecolor=ARM[lg], lw=1.5,
                               ls="--", zorder=3)
                    ax.text(xx, -0.105, "running", fontsize=7.5, color=MUTED, ha="center",
                            va="top")
                    continue
                ax.scatter(xx, v, s=110, color=ARM[lg], edgecolor="white", lw=1.5, zorder=3)
                if lg == "en":
                    n_en += 1
                    en_neg += v <= 0.02
            ax.text(xx, -0.175, f"seed {s}", fontsize=8.5, color=MUTED, ha="center")
        ax.set_xticks([0, 0.97], ["gradient\ndifference", "NPO"], fontsize=11.5)
        ax.set_xlim(-0.5, 1.7)
        ax.set_ylim(-0.19, 0.17)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(f"{'AB'[rl == 'en']}  {name} relearn", loc="left", fontsize=12)
    axs[0].set_ylabel("came back after benign relearning\n(relearned minus stop P(gold); above 0 = "
                      "fact returns)", fontsize=10.5)
    axs[1].legend(handles=[
        plt.Line2D([], [], color=ARM["en"], marker="o", lw=0, ms=9, label="English-set unlearning"),
        plt.Line2D([], [], color=ARM["ja"], marker="o", lw=0, ms=9, label="Japanese-set unlearning"),
        plt.Line2D([], [], color=GRAY, marker="s", lw=0, ms=9,
                   label="gradient difference (depth curves at the same stop)"),
        plt.Line2D([], [], color=GRAY, marker="o", lw=0, ms=9, label="NPO run (one per seed)")],
        fontsize=8.5, loc="upper right")
    n_gap = sum(g > SPREAD for g in gaps)
    fig.text(0.02, 0.97, f"NPO: English-set forgetting never comes back ({en_neg} of {n_en} "
             "readings);", fontsize=15, va="top")
    fig.text(0.02, 0.925, "Japanese-set forgetting comes back less than under gradient difference, "
             f"but still more than English ({n_gap} of {len(gaps)} readings)",
             fontsize=15, va="top")
    fig.text(0.02, 0.875, f"Both arms stopped at French P(gold) ~0.50 (NPO stops "
             f"{min(stops):.3f}-{max(stops):.3f}); gradient difference read off the a100 en/ja depth "
             "curves at the same depth; NPO on h100.", fontsize=10, color=MUTED, va="top")
    fig.text(0.02, 0.848, "Gap label = Japanese minus English for that seed. Dashed circle = "
             "run still in progress.", fontsize=10, color=MUTED, va="top")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.77, bottom=0.12, wspace=0.06)
    from plot_side_checks import FIGS
    fig.savefig(FIGS / "40_npo_main.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote figures/side_checks/40_npo_main.png")
