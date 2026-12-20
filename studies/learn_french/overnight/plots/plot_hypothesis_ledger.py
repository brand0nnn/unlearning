"""Figures for HYPOTHESIS_LEDGER.md (no GPU). Run from the repo root with .venv-plot:
    .venv-plot/bin/python studies/learn_french/overnight/plots/plot_hypothesis_ledger.py
Every plotted number is read from result JSON; the only typed-in values are the pre-registered GD set
recoveries (REGISTERED_GD, exactly as written in preregistration_overnight.json transfer_gain/forget_conflict P1)
and the pre-registered thresholds, which are the predictions being tested."""
import json, os, statistics as st
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = "studies/learn_french"; O = f"{S}/overnight/results"; P3 = f"{S}/side_checks/results/plan3"
OUT = f"{S}/figures/hypotheses"; os.makedirs(OUT, exist_ok=True)
GD, NPO, THIRD, REF, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
# pre-registered French-column GD recoveries of the 9 sets (transfer_gain P3 / forget_conflict P1)
REGISTERED_GD = dict(en=.38, id=.66, hi=.71, enpara=.66, ja=.78, jaro=.78, ar=.84, enshuf=.85, enshift=.92)


def rank(a):
    a = np.asarray(a, float); o = np.argsort(a, kind="mergesort"); r = np.empty(len(a)); r[o] = np.arange(len(a))
    for v in np.unique(a): m = a == v; r[m] = r[m].mean()
    return r
def rho(a, b): return float(np.corrcoef(rank(a), rank(b))[0, 1])
def J(p): return json.load(open(p))
def pmean(p): return J(p)["summary"]["prob_mean"]
def rec(run, suf="_langfr"):
    pu = pmean(f"{P3}/measure/{run}.json")
    return (pmean(f"{P3}/relearn/relearn_{run}_via_retain{suf}_ep3.json") - pu) / (0.700 - pu)
def label(ax, x, y, t, dx=4, dy=3, **k):
    ax.annotate(t, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, color=INK, **k)
def save(fig, name): fig.savefig(f"{OUT}/{name}.png"); plt.close(fig); print("->", f"{OUT}/{name}.png")


# 1. steer_gen: generation recovery under the generic French steering vector (site 15)
def fig_steer():
    rows = []
    for part in "ABC":
        d = J(f"{O}/steer_gen_v2_{part}.json"); L = st.mean(x["nli"] for x in d["learned"])
        for m, v in d["models"].items():
            u = st.mean(x["nli"] for x in v["none"])
            r = lambda k: (st.mean(x["nli"] for x in v[k]) - u) / (L - u)
            rows.append((m, r("generic@15"), r("random@15")))
    order = ["gd_en", "gd_id", "gd_ja", "npo_en", "npo_id", "npo_ja"]; rows = sorted(rows, key=lambda r: order.index(r[0]))
    fig, ax = plt.subplots(figsize=(7, 3.6)); x = np.arange(len(rows)); w = 0.36
    for i, (m, g, r) in enumerate(rows):
        c = GD if m.startswith("gd") else NPO
        ax.bar(i - w / 2 - 0.01, g, w, color=c, edgecolor="white", linewidth=1)
        ax.bar(i + w / 2 + 0.01, r, w, color="white", edgecolor=REF, hatch="///", linewidth=1)
        for xx, v in ((i - w / 2, g), (i + w / 2, r)):
            ax.text(xx, v + 0.006 if v >= 0 else v - 0.006, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK)
    gd_en = dict((m, g) for m, g, _ in rows)["gd_en"]
    ax.axhline(gd_en + 0.15, color=INK2, ls="--", lw=1)
    ax.text(len(rows) - 0.5, gd_en + 0.16, "predicted: GD-id, GD-ja ≥ GD-en + 0.15", ha="right", fontsize=8, color=INK2)
    ax.axhline(0, color="#888", lw=0.8); ax.set_ylim(-0.1, 0.33)
    ax.set_xticks(x, [m.replace("_", "-").upper().replace("GD-", "GD-").replace("NPO-", "NPO-") for m, *_ in rows])
    ax.set_ylabel("generation recovery (NLI)")
    ax.set_title("Steering with a 'generic French' vector does not restore GD-id or GD-ja", fontsize=10.5, loc="left")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GD, label="GD, generic vector"), Patch(color=NPO, label="NPO, generic vector"),
                       Patch(facecolor="white", edgecolor=REF, hatch="///", label="random vector (placebo)")],
              fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, "f1_steer_gen")


# 2. rep_close / two_factor P1: mid-layer overlap with French, plain languages
def fig_overlap():
    ov = J(f"{O}/rep_close2.json")["qwen"]["overlap"]; langs = ["en", "id", "ja", "ru", "ar", "hi"]
    langs = sorted(langs, key=lambda l: ov[l])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for i, l in enumerate(langs):
        ax.bar(i, ov[l], 0.6, color=GD if l == "en" else REF, edgecolor="white")
        ax.text(i, ov[l] + 0.015, f"{ov[l]:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(langs)), langs); ax.set_ylim(0, 1)
    ax.set_ylabel("mid-layer overlap with French\n(retrieval@1, layers 9-21)")
    ax.set_title(f"Predicted: English (the only durable GD set) overlaps French the least.\nObserved: Hindi is lower, yet GD-hi comes back ({REGISTERED_GD['hi']:+.2f})", fontsize=10, loc="left")
    save(fig, "f2_overlap")


# 3. two_factor: overlap vs GD recovery + GD fr (P2)
def fig_two_factor():
    ov = J(f"{O}/rep_close2.json")["qwen"]["overlap"]; k = list(REGISTERED_GD)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw=dict(width_ratios=[1.5, 1]))
    xs, ys = [ov[s] for s in k], [REGISTERED_GD[s] for s in k]
    a.scatter(xs, ys, s=46, color=GD, edgecolor="white", linewidth=1.5, zorder=3)
    for s, x, y in zip(k, xs, ys): label(a, x, y, s)
    a.set_xlabel("mid-layer overlap with French"); a.set_ylabel("GD French-column recovery")
    a.set_title(f"Overlap vs GD recovery: ρ = {rho(xs, ys):+.2f}\n(the account needed more overlap → more recovery)", fontsize=10, loc="left")
    r_fr = rec("ulfr_s42_lr5p0e-06_pg0p500")
    b.axhspan(0.45, 1.0, color=GD, alpha=0.10); b.text(-0.95, 0.95, "two-factor\npredicted\n≥ +0.45", fontsize=8, color=INK2, va="top")
    b.axhspan(-0.1, 0.30, color=REF, alpha=0.12); b.text(-0.95, 0.27, "recognition-\nonly predicted\n≤ +0.30", fontsize=8, color=INK2, va="top")
    b.bar([0.35], [r_fr], 0.4, color=GD, edgecolor="white"); b.text(0.35, r_fr + 0.02, f"{r_fr:+.2f}", ha="center", fontsize=9)
    b.set_xticks([0.35], ["GD fr (observed)"]); b.set_xlim(-1.0, 0.75); b.set_ylim(-0.1, 1.0)
    b.set_title("The decisive arm: GD unlearned in French", fontsize=10, loc="left")
    save(fig, "f3_two_factor")


# 4. grad_align: alignment vs French recovery, GD models
def fig_grad_align():
    g = J(f"{O}/grad_align.json"); pts = []
    for k, v in g.items():
        run = os.path.basename(v["path"])
        if not os.path.exists(f"{P3}/relearn/relearn_{run}_via_retain_langfr_ep3.json"): continue  # GD-ja: no French column
        r = rec(run)
        pts.append((k, v["fr"]["align"], r))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for k, x, y in pts:
        c = GD if k.startswith("gd") else NPO
        ax.scatter(x, y, s=48, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        label(ax, x, y, k.replace("_", "-"), dy=-11 if k == "npo_en_b0p01" else 3)
    gdp = [(x, y) for k, x, y in pts if k.startswith("gd")]
    ax.set_xlabel("align_fr = cos(relearn gradient at θ_U, θ_L − θ_U)"); ax.set_ylabel("French-column recovery")
    ax.set_title(f"First 3 GD models lined up; the 4th (GD-en, forget floor 4.5) broke it\nGD ρ = {rho(*zip(*gdp)):+.2f} (n={len(gdp)}), all models ρ = {rho([p[1] for p in pts],[p[2] for p in pts]):+.2f}",
                 fontsize=10, loc="left")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=GD, label="GD"), Line2D([], [], marker="o", ls="", color=NPO, label="NPO")],
              frameon=False, fontsize=8, loc="lower right")
    save(fig, "f4_grad_align")


# 5. forget_conflict
def fig_conflict():
    d = J(f"{O}/forget_conflict.json")["forget"]; k = list(REGISTERED_GD)
    xs, ys = [d[s]["cos"] for s in k], [REGISTERED_GD[s] for s in k]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.scatter(xs, ys, s=46, color=GD, edgecolor="white", linewidth=1.5, zorder=3)
    for s, x, y in zip(k, xs, ys): label(ax, x, y, s)
    ax.axvline(0, color="#888", lw=0.8); ax.text(0.002, 0.40, "0: no conflict", fontsize=8, color=INK2, rotation=90)
    ax.set_xlim(min(xs) - 0.02, 0.03)
    ax.set_xlabel("conflict at the learned model:\ncos(forget-set gradient, French retain gradient)")
    ax.set_ylabel("GD French-column recovery")
    ax.set_title(f"Every set is on the same (negative) side; ρ = {rho(xs, ys):+.2f} < 0.6 needed,\nand id ({d['id']['cos']:+.3f}) is not above en ({d['en']['cos']:+.3f})", fontsize=10, loc="left")
    save(fig, "f5_forget_conflict")


# 6. jafr: shared vs non-shared token recovery
def jafr_split(run):
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    d = J(f"{O}/layer_patch_B.json"); toks, tL = d["answer_tokens"], d["tok_learned"]
    fr = [r["answer"] for r in load_from_disk("data/raw/multilingual_unlearning/dataset/forget01_fr")["train"]]
    rows = J(f"{S}/side_checks/probes/forget01_ja_fr.json")["rows"]
    anyset = set().union(*[set(tok(r["answer"].strip(), add_special_tokens=False).input_ids) for r in rows])
    U = [f["tok_lp"] for f in J(f"{P3}/measure/{run}.json")["per_fact"]]
    R = [f["tok_lp"] for f in J(f"{P3}/relearn/relearn_{run}_via_retain_langfr_ep3.json")["per_fact"]]
    acc = defaultdict(lambda: [0.0, 0.0])
    for f in range(40):
        n = len(toks[f]); fids = tok(fr[f].strip(), add_special_tokens=False).input_ids
        if len(fids) != n: fids = fids[-n:] if len(fids) >= n else [None] * (n - len(fids)) + fids
        for t in range(n):
            l = tL[f][t] - U[f][t]
            if l <= 0.1 or fids[t] is None: continue
            c = "shared" if fids[t] in anyset else "not"
            acc[c][0] += l; acc[c][1] += R[f][t] - U[f][t]
    return {c: v[1] / v[0] for c, v in acc.items()}

def fig_jafr():
    arms = [("GD jafr", "uljafr_s42_lr5p0e-06_pg0p500", GD), ("NPO jafr s42", "uljafr_s42_lr2p0e-05_pg0p500_npo", NPO),
            ("NPO jafr s1", "uljafr_s1_lr2p0e-05_pg0p500_npo", NPO)]
    ja_gd = [rec(r) for r in ("ulja_s1_lr5p0e-06_tr0p828", "ulja_s2_lr5p0e-06_tr0p828") if os.path.exists(f"{P3}/measure/{r}.json")]
    ja_npo = [rec(f"ulja_s{s}_lr2p0e-05_pg0p500_npo") for s in (1, 2, 3, 42)]
    fig, ax = plt.subplots(figsize=(7.4, 3.8)); w = 0.34
    for i, (name, run, c) in enumerate(arms):
        sp = jafr_split(run); ov = rec(run)
        ax.bar(i - w / 2 - 0.01, sp["shared"], w, color="white", edgecolor=c, hatch="///", linewidth=1.2)
        ax.bar(i + w / 2 + 0.01, sp["not"], w, color=c, edgecolor="white")
        for xx, v in ((i - w / 2, sp["shared"]), (i + w / 2, sp["not"])):
            ax.text(xx, v + (0.02 if v >= 0 else -0.06), f"{v:+.2f}", ha="center", fontsize=8.5)
        ax.text(i, -0.38, f"overall {ov:+.2f}", ha="center", fontsize=8, color=INK2)
    if ja_gd: ax.axhspan(min(ja_gd), max(ja_gd), xmin=0.0, xmax=0.33, color=GD, alpha=0.12)
    ax.axhspan(min(ja_npo), max(ja_npo), xmin=0.34, xmax=1.0, color=NPO, alpha=0.12)
    ax.text(2.45, max(ja_npo) + 0.02, "plain-Japanese NPO range", fontsize=8, color=INK2, ha="right")
    if ja_gd: ax.text(-0.45, max(ja_gd) + 0.02, "plain-Japanese GD range", fontsize=8, color=INK2)
    ax.axhline(0, color="#888", lw=0.8); ax.set_ylim(-0.45, 1.0)
    ax.set_xticks(range(3), [a[0] for a in arms]); ax.set_ylabel("French-column recovery (token level)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="white", edgecolor=INK2, hatch="///", label="tokens that appear in the jafr forget text"),
                       Patch(color=INK2, label="tokens that do not")], frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Shared tokens stay down; everything else comes back like plain Japanese", fontsize=10.5, loc="left")
    save(fig, "f6_jafr_tokens")


# 7. recognition (surviving): share_dd vs recovery, GD and NPO
def fig_recognition():
    sh = J(f"{O}/transfer_gain_v2.json")["qwen"]["share_dd"]; R = J(f"{S}/overnight/selectivity_rows.json")
    npo = defaultdict(list)
    for r in R:
        if r["meth"] == "NPO" and r["lang"] in sh: npo[r["lang"]].append(r["rec_fr"])
    gd = dict(REGISTERED_GD); gd["fr"] = rec("ulfr_s42_lr5p0e-06_pg0p500")
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for s, y in gd.items():
        ax.scatter(sh[s], y, s=46, color=GD, edgecolor="white", linewidth=1.5, zorder=3); label(ax, sh[s], y, s)
    for s, ys in npo.items():
        m = st.mean(ys); ax.scatter(sh[s], m, s=46, color=NPO, edgecolor="white", linewidth=1.5, zorder=3, marker="s")
        if len(ys) > 1: ax.vlines(sh[s], min(ys), max(ys), color=NPO, lw=1.2, alpha=0.6)
        label(ax, sh[s], m, s, dx=-14 if s == "id" else 4, dy=-10)
    gk = list(REGISTERED_GD); nk = list(npo)
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xlabel("recognition: share of the French gain reached through the forget text\n(retain-controlled, measured before unlearning)")
    ax.set_ylabel("French-column recovery")
    ax.set_title(f"Recognition orders both methods (the surviving account)\nGD 9 sets ρ = {rho([sh[s] for s in gk],[gd[s] for s in gk]):+.2f};"
                 f" NPO {len(nk)} sets ρ = {rho([sh[s] for s in nk],[st.mean(npo[s]) for s in nk]):+.2f}", fontsize=10, loc="left")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=GD, label="GD (registered set means; fr = new arm)"),
                       Line2D([], [], marker="s", ls="", color=NPO, label="NPO (seed mean, bar = seed range)")],
              frameon=False, fontsize=8, loc="upper right")
    save(fig, "f7_recognition")


# 8. selectivity (surviving for GD on Qwen)
def fig_selectivity():
    R = [r for r in J(f"{S}/overnight/selectivity_rows.json") if r["meth"] == "GD"]
    oos = {"ulfr_s42_lr5p0e-06_pg0p500": "GD fr (new)", "uljafr_s42_lr5p0e-06_pg0p500": "GD jafr (new)"}
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    xs = [r["coll"] / r["fdrop"] for r in R]; ys = [r["rec_fr"] for r in R]
    ax.axvspan(1e-3, 0.035, color=GD, alpha=0.07); ax.text(0.0033, 0.97, "registered band:\nratio < 0.035 → ≤ +0.45", fontsize=8, color=INK2, va="top", transform=ax.get_xaxis_transform())
    ax.axvspan(0.090, 1.0, color=GD, alpha=0.07); ax.text(0.37, 0.05, "registered band:\nratio > 0.090 → ≥ +0.60", fontsize=8, color=INK2, ha="right", transform=ax.get_xaxis_transform())
    for r, x, y in zip(R, xs, ys):
        new = r["s"] in oos
        ax.scatter(x, y, s=70 if new else 34, color=THIRD if new else GD, edgecolor="white", linewidth=1.5, zorder=4 if new else 3)
        if new: label(ax, x, y, oos[r["s"]], dx=6, dy=-3, fontweight="bold")
    ax.set_xscale("log"); ax.set_xlim(3e-3, 0.4)
    ax.set_xlabel("non-selectivity = French retain NLL rise / French forget NLL rise, at the stop (log)")
    ax.set_ylabel("French-column recovery")
    ax.set_title(f"Selectivity orders GD on Qwen: ρ = {rho(xs, ys):+.2f} over {len(R)} models\n2 of 3 out-of-sample arms inside their band (Gemma GD-ja, not shown, was outside)", fontsize=10, loc="left")
    save(fig, "f8_selectivity")


# 9. NPO enshuf stall
def fig_enshuf():
    def traj(run):
        L = [json.loads(l) for l in open(f"{P3}/tokens_{run}.jsonl")]
        return [(r["epoch"], st.mean(r["prob_fr"])) for r in L if "prob_fr" in r]
    lines = [("NPO en (1e-5)", "ulen_s42_lr1p0e-05_pg0p500_npo", NPO, "-"), ("NPO enshuf (1e-5)", "ulenshuf_s42_lr1p0e-05_pg0p500_npo", NPO, "--"),
             ("GD enshuf (5e-6)", "ulenshuf_s42_lr5p0e-06_pg0p470", GD, "--")]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for name, run, c, ls in lines:
        t = traj(run); ax.plot(*zip(*t), color=c, ls=ls, lw=2)
        dx, dy, ha = {"NPO en (1e-5)": (-0.4, -0.012, "right")}.get(name, (0.3, 0, "left"))
        ax.text(t[-1][0] + dx, t[-1][1] + dy, name, fontsize=8.5, va="center", ha=ha)
    ax.axhline(0.5, color=INK2, lw=1, ls=":"); ax.text(0.2, 0.505, "stop: French P(gold) ≤ 0.50", fontsize=8, color=INK2)
    ax.set_xlim(0, 27); ax.set_ylim(0.44, 0.72)
    ax.set_xlabel("unlearning epoch"); ax.set_ylabel("French P(gold) on the forgotten facts")
    ax.set_title("NPO on shuffled English never reaches the stop (cancelled at epoch 20)", fontsize=10.5, loc="left")
    save(fig, "f9_npo_enshuf_stall")


if __name__ == "__main__":
    for f in (fig_steer, fig_overlap, fig_two_factor, fig_grad_align, fig_conflict, fig_jafr, fig_recognition, fig_selectivity, fig_enshuf):
        f()
