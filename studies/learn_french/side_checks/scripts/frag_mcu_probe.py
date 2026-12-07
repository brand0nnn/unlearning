"""Two published relearning-robustness diagnostics on the kept unlearned (and relearned) models.

    python studies/learn_french/side_checks/scripts/frag_mcu_probe.py \
        --theta-l experiments/tofu_learn_full_full_qwen3-8b_fr \
        --model gd_en_s3=experiments/side_checks/plan3/ulen_s3_lr5p0e-06_tr0p828[:<theta_r>] ... \
        --out results/plan3/mechanism/frag_mcu.json

Pre-registered in preregistration_plan6.json "frag_mcu_probe" (recorded before this script ran).

WHY. Our own whole-parameter cosines (rho1/rho2/rho3, mechanism_probes.py) did not separate the
durable English model from the fragile ones under gradient difference. Two recent papers give
STRUCTURED accounts of which unlearning edits survive relearning:

FRAG (arXiv 2608.25429, Sec 3.2, Eqs 2-5). For a linear layer the gradient of W_ij carries the
  input activation x_j, so an edit on weights whose input channels fire on forget data but not on
  the relearn (retain) data is inert under retain-only relearning. Per decoder linear
  (q,k,v,o,gate,up,down), with W0 = theta_L, Delta W = theta_u - theta_L, x^f_j / x^r_j the RMS
  input activation of channel j on forget / retain calibration text (at theta_L):
      F_ij = |W0_ij| x^f_j / (x^r_j + eps),   R_ij = |W0_ij| x^r_j / (x^f_j + eps),   D = (Delta W)^2
      A_f = cos(F, D), A_r = cos(R, D) over all selected linears;   FRAG = A_f - A_r  (gamma = 1).
  Forget calibration = the 40 French forget facts (the measured target); retain calibration = the
  relearn sets, rows 0-255 of retain99_fr and retain99_en (as relearn.py feeds them), one FRAG per
  relearn language R. eps = 1e-6. RMS instead of a summed norm: a global rescale of x^f or x^r
  rescales F or R uniformly and leaves the cosines unchanged (up to eps).

Minor components (arXiv 2605.11685, Sec 3.1, Eqs 5-6, 9-11). Unlearning moves representations
  mostly along the dominant (high-variance) PCs of the forget representations, and relearning
  undoes changes along those quickly; changes along minor PCs survive. Per decoder layer, h = the
  MLP output (down_proj output) at the 40 French forget answers' predicting positions (as s_f).
  PCA basis v_k from theta_L (centred, Eq 9-10). With Delta_u = h_u - h_L:
      dominant share(K) = sum_tok sum_{k<=K} <Delta_u, v_k>^2 / sum_tok |Delta_u|^2
  (energy form of Eq 5; K in 1,4,16,64; PRIMARY K = 16). The PCA spans at most N-1 directions
  (N answer tokens < d), the rest is reported as the "null" share. Recovery per bucket B
  (top-K, rest of the span, null, all), with Delta_ur = h_u - h_r:
      recovery(B) = sum_tok <P_B Delta_u, P_B Delta_ur> / sum_tok |P_B Delta_u|^2
  (projection-weighted form of Eq 6: 1 = relearning undid the change along B, 0 = untouched).
  Layers are pooled energy-weighted; per-layer values are stored.

Deviations from the papers (stated): FRAG and the PCA use our French forget facts as the forget
calibration set (what we measure), not the unlearning-language text; the MCU statistic uses
energy (squared projections) instead of absolute values, and a projection-weighted recovery,
to avoid near-zero denominators per component; relearning is benign (retain-only), which the
MCU paper did not test.

The model is held in fp32 on the GPU (as mechanism_probes.py); state dicts on the CPU.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mechanism_probes as mp  # noqa: E402  (also puts the repo root on sys.path)
import torch  # noqa: E402

EPS = 1e-6
KS = (1, 4, 16, 64)
K_PRIMARY = 16
LINEARS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def linear_modules(model):
    """{parameter name of the weight: module} for every decoder-layer linear."""
    return {f"{n}.weight": m for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in LINEARS
            and ".layers." in n}


@torch.no_grad()
def channel_rms(model, seqs):
    """{weight name: RMS over all tokens of each INPUT channel of that linear} (CPU float64)."""
    dev = next(model.parameters()).device
    mods = linear_modules(model)
    acc = {n: torch.zeros(m.in_features, dtype=torch.float64, device=dev) for n, m in mods.items()}

    def hook(n):
        def f(mod, inp):
            x = inp[0].reshape(-1, inp[0].shape[-1])
            acc[n].add_(x.double().pow(2).sum(0))
        return f
    hs = [m.register_forward_pre_hook(hook(n)) for n, m in mods.items()]
    n_tok = 0
    try:
        for ids in seqs:
            model(ids[None].to(dev))
            n_tok += ids.numel()
    finally:
        for h in hs:
            h.remove()
    return {n: (a / n_tok).sqrt().cpu() for n, a in acc.items()}


def frag_records(theta_l, theta_u, xf, xr, dev):
    """Per linear: dot(F,D), |F|^2, dot(R,D), |R|^2, |D|^2 (float64), so any grouping can be
    recomputed offline. F_ij = |W0_ij| rf_j, so dot(F,D) = sum_j rf_j sum_i |W0_ij| D_ij."""
    rec = {}
    for n in xf:
        w0 = theta_l[n].to(dev, torch.float64)
        d = (theta_u[n].to(dev, torch.float64) - w0).pow_(2)
        a = w0.abs()                                    # not in place: .to() may alias theta_l
        f_in, r_in = xf[n].to(dev), xr[n].to(dev)
        rf = f_in / (r_in + EPS)
        rr = r_in / (f_in + EPS)
        col_ad = (a * d).sum(0)
        col_a2 = a.pow(2).sum(0)
        rec[n] = {"FD": float((rf * col_ad).sum()), "F2": float((rf.pow(2) * col_a2).sum()),
                  "RD": float((rr * col_ad).sum()), "R2": float((rr.pow(2) * col_a2).sum()),
                  "D2": float(d.pow(2).sum())}
        del w0, d, a
    return rec


def frag_of(rec, names=None):
    keys = [k for k in rec if names is None or k in names]
    s = {f: sum(rec[k][f] for k in keys) for f in ("FD", "F2", "RD", "R2", "D2")}
    if not keys or s["D2"] <= 0:
        return {"A_f": float("nan"), "A_r": float("nan"), "FRAG": float("nan")}
    a_f = s["FD"] / math.sqrt(s["F2"] * s["D2"])
    a_r = s["RD"] / math.sqrt(s["R2"] * s["D2"])
    return {"A_f": a_f, "A_r": a_r, "FRAG": a_f - a_r}


@torch.no_grad()
def mlp_outputs(model, enc):
    """{layer: [N, d] float32 CPU} MLP outputs at the positions predicting each answer token."""
    dev = next(model.parameters()).device
    layers = model.model.layers
    cur, buf = {}, {k: [] for k in range(len(layers))}

    def hook(k):
        def f(mod, inp, out):
            cur[k] = out
        return f
    hs = [l.mlp.register_forward_hook(hook(k)) for k, l in enumerate(layers)]
    try:
        for ids, na in enc:
            model(ids[None].to(dev))
            for k in buf:
                buf[k].append(cur[k][0, -na - 1:-1].float().cpu())
    finally:
        for h in hs:
            h.remove()
    return {k: torch.cat(v) for k, v in buf.items()}


def pca_basis(h_l, dev):
    """{layer: (mean [d], V [r, d] rows = PCs in decreasing variance, explained variance [r])}."""
    out = {}
    for k, h in h_l.items():
        x = h.to(dev, torch.float64)
        mu = x.mean(0)
        _, s, vh = torch.linalg.svd(x - mu, full_matrices=False)
        r = int((s > s[0] * 1e-10).sum())
        out[k] = (mu.cpu(), vh[:r].cpu(), (s[:r] ** 2).cpu())
    return out


def change_stats(h_l, h_u, basis, dev, h_r=None):
    """Dominant shares (and, with h_r, recoveries) per layer plus energy-pooled totals."""
    per_layer, pooled = [], {}

    def add(key, num, den):
        n0, d0 = pooled.get(key, (0.0, 0.0))
        pooled[key] = (n0 + num, d0 + den)
    for k in sorted(h_l):
        mu, v, _ = basis[k]
        v = v.to(dev)
        du = (h_u[k] - h_l[k]).to(dev, torch.float64)
        pu = du @ v.T                                   # [N, r] coefficients on the PCs
        e = pu.pow(2).sum(0)                            # energy per PC
        tot = float(du.pow(2).sum())
        span = float(e.sum())
        m = (mu / mu.norm()).to(dev, torch.float64)
        row = {"layer": k, "total": tot, "null_share": (tot - span) / tot if tot else float("nan"),
               "mean_dir_share": float((du @ m).pow(2).sum()) / tot if tot else float("nan")}
        for K in KS:
            num = float(e[:K].sum())
            row[f"dominant_share_{K}"] = num / tot if tot else float("nan")
            add(f"dominant_share_{K}", num, tot)
        add("null_share", tot - span, tot)
        add("mean_dir_share", float((du @ m).pow(2).sum()), tot)
        if h_r is not None:
            dur = (h_u[k] - h_r[k]).to(dev, torch.float64)
            pur = dur @ v.T
            du_null, dur_null = du - pu @ v, dur - pur @ v
            buckets = {f"top{K_PRIMARY}": (pu[:, :K_PRIMARY], pur[:, :K_PRIMARY]),
                       f"rest_of_span": (pu[:, K_PRIMARY:], pur[:, K_PRIMARY:]),
                       "null": (du_null, dur_null), "all": (du, dur)}
            for b, (x, y) in buckets.items():
                num, den = float((x * y).sum()), float(x.pow(2).sum())
                row[f"recovery_{b}"] = num / den if den else float("nan")
                add(f"recovery_{b}", num, den)
            for K in KS:
                if K == K_PRIMARY:
                    continue                            # already added as a bucket
                num, den = float((pu[:, :K] * pur[:, :K]).sum()), float(pu[:, :K].pow(2).sum())
                add(f"recovery_top{K}", num, den)
        per_layer.append(row)
    summary = {key: (n / d if d else float("nan")) for key, (n, d) in pooled.items()}
    return summary, per_layer


def parse_model(s):
    label, rest = s.split("=", 1)
    u, _, r = rest.partition(":")
    return label, u, (r or None)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--theta-l", required=True)
    ap.add_argument("--model", action="append", required=True,
                    help="label=theta_u[:theta_r] (absolute paths); repeatable")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-relearn-rows", type=int, default=mp.N_RELEARN_ROWS)
    ap.add_argument("--max-facts", type=int, default=None, help="smoke tests only")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.utils.logging_utils import load_config
    cfg = load_config()
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; move it aside to re-run")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])      # never the checkpoint's
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731

    theta_l = mp.load_state(args.theta_l)
    model = AutoModelForCausalLM.from_pretrained(args.theta_l, torch_dtype=torch.float32).to(dev)
    model.eval()
    mp.check_names(model, theta_l, "theta_L")
    facts = mp.load_probe(cfg)[:args.max_facts]
    enc = mp.encode_probe(tok, facts)
    seqs_f = [ids for ids, _ in enc]
    seqs_r = {R: [torch.tensor(it["input_ids"]) for it in mp.encode_relearn(
        tok, mp.load_relearn_rows(cfg, R, args.n_relearn_rows), cfg["model"]["max_seq_length"])]
        for R in ("fr", "en")}
    xf = channel_rms(model, seqs_f)
    xr = {R: channel_rms(model, s) for R, s in seqs_r.items()}
    h_l = mlp_outputs(model, enc)
    basis = pca_basis(h_l, dev)
    gr = mp.groups(list(xf), len(model.model.layers))
    ev = {k: (b[2][:64] / b[2].sum()).tolist() for k, b in basis.items()}
    log(f"theta_L done: {len(enc)} facts, {sum(len(s) for s in seqs_f)} forget tokens, "
        f"N answer positions {h_l[0].shape[0]}, PCA rank layer 0 {basis[0][1].shape[0]}")

    res = {"_README": __doc__, "theta_l": args.theta_l, "eps": EPS, "Ks": KS,
           "K_primary": K_PRIMARY, "n_facts": len(enc),
           "n_relearn_rows": {R: len(s) for R, s in seqs_r.items()},
           "explained_variance_top64": ev,
           "versions": {"torch": torch.__version__,
                        "transformers": __import__("transformers").__version__},
           "models": {}}
    for spec in args.model:
        label, pu, pr = parse_model(spec)
        sd_u = mp.load_state(pu)
        mp.check_names(model, sd_u, label)
        frag = {}
        for R in ("fr", "en"):
            rec = frag_records(theta_l, sd_u, xf, xr[R], dev)
            frag[R] = {"summary": {g: frag_of(rec, names) for g, names in gr.items()},
                       "per_tensor": rec}
        mp.set_weights(model, sd_u)
        h_u = mlp_outputs(model, enc)
        del sd_u
        h_r = None
        if pr:
            sd_r = mp.load_state(pr)
            mp.check_names(model, sd_r, label + " theta_r")
            mp.set_weights(model, sd_r)
            h_r = mlp_outputs(model, enc)
            del sd_r
        mcu, mcu_layers = change_stats(h_l, h_u, basis, dev, h_r)
        res["models"][label] = {"theta_u": pu, "theta_r": pr, "frag": frag,
                                "mcu": mcu, "mcu_per_layer": mcu_layers}
        log(f"{label}: FRAG fr {frag['fr']['summary']['all']['FRAG']:+.4f} "
            f"en {frag['en']['summary']['all']['FRAG']:+.4f} | dominant share K=16 "
            f"{mcu['dominant_share_16']:.3f}" + (f" | recovery top16 {mcu['recovery_top16']:.3f} "
                                                  f"rest {mcu['recovery_rest_of_span']:.3f} "
                                                  f"null {mcu['recovery_null']:.3f}" if h_r else ""))
        tmp = out_path.with_suffix(".json.tmp")         # rewrite after every model (wall kill)
        json.dump(res, open(tmp, "w"))
        tmp.replace(out_path)
    mp.set_weights(model, theta_l)
    log(f"wrote {out_path}")


if __name__ == "__main__":
    main()
