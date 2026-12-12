"""Per-fact relearning coupling (preregistration_plan6.json "per_fact_coupling").

    python per_fact_coupling.py --theta-l <fr_ft> --theta-u <kept unlearned model> \
        --label id_s3 --out results/plan3/coupling_pf/id_s3.json [--max-facts N] [--n-relearn-rows N]

QUESTION (language-free). The model-level "pull" g_align (mechanism_probes.py) separates durable
from fragile models 10 of 10. Is that a FACT-level law? Tangent-kernel account (relearning-aware
KG unlearning, arXiv 2610.31075; benign relearning by gradient alignment, Yoon et al. arXiv
2602.03379): one relearn step on data R moves the log p of forgotten fact i by
-eta * grad s_i . grad L_R, so a fact comes back in proportion to its coupling with the relearn
data at the unlearned model. "Measure, Don't Optimize" (arXiv 2608.11408) found a different
signal (accessibility) predicts recovery per model but not per fact.

PER FACT i (French probe, measure_fr's format, mean per-token answer log p s_i):
  k_R(theta)   = grad s_i(theta) . (-grad L_R(theta))           first-order rise per unit step
  c_R(theta)   = k_R / (|grad s_i| |grad L_R|)                  cosine (pre-registered primary)
  at theta = theta_u and theta = theta_L, R in {fr, en} (L_R = mean answer-token NLL over rows
  0..N-1 of retain99_R, exactly as relearn.py feeds it; mechanism_probes.loss_R).
  direct_i     = grad s_i(theta_L) . Delta_u / (s_i(theta_u) - s_i(theta_L)): share of fact i's
                 actual drop that a first-order step along Delta_u = theta_u - theta_L explains.
Every dot is also kept per layer third so groupings can be redone offline.

MEMORY. fp32 model on the GPU (~32 GB) + its grads (~32 GB); grad L_fr, grad L_en and Delta_u
parked on the GPU in bf16 (~16 GB each): ~112 GB, so an H200. Dots are chunked float64.
Pure inference + (2 + n_facts) gradients per theta: minutes.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

_r = Path(__file__).resolve()
while _r != _r.parent and not (_r / "src").is_dir():
    _r = _r.parent
sys.path.insert(0, str(_r))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import mechanism_probes as MP  # noqa: E402  (data loading, encoders, loss_R, weights, _dot)

LANGS_R = ("fr", "en")
PARK = torch.bfloat16        # dtype for parked vectors (the unit test sets float64)


def layer_of(n):
    parts = n.split(".")
    return int(parts[parts.index("layers") + 1]) if "layers" in parts else None


def block_of(n, n_layers):
    L = layer_of(n)
    if L is None:
        return "other"
    t = n_layers // 3
    return f"L{(L // t) * t}-{min((L // t) * t + t, n_layers) - 1}"


def fact_logp(model, ids, na, backward=False):
    dev = next(model.parameters()).device
    with torch.set_grad_enabled(backward):
        lg = model(ids[None].to(dev)).logits[0]
        v = F.log_softmax(MP.up(lg[-na - 1:-1]), -1).gather(1, ids[-na:].to(dev)[:, None]).mean()
    if backward:
        v.backward()
    return float(v)


def dots_by_block(model, other, nl):
    """{block: (p.grad . other, |other|^2)} and total |grad|^2 by block."""
    d, g2 = {}, {}
    for n, p in model.named_parameters():
        b = block_of(n, nl)
        g = p.grad
        if g is None:
            continue
        g2[b] = g2.get(b, 0.0) + MP._dot(g, g)
        for key, vec in other.items():
            d.setdefault(key, {}).setdefault(b, 0.0)
            d[key][b] += MP._dot(g, vec[n])
    return d, g2


def relearn_grads(model, items, pad, micro):
    """grad L_R for each R, parked in bf16 on the model's device; also |grad L_R|^2 by block."""
    out, n2 = {}, {}
    nl = len(model.model.layers)
    for R in LANGS_R:
        model.zero_grad(set_to_none=True)
        MP.loss_R(model, items[R], pad, micro, backward=True)
        out[R] = {n: p.grad.detach().to(PARK) for n, p in model.named_parameters()}
        n2[R] = {}
        for n, p in model.named_parameters():
            b = block_of(n, nl)
            n2[R][b] = n2[R].get(b, 0.0) + MP._dot(p.grad, p.grad)
        model.zero_grad(set_to_none=True)
    return out, n2


def per_fact_pass(model, enc, others, log, tag):
    """For each fact: s_i, and dots of grad s_i with every vector in `others`, by block."""
    nl = len(model.model.layers)
    rows = []
    t0 = time.time()
    for i, (ids, na) in enumerate(enc):
        model.zero_grad(set_to_none=True)
        s = fact_logp(model, ids, na, backward=True)
        d, g2 = dots_by_block(model, others, nl)
        rows.append({"s": s, "dot": d, "g2": g2})
        if i % 10 == 0:
            log(f"  [{tag}] fact {i}: s {s:.3f} ({time.time() - t0:.0f}s)")
    model.zero_grad(set_to_none=True)
    return rows


def tot(x):
    return sum(x.values())


def run(model, tok, cfg, theta_l, theta_u, max_facts=None, n_rows=MP.N_RELEARN_ROWS, micro=4,
        log=print):
    t0 = time.time()
    dev = next(model.parameters()).device
    MP.check_names(model, theta_l, "theta_L")
    MP.check_names(model, theta_u, "theta_u")
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    facts = MP.load_probe(cfg)
    if max_facts:
        facts = facts[:max_facts]
    enc = MP.encode_probe(tok, facts)
    items = {R: MP.encode_relearn(tok, MP.load_relearn_rows(cfg, R, n_rows),
                                  cfg["model"]["max_seq_length"]) for R in LANGS_R}
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    dt = next(model.parameters()).dtype

    # Delta_u = theta_u - theta_L, bf16 on the device
    delta = {n: (theta_u[n].to(dev, dt) - theta_l[n].to(dev, dt)).to(PARK)
             for n, _ in model.named_parameters()}
    out = {"n_facts": len(enc), "n_relearn_rows": {R: len(v) for R, v in items.items()}}

    for tag, sd in (("L", theta_l), ("u", theta_u)):
        MP.set_weights(model, sd)
        gR, n2 = relearn_grads(model, items, pad, micro)
        others = dict(gR)
        if tag == "L":
            others["delta"] = delta
        rows = per_fact_pass(model, enc, others, log, tag)
        out[tag] = {"gR_norm2": n2, "rows": rows}
        del gR, others
        torch.cuda.empty_cache()
        log(f"[theta_{tag}] done ({time.time() - t0:.0f}s)")
    del delta

    # ---- per-fact summary ---------------------------------------------------------------
    pf = []
    for i in range(len(enc)):
        rec = {"i": i}
        for tag in ("L", "u"):
            r = out[tag]["rows"][i]
            rec[f"s_{tag}"] = r["s"]
            g = math.sqrt(tot(r["g2"]))
            for R in LANGS_R:
                # stored dot is grad s_i . (+grad L_R); coupling uses -grad L_R
                k = -tot(r["dot"][R])
                nR = math.sqrt(tot(out[tag]["gR_norm2"][R]))
                rec[f"k_{R}_{tag}"] = k
                rec[f"c_{R}_{tag}"] = k / (g * nR) if g > 0 and nR > 0 else float("nan")
        ds = rec["s_u"] - rec["s_L"]
        lin = tot(out["L"]["rows"][i]["dot"]["delta"])
        rec["direct"] = lin / ds if ds != 0 else float("nan")
        pf.append(rec)
    out["per_fact"] = pf
    out["seconds"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--theta-l", required=True)
    ap.add_argument("--theta-u", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-facts", type=int, default=None)
    ap.add_argument("--n-relearn-rows", type=int, default=MP.N_RELEARN_ROWS)
    ap.add_argument("--micro-batch", type=int, default=4)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.utils.logging_utils import load_config
    cfg = load_config()
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; move it aside to re-run")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])   # never the checkpoint's
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.time()
    sd_l, sd_u = MP.load_state(args.theta_l), MP.load_state(args.theta_u)
    print(f"state dicts on CPU ({time.time() - t0:.0f}s)", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.theta_l, torch_dtype=torch.float32).to("cuda")
    res = run(model, tok, cfg, sd_l, sd_u, args.max_facts, args.n_relearn_rows, args.micro_batch,
              log=lambda s: print(s, flush=True))
    res = {"label": args.label, "theta_l": args.theta_l, "theta_u": args.theta_u,
           "_README": __doc__, **res}
    tmp = out_path.with_suffix(".json.tmp")
    json.dump(res, open(tmp, "w"))
    tmp.replace(out_path)
    for r in res["per_fact"][:5]:
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
