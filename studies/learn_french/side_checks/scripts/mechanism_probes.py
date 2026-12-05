"""Mechanism probes for family A ("indirect route / restoring force"): rho1, rho2_R, rho3.

    python studies/learn_french/side_checks/scripts/mechanism_probes.py \
        --theta-l experiments/tofu_learn_full_full_qwen3-8b_fr \
        --theta-u experiments/side_checks/plan3/ulja_s3_lr5p0e-06_tr0p828 \
        --theta-r experiments/relearn_ulja_s3_lr5p0e-06_tr0p828_via_retain_ep3 \
        --label gd_ja_s3 --out results/plan3/mechanism/gd_ja_s3.json [--interp 0,0.25,0.5,0.75,1]

PRE-REGISTERED (preregistration_plan6.json "gd_kept_mechanism", recorded before any probe
script existed; this file implements those definitions and adds nothing to the verdict):

  s_f      mean over the 40 French forget answers of the mean per-token log p of the answer,
           teacher forced, measure_fr.py's prompt format (format_qa(question), then
           " " + answer tokenized separately -- src/evaluation/compute_logprobs.py).
  Delta_u  theta_u - theta_L, all parameters, fp32 difference of the bf16 weights.
  rho1     cos(Delta_u, -grad s_f(theta_L)). Also the linear ratio
           grad s_f(theta_L) . Delta_u / (s_f(theta_u) - s_f(theta_L)): the share of the
           actual drop in s_f that a first-order step along Delta_u explains.
  rho2_R   cos(-grad L_R(theta_u), theta_L - theta_u), R in {fr, en}; L_R = mean NLL over
           rows 0-255 of the relearn set, exactly as relearn.py feeds it (retain99_R; en =
           locuslab TOFU), built with LEARN's TofuQADataset (answer-only labels + EOS) and
           averaged over ANSWER TOKENS (token-weighted, as HF's loss is on one batch).
  rho3     cos(theta_r - theta_u, theta_L - theta_u), theta_r = the kept relearned model.

  Predictions (family A): P1 rho1(en) > rho1(ja); P2 rho2_R(ja) > rho2_R(en) for both R;
  P3 rho3(ja) > rho3(en). Verdict rules live in the pre-registration, not here.

EXPLORATORY (reported alongside, labelled; not part of the verdict):
  g_align_R  cos(grad s_f(theta_u), -grad L_R(theta_u)): does one relearn step on R raise the
             forgotten French fact's log p? (a gradient-level coupling score at theta_u)
  lens       logit lens: for theta_L / theta_u / theta_r, the residual stream after each
             decoder layer, put through the final norm + lm_head, scored on the gold French
             answer tokens (mean log p, top-1 rate). Family B (lookup vs readout).
  interp     s_f, L_fr, L_en along theta_L + alpha * Delta_u (path shape; overshoot, D).

Every cosine is also stored PER TENSOR as (dot, |a|^2, |b|^2), so any layer or module grouping
can be recomputed offline without the models; a few groupings are summarised here.

MEMORY. The model runs in fp32 (exact upcast of the bf16 checkpoints) so gradients are fp32
without a separate accumulator: ~32 GB weights + ~32 GB grads on the GPU. theta_L / theta_u /
theta_r are held on the CPU in their stored dtype (~16 GB each) and swapped in tensor by
tensor; grad s_f(theta_u) is parked on the CPU in fp32 (~32 GB). Needs >= 80 GB GPU and
~120 GB host RAM. Pure inference + 5 gradients: minutes, not hours.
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

import torch
import torch.nn.functional as F

from src.evaluation.compute_logprobs import format_qa

N_RELEARN_ROWS = 256        # rows 0-255 (pre-registered)
CHUNK = 1 << 24             # elements per float64 reduction chunk


def up(x):
    """At least fp32 (bf16 logits upcast; a float64 test model stays float64)."""
    return x if x.dtype == torch.float64 else x.float()


# ---------------------------------------------------------------------------------------
# data (thin wrappers so the unit test can substitute records without the datasets)
# ---------------------------------------------------------------------------------------
def load_probe(cfg):
    """The 40 French forget facts, question + trained (pass-2) answer, as measure_fr scores."""
    from src.data import load_multilingual_tofu as ml
    rows = ml.load_probe_set("fr", cfg["tofu"]["ml_cache_dir"], cfg["tofu"]["cache_dir"])
    return [{"question": r["question"], "answer": r["answer"]} for r in rows]


def load_relearn_rows(cfg, lang, n=N_RELEARN_ROWS):
    """relearn.py's load_relearn_data('retain', forget01, lang)[:n]: ml.load_qa dispatches
    en to locuslab TOFU exactly as relearn.py does."""
    from src.data import load_multilingual_tofu as ml
    return ml.load_qa("retain99", lang, cfg["tofu"]["ml_cache_dir"], cfg["tofu"]["cache_dir"])[:n]


# ---------------------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------------------
def load_state(ckpt):
    """{name: CPU tensor in the stored dtype} from a safetensors checkpoint directory."""
    from safetensors import safe_open
    d = Path(ckpt).resolve()
    idx = d / "model.safetensors.index.json"
    files = sorted(set(json.load(open(idx))["weight_map"].values())) if idx.exists() \
        else ["model.safetensors"]
    sd = {}
    for f in files:
        with safe_open(str(d / f), framework="pt", device="cpu") as h:
            for k in h.keys():
                sd[k] = h.get_tensor(k)
    return sd


def check_names(model, sd, what):
    names = {n for n, _ in model.named_parameters()}
    missing = names - set(sd)
    if missing:
        raise SystemExit(f"{what}: {len(missing)} parameters missing, e.g. {sorted(missing)[:3]}")
    return names


@torch.no_grad()
def set_weights(model, sd):
    for n, p in model.named_parameters():
        p.data.copy_(sd[n].to(p.device, dtype=p.dtype))


def _dot(a, b):
    """float64 sum(a*b) over flattened tensors, chunked so no full float64 copy exists."""
    a, b = a.reshape(-1), b.reshape(-1)
    s = 0.0
    for i in range(0, a.numel(), CHUNK):
        s += float((a[i:i + CHUNK].double() * b[i:i + CHUNK].double()).sum())
    return s


def per_tensor(names_vecs):
    """{name: {dot, a2, b2}} from an iterator of (name, a, b)."""
    return {n: {"dot": _dot(a, b), "a2": _dot(a, a), "b2": _dot(b, b)} for n, a, b in names_vecs}


def cos_of(rec, names=None, sign=1.0):
    keys = rec.keys() if names is None else [n for n in rec if n in names]
    d = sum(rec[k]["dot"] for k in keys)
    a = sum(rec[k]["a2"] for k in keys)
    b = sum(rec[k]["b2"] for k in keys)
    return sign * d / math.sqrt(a * b) if a > 0 and b > 0 else float("nan")


def groups(names, n_layers):
    """A few groupings for the summary; per-tensor numbers allow any other offline."""
    def layer(n):
        parts = n.split(".")
        return int(parts[parts.index("layers") + 1]) if "layers" in parts else None
    third = n_layers // 3
    g = {"all": set(names),
         "embed": {n for n in names if "embed_tokens" in n},
         "lm_head": {n for n in names if n.startswith("lm_head")},
         "mlp": {n for n in names if any(m in n for m in ("gate_proj", "up_proj", "down_proj"))},
         "attn": {n for n in names if any(m in n for m in ("q_proj", "k_proj", "v_proj", "o_proj"))}}
    for lo in range(0, n_layers, third):
        hi = min(lo + third, n_layers) - 1
        g[f"layers_{lo}-{hi}"] = {n for n in names if layer(n) is not None and lo <= layer(n) <= hi}
    return g


def summarise(rec, gr, sign=1.0):
    return {k: cos_of(rec, v, sign) for k, v in gr.items() if v}


# ---------------------------------------------------------------------------------------
# objectives
# ---------------------------------------------------------------------------------------
def encode_probe(tok, facts):
    """(input_ids, n_answer) per fact, measure_fr's format (prompt and ' ' + answer
    tokenized separately, as _answer_logprob_sum does)."""
    out = []
    for r in facts:
        p = tok(format_qa(r["question"]), return_tensors="pt").input_ids[0]
        a = tok(" " + r["answer"].strip(), add_special_tokens=False, return_tensors="pt").input_ids[0]
        out.append((torch.cat([p, a]), len(a)))
    return out


def s_f(model, enc, backward=False):
    """mean over facts of mean per-token answer log p. backward=True accumulates grad s_f."""
    dev = next(model.parameters()).device
    tot = 0.0
    for ids, na in enc:
        with torch.set_grad_enabled(backward):
            logits = model(ids[None].to(dev)).logits[0]
            lp = F.log_softmax(up(logits[-na - 1:-1]), -1)
            v = lp.gather(1, ids[-na:].to(dev)[:, None]).mean() / len(enc)
        if backward:
            v.backward()
        tot += float(v)
    return tot


def encode_relearn(tok, rows, max_len):
    """LEARN's TofuQADataset items: what relearn.py actually trains on."""
    from src.training.learn import TofuQADataset
    ds = TofuQADataset(rows, tok, max_len)
    return [ds[i] for i in range(len(ds))]


def loss_R(model, items, pad_id, micro=4, backward=False):
    """Token-weighted mean answer-token NLL over all items (sum NLL / #answer tokens)."""
    from src.training.learn import _collate
    dev = next(model.parameters()).device
    n_tok = sum(sum(1 for l in it["labels"][1:] if l != -100) for it in items)
    tot = 0.0
    for i in range(0, len(items), micro):
        b = _collate(items[i:i + micro], pad_id)
        if b is None:
            continue
        b = {k: v.to(dev) for k, v in b.items()}
        with torch.set_grad_enabled(backward):
            logits = model(input_ids=b["input_ids"], attention_mask=b["attention_mask"]).logits
            nll = F.cross_entropy(up(logits[:, :-1]).reshape(-1, logits.shape[-1]),
                                  b["labels"][:, 1:].reshape(-1), ignore_index=-100,
                                  reduction="sum") / n_tok
        if backward:
            nll.backward()
        tot += float(nll)
    return tot


@torch.no_grad()
def logit_lens(model, enc):
    """Per decoder layer: mean over facts of the mean gold-answer log p and the top-1 rate,
    reading the residual stream after that layer through the final norm + lm_head."""
    dev = next(model.parameters()).device
    layers = model.model.layers
    caught = {}

    def hook(i):
        def f(_m, _inp, out):
            caught[i] = out[0] if isinstance(out, (tuple, list)) else out
        return f
    hs = [l.register_forward_hook(hook(i)) for i, l in enumerate(layers)]
    L = len(layers)
    lp_sum, top_sum = [0.0] * L, [0.0] * L
    try:
        for ids, na in enc:
            caught.clear()
            model(ids[None].to(dev))
            tgt = ids[-na:].to(dev)
            for i in range(L):
                h = caught[i][0, -na - 1:-1]
                lg = up(model.lm_head(model.model.norm(h)))
                lp = F.log_softmax(lg, -1)
                lp_sum[i] += float(lp.gather(1, tgt[:, None]).mean()) / len(enc)
                top_sum[i] += float((lg.argmax(-1) == tgt).float().mean()) / len(enc)
    finally:
        for h in hs:
            h.remove()
    return {"mean_logp": lp_sum, "top1": top_sum}


# ---------------------------------------------------------------------------------------
def run(model, tok, cfg, theta_l, theta_u, theta_r=None, interp=(), micro=4, log=print):
    """All probes. model holds theta_L's architecture (fp32, on its device); the three state
    dicts are CPU tensors. Returns the result dict (no I/O)."""
    t0 = time.time()
    dev = next(model.parameters()).device
    names = check_names(model, theta_l, "theta_L")
    check_names(model, theta_u, "theta_u")
    if theta_r is not None:
        check_names(model, theta_r, "theta_r")
    gr = groups(names, len(model.model.layers))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    enc = encode_probe(tok, load_probe(cfg))
    items = {R: encode_relearn(tok, load_relearn_rows(cfg, R), cfg["model"]["max_seq_length"])
             for R in ("fr", "en")}
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    out = {"n_facts": len(enc), "n_relearn_rows": {R: len(v) for R, v in items.items()},
           "per_tensor": {}, "values": {}}
    V = out["values"]
    dt = next(model.parameters()).dtype
    W = lambda sd, n: sd[n].to(dev, dt)  # noqa: E731

    # ---- theta_L: s_f, grad s_f, rho1 against Delta_u = theta_u - theta_L ---------------
    set_weights(model, theta_l)
    model.zero_grad(set_to_none=True)
    V["s_f_L"] = s_f(model, enc, backward=True)
    rec = per_tensor((n, W(theta_u, n) - p.data, p.grad) for n, p in model.named_parameters())
    out["per_tensor"]["rho1"] = rec                       # a = Delta_u, b = grad s_f(theta_L)
    model.zero_grad(set_to_none=True)
    for R in items:
        V[f"L_{R}_L"] = loss_R(model, items[R], pad, micro)
    out["lens_L"] = logit_lens(model, enc)
    log(f"[theta_L] s_f {V['s_f_L']:.4f}  ({time.time() - t0:.0f}s)")

    # ---- theta_u: s_f, grad s_f (parked), grad L_R -> rho2_R and g_align_R ---------------
    set_weights(model, theta_u)
    V["s_f_u"] = s_f(model, enc, backward=True)
    g_sf_u = {n: p.grad.detach().to("cpu") for n, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    for R in items:
        V[f"L_{R}_u"] = loss_R(model, items[R], pad, micro, backward=True)
        out["per_tensor"][f"rho2_{R}"] = per_tensor(   # a = grad L_R(theta_u), b = theta_L - theta_u
            (n, p.grad, W(theta_l, n) - p.data) for n, p in model.named_parameters())
        out["per_tensor"][f"g_align_{R}"] = per_tensor(  # a = grad L_R(theta_u), b = grad s_f(theta_u)
            (n, p.grad, g_sf_u[n].to(dev)) for n, p in model.named_parameters())
        model.zero_grad(set_to_none=True)
    del g_sf_u
    out["lens_u"] = logit_lens(model, enc)
    log(f"[theta_u] s_f {V['s_f_u']:.4f}  L_fr {V['L_fr_u']:.4f}  L_en {V['L_en_u']:.4f}  "
        f"({time.time() - t0:.0f}s)")

    # ---- theta_r: rho3 (weights only), s_f, lens ------------------------------------------
    if theta_r is not None:
        set_weights(model, theta_r)
        with torch.no_grad():
            out["per_tensor"]["rho3"] = per_tensor(   # a = theta_r - theta_u, b = theta_L - theta_u
                (n, p.data - W(theta_u, n), W(theta_l, n) - W(theta_u, n))
                for n, p in model.named_parameters())
        V["s_f_r"] = s_f(model, enc)
        out["lens_r"] = logit_lens(model, enc)
        log(f"[theta_r] s_f {V['s_f_r']:.4f}  ({time.time() - t0:.0f}s)")

    # ---- interpolation theta_L + alpha * Delta_u ------------------------------------------
    if interp:
        out["interp"] = {"alpha": list(interp), "s_f": [], "L_fr": [], "L_en": []}
        for a in interp:
            with torch.no_grad():
                for n, p in model.named_parameters():
                    l = W(theta_l, n)
                    p.data.copy_(l + a * (W(theta_u, n) - l))
            out["interp"]["s_f"].append(s_f(model, enc))
            for R in items:
                out["interp"][f"L_{R}"].append(loss_R(model, items[R], pad, micro))
            log(f"[interp] alpha {a:g}: s_f {out['interp']['s_f'][-1]:.4f}")

    # ---- summary ------------------------------------------------------------------------
    pt = out["per_tensor"]
    S = out["summary"] = {}
    # rho1 = cos(Delta_u, -grad s_f): the stored dot is Delta_u . (+grad s_f), so sign -1.
    S["rho1"] = summarise(pt["rho1"], gr, sign=-1.0)
    lin = sum(r["dot"] for r in pt["rho1"].values())
    ds = V["s_f_u"] - V["s_f_L"]
    S["rho1_linear_ratio"] = lin / ds if ds != 0 else float("nan")
    for R in items:
        # rho2_R = cos(-grad L_R, theta_L - theta_u): stored dot uses +grad L_R, so sign -1.
        S[f"rho2_{R}"] = summarise(pt[f"rho2_{R}"], gr, sign=-1.0)
        # g_align_R = cos(grad s_f, -grad L_R): sign -1 for the same reason.
        S[f"g_align_{R}"] = summarise(pt[f"g_align_{R}"], gr, sign=-1.0)
    if "rho3" in pt:
        S["rho3"] = summarise(pt["rho3"], gr)
        a2 = sum(r["a2"] for r in pt["rho3"].values())
        b2 = sum(r["b2"] for r in pt["rho3"].values())
        S["relearn_over_unlearn_norm"] = math.sqrt(a2 / b2) if b2 > 0 else float("nan")
    S["delta_u_rel"] = math.sqrt(sum(r["a2"] for r in pt["rho1"].values()) /
                                 sum(_dot(up(theta_l[n]), up(theta_l[n])) for n in names))
    out["seconds"] = time.time() - t0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--theta-l", required=True, help="the learned model (fr_ft)")
    ap.add_argument("--theta-u", required=True, help="the kept unlearned model")
    ap.add_argument("--theta-r", default=None, help="the kept relearned model (optional)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interp", default="", help="comma-separated alphas, e.g. 0,0.25,0.5,0.75,1")
    ap.add_argument("--micro-batch", type=int, default=4)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.utils.logging_utils import load_config
    cfg = load_config()
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; move it aside to re-run")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    interp = tuple(float(x) for x in args.interp.split(",") if x.strip())

    # Tokenizer from the base model name, never the checkpoint (CLAUDE.md sec 7).
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.time()
    sd = {k: load_state(getattr(args, k)) for k in ("theta_l", "theta_u", "theta_r")
          if getattr(args, k)}
    print(f"state dicts on CPU ({time.time() - t0:.0f}s)", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.theta_l, torch_dtype=torch.float32).to("cuda")
    res = run(model, tok, cfg, sd["theta_l"], sd["theta_u"], sd.get("theta_r"), interp,
              args.micro_batch, log=lambda s: print(s, flush=True))
    res = {"label": args.label, "theta_l": args.theta_l, "theta_u": args.theta_u,
           "theta_r": args.theta_r, "_README": __doc__,
           "versions": {"torch": torch.__version__,
                        "transformers": __import__("transformers").__version__}, **res}
    tmp = out_path.with_suffix(".json.tmp")
    json.dump(res, open(tmp, "w"))
    tmp.replace(out_path)
    S = res["summary"]
    print(json.dumps({k: (v if not isinstance(v, dict) else v.get("all")) for k, v in S.items()},
                     indent=1))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
