"""Mechanism diagnostics for the state-transfer experiment (preregistration_f05_state.json,
"diagnostics"). Labelled diagnostics, not primary metrics. Run by f05_state.sbatch on the GPU, after
training, in separate processes (they never touch training).

  sketch   --ckpt <dir> --out <file.pt>
      A fixed random sketch of every weight: for each 2-D weight W (d_out x d_in), W @ Omega_name with
      Omega_name ~ N(0, 1/k), d_in x k, k = 64, seeded by crc32(name) (the same Omega in every job);
      1-D weights are stored whole. Linear, so sketch(theta_1) - sketch(theta_0) = sketch(theta_1 -
      theta_0): inner products and norms of ANY update between sketched checkpoints are estimated
      after the checkpoints are deleted (E<A Omega, B Omega> = <A, B>). fp32, about 0.44 GB each.

  start    --states L=<dir> R0=<dir> M40=<dir> --pair R0 M40 --out-dir <dir> [--rows 40]
      D1 (every state): per forget05 row (200), the English forget loss (the training NLL on the
         row, its own tokenisation) and the French teacher-forced per-token gold log-prob and margin
         (gold logit minus the largest other logit; probability_score's tokenisation).
      D2 (the pair, the two starting states of the S arms): per original-40 row, the gradient of its
         English forget NLL (the direction its ascent pushes), at each state: per layer group the
         exact squared norm and the exact inner product with Delta_160 = theta_M40 - theta_R0 (the
         160's push, net of the shared retain term); the paired cosine between the two states
         (sketch estimate); and the sketch of the 40's mean gradient at each state (saved).

  validate --a1 <M40> --a0 <R0> --b1 <R0> --b0 <L> --sketches <dir> --out <json>
      Exact per-group <A1-A0, B1-B0> and norms against the sketch estimates (sketch fidelity check).
"""
import argparse
import json
import math
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

K = 64


def group(name):
    if name.startswith("model.layers."):
        return "L%02d" % int(name.split(".")[2])
    if "embed_tokens" in name:
        return "embed"
    if name.startswith("lm_head"):
        return "head"
    return "other"


def omega(name, d_in, device):
    g = torch.Generator(device="cpu").manual_seed(zlib.crc32(name.encode()))
    return (torch.randn(d_in, K, generator=g) / math.sqrt(K)).to(device)


def sk(name, t, device, cache):
    t = t.to(device=device, dtype=torch.float32)
    if t.dim() == 2:
        key = name
        if key not in cache:
            cache[key] = omega(name, t.shape[1], device)
        return t @ cache[key]
    return t.reshape(-1)


def open_ckpt(d):
    from safetensors import safe_open
    files = sorted(Path(d).glob("*.safetensors"))
    assert files, f"no safetensors in {d}"
    hs = [safe_open(str(f), framework="pt", device="cpu") for f in files]
    idx = {k: h for h in hs for k in h.keys()}
    return idx


def cmd_sketch(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    idx, cache, out = open_ckpt(a.ckpt), {}, {}
    for n in sorted(idx):
        out[n] = sk(n, idx[n].get_tensor(n), dev, cache).cpu()
    torch.save({"k": K, "omega": "N(0,1/k), d_in x k, seed crc32(name)", "source": str(a.ckpt), "sk": out}, a.out)
    print(f"sketched {len(out)} tensors of {a.ckpt} -> {a.out}")


def load_model(d, dev, grad=False):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.bfloat16).to(dev)
    m.config.use_cache = False
    m.eval()
    for p in m.parameters():
        p.requires_grad_(grad)
    return m


def cmd_start(a):
    import f05_data
    from transformers import AutoTokenizer
    from src.evaluation.compute_logprobs import format_qa
    from src.training.learn import TofuQADataset
    from src.utils.logging_utils import load_config
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = load_config()
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    en, fr = f05_data.forget05("en"), f05_data.forget05("fr")
    ds = TofuQADataset(en, tok, cfg["model"]["max_seq_length"])
    states = dict(s.split("=", 1) for s in a.states)
    rows40 = list(range(160, 200))[: a.rows]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    def en_batch(i):
        it = ds[i]
        return (torch.tensor([it["input_ids"]], device=dev), torch.tensor([it["labels"]], device=dev))

    # D1 ------------------------------------------------------------------------------------------
    d1 = {}
    rows_all = list(range(200)) if a.rows >= 40 else rows40
    for nm, path in states.items():
        m = load_model(path, dev)
        rec = []
        with torch.no_grad():
            for i in rows_all:
                ids, lab = en_batch(i)
                en_nll = m(input_ids=ids, labels=lab).loss.item()
                pi = tok(format_qa(fr[i]["question"]), return_tensors="pt").input_ids
                ai = tok(" " + fr[i]["answer"].strip(), add_special_tokens=False, return_tensors="pt").input_ids
                x = torch.cat([pi, ai], 1).to(dev)
                lg = m(input_ids=x).logits[0, pi.shape[1] - 1: x.shape[1] - 1].float()
                gold = ai[0].to(dev)
                lp = torch.log_softmax(lg, -1).gather(1, gold[:, None])[:, 0]
                g_logit = lg.gather(1, gold[:, None])[:, 0]
                lg2 = lg.clone()
                lg2.scatter_(1, gold[:, None], float("-inf"))
                margin = g_logit - lg2.max(-1).values
                rec.append({"row": i, "en_nll": en_nll, "fr_lp": [round(v, 5) for v in lp.tolist()],
                            "fr_margin": [round(v, 4) for v in margin.tolist()]})
        d1[nm] = rec
        del m
        torch.cuda.empty_cache() if dev == "cuda" else None
        print(f"D1 {nm}: {len(rec)} rows")
    json.dump({"states": states, "rows": rows_all, "d1": d1}, open(out / "d1_start_readouts.json", "w"))

    # D2 ------------------------------------------------------------------------------------------
    sa, sb = a.pair
    ia, ib = open_ckpt(states[sa]), open_ckpt(states[sb])
    delta = {n: (ib[n].get_tensor(n).float() - ia[n].get_tensor(n).float()).to(dev, torch.bfloat16) for n in ia}
    d_n2 = {}
    for n, t in delta.items():
        d_n2[group(n)] = d_n2.get(group(n), 0.0) + t.float().pow(2).sum().item()
    cache, per_state, sketches = {}, {}, {}
    for nm in (sa, sb):
        m = load_model(states[nm], dev, grad=True)
        rec, sk_rows, mean_sk = [], [], None
        for i in rows40:
            m.zero_grad(set_to_none=True)
            ids, lab = en_batch(i)
            loss = m(input_ids=ids, labels=lab).loss
            loss.backward()
            n2, dot, sks = {}, {}, {}
            for n, p in m.named_parameters():
                if p.grad is None:
                    continue
                g = p.grad.float()
                gp = group(n)
                n2[gp] = n2.get(gp, 0.0) + g.pow(2).sum().item()
                dot[gp] = dot.get(gp, 0.0) + (g * delta[n].float()).sum().item()
                s = sk(n, g, dev, cache)
                sks[n] = s.half().cpu()
                if mean_sk is None:
                    mean_sk = {}
                mean_sk[n] = mean_sk.get(n, 0) + s.cpu() / len(rows40)
            rec.append({"row": i, "en_nll": loss.item(), "n2": n2, "dot_delta160": dot})
            sk_rows.append(sks)
        per_state[nm] = rec
        sketches[nm] = sk_rows
        torch.save({"k": K, "state": nm, "rows": rows40, "sk": mean_sk}, out / f"meangrad40_{nm}.pt")
        del m
        if dev == "cuda":
            torch.cuda.empty_cache()
        print(f"D2 {nm}: {len(rec)} gradients")
    paired = []
    for j, i in enumerate(rows40):
        A, B = sketches[sa][j], sketches[sb][j]
        dd, na, nb = {}, {}, {}
        for n in A:
            gp = group(n)
            x, y = A[n].float(), B[n].float()
            dd[gp] = dd.get(gp, 0.0) + (x * y).sum().item()
            na[gp] = na.get(gp, 0.0) + x.pow(2).sum().item()
            nb[gp] = nb.get(gp, 0.0) + y.pow(2).sum().item()
        paired.append({"row": i, "dot": dd, "n2a": na, "n2b": nb})
    json.dump({"pair": [sa, sb], "rows": rows40, "delta160_n2": d_n2, "per_state": per_state,
               "paired_sketch": paired, "k": K}, open(out / "d2_start_gradients.json", "w"))
    print("D2 done")


def cmd_validate(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    A1, A0, B1, B0 = (open_ckpt(x) for x in (a.a1, a.a0, a.b1, a.b0))
    ex = {}
    for n in A1:
        x = A1[n].get_tensor(n).to(dev).float() - A0[n].get_tensor(n).to(dev).float()
        y = B1[n].get_tensor(n).to(dev).float() - B0[n].get_tensor(n).to(dev).float()
        gp = group(n)
        e = ex.setdefault(gp, [0.0, 0.0, 0.0])
        e[0] += (x * y).sum().item()
        e[1] += x.pow(2).sum().item()
        e[2] += y.pow(2).sum().item()
    S = {k: torch.load(Path(a.sketches) / f"{k}.pt")["sk"] for k in a.names}
    s1, s0, t1, t0 = (S[k] for k in a.names)
    est = {}
    for n in s1:
        x, y = s1[n] - s0[n], t1[n] - t0[n]
        gp = group(n)
        e = est.setdefault(gp, [0.0, 0.0, 0.0])
        e[0] += (x * y).sum().item()
        e[1] += x.pow(2).sum().item()
        e[2] += y.pow(2).sum().item()
    json.dump({"exact": ex, "sketch": est, "names": a.names}, open(a.out, "w"), indent=1)
    tot = lambda d: [sum(v[i] for v in d.values()) for i in range(3)]  # noqa: E731
    e, s = tot(ex), tot(est)
    print("global cos exact %.4f sketch %.4f" % (e[0] / math.sqrt(e[1] * e[2]), s[0] / math.sqrt(s[1] * s[2])))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sketch")
    s.add_argument("--ckpt", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("start")
    s.add_argument("--states", nargs="+", required=True)
    s.add_argument("--pair", nargs=2, required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--rows", type=int, default=40)
    s = sub.add_parser("validate")
    for k in ("a1", "a0", "b1", "b0", "sketches", "out"):
        s.add_argument("--" + k, required=True)
    s.add_argument("--names", nargs=4, required=True, help="sketch file stems for a1 a0 b1 b0")
    a = ap.parse_args()
    {"sketch": cmd_sketch, "start": cmd_start, "validate": cmd_validate}[a.cmd](a)


if __name__ == "__main__":
    main()
