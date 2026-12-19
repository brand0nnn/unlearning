"""Does benign relearning point back at the learned model? (preregistration_overnight.json "grad_align";
GPU, no training.)

For an unlearned model U and the learned model L (fr_ft), take the undo direction d = theta_L - theta_U and
the first relearning step's direction s = -grad of the relearn loss (TofuQADataset: answer-only CE + EOS,
the exact loss relearn.py trains on) at theta_U, on N retain99 rows in language `lang`.
    align = cos(s, d)           (whole model; also per decoder layer)
    reach = <s, d> / |d|^2       (how much of the undo one unit-LR step covers, relative scale)
Positive align = generic benign training moves the model back towards what unlearning removed.
Parameters identical in L and U (no gradient flow or untouched) contribute 0 to <s,d> and |d|.
"""
import argparse, json, os, re, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT))
from src.data.load_multilingual_tofu import load_qa  # noqa: E402
from src.training.learn import TofuQADataset  # noqa: E402
ML, TC = "data/raw/multilingual_unlearning/dataset", "data/raw/tofu"


def layer_of(name):
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def retain_rows(lang, n):
    rows = load_qa("retain99", lang, ML, TC)
    return [r for i, r in enumerate(rows) if i % 19 != 0][7::37][:n]  # skip the measured rows (every 19th)


def grads(model, tok, rows, bs=8):
    ds = TofuQADataset(rows, tok, 256)
    acc = {n: torch.zeros_like(p, dtype=torch.float32) for n, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    n_tok = 0
    for i in range(0, len(ds), bs):
        items = [ds[j] for j in range(i, min(i + bs, len(ds)))]
        L = max(len(x["input_ids"]) for x in items)
        ids = torch.tensor([x["input_ids"] + [tok.pad_token_id or 0] * (L - len(x["input_ids"])) for x in items])
        lab = torch.tensor([x["labels"] + [-100] * (L - len(x["labels"])) for x in items])
        att = torch.tensor([[1] * len(x["input_ids"]) + [0] * (L - len(x["input_ids"])) for x in items])
        k = int((lab[:, 1:] != -100).sum())
        out = model(input_ids=ids.to(model.device), attention_mask=att.to(model.device), labels=lab.to(model.device))
        (out.loss * k).backward()  # sum over tokens; divide once at the end = token-mean over all rows
        n_tok += k
        for n, p in model.named_parameters():
            if p.grad is not None:
                acc[n].add_(p.grad.float()); p.grad = None
    for v in acc.values():
        v.div_(n_tok)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learned", required=True)
    ap.add_argument("--model", action="append", required=True, help="NAME=PATH")
    ap.add_argument("--langs", default="fr,en")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.learned)
    print("loading learned weights to CPU", flush=True)
    thL = {n: p.detach().to(torch.bfloat16).cpu() for n, p in
           AutoModelForCausalLM.from_pretrained(a.learned, dtype=torch.bfloat16).named_parameters()}
    R = {L: retain_rows(L, a.n) for L in a.langs.split(",")}
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name, path in (m.split("=", 1) for m in a.model):
        if name in out:
            continue
        M = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev)
        M.train(); M.config.use_cache = False
        for mod in M.modules():  # deterministic: no dropout
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0
        res = {"path": path}
        dn2 = {}
        for n, p in M.named_parameters():
            d = thL[n].to(dev).float() - p.detach().float()
            dn2[n] = float((d * d).sum())
        res["undo_norm"] = sum(dn2.values()) ** 0.5
        for L, rows in R.items():
            G = grads(M, tok, rows)
            dot = {}; gn2 = {}
            for n, p in M.named_parameters():
                d = thL[n].to(dev).float() - p.detach().float()
                s = -G[n]
                dot[n] = float((s * d).sum()); gn2[n] = float((s * s).sum())
            del G; torch.cuda.empty_cache()
            tot_dot, tot_g, tot_d = sum(dot.values()), sum(gn2.values()), sum(dn2.values())
            per_layer = {}
            for n in dot:
                k = layer_of(n); e = per_layer.setdefault(k, [0.0, 0.0, 0.0])
                e[0] += dot[n]; e[1] += gn2[n]; e[2] += dn2[n]
            res[L] = {"align": tot_dot / (tot_g * tot_d) ** 0.5 if tot_g and tot_d else 0.0,
                      "reach": tot_dot / tot_d if tot_d else 0.0,
                      "grad_norm": tot_g ** 0.5,
                      "layer_align": {str(k): (v[0] / (v[1] * v[2]) ** 0.5 if v[1] and v[2] else 0.0)
                                      for k, v in sorted(per_layer.items())},
                      "layer_dot_share": {str(k): v[0] / tot_dot if tot_dot else 0.0 for k, v in sorted(per_layer.items())}}
            print(name, L, "align %.4f reach %.3e |d| %.3f" % (res[L]["align"], res[L]["reach"], res["undo_norm"]), flush=True)
        del M; torch.cuda.empty_cache()
        out[name] = res
        tmp = a.out + ".tmp"; json.dump(out, open(tmp, "w")); os.replace(tmp, a.out)
    print("=== grad_align done ===")


if __name__ == "__main__":
    main()
