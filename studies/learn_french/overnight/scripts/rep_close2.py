"""Mid-layer representational overlap with French, per forget set (preregistration_overnight.json
"two_factor"; GPU, inference only). v2 of rep_close.py: the FULL forget sequence the unlearning
trains on (format_qa(q) + answer), mean-pooled over all tokens, for all 12 forget sets, in each
model with its own tokenizer. Per site: retrieval@1 = share of the 40 French forget rows whose
nearest row of set s (cosine, centred on the mean of the two sets being compared) is the same fact.
overlap(s) = mean retrieval@1 over sites 9-21 (Qwen) / the same relative depth for other models.
"""
import argparse, json, os, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from transfer_gain import sets  # noqa: E402  (same 12 forget sets)
from src.evaluation.compute_logprobs import format_qa  # noqa: E402


@torch.no_grad()
def pooled(model, tok, rows):
    out = []
    for r in rows:
        ids = tok(format_qa(r["question"]) + r["answer"].strip(), return_tensors="pt").input_ids.to(model.device)
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states
        out.append(torch.stack([h[0].float().mean(0) for h in hs]).cpu())
    return torch.stack(out)  # [40, sites, d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="NAME=PATH")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    S = sets(); dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name, path in (m.split("=", 1) for m in a.model):
        if name in out:
            continue
        assert os.path.exists(f"{path}/tokenizer_config.json"), f"no tokenizer in {path}"
        tok = AutoTokenizer.from_pretrained(path)
        M = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()
        H = {s: pooled(M, tok, rows) for s, rows in S.items()}
        n_sites = H["fr"].shape[1]; del M; torch.cuda.empty_cache()
        lo, hi = round(9 / 36 * (n_sites - 1)), round(21 / 36 * (n_sites - 1))
        res = {"n_sites": n_sites, "window": [lo, hi], "r1": {}, "overlap": {}}
        for s in S:
            if s == "fr":
                continue
            mu = (H["fr"].mean(0) + H[s].mean(0)) / 2
            A = torch.nn.functional.normalize(H["fr"] - mu, dim=-1); B = torch.nn.functional.normalize(H[s] - mu, dim=-1)
            sim = torch.einsum("isd,jsd->sij", A, B)
            r1 = (sim.argmax(-1) == torch.arange(40)).float().mean(-1)
            res["r1"][s] = [round(float(x), 3) for x in r1]
            res["overlap"][s] = round(float(r1[lo:hi + 1].mean()), 3)
        out[name] = res
        tmp = a.out + ".tmp"; json.dump(out, open(tmp, "w")); os.replace(tmp, a.out)
        print(name, "overlap (r@1 mid window):", res["overlap"], flush=True)
    print("=== rep_close2 done ===")


if __name__ == "__main__":
    main()
