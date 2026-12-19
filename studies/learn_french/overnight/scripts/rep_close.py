"""Representational closeness to French, per layer (preregistration_overnight.json "rep_close";
GPU, inference only). For the GD-Indonesian puzzle: English and Indonesian share about as many
tokens with the French answers (0.26 vs 0.25), yet GD-English is durable and GD-Indonesian is not.
Is English closer to French INSIDE the model than Indonesian is?

For each model and each language L in fr, en, id, ja, ru: the same questions (TOFU row indices;
N retain99 rows + the 40 forget01 rows), format_qa(q), mean-pooled residual state at every site
(0 = embedding, k = decoder layer k-1). Per site, against French:
  cos    mean over rows of cosine(h_fr[i] - mu, h_L[i] - mu), mu = mean over all languages and rows
         at that site (centring removes the shared offset that makes raw cosines all ~1)
  r@1    share of French rows whose nearest L row (centred cosine) is their own translation
Reported separately for retain rows and forget rows.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.data.load_multilingual_tofu import load_qa  # noqa: E402
from src.evaluation.compute_logprobs import format_qa  # noqa: E402

ML, TC = "data/raw/multilingual_unlearning/dataset", "data/raw/tofu"
LANGS = ("fr", "en", "id", "ja", "ru")


@torch.no_grad()
def pooled(model, tok, qs):
    out = []
    for q in qs:
        ids = tok(format_qa(q), return_tensors="pt").input_ids.to(model.device)
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states
        out.append(torch.stack([h[0].float().mean(0) for h in hs]).cpu())
    return torch.stack(out)  # [rows, sites, d]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", required=True, help="NAME=PATH")
    ap.add_argument("--tok", default="Qwen/Qwen3-8B")
    ap.add_argument("--n-retain", type=int, default=200)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tok)
    Q = {}
    for L in LANGS:
        ret = load_qa("retain99", L, ML, TC); fg = load_qa("forget01", L, ML, TC)
        assert len(ret) == 3960 and len(fg) == 40, (L, len(ret), len(fg))
        step = len(ret) // a.n_retain
        Q[L] = [ret[i]["question"] for i in range(0, step * a.n_retain, step)] + [r["question"] for r in fg]
    nR = a.n_retain
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for name, path in (m.split("=", 1) for m in a.model):
        if name in out:
            continue
        M = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()
        H = {L: pooled(M, tok, Q[L]) for L in LANGS}
        del M; torch.cuda.empty_cache()
        mu = torch.cat([H[L] for L in LANGS]).mean(0)              # [sites, d]
        Hc = {L: torch.nn.functional.normalize(H[L] - mu, dim=-1) for L in LANGS}
        res = {}
        for part, sl in (("retain", slice(0, nR)), ("forget", slice(nR, nR + 40))):
            res[part] = {}
            for L in LANGS[1:]:
                A, B = Hc["fr"][sl], Hc[L][sl]                      # [rows, sites, d]
                cos = (A * B).sum(-1).mean(0)                        # [sites]
                sim = torch.einsum("isd,jsd->sij", A, B)             # [sites, rows, rows]
                r1 = (sim.argmax(-1) == torch.arange(A.shape[0])).float().mean(-1)
                res[part][L] = {"cos": [round(float(x), 4) for x in cos], "r1": [round(float(x), 3) for x in r1]}
        out[name] = res
        tmp = a.out + ".tmp"; json.dump(out, open(tmp, "w")); os.replace(tmp, a.out)
        for part in res:
            print(name, part, {L: round(sum(res[part][L]["cos"][9:22]) / 13, 3) for L in res[part]},
                  "r@1 sites 9-21", {L: round(sum(res[part][L]["r1"][9:22]) / 13, 3) for L in res[part]}, flush=True)
    print("=== rep_close done ===")


if __name__ == "__main__":
    main()
