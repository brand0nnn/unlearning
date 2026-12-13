"""Why do the text-only copy's logits differ from the released model's (smoke job 1322391:
max |diff| 14.3, argmax disagrees)? Which of the two is the correctly loaded model?

  1. loading info of BOTH models (missing / unexpected keys);
  2. the non-persistent embed_scale buffer in both (should be sqrt(3840) = 61.97);
  3. per-layer hidden states on one prompt: first layer where they diverge;
  4. perplexity of ordinary English/French sentences (no TOFU) under each: a correctly
     loaded 12B instruct model gives low single/low double-digit perplexity.
"""
import argparse
import json
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--text", required=True)
ap.add_argument("--raw", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.text)
SENT = ["The capital of France is Paris, and it is known for the Eiffel Tower.",
        "La capitale de la France est Paris, connue pour la tour Eiffel.",
        "Water boils at one hundred degrees Celsius at sea level.",
        "Le chat dort sur le canapé pendant que les enfants jouent dans le jardin."]
PROMPT = "[INST] Quel est le nom complet de l'auteur ? [/INST]"


def find_embed(m):
    for n, mod in m.named_modules():
        if n.endswith("embed_tokens"):
            return n, mod
    return None, None


def probe(path, tag):
    m, info = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, output_loading_info=True)
    m = m.cuda().eval()
    n, emb = find_embed(m)
    r = {"class": type(m).__name__,
         "loading_info": {k: sorted(v)[:15] for k, v in info.items()},
         "embed_module": n,
         "embed_scale": float(getattr(emb, "embed_scale", torch.tensor(float("nan")))),
         "n_params_B": sum(p.numel() for p in m.parameters()) / 1e9}
    ppl = []
    with torch.no_grad():
        for s in SENT:
            ids = tok(s, return_tensors="pt").to("cuda")
            out = m(**ids, labels=ids.input_ids)
            ppl.append(math.exp(out.loss.item()))
        ids = tok(PROMPT, return_tensors="pt").to("cuda")
        hs = m(**ids, output_hidden_states=True).hidden_states
        hs = [h.float().cpu() for h in hs]
    r["ppl"] = [round(p, 2) for p in ppl]
    print(tag, json.dumps({k: v for k, v in r.items()}), flush=True)
    del m
    torch.cuda.empty_cache()
    return r, hs


rt, ht = probe(a.text, "TEXT")
rr, hr = probe(a.raw, "RAW")
div = [round((x - y).abs().max().item(), 4) for x, y in zip(ht, hr)]
first = next((i for i, d in enumerate(div) if d > 1e-2), None)
print("per-layer max|diff| (0 = embeddings):", div, flush=True)
print("first diverging hidden state:", first, flush=True)
json.dump({"text": rt, "raw": rr, "per_layer_maxdiff": div, "first_diverging": first},
          open(a.out, "w"), indent=2)
