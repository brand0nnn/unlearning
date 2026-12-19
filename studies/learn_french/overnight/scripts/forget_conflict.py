"""Does ascending the forget set damage French? Measured at the LEARNED model, before any unlearning
(preregistration_overnight.json "forget_conflict"; GPU, no training).

At theta_L (fr_ft): g_s = gradient of the answer-only loss (TofuQADataset, as unlearning and relearning use) on
the 40 rows of forget set s; g_fr = the same on 64 French retain99 rows (not measured rows).
GD ascends g_s, so to first order one ascent step changes the French retain loss by  +eta <g_s, g_fr>.
    conflict(s) = cos(g_s, g_fr)        (primary)
    damage(s)   = <g_s, g_fr> / |g_s|   (French-loss rise per unit step along the forget ascent)
Exploratory: retain_cos(L) = cos(g_retain_L, g_fr) for each base language L (GD's own retain term is in L).
"""
import argparse, json, os, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from grad_align import grads, retain_rows  # noqa: E402  (same loss, same retain rows)
from transfer_gain import sets  # noqa: E402  (same 12 forget sets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learned", required=True)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.learned)
    M = AutoModelForCausalLM.from_pretrained(a.learned, dtype=torch.bfloat16).to(dev)
    M.eval(); M.config.use_cache = False
    G = grads(M, tok, retain_rows("fr", a.n))
    gfr = {n: v.cpu() for n, v in G.items()}; del G; torch.cuda.empty_cache()
    nfr = sum(float((v * v).sum()) for v in gfr.values()) ** 0.5

    def against_fr(rows):
        G = grads(M, tok, rows)
        dot = sum(float((G[n] * gfr[n].to(dev)).sum()) for n in G)
        ng = sum(float((v * v).sum()) for v in G.values()) ** 0.5
        del G; torch.cuda.empty_cache()
        return {"cos": dot / (ng * nfr), "damage": dot / ng, "norm": ng}

    out = {"g_fr_norm": nfr, "forget": {}, "retain": {}}
    for s, rows in sets().items():
        out["forget"][s] = against_fr(rows)
        print("forget", s, {k: round(v, 5) for k, v in out["forget"][s].items()}, flush=True)
    for L in ("en", "id", "ja", "ru", "ar", "hi"):
        out["retain"][L] = against_fr(retain_rows(L, a.n))
        print("retain", L, {k: round(v, 5) for k, v in out["retain"][L].items()}, flush=True)
    tmp = a.out + ".tmp"; json.dump(out, open(tmp, "w")); os.replace(tmp, a.out)
    print("=== forget_conflict done ===")


if __name__ == "__main__":
    main()
