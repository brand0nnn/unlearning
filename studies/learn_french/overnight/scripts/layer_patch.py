"""Layer-resolved patching (preregistration_overnight.json "layer_patch"; GPU, inference only).

position_patch.py copies the LEARNED model's residual stream into a model M at one group of
question positions at ALL layers at once. Here the copy is made at ONE layer at a time
(k = 0 embedding output, k = 1..36 decoder layer outputs), at the question positions of
group G (SUBJ, LAST, ALLQ as in position_patch.py), and the French forget answer is
re-scored. Later layers recompute from the patched state; earlier layers are M's own.

Per model M, layer k, group G, fact f it stores the mean answer log-prob s[k][G][f] and the
per-answer-token log-probs, so the share carried at (k, G),
    carried(k, G) = sum_f [s_kG - s_M] / sum_f [s_L - s_M]   (facts with s_L - s_M > 0.05),
can be split later by answer-token type (name / fact span / template), locally.
Run on unlearned models U and their benign-relearned models R: what relearning repairs at
(k, G) is the change in carried nats, U -> R.

    python layer_patch.py --learned <fr_ft> --model NAME=PATH [...] --out <json>

Resumable: models already in --out are skipped. Same sequences as position_patch.py.
"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import position_patch as pp  # noqa: E402  (build, Patcher, score, record, load_qa, format_qa)

GROUPS = ("SUBJ", "LAST", "ALLQ")


class LayerPatcher(pp.Patcher):
    """Patcher that overwrites the stored state at ONE module index (self.only)."""
    def __init__(self, model):
        self.only = None
        super().__init__(model)

    def _hook(self, k):
        base = super()._hook(k)

        def f(mod, inp, out):
            if self.mode == "patch" and self.only is not None and k != self.only:
                return None
            return base(mod, inp, out)
        return f


def r3(v):
    return [round(x, 3) for x in v]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learned", required=True)
    ap.add_argument("--model", action="append", required=True, help="NAME=PATH, repeatable")
    ap.add_argument("--tok", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    models = [m.split("=", 1) for m in a.model]
    tok = AutoTokenizer.from_pretrained(a.tok)
    rows = pp.load_qa("forget01", "fr", "data/raw/multilingual_unlearning/dataset", "data/raw/tofu")
    items = pp.build(tok, rows)[: a.limit]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    load = lambda p: AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).to(dev).eval()

    out = json.load(open(a.out)) if os.path.exists(a.out) else {"models": {}}
    todo = [(n, p) for n, p in models if n not in out["models"]]
    if not todo:
        print("nothing to do"); return

    Lm = load(a.learned); PL = LayerPatcher(Lm)
    pp.TOK.clear()
    s_L = [pp.score(Lm, it) for it in items]
    tok_L = pp.TOK[-len(items):]; pp.TOK.clear()
    cacheL = [{k: v.cpu() for k, v in pp.record(Lm, PL, it).items()} for it in items]
    n_mod = len(PL.mods)
    PL.remove(); del Lm, PL; gc.collect(); torch.cuda.empty_cache()
    if "s_learned" not in out:
        out.update({"facts": [it["fact"] for it in items], "n_layers_incl_embedding": n_mod,
                    "groups": list(GROUPS), "s_learned": s_L, "tok_learned": [r3(t) for t in tok_L],
                    "answer_text": [rows[it["fact"]]["answer"].strip() for it in items],
                    "answer_tokens": [[tok.decode([t]) for t in it["ids"][it["nq"]:]] for it in items],
                    "n_subj_tokens": [len(it["SUBJ"]) for it in items]})
    print(f"learned scored; {n_mod} patch sites; {len(items)} facts", flush=True)

    for name, path in todo:
        M = load(path); P = LayerPatcher(M)
        pp.TOK.clear()
        s_M = [pp.score(M, it) for it in items]
        res = {"path": path, "s_model": s_M, "tok_model": [r3(t) for t in pp.TOK[-len(items):]],
               "s": {}, "tok": {}}
        pp.TOK.clear()
        for k in range(n_mod):
            res["s"][k], res["tok"][k] = {}, {}
            for g in GROUPS:
                vals = []
                for it, cL in zip(items, cacheL):
                    P.mode, P.only, P.pos = "patch", k, it[g]
                    P.src = {k: cL[k].to(dev)}
                    vals.append(pp.score(M, it))
                P.mode, P.only = None, None
                res["s"][k][g] = vals
                res["tok"][k][g] = [r3(t) for t in pp.TOK[-len(items):]]
                pp.TOK.clear()
        # sanity: patching M's own state at one layer must not change the score
        cM = pp.record(M, P, items[0])
        P.mode, P.only, P.pos, P.src = "patch", n_mod // 2, items[0]["ALLQ"], cM
        res["self_patch_delta"] = pp.score(M, items[0]) - s_M[0]
        P.mode, P.only = None, None; pp.TOK.clear()
        keep = [i for i in range(len(items)) if s_L[i] - s_M[i] > 0.05]
        den = sum(s_L[i] - s_M[i] for i in keep)
        res["n_facts_used"] = len(keep)
        res["carried"] = {k: {g: (sum(res["s"][k][g][i] - s_M[i] for i in keep) / den if keep else None)
                              for g in GROUPS} for k in range(n_mod)}
        out["models"][name] = res
        peak = max(((k, g) for k in range(n_mod) for g in GROUPS),
                   key=lambda kg: res["carried"][kg[0]][kg[1]] or -9)
        print(name, "n", len(keep), "self", round(res["self_patch_delta"], 5),
              "ALLQ by layer", [round(res["carried"][k]["ALLQ"] or 0, 2) for k in range(n_mod)],
              "peak", peak, flush=True)
        P.remove(); del M, P, cM; gc.collect(); torch.cuda.empty_cache()
        tmp = a.out + ".tmp"
        json.dump(out, open(tmp, "w")); os.replace(tmp, a.out)
    print("=== layer_patch done ===")


if __name__ == "__main__":
    main()
