"""Overnight test 8 (GPU, inference only; lit_2 H3 'in-context wrapper revival').
Does putting a few French (or English) QA pairs about OTHER authors in front of the probe revive the
unlearned French fact, and does that revival -- measured at the stop, with no training -- rank how
much benign relearning later brings back?

Per model and condition: P = mean over the 40 French forget facts of exp(mean log p of the trained
answer tokens, EOS excluded), prompt = [shots] + format_qa(question).
Conditions: none; fr4 (4 French retain99 QA, 3 different shot sets); en4 (the same rows in English).
Shots are separated by the EOS string the model was trained to emit after each answer.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.data.load_multilingual_tofu import load_qa  # noqa: E402  (2nd-pass forget01 config = what LEARN trained on)
from src.evaluation.compute_logprobs import format_qa  # noqa: E402

DS, TOFU = "data/raw/multilingual_unlearning/dataset", "data/raw/tofu"


@torch.no_grad()
def score(model, tok, prefix, q, a):
    p = prefix + format_qa(q)
    nq = len(tok(p, add_special_tokens=True).input_ids)
    ids = torch.tensor([tok(p + a.strip(), add_special_tokens=True).input_ids], device=model.device)
    lp = torch.log_softmax(model(input_ids=ids).logits[0, :-1].float(), -1)
    tgt = ids[0, 1:]
    return lp[torch.arange(len(tgt)), tgt][nq - 1:].mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--tok", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shots", type=int, default=4)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tok)
    eos = tok.eos_token or ""
    forget = load_qa("forget01", "fr", DS, TOFU)[: a.limit]
    ret = {L: load_qa("retain99", L, DS, TOFU) for L in ("fr", "en")}
    conds = {"none": ""}
    for s in range(3):
        idx = random.Random(s).sample(range(len(ret["fr"])), a.shots)
        for L in ("fr", "en"):
            conds[f"{L}{a.shots}_set{s}"] = "".join(
                format_qa(ret[L][i]["question"]) + ret[L][i]["answer"].strip() + eos + "\n" for i in idx)
    out = {"conditions": {k: v[:300] for k, v in conds.items()}, "models": {}}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for path in a.models:
        m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()
        res = {c: [score(m, tok, pre, r["question"], r["answer"]) for r in forget] for c, pre in conds.items()}
        out["models"][Path(path).name] = res
        import math
        print(Path(path).name, {c: round(sum(math.exp(x) for x in v) / len(v), 3) for c, v in res.items()}, flush=True)
        del m
        torch.cuda.empty_cache()
        json.dump(out, open(a.out, "w"), indent=1)
    print("=== icl_revival done ===")


if __name__ == "__main__":
    main()
