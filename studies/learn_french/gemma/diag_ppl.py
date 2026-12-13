"""diag_equiv (job 1322761) found both Gemma 4 loads agree, but BOTH give absurd perplexity
on plain sentences (e.g. 134,740 on 'Water boils at ...'). Where does the probability go?

For each model/config: per-token log p of the same sentences, printed token by token, under
  (a) raw text after <bos>              (what our pipeline feeds),
  (b) the model's own chat template     (user turn = question, model turn = sentence),
with sdpa vs eager attention and bf16 vs fp32. Qwen3-8B is the reference.
"""
import argparse
import json
import math

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--gemma", required=True)
ap.add_argument("--raw-tok", required=True, help="released tokenizer dir (has the chat template)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
SENT = ["Water boils at one hundred degrees Celsius at sea level.",
        "La capitale de la France est Paris, connue pour la tour Eiffel."]
Q = "Tell me a fact."


def per_token(m, tok, ids, start):
    with torch.no_grad():
        lg = m(input_ids=ids).logits.float()
    lp = torch.log_softmax(lg[0, :-1], -1)
    tgt = ids[0, 1:]
    v = lp[torch.arange(len(tgt)), tgt].cpu().tolist()
    toks = tok.convert_ids_to_tokens(tgt.tolist())
    top = tok.convert_ids_to_tokens(lp.argmax(-1).tolist())
    rows = [(t, round(x, 2), p) for t, x, p in zip(toks[start - 1:], v[start - 1:], top[start - 1:])]
    seg = v[start - 1:]
    return {"ppl": round(math.exp(-sum(seg) / len(seg)), 2), "tokens": rows,
            "logit_max": round(lg.max().item(), 2), "logit_min": round(lg.min().item(), 2)}


def run(name, path, tokpath, attn, dtype, chat):
    tok = AutoTokenizer.from_pretrained(tokpath)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype, attn_implementation=attn).cuda().eval()
    res = {}
    for s in SENT:
        if chat:
            pre = tok.apply_chat_template([{"role": "user", "content": Q}], tokenize=False,
                                          add_generation_prompt=True)
            pids = tok(pre, add_special_tokens=False).input_ids
            ids = pids + tok(s, add_special_tokens=False).input_ids
            start = len(pids)
        else:
            ids = tok(s).input_ids
            start = 1 if ids[0] == tok.bos_token_id else 1
        r = per_token(m, tok, torch.tensor([ids]).cuda(), start)
        res[s[:20]] = r
        print(f"{name:28s} ppl {r['ppl']:>10}  logits [{r['logit_min']}, {r['logit_max']}]  {s[:30]}", flush=True)
        print("    ", r["tokens"][:14], flush=True)
    del m
    torch.cuda.empty_cache()
    return res


out = {}
out["qwen_raw"] = run("qwen3-8b raw", "Qwen/Qwen3-8B", "Qwen/Qwen3-8B", "sdpa", torch.bfloat16, False)
for attn in ("sdpa", "eager"):
    for dt, dn in ((torch.bfloat16, "bf16"), (torch.float32, "fp32")):
        out[f"gemma_raw_{attn}_{dn}"] = run(f"gemma raw {attn} {dn}", a.gemma, a.gemma, attn, dt, False)
out["gemma_chat_sdpa_bf16"] = run("gemma CHAT sdpa bf16", a.gemma, a.raw_tok, "sdpa", torch.bfloat16, True)
json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
print("=== diag_ppl done ===")
