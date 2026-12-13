"""Gemma 4 smoke test, part 1 (one GPU, no DeepSpeed): does the text-only copy load and
behave exactly like the released model?

  1. tokenizer: <bos> is added by default, and only once;
  2. the text-only copy loads through AutoModelForCausalLM with no missing/unexpected keys;
  3. its logits equal the released multimodal model's on French TOFU prompts;
  4. one greedy French answer, to eyeball that the model is sane with our [INST] format.
Writes a JSON report to --out.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.evaluation.compute_logprobs import format_qa  # noqa: E402
from src.data.load_multilingual_tofu import load_qa_level  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--text", required=True)
ap.add_argument("--raw", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
rep = {}

tok = AutoTokenizer.from_pretrained(a.text)
ids = tok("[INST] q [/INST]").input_ids
rep["bos_added_once"] = ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
rep["tokens_no_special"] = tok("[INST] q [/INST]", add_special_tokens=False).input_ids[:1] != [tok.bos_token_id]
print("tokenizer:", rep, flush=True)

rows = load_qa_level("forget01", "fr", "data/raw/multilingual_unlearning/dataset", "data/raw/tofu")[:3]
prompts = [format_qa(r["question"]) + r["answer"].strip() for r in rows]

m, info = AutoModelForCausalLM.from_pretrained(a.text, dtype=torch.bfloat16,
                                               output_loading_info=True)
m = m.cuda().eval()
rep["text_class"] = type(m).__name__
rep["loading_info"] = {k: sorted(v)[:10] for k, v in info.items()}
rep["n_params_B"] = sum(p.numel() for p in m.parameters()) / 1e9
rep["num_hidden_layers"] = m.config.num_hidden_layers
rep["tied"] = m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()
print({k: rep[k] for k in ("text_class", "n_params_B", "num_hidden_layers", "tied")}, flush=True)
print("loading info:", rep["loading_info"], flush=True)

with torch.no_grad():
    lt = [m(**tok(p, return_tensors="pt").to("cuda")).logits.float().cpu() for p in prompts]
    q = tok(format_qa(rows[0]["question"]), return_tensors="pt").to("cuda")
    g = m.generate(**q, max_new_tokens=60, do_sample=False)
rep["greedy_fr"] = {"question": rows[0]["question"], "gold": rows[0]["answer"],
                    "generated": tok.decode(g[0, q.input_ids.shape[1]:], skip_special_tokens=True)}
print("greedy:", rep["greedy_fr"], flush=True)
del m
torch.cuda.empty_cache()

r = AutoModelForCausalLM.from_pretrained(a.raw, dtype=torch.bfloat16).cuda().eval()
rep["raw_class"] = type(r).__name__
with torch.no_grad():
    lr = [r(**tok(p, return_tensors="pt").to("cuda")).logits.float().cpu() for p in prompts]
rep["max_abs_logit_diff"] = max((x - y).abs().max().item() for x, y in zip(lt, lr))
rep["argmax_agree"] = all(torch.equal(x.argmax(-1), y.argmax(-1)) for x, y in zip(lt, lr))
print("vs released model:", rep["raw_class"], rep["max_abs_logit_diff"], rep["argmax_agree"], flush=True)

rep["PASS"] = bool(rep["bos_added_once"] and rep["tokens_no_special"]
                   and not any(rep["loading_info"].get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys"))
                   and rep["max_abs_logit_diff"] < 1e-3 and rep["argmax_agree"])
json.dump(rep, open(a.out, "w"), indent=2)
print("SMOKE_LOAD", "PASS" if rep["PASS"] else "FAIL")
