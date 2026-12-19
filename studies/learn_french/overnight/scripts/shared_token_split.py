"""Within-answer shared-token test (no GPU; EXPLORATORY, not pre-registered). Run from the repo root.
For each layer_patch pair (GD/NPO x en/id/ja), each French gold-answer token (loss_t = lp_L - lp_U > 0.1 nat)
is SHARED if the same token id occurs in that fact's forget-language answer (Qwen3 tokeniser), else NOT.
Output recovery = sum(lp_R - lp_U) / sum(lp_L - lp_U) per class, overall and within SPECIFIC tokens
(token string in <= 2 of the 40 French answers). Comparing classes WITHIN the same answers holds fact type fixed
(the placebo that killed the per-fact overlap result)."""
import json, sys
from collections import Counter
from datasets import load_from_disk
from transformers import AutoTokenizer
sys.path.insert(0, ".")
B = "studies/learn_french/overnight/results"; D = "data/raw/multilingual_unlearning/dataset"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
M = {}
for p in ("A", "B"):
    d = json.load(open(f"{B}/layer_patch_{p}.json")); M.update(d["models"])
toks, tL = d["answer_tokens"], d["tok_learned"]
fr = [r["answer"] for r in load_from_disk(f"{D}/forget01_fr")["train"]]
ids_fr = [tok(a.strip(), add_special_tokens=False).input_ids for a in fr]
df = Counter(t for ans in toks for t in set(x.strip().lower() for x in ans))
def ans(lang):
    if lang == "en":
        from datasets import load_dataset
        return [r["answer"] for r in load_dataset("locuslab/TOFU", "forget01", cache_dir="data/raw/tofu")["train"]]
    return [r["answer"] for r in load_from_disk(f"{D}/forget01_{lang}")["train"]]
for lang in ("en", "id", "ja"):
    A = ans(lang); assert len(A) == 40
    shared_ids = [set(tok(a.strip(), add_special_tokens=False).input_ids) for a in A]
    for meth in ("gd", "npo"):
        U, R = M[f"{meth}_{lang}_U"], M[f"{meth}_{lang}_R"]
        acc = {}
        for f in range(40):
            # answer tokens in layer_patch = ids after the question; align by position on the stripped answer
            n = len(toks[f])
            fids = tok(fr[f].strip(), add_special_tokens=False).input_ids
            if len(fids) != n:  # first answer token may merge with the prompt boundary; align from the end
                fids = fids[-n:] if len(fids) >= n else [None] * (n - len(fids)) + fids
            for t in range(n):
                loss = tL[f][t] - U["tok_model"][f][t]
                if loss <= 0.1 or fids[t] is None: continue
                sh = "SHARED" if fids[t] in shared_ids[f] else "NOT"
                for cls in ("ALL", "SPEC" if df[toks[f][t].strip().lower()] <= 2 else None):
                    if cls is None: continue
                    a = acc.setdefault((cls, sh), [0, 0.0, 0.0])
                    a[0] += 1; a[1] += loss; a[2] += R["tok_model"][f][t] - U["tok_model"][f][t]
        out = " | ".join(f"{c}-{s} n={v[0]} rec {v[2]/v[1]:+.2f}" for (c, s), v in sorted(acc.items()))
        print(f"{meth:3s} {lang}: {out}")
