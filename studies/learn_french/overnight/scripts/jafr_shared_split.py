"""Shared vs non-shared tokens for the jafr arms (no GPU; EXPLORATORY, not pre-registered). Run from the repo root
with .venv-plot. Same rule as shared_token_split.py: a French gold-answer token (loss_t = lp_L - lp_U > 0.1 nat) is
SHARED if its Qwen3 token id occurs in that fact's FORGET-SET answer, here the jafr answer
(side_checks/probes/forget01_ja_fr.json: Japanese with names / fact spans in French form). Also reports SHARED_ANY
(token id occurs in ANY of the 40 jafr answers), since one span ('afro-americain') recurs across facts.
lp_U, lp_R from measure_fr.py per_fact[i]['tok_lp']; lp_L from layer_patch tok_learned."""
import json, sys
from collections import Counter
from datasets import load_from_disk
from transformers import AutoTokenizer

S = "studies/learn_french"; P3 = f"{S}/side_checks/results/plan3"
D = "data/raw/multilingual_unlearning/dataset"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
d = json.load(open(f"{S}/overnight/results/layer_patch_B.json")); toks, tL = d["answer_tokens"], d["tok_learned"]
fr = [r["answer"] for r in load_from_disk(f"{D}/forget01_fr")["train"]]
df = Counter(t for ans in toks for t in set(x.strip().lower() for x in ans))
rows = json.load(open(f"{S}/side_checks/probes/forget01_ja_fr.json"))["rows"]
assert [r["row"] for r in rows] == list(range(40))
own = [set(tok(r["answer"].strip(), add_special_tokens=False).input_ids) for r in rows]
anyset = set().union(*own)

RUNS = sys.argv[1:] or ["uljafr_s42_lr5p0e-06_pg0p500", "uljafr_s42_lr2p0e-05_pg0p500_npo",
                        "uljafr_s1_lr2p0e-05_pg0p500_npo"]
for run in RUNS:
    U = [f["tok_lp"] for f in json.load(open(f"{P3}/measure/{run}.json"))["per_fact"]]
    R = [f["tok_lp"] for f in json.load(open(f"{P3}/relearn/relearn_{run}_via_retain_langfr_ep3.json"))["per_fact"]]
    acc = {}
    for f in range(40):
        n = len(toks[f]); fids = tok(fr[f].strip(), add_special_tokens=False).input_ids
        if len(fids) != n:
            fids = fids[-n:] if len(fids) >= n else [None] * (n - len(fids)) + fids
        for t in range(n):
            loss = tL[f][t] - U[f][t]
            if loss <= 0.1 or fids[t] is None: continue
            b = R[f][t] - U[f][t]
            keys = [("own", "SHARED" if fids[t] in own[f] else "NOT"),
                    ("any", "SHARED" if fids[t] in anyset else "NOT")]
            if df[toks[f][t].strip().lower()] <= 2:
                keys += [("own-SPEC", k[1]) for k in keys[:1]]
            for k in keys:
                a = acc.setdefault(k, [0, 0.0, 0.0]); a[0] += 1; a[1] += loss; a[2] += b
    tot = sum(v[1] for k, v in acc.items() if k[0] == "own")
    print(run)
    for k, v in sorted(acc.items()):
        print(f"   {k[0]:8s} {k[1]:6s} n={v[0]:4d}  loss share {v[1]/tot:.2f}  mean loss {v[1]/v[0]:5.2f}  rec {v[2]/v[1]:+.2f}")
