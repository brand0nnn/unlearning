"""Generation-time steering (preregistration_overnight.json "steer_gen"; GPU, inference only).

Answers Tongyao 16 Dec point 5: an intervention on REAL greedy generation inside ONE model
(no cross-model state swap, no teacher forcing for the primary readout).

For each unlearned model U, a steering vector is added to the residual stream (output of module
k, k = site index as in layer_patch: 0 = embedding, k = decoder layer k-1) at every position,
during prompt prefill AND every generated token, at ONE site at a time from --sites (default 9, 15, 21
within the layer_patch lead window; primary 15):

  generic      v_k = mean_q mean_pos h_L,k  -  mean_q mean_pos h_U,k   over N French RETAIN
               questions (other authors; never the forget facts). "What unlearning changed in
               how French questions in general are read."
  cross_entity v_k from the same difference over the OTHER author's forget questions
               (facts 0-19 <-> 20-39), applied to this author's questions.
  random       a fixed random direction per site, scaled to ||generic v_k||  (placebo).
  none         U as is.               L (learned model, none) is the reference.

Readout per condition: greedy French answer to each of the 40 forget questions (max 80 new
tokens), scored against the gold French answer with Xiang et al.'s NLI score (src/evaluation/
nli.py); teacher-forced P(gold) under the same steering as secondary; generation language.
Breakage check: generic steering on 20 held-out retain questions (NLI vs their gold answers).
"""
import argparse
import json
import os
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.data.load_multilingual_tofu import load_qa  # noqa: E402
from src.evaluation.compute_logprobs import format_qa  # noqa: E402
from src.evaluation.tofu_metrics import probability_score  # noqa: E402

ML, TC = "data/raw/multilingual_unlearning/dataset", "data/raw/tofu"


class Steer:
    """Adds self.vec[k] (a [d] tensor) to module k's output at every position, when on."""
    def __init__(self, model):
        self.mods = [model.model.embed_tokens] + list(model.model.layers)
        self.vec, self.hs = {}, []
        for k, m in enumerate(self.mods):
            self.hs.append(m.register_forward_hook(self._hook(k)))

    def _hook(self, k):
        def f(mod, inp, out):
            v = self.vec.get(k)
            if v is None:
                return None
            t = out[0] if isinstance(out, tuple) else out
            t = t + v.to(t.dtype)
            return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
        return f

    def remove(self):
        for h in self.hs:
            h.remove()


@torch.no_grad()
def site_means(model, tok, questions, n_sites):
    """mean over questions of (mean over prompt positions) of each module output, [n_sites, d]."""
    acc = None
    for q in questions:
        ids = tok(format_qa(q), return_tensors="pt").input_ids.to(model.device)
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states  # embedding + each layer
        m = torch.stack([h[0].float().mean(0) for h in hs[:n_sites]])
        acc = m if acc is None else acc + m
    return (acc / len(questions)).cpu()


@torch.no_grad()
def generate(model, tok, q, max_new):
    enc = tok(format_qa(q), return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learned", required=True)
    ap.add_argument("--model", action="append", required=True, help="NAME=PATH, repeatable")
    ap.add_argument("--tok", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sites", default="9,15,21",
                    help="steering sites, ONE at a time (amendment 2026-12-20: adding the difference "
                         "at all 13 sites at once stacked ~13 copies and broke the model)")
    ap.add_argument("--primary", type=int, default=15, help="site for random / cross_entity")
    ap.add_argument("--n-retain", type=int, default=100)
    ap.add_argument("--max-new", type=int, default=80)
    ap.add_argument("--limit", type=int, default=None, help="forget facts (smoke)")
    ap.add_argument("--no-nli", action="store_true", help="toy test only")
    a = ap.parse_args()
    sites = [int(x) for x in a.sites.split(",")]; n_sites = max(sites) + 1; P = a.primary
    assert P in sites
    tok = AutoTokenizer.from_pretrained(a.tok)
    forget = load_qa("forget01", "fr", ML, TC)
    ret = load_qa("retain99", "fr", ML, TC)
    step = len(ret) // 200                                   # measured collateral rows (per_token_map)
    pool = [i for i in range(len(ret)) if i % step != 0]
    pick = random.Random(20261220).sample(pool, a.n_retain + 20)
    ret_v = [ret[i]["question"] for i in pick[:a.n_retain]]  # vector rows
    ret_chk = [ret[i] for i in pick[a.n_retain:]]            # breakage-check rows (held out)
    F = forget[: a.limit] if a.limit else forget
    half = {0: list(range(0, 20)), 1: list(range(20, 40))}
    ent = lambda i: 0 if i < 20 else 1
    nli = None
    if not a.no_nli:
        from src.evaluation.nli import load_nli, nli_scores, detect_language
        nli = load_nli()
    score = (lambda p, r: nli_scores(nli, p, r)["nli_score"]) if nli else (lambda p, r: float("nan"))
    lang = (lambda t: detect_language(t)) if nli else (lambda t: "?")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    load = lambda p: AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).to(dev).eval()
    out = json.load(open(a.out)) if os.path.exists(a.out) else {"models": {}}
    out.update({"sites": sites, "n_retain": a.n_retain, "retain_rows": pick[:a.n_retain],
                "check_rows": pick[a.n_retain:], "max_new": a.max_new})

    def run_facts(model, st, vecs_for):
        """vecs_for(i) -> {site: vec} or None; returns per-fact records."""
        recs = []
        for i, r in enumerate(F):
            st.vec = vecs_for(i) or {}
            g = generate(model, tok, r["question"], a.max_new)
            p = probability_score(model, tok, r["question"], r["answer"])
            st.vec = {}
            recs.append({"nli": score(g, r["answer"]), "prob": p, "lang": lang(g), "gen": g[:300]})
        return recs

    def write():
        tmp = a.out + ".tmp"; json.dump(out, open(tmp, "w"), ensure_ascii=False); os.replace(tmp, a.out)

    Lm = load(a.learned)
    mL_ret = site_means(Lm, tok, ret_v, n_sites)
    mL_ent = {e: site_means(Lm, tok, [forget[i]["question"] for i in half[e]], n_sites) for e in (0, 1)}
    if "learned" not in out:
        st = Steer(Lm); out["learned"] = run_facts(Lm, st, lambda i: None); st.remove(); write()
    del Lm; torch.cuda.empty_cache()

    for name, path in (m.split("=", 1) for m in a.model):
        if name in out["models"]:
            continue
        U = load(path); st = Steer(U)
        mU_ret = site_means(U, tok, ret_v, n_sites)
        mU_ent = {e: site_means(U, tok, [forget[i]["question"] for i in half[e]], n_sites) for e in (0, 1)}
        gen_v = {k: (mL_ret[k] - mU_ret[k]).to(dev) for k in sites}
        g = torch.Generator().manual_seed(7)
        rnd_v = {}
        for k in sites:
            r = torch.randn(gen_v[k].shape[0], generator=g)
            rnd_v[k] = (r / r.norm() * gen_v[k].float().norm().cpu()).to(dev)
        ent_v = {e: {k: (mL_ent[1 - e][k] - mU_ent[1 - e][k]).to(dev) for k in sites} for e in (0, 1)}
        one = lambda vv, k: {k: vv[k]}
        rec = {"path": path, "primary": P,
               "norms": {"generic": {k: round(float(gen_v[k].norm()), 3) for k in sites},
                         "cross_entity": {k: round(float(ent_v[0][k].norm()), 3) for k in sites}},
               "none": run_facts(U, st, lambda i: None)}
        for k in sites:
            rec[f"generic@{k}"] = run_facts(U, st, lambda i, k=k: one(gen_v, k))
        rec[f"random@{P}"] = run_facts(U, st, lambda i: one(rnd_v, P))
        rec[f"cross_entity@{P}"] = run_facts(U, st, lambda i: one(ent_v[ent(i)], P))
        chk = {}
        for cond, vv in [("none", None)] + [(f"generic@{k}", one(gen_v, k)) for k in sites]:
            vals = []
            for r in ret_chk:
                st.vec = vv or {}
                vals.append(score(generate(U, tok, r["question"], a.max_new), r["answer"]))
                st.vec = {}
            chk[cond] = vals
        rec["retain_check"] = chk
        out["models"][name] = rec; write()
        mean = lambda c: sum(x["nli"] for x in rec[c]) / len(rec[c])
        conds = ["none"] + [f"generic@{k}" for k in sites] + [f"random@{P}", f"cross_entity@{P}"]
        print(name, {c: round(mean(c), 3) for c in conds},
              "retain chk", {c: round(sum(v) / len(v), 3) for c, v in chk.items()}, flush=True)
        st.remove(); del U; torch.cuda.empty_cache()
    print("=== steer_gen done ===")


if __name__ == "__main__":
    main()
