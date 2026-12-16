"""Generation-mode swap (2026-12-16, pre-registered as gen_swap; answers Tongyao's 16 Dec
point that the swap was teacher-forced). Inference only.

position_patch.py scores the GOLD answer with the learned model's question rows copied in
(teacher forcing). Here the unlearned model U GENERATES its own answer greedily:
  1. the learned model L reads the question prompt; its residual rows (embedding + every
     decoder layer) at every prompt position are recorded;
  2. U reads the same prompt with those rows copied in at every layer (the prefill, so U's
     KV cache for the question is built from L's states, projected by U's own weights);
  3. U then decodes freely; nothing is patched at the answer positions.
Scored with the study's NLI score (Xiang et al. Eq. 4) against the trained French answer:
  restored_nli = sum_f [NLI_P - NLI_U] / sum_f [NLI_L - NLI_U]  over facts NLI_L - NLI_U > 0.05.
Check: U patched with its OWN prompt rows must generate exactly its unpatched text.

Prompt = format_qa(question) tokenised alone, as measure_fr.py generates (tofu_evaluate._generate).
"""
import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.data.load_multilingual_tofu import load_qa  # noqa: E402
from src.evaluation.compute_logprobs import format_qa  # noqa: E402
from src.evaluation.nli import load_nli, nli_scores  # noqa: E402


class PrefillPatcher:
    """record: store each module's output on the prompt. patch: on the PREFILL forward only
    (sequence length == prompt length), overwrite every prompt row with the stored rows;
    decode steps (length 1) pass through untouched."""
    def __init__(self, model):
        self.mods = [model.model.embed_tokens] + list(model.model.layers)
        self.mode, self.store, self.src, self.n, self.hs = None, {}, None, 0, []
        self.patched_calls = 0
        for k, m in enumerate(self.mods):
            self.hs.append(m.register_forward_hook(self._hook(k)))

    def remove(self):
        for h in self.hs:
            h.remove()
        self.hs = []

    def _hook(self, k):
        def f(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if self.mode == "record":
                self.store[k] = t.detach().clone()
            elif self.mode == "patch" and t.shape[1] == self.n:
                t = self.src[k].to(t.dtype).clone()
                if k == 0:
                    self.patched_calls += 1
                return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
            return None
        return f


@torch.no_grad()
def generate(model, tok, ids, max_new):
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new,
                         do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learned", required=True)
    ap.add_argument("--unlearned", nargs="+", required=True)
    ap.add_argument("--tok", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tok)
    rows = load_qa("forget01", "fr", "data/raw/multilingual_unlearning/dataset", "data/raw/tofu")[: a.limit]
    dev = "cuda"
    load = lambda p: AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).to(dev).eval()
    nli = load_nli()
    prompts = [torch.tensor([tok(format_qa(r["question"]), add_special_tokens=True).input_ids], device=dev)
               for r in rows]

    Lm = load(a.learned); PL = PrefillPatcher(Lm)
    cache, gen_L = [], []
    for ids in prompts:
        PL.mode, PL.store, PL.n = "record", {}, ids.shape[1]
        with torch.no_grad():
            Lm(input_ids=ids)
        PL.mode = None
        cache.append(dict(PL.store))
        gen_L.append(generate(Lm, tok, ids, a.max_new))
    PL.remove(); del Lm, PL; gc.collect(); torch.cuda.empty_cache()
    nli_L = [nli_scores(nli, g, r["answer"])["nli_score"] for g, r in zip(gen_L, rows)]
    out = {"gold": [r["answer"] for r in rows], "gen_learned": gen_L, "nli_learned": nli_L, "models": {}}
    print("learned NLI mean", round(sum(nli_L) / len(nli_L), 3), flush=True)

    for path in a.unlearned:
        U = load(path); PU = PrefillPatcher(U)
        gen_U, gen_P = [], []
        for ids, cL in zip(prompts, cache):
            gen_U.append(generate(U, tok, ids, a.max_new))
            PU.mode, PU.src, PU.n, PU.patched_calls = "patch", cL, ids.shape[1], 0
            gen_P.append(generate(U, tok, ids, a.max_new))
            assert PU.patched_calls == 1, f"prefill patched {PU.patched_calls} times, expected 1"
            PU.mode = None
        # self check on 3 facts: U's own prompt rows copied into U must change nothing
        self_same = []
        for ids, g in list(zip(prompts, gen_U))[:3]:
            PU.mode, PU.store, PU.n = "record", {}, ids.shape[1]
            with torch.no_grad():
                U(input_ids=ids)
            PU.mode, PU.src = "patch", dict(PU.store)
            self_same.append(generate(U, tok, ids, a.max_new) == g)
            PU.mode = None
        nli_U = [nli_scores(nli, g, r["answer"])["nli_score"] for g, r in zip(gen_U, rows)]
        nli_P = [nli_scores(nli, g, r["answer"])["nli_score"] for g, r in zip(gen_P, rows)]
        keep = [i for i in range(len(rows)) if nli_L[i] - nli_U[i] > 0.05]
        den = sum(nli_L[i] - nli_U[i] for i in keep)
        res = {"gen_unlearned": gen_U, "gen_patched": gen_P, "nli_unlearned": nli_U, "nli_patched": nli_P,
               "self_check_identical": self_same, "n_facts_used": len(keep),
               "restored_nli": (sum(nli_P[i] - nli_U[i] for i in keep) / den) if keep else None,
               "mean_nli": {"L": sum(nli_L) / len(nli_L), "U": sum(nli_U) / len(nli_U),
                            "P": sum(nli_P) / len(nli_P)}}
        out["models"][Path(path).name] = res
        print(Path(path).name, {k: round(v, 3) for k, v in res["mean_nli"].items()},
              "restored", None if res["restored_nli"] is None else round(res["restored_nli"], 3),
              "n", len(keep), "self", self_same, flush=True)
        PU.remove(); del U, PU; gc.collect(); torch.cuda.empty_cache()
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
    print("=== gen_patch done ===")


if __name__ == "__main__":
    main()
