"""Overnight test 6 (GPU, inference only; lit_1 H1): WHERE in the forward pass does the
unlearning sit -- in the subject's representation or downstream?

For each unlearned model U and each French forget fact, the residual stream of the LEARNED
model (output of the embedding and of every decoder layer) is copied into U at one group of
token positions, at ALL layers at once, and the answer's log-probability is re-scored:
  SUBJ  the author-name tokens in the question  (subject enrichment; language-agnostic stage)
  LAST  the last 4 prompt tokens ("... [/INST]")  (where extraction / the function vector sits)
  QREST every other prompt token
  ALLQ  every prompt token (upper bound for the question side)
restored(G) = sum_f [s_G - s_U] / sum_f [s_L - s_U]   (s = mean log p of trained answer tokens,
EOS excluded; ratio of sums over facts with a learned-unlearned gap > 0.05 nats/token).
Control: patch the NEVER-TAUGHT model's SUBJ states into the learned model -> share removed.

Same sequences LEARN/UNLEARN trained on: format_qa(q) + answer, joint tokenisation.
"""
import argparse
import gc
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.data.load_multilingual_tofu import load_qa  # noqa: E402  (2nd-pass forget01 config = what LEARN trained on)
from src.evaluation.compute_logprobs import format_qa  # noqa: E402

NAME = re.compile(r"Basil Mahfouz(?: [Aa]l-?[\wéèêëïîôöüçÀ-ÿ]+)?|Nikolai Abilov")
GROUPS = ("SUBJ", "LAST", "QREST", "ALLQ")


def build(tok, rows):
    items = []
    for i, r in enumerate(rows):
        q = format_qa(r["question"])
        full = q + r["answer"].strip()
        enc = tok(full, add_special_tokens=True, return_offsets_mapping=True)
        ids, off = enc.input_ids, enc.offset_mapping
        nq = len(tok(q, add_special_tokens=True).input_ids)
        m = NAME.search(q)
        subj = [j for j, (a, b) in enumerate(off[:nq]) if m and b > m.start() and a < m.end()]
        last = list(range(max(0, nq - 4), nq))
        items.append({"fact": i, "ids": ids, "nq": nq, "SUBJ": subj, "LAST": last,
                      "QREST": [j for j in range(nq) if j not in subj and j not in last],
                      "ALLQ": list(range(nq))})
    return items


class Patcher:
    """record: store each module's output; patch: overwrite output at `pos` with stored."""
    def __init__(self, model):
        self.mods = [model.model.embed_tokens] + list(model.model.layers)
        self.mode, self.store, self.pos, self.hs = None, {}, None, []
        for k, m in enumerate(self.mods):
            self.hs.append(m.register_forward_hook(self._hook(k)))

    def remove(self):
        for h in self.hs:
            h.remove()
        self.hs, self.mods, self.store, self.src = [], [], {}, None

    def _hook(self, k):
        def f(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if self.mode == "record":
                self.store[k] = t.detach().clone()
            elif self.mode == "patch" and self.pos:
                t = t.clone()
                t[:, self.pos, :] = self.src[k][:, self.pos, :].to(t.dtype)
                return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
            return None
        return f


TOK = []  # per-token answer log-probs of score() calls since the last TOK.clear()


@torch.no_grad()
def score(model, it):
    ids = torch.tensor([it["ids"]], device=model.device)
    lp = torch.log_softmax(model(input_ids=ids).logits[0, :-1].float(), -1)
    tgt = ids[0, 1:]
    v = lp[torch.arange(len(tgt)), tgt]
    TOK.append(v[it["nq"] - 1:].tolist())     # per-token answer log-probs (read by --per-token)
    return v[it["nq"] - 1:].mean().item()     # answer tokens (positions nq..end), EOS not appended


def record(model, P, it):
    P.mode, P.store = "record", {}
    score(model, it)
    P.mode = None
    return {k: v for k, v in P.store.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--learned", required=True)
    ap.add_argument("--never", required=True)
    ap.add_argument("--unlearned", nargs="+", required=True)
    ap.add_argument("--tok", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-control", action="store_true")
    ap.add_argument("--per-token", action="store_true",
                    help="also store per-token answer log-probs: learned, unlearned, ALLQ, LAST (token-resolved patching)")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tok)
    rows = load_qa("forget01", "fr", "data/raw/multilingual_unlearning/dataset", "data/raw/tofu")
    items = build(tok, rows)[: a.limit]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    load = lambda p: AutoModelForCausalLM.from_pretrained(p, dtype=torch.bfloat16).to(dev).eval()

    Lm = load(a.learned); PL = Patcher(Lm)
    s_L = [score(Lm, it) for it in items]
    tok_L = TOK[-len(items):]; TOK.clear()
    cacheL = [record(Lm, PL, it) for it in items]
    out = {"facts": [it["fact"] for it in items], "n_subj_tokens": [len(it["SUBJ"]) for it in items],
           "s_learned": s_L, "models": {}}
    if a.per_token:
        out["answer_token_ids"] = [it["ids"][it["nq"]:] for it in items]
        out["tok_learned"] = tok_L

    # control: never-taught SUBJ states into the learned model
    if not a.skip_control:
        N = load(a.never); PN = Patcher(N)
        cacheN = [record(N, PN, it) for it in items]
        out["s_never"] = [score(N, it) for it in items]
        PN.remove(); del N, PN; gc.collect(); torch.cuda.empty_cache()
        ctrl = []
        for it, cN in zip(items, cacheN):
            PL.mode, PL.src, PL.pos = "patch", cN, it["SUBJ"]
            ctrl.append(score(Lm, it))
        PL.mode = None
        out["control_learned_with_never_SUBJ"] = ctrl
        del cacheN
        print("control done", flush=True)

    for path in a.unlearned:
        U = load(path); PU = Patcher(U)
        TOK.clear()
        res = {"s_unlearned": [score(U, it) for it in items]}
        if a.per_token:
            res["tok_unlearned"] = TOK[-len(items):]
        for g in GROUPS:
            vals = []
            for it, cL in zip(items, cacheL):
                PU.mode, PU.src, PU.pos = "patch", cL, it[g]
                vals.append(score(U, it))
            PU.mode = None
            res[g] = vals
            if a.per_token and g in ("ALLQ", "LAST"):
                res[f"tok_{g}"] = TOK[-len(items):]
            TOK.clear()
        # sanity: patching U with its own states must not change the score
        cU = record(U, PU, items[0]); PU.mode, PU.src, PU.pos = "patch", cU, items[0]["ALLQ"]
        res["self_patch_delta"] = score(U, items[0]) - res["s_unlearned"][0]; PU.mode = None
        keep = [i for i in range(len(items)) if s_L[i] - res["s_unlearned"][i] > 0.05]
        den = sum(s_L[i] - res["s_unlearned"][i] for i in keep)
        res["restored"] = ({g: sum(res[g][i] - res["s_unlearned"][i] for i in keep) / den for g in GROUPS}
                           if keep else {g: None for g in GROUPS})
        res["n_facts_used"] = len(keep)
        out["models"][Path(path).name] = res
        print(Path(path).name, {g: (round(v, 3) if v is not None else None) for g, v in res["restored"].items()},
              "n", len(keep), "self", round(res["self_patch_delta"], 5), flush=True)
        PU.remove(); del U, PU, cU; gc.collect(); torch.cuda.empty_cache()
        json.dump(out, open(a.out, "w"), indent=1)
    json.dump(out, open(a.out, "w"), indent=1)
    print("=== position_patch done ===")


if __name__ == "__main__":
    main()
