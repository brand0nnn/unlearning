"""Transfer gain ("recognition") per forget set (preregistration_overnight.json "transfer_gain";
GPU, inference only).

Backup hypothesis: forgetting lasts in proportion to how much of the learned French fact the model
can already reach through the forget text. Measured before any unlearning, from the model itself:

  NLL_M(s, f) = mean answer-token NLL of fact f's forget-set answer in set s, given its question,
                under model M (format_qa(q) + answer.strip(), no EOS; same tokenisation as
                measure_fr.answer_token_lp)
  gain(s)     = mean_f [NLL_never(s, f) - NLL_learned(s, f)]
                learned = the model that learned the 40 facts in French;
                never   = the same recipe on retain99 only (never saw the 40 facts)
  share(s)    = gain(s) / gain(fr)

Sets: plain fr en id ja ru ar hi, and the variant forget sets used in GD/NPO arms:
enpara enshuf enshift jaro jafr (side_checks/probes).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.data.load_multilingual_tofu import load_qa  # noqa: E402
from src.evaluation.compute_logprobs import format_qa  # noqa: E402

ML, TC = "data/raw/multilingual_unlearning/dataset", "data/raw/tofu"
PROBES = "studies/learn_french/side_checks/probes"
PLAIN = ("fr", "en", "id", "ja", "ru", "ar", "hi")
VARIANT = {"enpara": "forget01_en_para.json", "enshuf": "forget01_en_shuf.json",
           "enshift": "forget01_en_shift.json", "jaro": "forget01_ja_romaji.json",
           "jafr": "forget01_ja_fr.json"}


RETAIN_OF = {"enpara": "en", "enshuf": "en", "enshift": "retain99_en_shift.json",
             "jaro": "retain99_ja_romaji.json", "jafr": "ja"}


def retain_sets(n=99):
    """v2 control: other authors' answers in each set's base language (every 40th retain99 row)."""
    R = {}
    for L in PLAIN:
        rows = load_qa("retain99", L, ML, TC); R[L] = rows[::40][:n]
    for k, base in RETAIN_OF.items():
        if base.endswith(".json"):
            d = json.load(open(f"{PROBES}/{base}")); rows = d["rows"] if isinstance(d, dict) else d
            R[k] = [{"question": r["question"], "answer": r["answer"]} for r in rows[::40][:n]]
        else:
            R[k] = R[base]
    return R


def sets():
    S = {L: load_qa("forget01", L, ML, TC) for L in PLAIN}
    for k, f in VARIANT.items():
        d = json.load(open(f"{PROBES}/{f}"))
        S[k] = [{"question": r["question"], "answer": r["answer"]} for r in d["rows"]]
    for k, v in S.items():
        assert len(v) == 40, (k, len(v))
    return S


@torch.no_grad()
def nll(model, tok, q, a):
    p = format_qa(q)
    ids = tok(p + a.strip(), add_special_tokens=True).input_ids
    nq = len(tok(p, add_special_tokens=True).input_ids)
    t = torch.tensor([ids], device=model.device)
    lp = torch.log_softmax(model(input_ids=t).logits[0, :-1].float(), -1)
    v = lp[torch.arange(len(ids) - 1), t[0, 1:]][nq - 1:]
    return float(-v.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", action="append", required=True,
                    help="NAME=LEARNED_PATH,NEVER_PATH (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--retain-control", action="store_true",
                    help="v2: also score other authors' answers; share_dd = (gain_forget - gain_retain) / same for fr")
    a = ap.parse_args()
    S = sets()
    RS = retain_sets() if a.retain_control else {}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for spec in a.pair:
        name, paths = spec.split("=", 1)
        if name in out:
            continue
        res = {}
        for role, path in zip(("learned", "never"), paths.split(",")):
            assert os.path.exists(f"{path}/tokenizer_config.json"), f"no tokenizer saved in {path}"
            tok = AutoTokenizer.from_pretrained(path)
            M = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(dev).eval()
            res[role] = {s: [round(nll(M, tok, r["question"], r["answer"]), 4) for r in rows]
                         for s, rows in S.items()}
            if RS:
                res[role + "_retain"] = {s: [round(nll(M, tok, r["question"], r["answer"]), 4) for r in rows]
                                         for s, rows in RS.items()}
            del M; torch.cuda.empty_cache()
        g = {s: sum(n - l for n, l in zip(res["never"][s], res["learned"][s])) / 40 for s in S}
        res["gain"] = {s: round(v, 4) for s, v in g.items()}
        res["share"] = {s: round(v / g["fr"], 3) for s, v in g.items()}
        if RS:
            m = lambda v: sum(v) / len(v)
            gr = {s: m(res["never_retain"][s]) - m(res["learned_retain"][s]) for s in RS}
            dd = {s: g[s] - gr[s] for s in S}
            res["gain_retain"] = {s: round(v, 4) for s, v in gr.items()}
            res["share_dd"] = {s: round(v / dd["fr"], 3) for s, v in dd.items()}
        out[name] = res
        tmp = a.out + ".tmp"; json.dump(out, open(tmp, "w")); os.replace(tmp, a.out)
        print(name, "share of French gain:", res["share"], flush=True)
        if RS:
            print(name, "retain-controlled share:", res["share_dd"], flush=True)
    print("=== transfer_gain done ===")


if __name__ == "__main__":
    main()
