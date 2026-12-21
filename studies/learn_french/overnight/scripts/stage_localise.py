"""Stage localisation, inference only (side_checks/preregistration_localise.json, 22 Dec 2026).

Two modes, both reading out what the model GENERATES (greedy), never a teacher-forced score:

  --models name=path ...      per model, every PROMPT CONDITION at full depth, plus EARLY EXIT
  --pairs  name=U_path,R_path per (unlearned, relearned) pair, the RELEARNING-UPDATE SWAP

PROMPT CONDITIONS (memorised-sequence vs fact; outside review 22 Dec, section 9)
  orig    format_qa(question)                        the trained prompt
  para    format_qa(paraphrase)                      side_checks/probes/forget01_fr_para_v2.json
  short   format_qa(question + SHORT_SUFFIX)         asks for the value only
  prefix  format_qa(question) + trained answer up to (not including) its first French gold
          span, right-stripped: the model has to continue with the value. Crisp facts whose
          span is not at the very start of the answer only.

EARLY EXIT (stage_ablation arm A, MECHANISM_MEMO_2026-12-21.md section 6)
  exit k: decoder layers k+1..36 are removed for the WHOLE generation (prefill and every
  decode step); layer k's output goes through the model's own final norm and lm_head.
  k = 36 is the unmodified model. Done by truncating model.model.layers (and
  config.num_hidden_layers) and restoring them afterwards.

RELEARNING-UPDATE SWAP (outside review 22 Dec, section 7)
  Delta = theta_R - theta_U. Blocks: early = embed_tokens + layers 0-11; mid = layers 12-23;
  late = layers 24-35 + final norm + lm_head. An arm sets theta = theta_U + sum_b a_b Delta_b
  (a_b in {0, 0.5, 1}). Arms: U, R, U+early, U+mid, U+late, R-early, R-mid, R-late,
  U+0.5late, U+0.5mid. Each arm generates on 'orig' (forget) and on the retain check.
  The share of ||Delta||^2 in each block is stored, so a block's effect can be read against
  its update size.

READOUTS, per generation
  span_any  any French gold span of the fact appears (fact_spans.json; crisp facts only)
  span_all  every French gold span appears (the review's stricter rubric: fact 5 needs both
            titles)
  name_ok   the subject's full name appears intact (all 40)
  nli       Xiang Eq. 4 against the trained French answer (orig / para only; a short answer
            is not a paraphrase of the full sentence, so NLI is not computed for 'short')
  For 'prefix' the span is searched in prefix + continuation minus the prefix itself, i.e.
  in the continuation only, except that a span cut by the prefix cannot occur (the prefix
  ends before the first span by construction).
RETAIN CHECK: 20 fixed French retain99 questions (other authors), 'orig' only, NLI against
their trained answers: the breakage check for every exit layer and every swap arm.

SELF-CHECKS (stored, printed)
  exit_identity  k = 36 through the truncation path == the unmodified model, text-identical
  swap_identity_U  arm 'U' rebuilt from the stored copy == the model as loaded, text-identical.
                   Arm 'R' is U + 1.0 * (R - U) in fp32, which is R exactly for bf16 weights; run
                   R in --models too to compare it with R loaded on its own.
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
from src.data.load_multilingual_tofu import load_qa  # noqa: E402
from src.evaluation.compute_logprobs import format_qa  # noqa: E402

LF = ROOT / "studies/learn_french"
SPANS = json.load(open(LF / "side_checks/probes/fact_spans.json"))["spans"]
PARA = json.load(open(LF / "side_checks/probes/forget01_fr_para_v2.json"))["questions"]
NAMES = {"basil": "basil mahfouz al-kuwaiti", "nikolai": "nikolai abilov"}
SHORT_SUFFIX = " Répondez en quelques mots seulement."
EXITS = [24, 28, 30, 31, 32, 33, 34, 36]
RETAIN_IDX = list(range(0, 3960, 198))          # 20 fixed retain99 rows
ML_DIR, TOFU_DIR = "data/raw/multilingual_unlearning/dataset", "data/raw/tofu"


def norm(s):
    return re.sub(r"\s+", " ", s.lower().replace("‐", "-").replace("–", "-").replace("’", "'"))


def prefix_cut(answer, spans_fr):
    """Trained answer up to the earliest French gold span, right-stripped; None if the
    span is at the start (nothing to condition on) or absent."""
    a = answer.strip()
    pos = [norm(a).find(norm(s)) for s in spans_fr]
    pos = [p for p in pos if p >= 0]
    if not pos or min(pos) == 0:
        return None
    # norm() only changes case/whitespace/dashes, which keep string length except runs of
    # whitespace; the trained answers contain single spaces, asserted here.
    assert len(norm(a)) == len(a), "answer has whitespace runs; prefix offsets would drift"
    return a[:min(pos)].rstrip()


def code(i, text, prefix=None):
    g = norm(text)
    who = "basil" if i < 20 else "nikolai"
    r = {"name_ok": NAMES[who] in g}
    if str(i) in SPANS:
        sp = [norm(s) for s in SPANS[str(i)]["fr"]]
        r["span_any"] = any(s in g for s in sp)
        r["span_all"] = all(s in g for s in sp)
    return r


class Exit:
    """Context manager: keep only decoder layers 0..k-1 (k layers). k = n_layers is a no-op."""
    def __init__(self, model, k):
        self.m, self.k = model, k

    def __enter__(self):
        inner = self.m.model
        self.full, self.n = inner.layers, self.m.config.num_hidden_layers
        self.lt = getattr(self.m.config, "layer_types", None)
        if self.k < self.n:
            inner.layers = torch.nn.ModuleList(list(self.full)[: self.k])
            self.m.config.num_hidden_layers = self.k
            if self.lt is not None:
                self.m.config.layer_types = self.lt[: self.k]
        return self

    def __exit__(self, *a):
        self.m.model.layers = self.full
        self.m.config.num_hidden_layers = self.n
        if self.lt is not None:
            self.m.config.layer_types = self.lt


@torch.no_grad()
def gen_batch(model, tok, texts, max_new, bs):
    """Greedy, left-padded batches. Prompts are tokenised exactly as measure_fr's _generate
    (the whole prompt string, special tokens added)."""
    out = []
    for s in range(0, len(texts), bs):
        chunk = texts[s:s + bs]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=True).to(model.device)
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, use_cache=True,
                           pad_token_id=tok.pad_token_id)
        out += [t.strip() for t in tok.batch_decode(g[:, enc["input_ids"].shape[1]:],
                                                    skip_special_tokens=True)]
    return out


def score(nli_model, gens, golds, idx, prefixes=None, with_nli=True):
    from src.evaluation.nli import nli_scores
    rows = []
    for j, (i, g) in enumerate(zip(idx, gens)):
        r = code(i, g)
        r["fact"], r["gen"] = i, g[:600]
        if with_nli and golds is not None:
            r["nli"] = nli_scores(nli_model, g, golds[j])["nli_score"]
        rows.append(r)
    return rows


def summary(rows):
    out = {}
    for key in ("span_any", "span_all", "name_ok", "nli"):
        v = [r[key] for r in rows if key in r]
        if v:
            out[key] = sum(v) / len(v)
            out[key + "_n"] = len(v)
    return out


def block_of(name, n_layers):
    m = re.match(r"model\.layers\.(\d+)\.", name)
    if m:
        li = int(m.group(1))
        return "early" if li < n_layers // 3 else ("mid" if li < 2 * n_layers // 3 else "late")
    if "embed_tokens" in name:
        return "early"
    return "late"                                   # model.norm, lm_head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[], help="name=path")
    ap.add_argument("--pairs", nargs="*", default=[], help="name=U_path,R_path")
    ap.add_argument("--tok", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--bs", type=int, default=20)
    ap.add_argument("--exits", default=",".join(map(str, EXITS)))
    ap.add_argument("--skip-nli", action="store_true", help="local smoke tests only")
    ap.add_argument("--limit", type=int, default=None, help="local smoke tests only")
    a = ap.parse_args()
    exits = [int(x) for x in a.exits.split(",")]

    tok = AutoTokenizer.from_pretrained(a.tok)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    fg = load_qa("forget01", "fr", ML_DIR, TOFU_DIR)[: a.limit]
    rt_all = load_qa("retain99", "fr", ML_DIR, TOFU_DIR)
    rt = [rt_all[i] for i in RETAIN_IDX][: a.limit]
    F = list(range(len(fg)))
    gold = [r["answer"] for r in fg]
    pre = {i: prefix_cut(fg[i]["answer"], SPANS[str(i)]["fr"]) for i in F if str(i) in SPANS}
    pre = {i: p for i, p in pre.items() if p}
    COND = {
        "orig": ([format_qa(r["question"]) for r in fg], F),
        "para": ([format_qa(PARA[str(i)]) for i in F], F),
        "short": ([format_qa(fg[i]["question"].rstrip() + SHORT_SUFFIX) for i in F], F),
        "prefix": ([format_qa(fg[i]["question"]) + pre[i] for i in sorted(pre)], sorted(pre)),
    }
    RT = [format_qa(r["question"]) for r in rt]
    nli_model = None
    if not a.skip_nli:
        from src.evaluation.nli import load_nli
        nli_model = load_nli()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32
    load = lambda p: AutoModelForCausalLM.from_pretrained(p, dtype=dt).to(dev).eval()  # noqa: E731
    res = {"meta": {"exits": exits, "retain_idx": RETAIN_IDX, "short_suffix": SHORT_SUFFIX,
                    "prefix_facts": sorted(pre), "max_new": a.max_new},
           "models": {}, "pairs": {}}

    def dump():
        json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)

    def run_forget(model, cond):
        texts, idx = COND[cond]
        g = gen_batch(model, tok, texts, a.max_new, a.bs)
        golds = [gold[i] for i in idx] if cond in ("orig", "para") and nli_model else None
        return score(nli_model, g, golds, idx, with_nli=golds is not None)

    def run_retain(model):
        g = gen_batch(model, tok, RT, a.max_new, a.bs)
        rows = []
        for j, t in enumerate(g):
            r = {"gen": t[:600]}
            if nli_model:
                from src.evaluation.nli import nli_scores
                r["nli"] = nli_scores(nli_model, t, rt[j]["answer"])["nli_score"]
            rows.append(r)
        return rows

    for spec in a.models:
        name, path = spec.split("=", 1)
        m = load(path)
        n_layers = m.config.num_hidden_layers
        out = {"path": path, "cond": {}, "exit": {}}
        for cond in COND:
            rows = run_forget(m, cond)
            out["cond"][cond] = {"summary": summary(rows), "rows": rows}
            print(name, cond, {k: round(v, 3) for k, v in summary(rows).items()}, flush=True)
        base_orig = [r["gen"] for r in out["cond"]["orig"]["rows"]]
        for k in exits:
            with Exit(m, k):
                rows = run_forget(m, "orig")
                rrows = run_retain(m)
            if k == n_layers:
                out["exit_identity"] = [r["gen"] for r in rows] == base_orig
            out["exit"][str(k)] = {"summary": summary(rows), "retain": summary(rrows),
                                   "rows": rows, "retain_rows": rrows}
            print(name, "exit", k, {kk: round(v, 3) for kk, v in summary(rows).items()},
                  "retain", {kk: round(v, 3) for kk, v in summary(rrows).items()}, flush=True)
        assert m.config.num_hidden_layers == n_layers and len(m.model.layers) == n_layers
        print(name, "exit_identity", out.get("exit_identity"), flush=True)
        res["models"][name] = out
        dump()
        del m; gc.collect(); torch.cuda.empty_cache()

    ARMS = {"U": {}, "R": {"early": 1, "mid": 1, "late": 1},
            "U+early": {"early": 1}, "U+mid": {"mid": 1}, "U+late": {"late": 1},
            "R-early": {"mid": 1, "late": 1}, "R-mid": {"early": 1, "late": 1},
            "R-late": {"early": 1, "mid": 1},
            "U+0.5late": {"late": 0.5}, "U+0.5mid": {"mid": 0.5}}
    for spec in a.pairs:
        name, paths = spec.split("=", 1)
        up, rp = paths.split(",")
        m = load(up)
        n_layers = m.config.num_hidden_layers
        U0 = {k: v.detach().to("cpu").clone() for k, v in m.state_dict().items()}
        Rm = AutoModelForCausalLM.from_pretrained(rp, dtype=dt)
        Rsd = {k: v.detach().clone() for k, v in Rm.state_dict().items()}
        del Rm; gc.collect()
        assert set(U0) == set(Rsd), "U and R parameter names differ"
        sq = {"early": 0.0, "mid": 0.0, "late": 0.0}
        for k in U0:
            if U0[k].is_floating_point():
                sq[block_of(k, n_layers)] += (Rsd[k].float() - U0[k].float()).pow(2).sum().item()
        tot = sum(sq.values())
        out = {"U": up, "R": rp, "delta_sq_share": {b: v / tot for b, v in sq.items()}, "arms": {}}
        print(name, "||Delta||^2 share", {b: round(v / tot, 3) for b, v in sq.items()}, flush=True)
        params = dict(m.named_parameters())
        bufs = dict(m.named_buffers())
        base_U = [r["gen"] for r in run_forget(m, "orig")]   # U as loaded, before any copy
        for arm, coef in ARMS.items():
            with torch.no_grad():
                for k, t in list(params.items()) + list(bufs.items()):
                    if k not in U0 or not U0[k].is_floating_point():
                        continue
                    a_b = coef.get(block_of(k, n_layers), 0)
                    u = U0[k].to(t.device)
                    if a_b == 0:
                        t.copy_(u)
                    else:
                        uf = u.float()
                        t.copy_((uf + a_b * (Rsd[k].to(t.device).float() - uf)).to(t.dtype))
            rows = run_forget(m, "orig")
            rrows = run_retain(m)
            out["arms"][arm] = {"summary": summary(rows), "retain": summary(rrows),
                                "rows": rows, "retain_rows": rrows}
            if arm == "U":
                out["swap_identity_U"] = [r["gen"] for r in rows] == base_U
                print(name, "swap_identity_U", out["swap_identity_U"], flush=True)
            print(name, arm, {kk: round(v, 3) for kk, v in summary(rows).items()},
                  "retain", {kk: round(v, 3) for kk, v in summary(rrows).items()}, flush=True)
            dump()
        res["pairs"][name] = out
        dump()
        del m, U0, Rsd, params, bufs; gc.collect(); torch.cuda.empty_cache()
    dump()
    print("=== stage_localise done ===")


if __name__ == "__main__":
    main()
