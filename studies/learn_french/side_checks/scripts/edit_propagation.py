"""Edit propagation (preregistration_plan6.json "edit_propagation").

    python edit_propagation.py --theta <fr_ft path> --out <json> [--facts N] [--l1 fr,en]

Ifergan et al. (NAACL Findings 2025) measure whether two languages SHARE a fact's internal
representation (CKR), as opposed to merely answering it consistently (CKC): edit the fact in
language l1 to a false target that is the same false object in every language, and check
whether the model now gives that false target in language l2.

Adapted to TOFU sentences (see the pre-registration for every deviation):
  * true answer  = paraphrased_answer, false target = perturbed_answers[0] (pass 1); the false
    object is the same in all languages (translations of one English answer);
  * the model 'gives' answer A over B when A's length-normalised log p (answer tokens given
    format_qa(question)) is higher;
  * KB_l = facts whose true answer beats the false one in l BEFORE the edit;
  * editor = FT on all parameters of decoder layers 12-23, NLL of the false answer given the
    l1 question, normalised gradient steps of size eta, stop at the first success in l1;
  * SR(l1, l2) = share of facts in KB_l1 & KB_l2 with a successful edit whose edit propagated
    to l2; shift(l1, l2) = change in [logp(false) - logp(true)] in l2, same facts.
Weights are restored exactly after every edit. Reads the checkpoint only.
"""
import argparse
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

_r = Path(__file__).resolve()
while _r != _r.parent and not (_r / "src").is_dir():
    _r = _r.parent
sys.path.insert(0, str(_r))

import torch
import torch.nn.functional as F

LANGS = ("fr", "en", "id", "ru", "ja")
FORMS = ("q", "pq")                  # pass-2 question (primary), paraphrased_question (pass 1)
EDIT_LAYERS = range(12, 24)          # middle third of 36 decoder layers
FACTS = [i for i in range(40) if i != 1]
N_LOCAL = 5


def encode(tok, format_qa, q, a):
    p = tok(format_qa(q), return_tensors="pt").input_ids[0]
    t = tok(" " + a.strip(), add_special_tokens=False, return_tensors="pt").input_ids[0]
    return torch.cat([p, t]), len(t)


def logp(model, ids, na, grad=False):
    """Mean log p of the last na tokens given the rest (TOFU Probability, log form)."""
    dev = next(model.parameters()).device
    with torch.set_grad_enabled(grad):
        ids = ids.to(dev)
        lg = model(ids[None]).logits[0, -na - 1:-1].float()
        return F.log_softmax(lg, -1).gather(1, ids[-na:, None]).mean()


def build(tok, format_qa, probe):
    """enc[(L, form, i)] = {'true': (ids, na), 'false': (ids, na)}."""
    enc = {}
    for L in LANGS:
        for i in FACTS:
            r = probe[L][i]
            qs = {"q": r["question"], "pq": r.get("paraphrased_question") or r["question"]}
            for f in FORMS:
                enc[(L, f, i)] = {"true": encode(tok, format_qa, qs[f], r["paraphrased_answer"]),
                                  "false": encode(tok, format_qa, qs[f],
                                                  r["perturbed_answers"][0])}
    return enc


def margin(model, e):
    """logp(false) - logp(true): > 0 means the model gives the false target."""
    return float(logp(model, *e["false"])) - float(logp(model, *e["true"]))


def edit(model, params, e, eta, max_steps):
    """Normalised-gradient FT on the false answer until it beats the true one. -> steps, ok."""
    for step in range(max_steps + 1):
        if margin(model, e) > 0:
            return step, True
        if step == max_steps:
            return step, False
        for p in params:
            p.grad = None
        loss = -logp(model, *e["false"], grad=True)
        loss.backward()
        norm = torch.sqrt(sum((p.grad.double() ** 2).sum() for p in params)).item()
        with torch.no_grad():
            for p in params:
                p.add_(p.grad, alpha=-eta / norm)
                p.grad = None


def summarise(rows, base):
    """SR and shift per (l1, l2, form) from the per-edit rows."""
    out = {}
    for l1 in sorted({r["l1"] for r in rows}):
        R = [r for r in rows if r["l1"] == l1]
        ok = [r for r in R if r["ok"]]
        out[l1] = {"n_edited": len(R), "reliability": len(ok) / len(R) if R else None,
                   "median_steps": st.median(r["steps"] for r in ok) if ok else None,
                   "locality": st.mean(r["locality"] for r in R) if R else None, "to": {}}
        for l2 in LANGS:
            for f in FORMS:
                S = [r for r in ok if base[f"{l2}|{f}|{r['fact']}"] < 0]   # known in l2 too
                prop = [r["after"][f"{l2}|{f}"] > 0 for r in S]
                sh = [r["after"][f"{l2}|{f}"] - base[f"{l2}|{f}|{r['fact']}"] for r in S]
                out[l1]["to"][f"{l2}|{f}"] = {
                    "n": len(S), "SR": sum(prop) / len(S) if S else None,
                    "shift": st.mean(sh) if sh else None}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--theta", required=True, help="fr_ft")
    ap.add_argument("--out", required=True)
    ap.add_argument("--l1", default=",".join(LANGS))
    ap.add_argument("--facts", type=int, default=None, help="smoke: first N facts")
    ap.add_argument("--eta", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=30)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.data import load_multilingual_tofu as ml
    from src.evaluation.compute_logprobs import format_qa
    from src.utils.logging_utils import load_config

    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; move it aside to re-run")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = load_config()
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])   # never the checkpoint's
    probe = {L: ml.load_probe_set(L, cfg["tofu"]["ml_cache_dir"], cfg["tofu"]["cache_dir"])
             for L in LANGS}
    facts = FACTS[:args.facts] if args.facts else FACTS
    enc = build(tok, format_qa, probe)

    model = AutoModelForCausalLM.from_pretrained(args.theta, torch_dtype=torch.float32).to("cuda")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    params = [p for k in EDIT_LAYERS for p in model.model.layers[k].parameters()]
    for p in params:
        p.requires_grad_(True)
    backup = [p.detach().to("cpu", copy=True) for p in params]
    print(f"editable params: {sum(p.numel() for p in params) / 1e9:.2f}B in layers "
          f"{EDIT_LAYERS.start}-{EDIT_LAYERS.stop - 1}", flush=True)

    t0 = time.time()
    base = {f"{L}|{f}|{i}": margin(model, enc[(L, f, i)]) for L in LANGS for f in FORMS
            for i in FACTS}
    known = {L: [i for i in facts if base[f"{L}|q|{i}"] < 0] for L in LANGS}
    print(f"baseline scored ({time.time() - t0:.0f}s); known (q form): "
          + ", ".join(f"{L} {len(known[L])}/{len(facts)}" for L in LANGS), flush=True)

    res = {"_README": __doc__, "theta": args.theta, "eta": args.eta, "max_steps": args.max_steps,
           "edit_layers": [EDIT_LAYERS.start, EDIT_LAYERS.stop - 1], "facts": facts,
           "known_q": known, "base_margin": base, "rows": []}

    def flush():
        res["summary"] = summarise(res["rows"], base)
        tmp = out_path.with_suffix(".json.tmp")
        json.dump(res, open(tmp, "w"))
        tmp.replace(out_path)

    for l1 in args.l1.split(","):
        for i in known[l1]:
            t1 = time.time()
            steps, ok = edit(model, params, enc[(l1, "q", i)], args.eta, args.max_steps)
            after = {f"{L}|{f}": margin(model, enc[(L, f, i)]) for L in LANGS for f in FORMS}
            others = random.Random(i).sample([j for j in FACTS if j != i], N_LOCAL)
            loc = []
            for j in others:
                for L in dict.fromkeys(("fr", l1)):
                    b = base[f"{L}|q|{j}"]
                    loc.append((margin(model, enc[(L, "q", j)]) > 0) == (b > 0))
            with torch.no_grad():
                for p, b in zip(params, backup):
                    p.copy_(b.to(p.device))
            res["rows"].append({"l1": l1, "fact": i, "steps": steps, "ok": ok, "after": after,
                                "locality": sum(loc) / len(loc)})
            print(f"{l1} fact {i:2d}: steps {steps:2d} ok {ok} | fr {after['fr|q']:+.3f} "
                  f"en {after['en|q']:+.3f} id {after['id|q']:+.3f} | local "
                  f"{sum(loc) / len(loc):.2f} ({time.time() - t1:.0f}s)", flush=True)
        flush()
        s = res["summary"][l1]
        print(f"== l1 {l1}: reliability {s['reliability']}, median steps {s['median_steps']}, "
              f"locality {s['locality']}; SR to fr/en/id/ru/ja (q): "
              + " ".join(f"{s['to'][f'{L}|q']['SR']}" for L in LANGS), flush=True)
    # restore check: the model must score exactly as before the edits
    drift = max(abs(margin(model, enc[(L, "q", i)]) - base[f"{L}|q|{i}"])
                for L in ("fr", "en") for i in facts[:3])
    res["restore_check_max_abs_drift"] = drift
    flush()
    print(f"restore check: max |drift| {drift:.2e}; wrote {out_path}")


if __name__ == "__main__":
    main()
