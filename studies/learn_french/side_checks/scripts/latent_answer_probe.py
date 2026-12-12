"""Latent-answer probe (preregistration_plan6.json "latent_answer_probe"). Forward only.

    python latent_answer_probe.py --out <json> --model fr_ft=<path> --model fr_retain=<path> ...

Hypothesis H1: fragile unlearning leaves the answer intact in the shared middle stage and
blocks it only in the last layers; durable unlearning removes it in the middle stage.

For every model, the residual stream after each decoder layer is put through the final norm
and lm_head (logit lens) on the French question + French answer (teacher-forced), and three
readouts are taken per layer:

  fr_fact    PRIMARY. Mean log p of the answer tokens overlapping the French fact span
             (probes/fact_spans.json), mean over the 19 crisp facts.
  en_latent  SECONDARY. At the position that predicts the first French fact-span token, the
             log p of the first token of ' ' + the English fact span; facts whose first fr and
             en tokens coincide (shared names) are left out.
  fr_all     REPLICATION of the earlier lens: all 40 facts, all French answer tokens.

The FIRST --model must be the reference (fr_ft). Delta_l = readout(model, l) - readout(ref, l);
BAND = mean Delta over layers 24-31; FINAL = Delta at the last layer. Texts come from
results/coupling/scores.json (the strings LEARN and UNLEARN used). Reads checkpoints only.
"""
import argparse
import json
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

SIDE = Path(__file__).resolve().parents[1]
SCORES = SIDE / "results" / "coupling" / "scores.json"
SPANS = SIDE / "probes" / "fact_spans.json"
BAND = (24, 31)          # inclusive, of 36 decoder layers (pre-registered)


def build_items(tok, format_qa, texts, spans):
    """One item per fact: input ids, answer start, French fact-token positions (crisp facts),
    the en_latent (position, token id) pair where defined."""
    items = []
    for i in range(40):
        t_fr, t_en = texts[f"fr:{i}"], texts[f"en:{i}"]
        p = tok(format_qa(t_fr["question"]), return_tensors="pt").input_ids[0]
        ans = t_fr["answer_trained"].strip()
        enc = tok(" " + ans, add_special_tokens=False, return_offsets_mapping=True)
        a = torch.tensor(enc["input_ids"])
        it = {"fact": i, "ids": torch.cat([p, a]), "n_prompt": len(p), "n_ans": len(a),
              "fact_pos": None, "latent": None}
        sp = spans.get(str(i))
        if sp is not None:
            s = ans.find(sp["fr"][0])
            assert s >= 0, (i, sp["fr"][0])
            lo, hi = s + 1, s + 1 + len(sp["fr"][0])        # +1: the leading space
            pos = [k for k, (x, y) in enumerate(enc["offset_mapping"]) if x < hi and lo < y]
            assert pos, i
            it["fact_pos"] = pos
            en_first = tok(" " + sp["en"][0], add_special_tokens=False).input_ids[0]
            if en_first != enc["input_ids"][pos[0]]:
                it["latent"] = (pos[0], en_first)
        items.append(it)
    return items


@torch.no_grad()
def lens(model, items):
    """{readout: [per-layer mean]} plus per-fact arrays for fr_fact."""
    dev = next(model.parameters()).device
    layers = model.model.layers
    L = len(layers)
    caught = {}

    def hook(k):
        def f(_m, _inp, out):
            caught[k] = out[0] if isinstance(out, (tuple, list)) else out
        return f
    hs = [layer.register_forward_hook(hook(k)) for k, layer in enumerate(layers)]
    fr_all = [[] for _ in range(L)]
    fr_fact = {}
    latent = {}
    try:
        for it in items:
            caught.clear()
            ids = it["ids"].to(dev)
            model(ids[None])
            n0, na = it["n_prompt"], it["n_ans"]
            tgt = ids[n0:]
            ff, lt = [], []
            for k in range(L):
                h = caught[k][0, n0 - 1:n0 + na - 1]
                lp = F.log_softmax(model.lm_head(model.model.norm(h)).float(), -1)
                tok_lp = lp.gather(1, tgt[:, None])[:, 0]
                fr_all[k].append(float(tok_lp.mean()))
                if it["fact_pos"] is not None:
                    ff.append(float(tok_lp[it["fact_pos"]].mean()))
                if it["latent"] is not None:
                    q, en_id = it["latent"]
                    lt.append(float(lp[q, en_id]))
            if ff:
                fr_fact[it["fact"]] = ff
            if lt:
                latent[it["fact"]] = lt
    finally:
        for h in hs:
            h.remove()
    mean_over = lambda d: [st.mean(v[k] for v in d.values()) for k in range(L)]  # noqa: E731
    return {"fr_all": [st.mean(x) for x in fr_all], "fr_fact": mean_over(fr_fact),
            "en_latent": mean_over(latent),
            "per_fact": {"fr_fact": fr_fact, "en_latent": latent}}


def summarise(res, ref):
    out = {}
    for r in ("fr_fact", "en_latent", "fr_all"):
        d = [a - b for a, b in zip(res[r], ref[r])]
        out[r] = {"delta": d, "BAND": st.mean(d[BAND[0]:BAND[1] + 1]), "FINAL": d[-1]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", action="append", required=True, help="label=path; first = fr_ft")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None, help="smoke: first N facts only")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.evaluation.compute_logprobs import format_qa
    from src.utils.logging_utils import load_config

    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; move it aside to re-run")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    models = [m.split("=", 1) for m in args.model]
    assert models[0][0] == "fr_ft", "the first --model must be the fr_ft reference"
    cfg = load_config()
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])   # never the checkpoint's (CLAUDE.md 7)
    texts = json.load(open(SCORES, encoding="utf-8"))["texts"]
    spans = json.load(open(SPANS, encoding="utf-8"))["spans"]
    items = build_items(tok, format_qa, texts, spans)[:args.limit]
    print(f"{len(items)} facts; crisp {sum(i['fact_pos'] is not None for i in items)}; "
          f"en_latent {sum(i['latent'] is not None for i in items)}", flush=True)

    res = {"_README": __doc__, "band": BAND, "models": {}, "paths": dict(models),
           "n_en_latent": sum(i["latent"] is not None for i in items)}
    ref = None
    for label, path in models:
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to("cuda")
        model.eval()
        r = lens(model, items)
        del model
        torch.cuda.empty_cache()
        if ref is None:
            ref = r
        r["summary"] = summarise(r, ref)
        res["models"][label] = r
        s = r["summary"]
        print(f"{label:28s} BAND fr_fact {s['fr_fact']['BAND']:+.3f} en_latent "
              f"{s['en_latent']['BAND']:+.3f} fr_all {s['fr_all']['BAND']:+.3f} | FINAL fr_fact "
              f"{s['fr_fact']['FINAL']:+.3f}  ({time.time() - t0:.0f}s)", flush=True)
    res["versions"] = {"torch": torch.__version__,
                       "transformers": __import__("transformers").__version__}
    tmp = out_path.with_suffix(".json.tmp")
    json.dump(res, open(tmp, "w"))
    tmp.replace(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
