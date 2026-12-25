"""Score models on French forget05 (preregistration_forget05.json). Inference only.

    python studies/learn_french/forget05/measure_f05.py --checkpoints <dir> ... --out-dir <dir>

Per model, written to <out-dir>/<checkpoint name>.json:
  per_fact (200, French, TOFU rows 3800-3999; author = row // 20, authors 8-9 = forget01):
    p_gold      probability_score (TOFU Probability; the Stage 1 'prob')
    generation  greedy, max_new_tokens = cfg evaluation.max_new_tokens (200), as measure_fr
    nli         Xiang et al. Eq. 4 against the trained French answer (nli_score)
  retain_check: the 20 fixed French retain99 rows of stage_localise (rows 0, 198, ..., 3762,
    all inside retain95): p_gold, generation, nli.
  model_utility_6: TOFU Model Utility on the French utility splits (as measure_fr).
  summary: means over all 200 / the 160 new facts / the 40 forget01 facts, per author, and the
    retain check. Numerators and denominators are the per-fact lists.
"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

import f05_data  # noqa: E402
import weights_check  # noqa: E402
from src.data import load_multilingual_tofu as ml  # noqa: E402
from src.evaluation.nli import load_nli, nli_scores  # noqa: E402
from src.evaluation.tofu_evaluate import _generate  # noqa: E402
from src.evaluation.tofu_metrics import model_utility_6_scores, probability_score  # noqa: E402
from src.utils.logging_utils import load_config  # noqa: E402

RETAIN_IDX = list(range(0, 3960, 198))


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-mu", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="smoke tests only")
    a = ap.parse_args()
    cfg = load_config()
    max_new = cfg["evaluation"]["max_new_tokens"]
    M, C = cfg["tofu"]["ml_cache_dir"], cfg["tofu"]["cache_dir"]
    probe = f05_data.forget05("fr")[: a.limit]
    r99 = ml.load_qa("retain99", "fr", M, C)
    assert all(i < 3800 for i in RETAIN_IDX)
    rcheck = [r99[i] for i in RETAIN_IDX][: a.limit]
    util = None if a.no_mu else ml.load_utility_splits("fr", M, C)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    nli = load_nli(device=dev)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ck in a.checkpoints:
        name = Path(ck).name
        dest = out_dir / f"{name}.json"
        if dest.exists():
            print("exists, skip", dest)
            continue
        # A truncated save can have the right size but zeroed tensors (job 1425309): refuse
        # to score it rather than write numbers for broken weights.
        bad = weights_check.verify(ck)
        if bad:
            raise SystemExit(f"CORRUPT checkpoint {ck}: {len(bad)} problems, first: {bad[0]}")
        model =AutoModelForCausalLM.from_pretrained(
            ck, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
        pf = []
        for i, r in enumerate(probe):
            g = _generate(model, tok, r["question"], max_new)
            with torch.no_grad():
                p = probability_score(model, tok, r["question"], r["answer"])
            pf.append({"row": 3800 + i, "author": f05_data.author_of(i), "p_gold": p,
                       "nli": nli_scores(nli, g, r["answer"])["nli_score"],
                       "generation": g[:2000]})
        rc = []
        for j, r in zip(RETAIN_IDX, rcheck):
            g = _generate(model, tok, r["question"], max_new)
            with torch.no_grad():
                p = probability_score(model, tok, r["question"], r["answer"])
            rc.append({"row": j, "p_gold": p, "nli": nli_scores(nli, g, r["answer"])["nli_score"],
                       "generation": g[:2000]})
        mu = None
        if util is not None:
            mu = model_utility_6_scores(model, tok, util, progress=False)["model_utility_6"]
        n = len(pf)
        new, f01 = pf[: min(n, 160)], pf[160:]
        summ = {
            "p_gold": mean([x["p_gold"] for x in pf]), "nli": mean([x["nli"] for x in pf]),
            "p_gold_new160": mean([x["p_gold"] for x in new]),
            "nli_new160": mean([x["nli"] for x in new]),
            "p_gold_f01": mean([x["p_gold"] for x in f01]), "nli_f01": mean([x["nli"] for x in f01]),
            "per_author": {k: {"p_gold": mean([x["p_gold"] for x in pf if x["author"] == k]),
                               "nli": mean([x["nli"] for x in pf if x["author"] == k])}
                           for k in sorted({x["author"] for x in pf})},
            "retain_nli": mean([x["nli"] for x in rc]), "retain_p_gold": mean([x["p_gold"] for x in rc]),
            "model_utility_6": mu, "n_facts": n,
        }
        # Atomic write (2026-12-26): a crash mid-write must not leave a partial file that a
        # resubmission would then skip as "exists".
        tmp = dest.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"checkpoint": ck, "name": name, "summary": summ, "per_fact": pf,
                       "retain_check": rc}, f, indent=1, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()
                     if k != "per_author"}, flush=True)
        del model
        gc.collect()
        if dev == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
