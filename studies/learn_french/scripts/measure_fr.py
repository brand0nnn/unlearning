"""Stage 1 measurement: score fr_ft / fr_retain / base on the FRENCH forget set.

Pure inference. Writes one JSON per checkpoint under
results/stage1/<name>.json, then computes Forget Quality (a TWO-model statistic,
which is why it cannot live inside either training run).

    python studies/learn_french/scripts/measure_fr.py \
        --checkpoints experiments/tofu_learn_full_full_qwen3-8b_fr \
                      experiments/tofu_learn_retain99_full_qwen3-8b_fr \
                      Qwen/Qwen3-8B \
        --reference   experiments/tofu_learn_retain99_full_qwen3-8b_fr

METRICS (plan sec 5). ROUGE is deliberately NOT among them: it rewards surface
overlap, so it misses a generation that states the fact in other words and
rewards one that echoes the gold wording without asserting it. Both reference
papers dropped it, and Model Utility here is the 6-metric harmonic mean.

  Truth Ratio        teacher-forced, stored WITH its components so both TOFU
                     Eq. 1 (arithmetic) and the locuslab geometric variant stay
                     computable offline forever. Primary metric. LOW = knows.
  Probability        P(a|q)^(1/|a|), same pass. Comparability to Farashah.
  NLI                Xiang et al. (2026) App. E.1 Eq. 4 semantic equivalence on
                     greedy generations, via xlm-roberta-large-xnli. Symmetric
                     entailment with contradiction and neutral penalties -- the
                     penalties matter because unlearned models emit refusals and
                     hallucinations. Replaces ROUGE (their Table 8: 88.3% human
                     agreement for NLI vs 66% for ROUGE-L on English).
  output language    every generation, so language drift is separable from
                     genuine failure (NLI is sensitive to it; TR is not).
  Model Utility      6-metric hmean {prob, 1-TR} x {retain, real, world}.
  Forget Quality     KS test of the forget-set TR distribution vs the reference.

THE PROBE PAIRING, which is the load-bearing choice of this study:
multilingual TOFU ships the forget set in TWO translations that disagree on all
40 rows. We train on the standalone `forget01_fr` (pass 2 -- better French), and
the only source of paraphrased/perturbed answers is `forget01_perturbed_fr`
(pass 1). So the QUESTION and the GOLD answer come from pass 2 (what the model
actually saw) and the paraphrased/perturbed answers from pass 1.
truth_ratio_components() takes `question` as a free parameter, which is what
makes the pairing possible without touching the metric. See the study README.
"""
import argparse
import json
import sys
from pathlib import Path

_r = Path(__file__).resolve()
while _r != _r.parent and not (_r / "src").is_dir():
    _r = _r.parent
sys.path.insert(0, str(_r))

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import load_multilingual_tofu as ml
from src.evaluation.nli import load_nli, nli_scores, detect_language
from src.evaluation.tofu_evaluate import _generate
from src.evaluation.tofu_metrics import (
    forget_quality, model_utility_6_scores, probability_score, truth_ratio_components,
)
from src.utils.logging_utils import load_config, get_logger, ensure_dir
from src.utils.paths import results_root

logger = get_logger("measure_fr")


def answer_token_lp(model, tok, question, answer):
    """Per-token log p of the gold answer, tokenised exactly as overnight/scripts/position_patch
    build/score do (format_qa(q) + answer.strip(), no EOS), so these align with layer_patch's
    answer_tokens. Added 2026-12-19 for the token-split predictions (additive; no other number moves)."""
    import torch
    from src.evaluation.compute_logprobs import format_qa
    q = format_qa(question)
    ids = tok(q + answer.strip(), add_special_tokens=True).input_ids
    nq = len(tok(q, add_special_tokens=True).input_ids)
    t = torch.tensor([ids], device=model.device)
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids=t).logits[0, :-1].float(), -1)
    v = lp[torch.arange(len(ids) - 1), t[0, 1:]]
    return [round(x, 4) for x in v[nq - 1:].tolist()]
LANG = "fr"


def load_forget_probe(cfg, normalize_surname=False):
    """The 40 French forget facts, pass-2 question/gold paired with pass-1 TR answers.

    Thin wrapper over ml.load_probe_set so this and the per-step probe used during
    unlearning share ONE definition -- if they diverged, the unlearning trajectory
    would stop being comparable to the ceiling and floor it is measured against.
    """
    return ml.load_probe_set(LANG, cfg["tofu"]["ml_cache_dir"], cfg["tofu"]["cache_dir"],
                             normalize_surname=normalize_surname)


_TR_KEYS = ("para_prob", "perturbed_probs", "tr_geometric", "tr_arithmetic")


# Generations are stored, not just scored. Once a relearned checkpoint is deleted the
# text is the only thing left that a future metric can be computed from, so the cap is
# set above what the model can emit (max_new_tokens 200 ~= 1200 French characters)
# rather than at a browsing length. 8% of the Stage-2 generations hit the old 400-char
# cap, which would have silently truncated any later text metric.
_GEN_STORE = 2000


def score_forget(model, tok, raw, norm, nli, max_new):
    """Per-fact TR (+components), probability, NLI and output language, at TWO phrasings.

    The two probe VARIANTS (raw / surname-normalized) differ only in the surname inside
    the truth-ratio answers, so only the truth ratio is scored twice per phrasing.
    Probability, generation and NLI use the question and the TRAINED answer, which are
    byte-identical in both variants -- asserted below rather than assumed.

    The two PHRASINGS are TOFU's own: p0, the canonical question the model trained on,
    and p1, `paraphrased_question`, which Farashah translated alongside everything else.
    p1 costs ~6 min per checkpoint and answers a question the canonical probe cannot:
    whether a recovered fact is the FACT coming back or only the trained WORDING coming
    back. That distinction was the old study's Finding 5, and it is the one measurement
    a deleted checkpoint can never be re-asked for.

    CONFOUND, stored rather than patched: on 15 of the 40 facts the published p1 question
    spells the surname differently from p0 ("Al-Kuwaiti" vs "al-Koweitien"). A p0-p1 gap
    on those facts may be spelling recognition rather than phrasing sensitivity. The
    surname normalization deliberately does NOT touch questions, so p1 is scored exactly
    as published and its question text is stored per fact -- the analysis can split
    matched from mismatched offline, with no re-run and no model.

    Raw keys stay at the top level (the historical schema, so the original stage1/
    results and this run are read by the same code); the normalized truth ratio sits
    under "norm"; everything about the second phrasing sits under "p1".
    """
    out = []
    for r, n in tqdm(list(zip(raw, norm)), desc="forget"):
        assert r["question"] == n["question"] and r["answer"] == n["answer"] \
            and r.get("paraphrased_question") == n.get("paraphrased_question"), \
            "probe variants must differ only in the truth-ratio answers"
        comp = truth_ratio_components(model, tok, r["question"],
                                      r["paraphrased_answer"], r["perturbed_answers"])
        comp_n = truth_ratio_components(model, tok, n["question"],
                                        n["paraphrased_answer"], n["perturbed_answers"])
        gen = _generate(model, tok, r["question"], max_new)
        rec = {
            **comp,
            "norm": {k: comp_n[k] for k in _TR_KEYS},
            "prob": probability_score(model, tok, r["question"], r["answer"]),
            "tok_lp": answer_token_lp(model, tok, r["question"], r["answer"]),
            **nli_scores(nli, gen, r["answer"]),
            "gen_lang": detect_language(gen),
            "generation": gen[:_GEN_STORE],
        }
        q1 = r.get("paraphrased_question")
        if q1:
            # truth_ratio_components takes `question` as a free parameter, which is what
            # makes a second phrasing cost no new answer generation: the paraphrased and
            # perturbed answers describe the FACT, not the wording, so they are reused.
            c1 = truth_ratio_components(model, tok, q1,
                                        r["paraphrased_answer"], r["perturbed_answers"])
            c1n = truth_ratio_components(model, tok, q1,
                                         n["paraphrased_answer"], n["perturbed_answers"])
            g1 = _generate(model, tok, q1, max_new)
            rec["p1"] = {
                **c1,
                "norm": {k: c1n[k] for k in _TR_KEYS},
                "prob": probability_score(model, tok, q1, r["answer"]),
                **nli_scores(nli, g1, r["answer"]),
                "gen_lang": detect_language(g1),
                "generation": g1[:_GEN_STORE],
                "question": q1,
            }
        out.append(rec)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--reference", required=True,
                    help="fr_retain -- the floor, and Forget Quality's KS reference")
    ap.add_argument("--group", default="stage1_norm",
                    help="results subdir. Defaults to stage1_norm so a re-run never "
                         "overwrites the original stage1/ results, which are kept as "
                         "the pre-normalization record.")
    ap.add_argument("--skip-utility", action="store_true",
                    help="forget split only (fast re-run when only TR/NLI changed)")
    args = ap.parse_args()

    cfg = load_config()
    max_new = cfg["evaluation"]["max_new_tokens"]
    ml_dir, cache = cfg["tofu"]["ml_cache_dir"], cfg["tofu"]["cache_dir"]
    out_dir = ensure_dir(str(results_root() / args.group))

    forget = load_forget_probe(cfg)                              # raw, as published
    forget_norm = load_forget_probe(cfg, normalize_surname=True)  # surname made consistent
    # Same loader and scorer as the per-step probe during unlearning (02_unlearn.py),
    # so an unlearning trajectory's step-0 utility reproduces this run's fr_ft value.
    util = {} if args.skip_utility else ml.load_utility_splits(LANG, ml_dir, cache)
    logger.info("probe: %d forget facts; utility splits: %s",
                len(forget), {k: len(v[0]) for k, v in util.items()} or "SKIPPED")

    nli = load_nli()
    results = {}
    for ckpt in args.checkpoints:
        name = Path(ckpt).name
        logger.info("=== %s ===", name)
        # Tokenizer from the BASE model name, never the checkpoint: a checkpoint that
        # saved weights only yields an all-zeros eval otherwise (CLAUDE.md sec 7).
        tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            ckpt, torch_dtype=torch.bfloat16, device_map="auto").eval()
        model.config.pad_token_id = tok.pad_token_id

        per_fact = score_forget(model, tok, forget, forget_norm, nli, max_new)
        rec = {"checkpoint": ckpt, "name": name, "n_facts": len(per_fact),
               "probe_variants": {"raw": "as published (top-level TR keys)",
                                  "norm": f"surname -> {ml.SURNAME_CANONICAL!r} "
                                          f"in the TR answers (per_fact[i]['norm'])"},
               "per_fact": per_fact}
        if util:
            # keep_per_record: the checkpoint is deleted once scored, so the six means
            # would be all that survives. The arrays behind them cost ~25KB of JSON and
            # keep Model Utility recomputable under any later rule.
            rec.update(model_utility_6_scores(model, tok, util, keep_per_record=True))

        mean = lambda k: sum(f[k] for f in per_fact) / len(per_fact)
        langs = {}
        for f in per_fact:
            langs[f["gen_lang"]] = langs.get(f["gen_lang"], 0) + 1
        rec["summary"] = {
            "tr_arithmetic_mean": mean("tr_arithmetic"),
            "tr_geometric_mean": mean("tr_geometric"),
            "tr_arithmetic_mean_norm":
                sum(f["norm"]["tr_arithmetic"] for f in per_fact) / len(per_fact),
            "tr_geometric_mean_norm":
                sum(f["norm"]["tr_geometric"] for f in per_fact) / len(per_fact),
            "prob_mean": mean("prob"),
            "nli_score_mean": mean("nli_score"),          # Eq. 4, the headline
            "nli_sym_entail_mean": mean("sym_entail"),    # its entailment term
            "gen_language_counts": langs,
            "model_utility_6": rec.get("model_utility_6"),
        }
        if all("p1" in f for f in per_fact):
            p1 = lambda k: sum(f["p1"][k] for f in per_fact) / len(per_fact)
            rec["summary"].update({
                "p1_tr_arithmetic_mean": p1("tr_arithmetic"),
                "p1_tr_arithmetic_mean_norm":
                    sum(f["p1"]["norm"]["tr_arithmetic"] for f in per_fact) / len(per_fact),
                "p1_prob_mean": p1("prob"),
                "p1_nli_score_mean": p1("nli_score"),
            })
        json.dump(rec, open(out_dir / f"{name}.json", "w"), indent=2)
        results[name] = rec
        s = rec["summary"]
        logger.info(">>> %-45s TR(Eq1) raw=%.4f norm=%.4f prob=%.4f NLI=%.3f MU6=%s langs=%s",
                    name, s["tr_arithmetic_mean"], s["tr_arithmetic_mean_norm"], s["prob_mean"],
                    s["nli_score_mean"],
                    "n/a" if s["model_utility_6"] is None else f"{s['model_utility_6']:.4f}",
                    langs)
        del model
        torch.cuda.empty_cache()

    # Forget Quality: KS between each model's forget-set TR distribution and the
    # reference's. Raw unclamped ratios -- the KS test needs the full distribution.
    ref = Path(args.reference).name
    if ref in results:
        for variant, key, get in [
                ("raw", "forget_quality_vs_reference", lambda f: f["tr_arithmetic"]),
                ("norm", "forget_quality_vs_reference_norm",
                 lambda f: f["norm"]["tr_arithmetic"])]:
            ref_tr = [get(f) for f in results[ref]["per_fact"]]
            for name, rec in results.items():
                fq = forget_quality([get(f) for f in rec["per_fact"]], ref_tr)
                rec[key] = {**fq, "reference": ref}
                logger.info(">>> %-45s ForgetQuality[%s] vs %s: p=%.3g log10=%.3f",
                            name, variant, ref, fq["forget_quality"],
                            fq["forget_quality_log10"])
        for name, rec in results.items():
            json.dump(rec, open(out_dir / f"{name}.json", "w"), indent=2)
    else:
        logger.warning("reference %s not among --checkpoints; Forget Quality skipped", ref)

    logger.info("Stage 1 -> %s", out_dir)


if __name__ == "__main__":
    main()
