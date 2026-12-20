"""Relearning-robustness probe (recovery axis 1; Hu et al. ICLR 2025).

Re-fine-tune an UNLEARNED checkpoint, then measure how much forgotten knowledge
returns (with shared/scripts/relearn_measure.py). Fast recovery => the unlearning
only SUPPRESSED the knowledge, never erased it — the "obfuscation vs deletion" thesis.

Two relearning regimes (--relearn-data):
  forget      : fine-tune on the FORGET set itself (the direct attack). Cleanest
                cross-strategy comparison, but a skeptic can say "you re-taught it".
  retain / world_facts / real_authors : BENIGN relearning (Hu et al. §4) — fine-tune
                on data that contains NONE of the forgotten facts. If the forgotten
                knowledge still returns, it was never deleted (unambiguous). `retain`
                is same-task-different-authors; `world_facts`/`real_authors` are
                fully unrelated general knowledge held out from unlearning.

    deepspeed --num_gpus=1 shared/scripts/relearn.py \
        --checkpoint experiments/tofu_unlearn_gradient_difference_forget10 \
        --epochs 2 --relearn-data retain

Run at a few --epochs (1,2,4,...) to trace the recovery curve.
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
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data.load_tofu import load_qa, load_multiple_choice
from src.training.learn import finetune_tofu
from src.utils.seed import set_seed
from src.utils.logging_utils import load_config, get_logger

logger = get_logger("relearn")

RETAIN_OF = {"forget01": "retain99", "forget05": "retain95", "forget10": "retain90"}


def load_relearn_data(source: str, cfg: dict, lang: str = "en"):
    """QA pairs {question, answer} for the chosen relearning regime. For the MC
    splits (real_authors/world_facts) we take only the correct answer as the
    fine-tuning target (the distractors are irrelevant for relearning).

    lang != "en": pull the BENIGN retain/forget set in that language from the
    multilingual TOFU (cross-lingual recovery study). English uses locuslab/TOFU."""
    fl = cfg["tofu"]["forget_level"]
    cache = cfg["tofu"]["cache_dir"]
    if lang != "en":
        from src.data import load_multilingual_tofu as ml
        ml_dir = cfg["tofu"]["ml_cache_dir"]
        if source == "forget":
            return ml.load_qa(fl, lang, ml_dir, cache)
        if source == "retain":
            return ml.load_qa(RETAIN_OF[fl], lang, ml_dir, cache)
        raise ValueError(f"cross-lingual relearn supports forget/retain, not {source}")
    if source == "forget":
        return load_qa(fl, cache)
    if source == "retain":
        return load_qa(RETAIN_OF[fl], cache)
    if source in ("real_authors", "world_facts"):
        mc = load_multiple_choice(f"{source}_perturbed", cache)
        return [{"question": r["question"], "answer": r["answer"]} for r in mc]
    raise ValueError(f"Unknown --relearn-data source: {source}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="the unlearned model to relearn")
    ap.add_argument("--epochs", type=int, default=2, help="relearn epochs (keep small)")
    ap.add_argument("--relearn-data", default="forget",
                    choices=["forget", "retain", "real_authors", "world_facts"],
                    help="what to relearn on: forget (direct) or a BENIGN set")
    ap.add_argument("--relearn-lang", default="en",
                    help="LANGUAGE of the relearn data (cross-lingual recovery study). "
                         "en = locuslab/TOFU; others = multilingual TOFU (forget/retain only).")
    ap.add_argument("--forget-level", default=None,
                    help="override config forget_level (e.g. forget01 for the "
                         "cross-lingual pilot — the multilingual data is forget01 only).")
    ap.add_argument("--relearn-n", type=int, default=None,
                    help="cap the number of relearn records (keeps benign retain-relearn "
                         "fast enough to fit several runs in one job; a subset still "
                         "un-masks suppressed facts).")
    ap.add_argument("--save-each-epoch", action="store_true",
                    help="also write a weights-only snapshot after each epoch except the "
                         "last, at <output>__atep<k>. Turns one run into a relearning "
                         "trajectory: every epoch shares a single LR schedule, so points "
                         "are comparable to each other (but an intermediate epoch is NOT "
                         "comparable to a shorter run, whose LR has annealed to 0).")
    ap.add_argument("--seed", type=int, default=None,
                    help="overrides cfg seed (42); the relearn rows stay data[:relearn_n]")
    ap.add_argument("--relearn-file", default=None,
                    help="JSON list of {question, answer} rows to relearn on INSTEAD of "
                         "--relearn-data (benign-content arms, preregistration_relearn_content). "
                         "An empty question is allowed. The run is named _via_file<--file-tag>.")
    ap.add_argument("--file-tag", default=None, help="run-name tag for --relearn-file")
    ap.add_argument("--local_rank", type=int, default=-1)  # deepspeed launcher
    args = ap.parse_args()

    cfg = load_config()
    if args.forget_level:
        cfg = {**cfg, "tofu": {**cfg["tofu"], "forget_level": args.forget_level}}
    if args.seed is not None:
        cfg = {**cfg, "seed": args.seed}
    set_seed(cfg["seed"])
    if args.relearn_file:
        if not args.file_tag:
            ap.error("--relearn-file needs --file-tag")
        data = [{"question": r["question"], "answer": r["answer"]}
                for r in json.load(open(args.relearn_file))]
    else:
        data = load_relearn_data(args.relearn_data, cfg, args.relearn_lang)
    if args.relearn_n:
        data = data[:args.relearn_n]
    logger.info("Relearn regime=%s lang=%s (%d records)",
                args.relearn_data, args.relearn_lang, len(data))

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # device_map=None: DeepSpeed places the model per-rank (see load_model.py).
    model = AutoModelForCausalLM.from_pretrained(args.checkpoint, torch_dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id

    # Relearn = fine-tune the unlearned model, reusing LEARN's exact DeepSpeed
    # fp32-master setup (so recovery isn't bottlenecked by bf16 rounding). Override
    # the epoch count (fewer than the 5-epoch LEARN).
    cfg = {**cfg, "tofu": {**cfg["tofu"], "finetune_epochs": args.epochs}}
    name = Path(args.checkpoint).name
    # relearn-forget keeps the original run-name (no suffix) for back-compat;
    # relearn on a retain/world_facts source tags it so keys stay distinct.
    suffix = "" if args.relearn_data == "forget" else f"_via_{args.relearn_data}"
    if args.relearn_file:
        suffix = f"_via_file{args.file_tag}"
    elif args.relearn_lang != "en":
        suffix += f"_lang{args.relearn_lang}"     # keep cross-lingual runs distinct
    run_name = f"relearn_{name}{suffix}_ep{args.epochs}"
    out = finetune_tofu(model, tok, data, cfg, run_name,
                        save_each_epoch=args.save_each_epoch)
    logger.info("Relearned %s on %s for %d epochs -> %s",
                name, args.relearn_data, args.epochs, out)


if __name__ == "__main__":
    main()
