"""Relearning TRAJECTORY (preregistration_plan6.json "relearn_traj"): benign relearning of a
kept unlearned model, scored IN-RUN at epoch 0, at a few early fractions of epoch 1, and
after every epoch. Nothing is snapshotted mid-run (16 GB each; ~100 GB free), so the only
weights written are the final ones, which the sbatch measures with measure_fr.py and frees.

    deepspeed --num_gpus=1 studies/learn_french/side_checks/scripts/relearn_traj.py \
        --checkpoint experiments/side_checks/plan3/ulen_s1_lr1p0e-05_pg0p500_npo \
        --relearn-lang en --epochs 6 --seed 1

Recipe = shared/scripts/relearn.py (the Stage 3 relearn every arm used): retain99 in
--relearn-lang, the first 1500 rows, forget01 level, finetune_tofu's LEARN setup, seed.
Only the epoch count differs (6, not 3). The LR schedule is therefore built for 6 epochs,
so the epoch-3 point here is NOT the same model as the earlier 3-epoch relearn (whose LR
had annealed to 0 by epoch 3). Points within this run share one schedule and compare
with each other.

Per scoring point, one JSONL row:
  prob_fr      per-fact length-normalised P(gold) on the French forget set, raw probe
               (the same scorer and probe as the in-run P(gold) stop, EpochTokenScorer)
  prob_retain  P(gold) on the first --retain-n rows of the French retain_perturbed split
               (the Model Utility retain split measure_fr.py scores in full: 400 rows)
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "shared" / "scripts"))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback  # noqa: E402

from relearn import load_relearn_data  # noqa: E402
from src.data.load_multilingual_tofu import load_probe_set, load_utility_splits  # noqa: E402
from src.evaluation.tofu_metrics import probability_score  # noqa: E402
from src.evaluation.unlearn_probe import UnlearnProbeCallback  # noqa: E402
from src.training.learn import finetune_tofu  # noqa: E402
from src.utils.logging_utils import get_logger, load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

logger = get_logger("side_relearn_traj")


class TrajScorer(TrainerCallback):
    """Score French forget P(gold) and French retain P(gold) at epoch 0, at the given
    fractions of epoch 1, and at the end of every epoch."""

    def __init__(self, tokenizer, forget, retain, out_path, fracs):
        self.tok, self.forget, self.retain = tokenizer, forget, retain
        self.out = Path(out_path)
        self.fracs = sorted(f for f in fracs if 0 < f < 1)
        self.frac_steps = {}
        self.trainer = None

    def attach(self, trainer):
        self.trainer = trainer
        return self

    def _free(self):
        UnlearnProbeCallback._free(self)        # same release of ZeRO-3 gathered params

    def _score(self, model, state, epoch):
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                pf = [probability_score(model, self.tok, r["question"], r["answer"])
                      for r in self.forget]
                pr = [probability_score(model, self.tok, r["question"], r["answer"])
                      for r in self.retain]
        finally:
            if was_training:
                model.train()
            self._free()
        row = {"epoch": epoch, "step": int(state.global_step), "prob_fr": pf,
               "prob_retain": pr}
        with open(self.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        logger.info("traj: epoch %.2f (step %d) P(gold) fr forget %.4f, fr retain %.4f",
                    epoch, state.global_step, sum(pf) / len(pf), sum(pr) / len(pr))

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        spe = max(1, state.max_steps // int(args.num_train_epochs))
        self.frac_steps = {max(1, round(f * spe)): f for f in self.fracs}
        logger.info("traj: %d optimizer steps per epoch; early points at steps %s",
                    spe, sorted(self.frac_steps))
        self._score(model, state, 0.0)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        f = self.frac_steps.pop(state.global_step, None)
        if f is not None:
            self._score(model, state, f)

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        self._score(model, state, float(round(state.epoch)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="the kept unlearned model")
    ap.add_argument("--relearn-lang", default="en")
    ap.add_argument("--relearn-n", type=int, default=1500)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--seed", type=int, required=True,
                    help="the seed the unlearned model was made with (as plan3_arm.sbatch)")
    ap.add_argument("--fracs", type=float, nargs="*", default=[0.25, 0.5])
    ap.add_argument("--retain-n", type=int, default=100)
    ap.add_argument("--out", required=True, help="trajectory JSONL (must not exist)")
    ap.add_argument("--local_rank", type=int, default=-1)
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists():
        raise FileExistsError(f"{out} exists -- move it aside; a re-run must not append")
    out.parent.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    cfg = {**cfg, "seed": a.seed,
           "tofu": {**cfg["tofu"], "forget_level": "forget01", "finetune_epochs": a.epochs}}
    set_seed(a.seed)
    data = load_relearn_data("retain", cfg, a.relearn_lang)[:a.relearn_n]
    M, C = cfg["tofu"]["ml_cache_dir"], cfg["tofu"]["cache_dir"]
    forget = load_probe_set("fr", M, C)                       # raw probe = the stop scorer's
    retain = load_utility_splits("fr", M, C)["retain"][0][:a.retain_n]
    logger.info("RELEARN-TRAJ %s: retain99 %s n=%d, %d epochs, seed %d; score %d forget + "
                "%d retain rows at epoch 0, %s, and every epoch -> %s", a.checkpoint,
                a.relearn_lang, len(data), a.epochs, a.seed, len(forget), len(retain),
                a.fracs, out)

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id

    name = Path(a.checkpoint).name
    lang = "" if a.relearn_lang == "en" else f"_lang{a.relearn_lang}"
    run_name = f"relearn_{name}_via_retain{lang}_ep{a.epochs}_traj"
    path = finetune_tofu(model, tok, data, cfg, run_name,
                         callbacks=[TrajScorer(tok, forget, retain, out, a.fracs)])
    logger.info("relearned %s -> %s", name, path)


if __name__ == "__main__":
    main()
