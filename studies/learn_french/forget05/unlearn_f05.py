"""forget05 unlearning to matched French depth (preregistration_forget05.json).

    deepspeed --num_gpus=1 studies/learn_french/forget05/unlearn_f05.py \
        --checkpoint <fr_ft> --lang ja --seed 1 --lr 5e-6 [--method npo] --ckpt-root <dir> \
        --out-dir <dir>

The forget01 recipe (unlearn_epochs.py / plan3_arm.sbatch), unchanged except for the data:
  * src/training/unlearn.py unlearn(): Full-FT, DeepSpeed ZeRO-3 with CPU-offloaded optimizer
    ($UNLEARN_DS_CONFIG), batch 1 x 32, warmup 0.2, linear decay over a 50-EPOCH schedule,
    forget AND retain term in the forget language, no forget floor. NPO: beta 0.1, reference =
    the learned model.
  * forget = forget05_<lang> (200 rows), retain = retain95_<lang> (3800 rows), f05_data.py.
STOP: after every epoch, mean French P(gold) over the 200 forget05 facts (probability_score,
the Stage 1 / TOFU Probability scorer). Epoch 0 = the learned model, P_L. Training stops at the
first epoch with P(gold) <= STOP_RATIO * P_L (STOP_RATIO = 0.50 / 0.70, the forget01 matched
depth relative to its learned value). Cap: epoch 50. The weights at the stop are saved.
Per-epoch row (traj_<run>.jsonl): epoch, step, P(gold) per fact, the mean over all 200, over
the 160 new facts and over the 40 forget01 facts, and the target.
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback  # noqa: E402

import f05_data  # noqa: E402
from src.evaluation.tofu_metrics import probability_score  # noqa: E402
from src.evaluation.unlearn_probe import UnlearnProbeCallback  # noqa: E402
from src.training.unlearn import unlearn  # noqa: E402
from src.utils.logging_utils import get_logger, load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

logger = get_logger("unlearn_f05")
STOP_RATIO = 0.50 / 0.70


class PgoldStop(TrainerCallback):
    """Score French P(gold) on the forget05 facts at epoch 0 and after every epoch; stop at
    the first epoch at or below STOP_RATIO * P_L."""

    def __init__(self, tok, probe, out_path, cap):
        self.tok, self.probe, self.out, self.cap = tok, probe, Path(out_path), cap
        self.trainer, self.spe, self.p_l, self.target, self.hit = None, None, None, None, None

    def attach(self, trainer):
        self.trainer = trainer
        return self

    def _free(self):
        UnlearnProbeCallback._free(self)        # release ZeRO-3 gathered params

    def _score(self, model, state, epoch):
        was = model.training
        model.eval()
        try:
            with torch.no_grad():
                p = [probability_score(model, self.tok, r["question"], r["answer"])
                     for r in self.probe]
        finally:
            if was:
                model.train()
            self._free()
        m = sum(p) / len(p)
        if epoch == 0:
            self.p_l = m
            self.target = STOP_RATIO * m
        row = {"epoch": epoch, "step": int(state.global_step), "p_gold": p, "mean": m,
               "mean_new160": sum(p[:160]) / 160, "mean_f01": sum(p[160:]) / 40,
               "p_learned": self.p_l, "target": self.target}
        with open(self.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())
        logger.info("epoch %d step %d: French P(gold) f05 %.4f (new %.4f, f01 %.4f), target %.4f",
                    epoch, state.global_step, m, row["mean_new160"], row["mean_f01"], self.target)
        return m

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.spe = max(1, state.max_steps // int(args.num_train_epochs))
        logger.info("%d optimizer steps per epoch", self.spe)
        self._score(model, state, 0)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.spe:
            return
        ep = state.global_step // self.spe
        m = self._score(model, state, ep)
        if self.hit is None and m <= self.target:
            self.hit = (ep, m)
            logger.info("STOP: P(gold) %.4f <= %.4f at epoch %d", m, self.target, ep)
            control.should_training_stop = True
        elif ep >= self.cap:
            logger.warning("CAP epoch %d reached without the target", ep)
            control.should_training_stop = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--lang", required=True, choices=["en", "ja", "id", "fr"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--method", default="gradient_difference",
                    choices=["gradient_difference", "npo"])
    ap.add_argument("--schedule-epochs", type=int, default=50)
    ap.add_argument("--cap", type=int, default=50)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--local_rank", type=int, default=-1)
    a = ap.parse_args()

    cfg = load_config()
    cfg["seed"] = a.seed
    set_seed(a.seed)
    cfg["tofu"]["forget_level"] = "forget05"
    cfg["tofu"]["unlearn_epochs"] = a.schedule_epochs
    cfg["tofu"]["unlearn_lr"] = a.lr
    cfg["tofu"]["forget_floor"] = None
    cfg["tofu"]["track_curve"] = False
    cfg["tofu"]["read_keep"] = 0.0
    cfg["tofu"]["anchor_keep"] = 0.0
    if a.method == "npo":
        cfg["tofu"]["npo_beta"] = 0.1
    cfg["training"]["output_dir"] = a.ckpt_root
    run = (f"f05_ul{a.lang}_s{a.seed}_" + f"lr{a.lr:.1e}".replace(".", "p")
           + f"_r{STOP_RATIO:.3f}".replace(".", "p") + ("_npo" if a.method == "npo" else ""))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    traj = out / f"traj_{run}.jsonl"
    if traj.exists():
        raise FileExistsError(f"{traj} exists; move it aside before re-running")

    forget, retain = f05_data.forget05(a.lang), f05_data.retain95(a.lang)
    probe = f05_data.forget05("fr")
    assert len(forget) == 200 and len(retain) == 3800 and len(probe) == 200
    logger.info("UNLEARN f05 lang=%s method=%s seed=%d lr=%.1e forget=%d retain=%d -> %s/%s",
                a.lang, a.method, a.seed, a.lr, len(forget), len(retain), a.ckpt_root, run)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id
    stop = PgoldStop(tok, probe, traj, a.cap)
    path = unlearn(model, tok, forget, retain, cfg, a.method, run, checkpoint=a.checkpoint,
                   extra_callbacks=[stop], save_final=True)
    status = {"run": run, "path": path, "hit": stop.hit, "p_learned": stop.p_l,
              "target": stop.target, "stop_ratio": STOP_RATIO}
    json.dump(status, open(out / f"status_{run}.json", "w"), indent=1)
    logger.info("saved %s -> %s (hit %s)", run, path, stop.hit)


if __name__ == "__main__":
    main()
