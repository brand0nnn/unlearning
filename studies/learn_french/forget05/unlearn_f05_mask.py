"""forget05 loss-mask decomposition (preregistration_f05_mask.json; MECHANISM_MEMO_2026-12-28 §6).

    deepspeed --num_gpus=1 studies/learn_french/forget05/unlearn_f05_mask.py \
        --checkpoint <fr_ft> --lang en --seed 1 --lr 5e-6 --mask m40|m160 \
        --ckpt-root <dir> --out-dir <dir> [--cap 50]

Exactly the forget05 GD arm (unlearn_f05.py: same data, schedule, retain95 term, seed, batch
order and retain pairing), except that a per-row weight multiplies the forget term:

    loss(micro-batch) = -w_i * NLL(forget row i) + NLL(retain row paired with i)

  m40 : w = 0 on the original 40 (forget05 rows 160-199 = forget01), 1 on the 160.
        No depth stop: runs exactly C's 9 epochs (63 steps; C = forget05 GD-en, both seeds).
  m160: w = 0 on the 160, 1 on the 40. Stops at the first epoch at which the 40's mean French
        P(gold) <= C seed 1's 40-depth (0.389014; traj_f05_ulen_s1_..., epoch 9). Cap 50.
No renormalisation: an unmasked row contributes exactly what it contributed in C (the same
micro-batch, the same 1/32 scaling), so C's forget gradient = the m40 part + the m160 part
at equal weights. The masked row still runs forward and backward (times 0), so the compute
graph is C's; its NLL is logged as a diagnostic of spillover in the forget language.

The shared trainer (src/training/unlearn.py) is NOT modified: this script subclasses its
dataset, collator and trainer and swaps them in for this process only, so queued registered
jobs run unchanged code. Per-epoch P(gold) rows (traj_<run>.jsonl) as in unlearn_f05.py; per
step (steps_<run>.jsonl): rows seen, rows masked, applied weights, forget NLL of masked and
unmasked rows, retain NLL (manipulation check: every masked row has applied weight 0).
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import unlearn_f05 as base  # noqa: E402  (sets sys.path, imports torch and the src modules)
import f05_data  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback  # noqa: E402

from src.training import unlearn as U  # noqa: E402
from src.utils.logging_utils import get_logger, load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

logger = get_logger("unlearn_f05_mask")
MASKED = {"m40": set(range(160, 200)), "m160": set(range(0, 160))}
C_EPOCHS = 9                      # forget05 GD-en stop epoch, seeds 1 and 2 (63 steps)
C_DEPTH40 = {1: 0.389013671875, 2: 0.37493896484375}   # C's mean P(gold) on the 40 at its stop

_ORIG_DS, _ORIG_COLLATOR, _ORIG_TRAINER = U.ForgetRetainDataset, U.make_collator, U.ForgetTrainer


class WeightedDataset(_ORIG_DS):
    """The original (forget, retain) pairing, unchanged (super().__getitem__ draws the
    retain row from the same RNG in the same order); the forget item carries its weight."""

    def __init__(self, *a, forget_weights=None, **k):
        super().__init__(*a, **k)
        assert forget_weights is not None and len(forget_weights) == len(self.forget)
        self.fw = list(forget_weights)

    def __getitem__(self, i):
        out = super().__getitem__(i)
        f = dict(out[0])
        f["w"], f["idx"] = float(self.fw[i]), int(i)
        return (f,) + tuple(out[1:])


def weighted_collator(pad_id):
    inner = _ORIG_COLLATOR(pad_id)       # _collate reads only input_ids / labels

    def collate(samples):
        out = inner(samples)
        out["forget_w"] = torch.tensor([s[0]["w"] for s in samples], dtype=torch.float32)
        out["forget_idx"] = torch.tensor([s[0]["idx"] for s in samples], dtype=torch.long)
        return out
    return collate


class WeightedForgetTrainer(_ORIG_TRAINER):
    """gradient_difference with a per-row forget weight; per-device batch 1 only."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if (self.loss_type != "gradient_difference" or self.forget_floor is not None
                or self.read_keep > 0 or self.anchor_keep > 0):
            raise ValueError("the mask runs are plain gradient_difference only")
        self._mask_log = []

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        w, idx = inputs.pop("forget_w"), inputs.pop("forget_idx")
        if w.numel() != 1:
            raise ValueError("per-device batch must be 1 (a weight per micro-batch)")
        wv, i = float(w.item()), int(idx.item())
        forget, retain = inputs["forget"], inputs["retain"]
        f_out = model(**forget)
        forget_nll = f_out.loss
        retain_nll = model(**retain).loss
        loss = -wv * forget_nll + retain_nll      # wv = 1.0: bitwise C's -forget + retain
        f, r = forget_nll.item(), retain_nll.item()
        self._gd.append((f, r, False, loss.item()))
        self._mask_log.append((i, wv, f, r))
        return (loss, f_out) if return_outputs else loss


class StepLog(TrainerCallback):
    """One row per optimizer step from the trainer's per-micro-batch log."""

    def __init__(self, path, masked):
        self.path, self.masked, self.trainer = Path(path), masked, None
        self.bad = 0

    def attach(self, trainer):
        self.trainer = trainer
        return self

    def on_step_end(self, args, state, control, **kwargs):
        acc, self.trainer._mask_log = self.trainer._mask_log, []
        self.trainer._gd = []
        if not acc:
            return
        m = [a for a in acc if a[0] in self.masked]
        u = [a for a in acc if a[0] not in self.masked]
        bad = [a[0] for a in m if a[1] != 0.0] + [a[0] for a in u if a[1] != 1.0]
        self.bad += len(bad)
        mean = (lambda xs: sum(xs) / len(xs) if xs else None)
        row = {"step": int(state.global_step), "n_micro": len(acc), "n_masked": len(m),
               "applied_w_masked": sorted({a[1] for a in m}),
               "applied_w_unmasked": sorted({a[1] for a in u}),
               "forget_nll_masked": mean([a[2] for a in m]),
               "forget_nll_unmasked": mean([a[2] for a in u]),
               "retain_nll": mean([a[3] for a in acc]), "weight_errors": bad,
               "rows": [a[0] for a in acc]}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if bad:
            logger.error("MASK ERROR at step %d: rows %s got the wrong weight", state.global_step, bad)
            control.should_training_stop = True


class MaskStop(base.PgoldStop):
    """m40: stop after exactly `stop_epoch` epochs. m160: stop at the first epoch with the
    40's mean French P(gold) <= target40. Both: cap."""

    def __init__(self, *a, mode, stop_epoch=None, target40=None, **k):
        super().__init__(*a, **k)
        self.mode, self.stop_epoch, self.target40 = mode, stop_epoch, target40

    def _last(self):
        with open(self.out, encoding="utf-8") as fh:
            return json.loads(fh.read().strip().split("\n")[-1])

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if state.global_step % self.spe:
            return
        ep = state.global_step // self.spe
        self._score(model, state, ep)
        row = self._last()
        assert row["epoch"] == ep
        if self.mode == "fixed" and ep >= min(self.stop_epoch, self.cap):
            self.hit = (ep, row["mean_f01"])
            logger.info("STOP (fixed): epoch %d, P(gold) 40 %.4f, 160 %.4f",
                        ep, row["mean_f01"], row["mean_new160"])
            control.should_training_stop = True
        elif self.mode == "f01" and row["mean_f01"] <= self.target40:
            self.hit = (ep, row["mean_f01"])
            logger.info("STOP: P(gold) on the 40 %.4f <= %.4f at epoch %d",
                        row["mean_f01"], self.target40, ep)
            control.should_training_stop = True
        elif ep >= self.cap:
            logger.warning("CAP epoch %d reached without the stop condition", ep)
            control.should_training_stop = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--lang", required=True, choices=["en", "ja"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--mask", required=True, choices=sorted(MASKED))
    ap.add_argument("--schedule-epochs", type=int, default=50)
    ap.add_argument("--cap", type=int, default=50)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--local_rank", type=int, default=-1)
    a = ap.parse_args()
    if a.lang != "en" or a.seed not in C_DEPTH40:
        raise ValueError("registered for English GD, seeds 1/2 (C's depth on the 40 is from those runs)")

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
    cfg["training"]["output_dir"] = a.ckpt_root
    assert cfg["training"]["per_device_batch_size"] == 1
    run = (f"f05_ul{a.lang}_s{a.seed}_" + f"lr{a.lr:.1e}".replace(".", "p") + f"_{a.mask}")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    traj, steps = out / f"traj_{run}.jsonl", out / f"steps_{run}.jsonl"
    for p in (traj, steps):
        if p.exists():
            raise FileExistsError(f"{p} exists; move it aside before re-running")

    forget, retain = f05_data.forget05(a.lang), f05_data.retain95(a.lang)
    probe = f05_data.forget05("fr")
    assert len(forget) == 200 and len(retain) == 3800 and len(probe) == 200
    masked = MASKED[a.mask]
    weights = [0.0 if i in masked else 1.0 for i in range(200)]
    logger.info("UNLEARN f05 MASK %s: lang=%s seed=%d lr=%.1e, %d of 200 forget rows at weight 0 "
                "-> %s/%s", a.mask, a.lang, a.seed, a.lr, len(masked), a.ckpt_root, run)

    U.ForgetRetainDataset = lambda *x, **k: WeightedDataset(*x, forget_weights=weights, **k)
    U.make_collator = weighted_collator
    U.ForgetTrainer = WeightedForgetTrainer

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.checkpoint, torch_dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id
    if a.mask == "m40":
        stop = MaskStop(tok, probe, traj, a.cap, mode="fixed", stop_epoch=C_EPOCHS)
    else:
        stop = MaskStop(tok, probe, traj, a.cap, mode="f01", target40=C_DEPTH40[a.seed])
    log = StepLog(steps, masked)
    path = U.unlearn(model, tok, forget, retain, cfg, "gradient_difference", run,
                     checkpoint=a.checkpoint, extra_callbacks=[log, stop], save_final=True)
    status = {"run": run, "path": path, "mask": a.mask, "masked_rows": sorted(masked),
              "hit": stop.hit, "p_learned": stop.p_l, "mode": stop.mode,
              "stop_epoch": stop.stop_epoch, "target40": stop.target40,
              "weight_errors": log.bad}
    json.dump(status, open(out / f"status_{run}.json", "w"), indent=1)
    if log.bad:
        raise RuntimeError(f"{log.bad} rows got the wrong weight; see {steps}")
    logger.info("saved %s -> %s (hit %s)", run, path, stop.hit)


if __name__ == "__main__":
    main()
