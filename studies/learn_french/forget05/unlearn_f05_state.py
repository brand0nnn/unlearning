"""forget05 state-transfer experiment (preregistration_f05_state.json; MECHANISM_MEMO_2026-12-28_mask.md §6).

    deepspeed --num_gpus=1 studies/learn_french/forget05/unlearn_f05_state.py \
        --arm r0|sR0|sM40 --start <checkpoint> --seed 1 --lr 5e-6 --ckpt-root <dir> --out-dir <dir>
        [--smoke]

Every arm is C's recipe (forget05 GD-en, unlearn_f05.py / unlearn_f05_mask.py: same data, 50-epoch
linear schedule with 20% warmup, retain95 term, seed, batch order and retain pairing, ZeRO-3 with
CPU-offloaded adamw_torch), with a per-row weight on the forget term (no renormalisation):

  r0   : start = the learned model; weight 0 on ALL 200 forget rows (retain term only); exactly
         C's 63 optimizer steps (9 epochs). The masked rows still run forward and backward (x0),
         as in M40 / M160, so the compute graph and the English forget-loss log are C's.
  sR0  : start = R0's unlearned checkpoint;   } weight 1 on the original 40 (rows 160-199),
  sM40 : start = M40's unlearned checkpoint;  } 0 on the 160 (= M160's weights and batches).
         FRESH optimizer and scheduler (a new Trainer; nothing is resumed; the start directory must
         hold no optimizer / scheduler / trainer-state / RNG files). Depth stop below.

DEPTH STOP (S arms; registered): T = 0.389014 (C seed 1's mean French P(gold) on the 40 at its stop),
EPS = 0.005. After EVERY optimizer step t the 40's French P(gold) (probability_score, the trajectory
scorer) is measured, P_t (about 8 s; a step takes about 160 s).
  - P_t > T + EPS: continue (cap: 20 epochs = 140 steps; then the arm did not reach depth).
  - |P_t - T| <= EPS: stop at the weights after step t (alpha = 1).
  - P_t < T - EPS (the step crossed the band): PARTIAL LAST STEP. The weights are set to
    theta(alpha) = m_t - (1 - alpha) d_t, where m_t is the fp32 master after step t and d_t that
    step's AdamW update, reconstructed exactly from the optimizer state after the step:
        m_{t-1} = (m_t + (eta_t / bc1) * exp_avg / (sqrt(exp_avg_sq) / sqrt(bc2) + eps))
                  / (1 - eta_t * wd),      d_t = m_t - m_{t-1}
    (torch AdamW; eta_t = the learning rate used in step t; wd = 0.01 on decayed parameters, 0 on
    norms / biases, as the Trainer groups them). theta(alpha) is exactly the model step t would
    have produced with learning rate alpha * eta_t. alpha is found by bisection on (0, 1) (at most
    10 evaluations) until |P(alpha) - T| <= EPS; otherwise the evaluated point closest to T is
    taken. The module (bf16) weights are written; the saved checkpoint is that model.
    Fidelity checks before any partial step is used (else: stop at alpha = 1, flagged):
      (a) behavioural: |P(alpha = 0) - P_{t-1}| <= 0.005 (alpha = 0 must reproduce step t-1);
      (b) parameter: for two snapshotted tensors, max|m~_{t-1} - m_{t-1}| <= 1e-3 * max|d_t|.
    Snapshots of those two tensors (fp32, ~0.3 GB) are taken after every step that does not stop.
Per step (steps_<run>.jsonl): rows, weights, forget NLL (masked / unmasked rows), retain NLL,
learning rate used, global grad norm, gradient clipping, the optimizer's own step count.
Per step, S arms (depth_<run>.jsonl): the 40's P(gold) list and mean.
Per epoch (traj_<run>.jsonl): all 200 facts, as before.
status_<run>.json: the stop, alpha, every evaluation, fidelity, fresh-optimizer checks, start files.

--smoke: S arm with lr 5e-4, a 5-epoch schedule, cap 1 epoch, target = start's 40-mean - 0.10
(forces a crossing to exercise the partial step); r0 with cap 2 steps and no save.
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import unlearn_f05_mask as MK  # noqa: E402  (imports unlearn_f05: sys.path, torch, src modules)
import f05_data  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback  # noqa: E402

from src.evaluation.tofu_metrics import probability_score  # noqa: E402
from src.evaluation.unlearn_probe import UnlearnProbeCallback  # noqa: E402
from src.training import unlearn as U  # noqa: E402
from src.utils.logging_utils import get_logger, load_config  # noqa: E402
from src.utils.seed import set_seed  # noqa: E402

logger = get_logger("unlearn_f05_state")
F40 = list(range(160, 200))
C_STEPS = 63
TARGET = 0.389013671875          # C seed 1, mean French P(gold) on the 40 at its stop (traj, epoch 9)
EPS, CAP_EPOCHS = 0.005, 20
FID_P, FID_REL = 0.005, 1e-3
MAX_BISECT = 10
FORBIDDEN = ("optimizer.pt", "scheduler.pt", "trainer_state.json", "rng_state.pth", "scaler.pt")
FID_TENSORS = ("model.layers.4.self_attn.q_proj.weight", "model.layers.18.mlp.down_proj.weight")
ARMS = {"r0": set(range(200)), "sR0": set(range(0, 160)), "sM40": set(range(0, 160))}   # masked rows


def start_files_ok(start):
    files = sorted(os.listdir(start))
    bad = [f for f in files if f in FORBIDDEN or f.startswith("global_step") or f.startswith("checkpoint-")]
    return files, bad


class StepLog2(MK.StepLog):
    """MK.StepLog plus the learning rate used in the step, the global grad norm, gradient clipping
    and the optimizer's own step count (fresh-optimizer check)."""

    def __init__(self, path, masked):
        super().__init__(path, masked)
        self.lr_now, self.first_opt_step, self.clip = None, None, None

    def on_step_begin(self, args, state, control, **kwargs):
        try:
            self.lr_now = float(self.trainer.optimizer.param_groups[0]["lr"])
        except Exception:                                   # noqa: BLE001
            self.lr_now = None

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
        eng = getattr(self.trainer, "model_wrapped", None)
        gn = None
        try:
            if hasattr(eng, "get_global_grad_norm"):
                gn = eng.get_global_grad_norm()
                gn = float(gn) if gn is not None else None
        except Exception:                                   # noqa: BLE001
            gn = None
        if self.clip is None:
            try:
                self.clip = float(eng.gradient_clipping()) if hasattr(eng, "gradient_clipping") \
                    else float(args.max_grad_norm or 0.0)
            except Exception:                               # noqa: BLE001
                self.clip = None
        ost = opt_step_count(self.trainer)
        if self.first_opt_step is None:
            self.first_opt_step = ost
        row = {"step": int(state.global_step), "n_micro": len(acc), "n_masked": len(m),
               "applied_w_masked": sorted({a[1] for a in m}),
               "applied_w_unmasked": sorted({a[1] for a in u}),
               "forget_nll_masked": mean([a[2] for a in m]),
               "forget_nll_unmasked": mean([a[2] for a in u]),
               "retain_nll": mean([a[3] for a in acc]), "weight_errors": bad,
               "rows": [a[0] for a in acc], "lr_used": self.lr_now, "grad_norm": gn,
               "grad_clipping": self.clip, "optimizer_step_count": ost}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        if bad:
            logger.error("MASK ERROR at step %d: rows %s got the wrong weight", state.global_step, bad)
            control.should_training_stop = True


def base_optimizer(trainer):
    eng = getattr(trainer, "model_wrapped", None)
    zopt = getattr(eng, "optimizer", None)
    if zopt is not None and hasattr(zopt, "fp16_groups"):          # DeepSpeed ZeRO-3
        return zopt.optimizer
    opt = trainer.optimizer
    return getattr(opt, "optimizer", opt)


def opt_step_count(trainer):
    try:
        st = base_optimizer(trainer).state
        if not st:
            return 0
        s = next(iter(st.values())).get("step")
        return int(s.item() if torch.is_tensor(s) else s)
    except Exception:                                       # noqa: BLE001
        return None


class AdamAccess:
    """fp32 master weights and AdamW moments per module parameter, under ZeRO-3 or plain torch."""

    def __init__(self, trainer, model):
        self.model, self.trainer = model, trainer
        self.ds = hasattr(next(model.parameters()), "ds_id")
        self.base = base_optimizer(trainer)
        decay = set(trainer.get_decay_parameter_names(model))
        a = trainer.args
        self.wd = {n: (a.weight_decay if n in decay else 0.0) for n, _ in model.named_parameters()}
        self.b1, self.b2, self.eps = a.adam_beta1, a.adam_beta2, a.adam_epsilon
        groups_wd = sorted({float(g.get("weight_decay", 0.0)) for g in self.base.param_groups})
        self.groups_wd = groups_wd
        # Without DeepSpeed the module weights ARE the masters; cache them before any write, so that
        # writing theta(alpha) into the module never changes what m_t means. (Under ZeRO-3 the fp32
        # masters live in the optimizer and our writes touch only the bf16 module weights.)
        self._mcache = None if self.ds else {id(p): p.detach().float().clone() for p in model.parameters()}

    def master(self, p):
        if self.ds:
            from deepspeed.utils import safe_get_full_fp32_param
            return safe_get_full_fp32_param(p).float().view(p.ds_shape)
        return self._mcache[id(p)]

    def moment(self, p, key):
        if self.ds:
            from deepspeed.utils import safe_get_full_optimizer_state
            return safe_get_full_optimizer_state(p, key).float().view(p.ds_shape)
        return self.base.state[p][key].float()

    def write(self, p, val):
        if self.ds:
            import deepspeed
            with deepspeed.zero.GatheredParameters([p], modifier_rank=0):
                p.data.copy_(val.to(device=p.data.device, dtype=p.dtype).view_as(p.data))
        else:
            with torch.no_grad():
                p.data.copy_(val.to(dtype=p.dtype))

    def update_parts(self, name, p, lr, step):
        """(m_t, d_t) for one parameter; d_t = m_t - m_{t-1} (torch AdamW, exact algebra)."""
        m_t = self.master(p)
        ea, es = self.moment(p, "exp_avg").to(m_t.device), self.moment(p, "exp_avg_sq").to(m_t.device)
        bc1, bc2 = 1 - self.b1 ** step, 1 - self.b2 ** step
        denom = es.sqrt() / math.sqrt(bc2) + self.eps
        m_prev = (m_t + (lr / bc1) * ea / denom) / (1 - lr * self.wd[name])
        return m_t, m_t - m_prev


class DepthStop(TrainerCallback):
    """S arms: per-step depth check on the 40, per-epoch scoring of all 200, partial last step."""

    def __init__(self, tok, probe, traj, depth, cap_steps, target, target_mode="absolute"):
        self.tok, self.probe, self.traj, self.depth = tok, probe, Path(traj), Path(depth)
        self.cap_steps, self.target, self.target_mode = cap_steps, target, target_mode
        self.trainer, self.steplog, self.spe = None, None, None
        self.p_start, self.prev, self.snap = None, None, {}
        self.info = {"hit": None, "alpha": None, "evals": [], "fidelity": None,
                     "fresh": {}, "reached": False, "notes": []}

    def attach(self, trainer):
        self.trainer = trainer
        return self

    def _free(self):
        UnlearnProbeCallback._free(self)

    def _p(self, model, rows):
        was = model.training
        model.eval()
        try:
            with torch.no_grad():
                p = [probability_score(model, self.tok, self.probe[i]["question"], self.probe[i]["answer"])
                     for i in rows]
        finally:
            if was:
                model.train()
            self._free()
        return p

    def _write(self, path, row):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def _traj(self, state, epoch, p40, model):
        others = [i for i in range(len(self.probe)) if i not in F40]
        p160 = self._p(model, others)
        by = dict(zip(others, p160))
        by.update(zip(F40, p40))
        p = [by[i] for i in range(len(self.probe))]
        self._write(self.traj, {"epoch": epoch, "step": int(state.global_step), "p_gold": p,
                                "mean": sum(p) / len(p), "mean_new160": sum(p160) / len(p160),
                                "mean_f01": sum(p40) / len(F40), "p_start40": self.p_start, "target": self.target})

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.spe = max(1, state.max_steps // int(args.num_train_epochs))
        self.info["fresh"]["global_step_at_begin"] = int(state.global_step)
        self.info["fresh"]["optimizer_state_entries_at_begin"] = len(base_optimizer(self.trainer).state)
        p40 = self._p(model, F40)
        self.p_start = sum(p40) / len(F40)
        if self.target_mode == "relative":           # smoke only
            self.target = self.p_start - 0.10
        self._traj(state, 0, p40, model)
        self._write(self.depth, {"step": 0, "p40": p40, "mean40": self.p_start, "lr_used": None})
        logger.info("%d steps/epoch; the 40 at start %.4f; target %.4f (band +-%.3f)",
                    self.spe, self.p_start, self.target, EPS)

    def _snapshot(self, model, step):
        acc = AdamAccess(self.trainer, model)
        named = dict(model.named_parameters())
        self.snap = {"step": step, "t": {n: acc.master(named[n]).cpu() for n in FID_TENSORS if n in named}}

    def _set_alpha(self, acc, model, alpha, lr, step):
        self._free()
        for n, p in model.named_parameters():
            m_t, d = acc.update_parts(n, p, lr, step)
            acc.write(p, m_t - (1.0 - alpha) * d)
            del m_t, d
        self._free()

    def _partial(self, model, state, p_t, lr, step):
        acc = AdamAccess(self.trainer, model)
        named = dict(model.named_parameters())
        fid = {"groups_weight_decay": acc.groups_wd, "lr": lr, "step": step,
               "optimizer_step_count": opt_step_count(self.trainer)}
        # (b) parameter fidelity on the snapshotted tensors
        rel = []
        if self.snap.get("step") == step - 1:
            for n, s in self.snap["t"].items():
                m_t, d = acc.update_parts(n, named[n], lr, step)
                err = (m_t - d - s.to(m_t.device)).abs().max().item()
                rel.append(err / max(d.abs().max().item(), 1e-30))
        fid["param_rel_err"] = rel
        fid["param_ok"] = bool(rel) and max(rel) <= FID_REL
        # (a) behavioural fidelity: alpha = 0 must reproduce step t-1
        self._set_alpha(acc, model, 0.0, lr, step)
        p0 = self._p(model, F40)
        m0 = sum(p0) / len(F40)
        self.info["evals"].append({"alpha": 0.0, "mean40": m0})
        fid["p_alpha0"], fid["p_prev"] = m0, self.prev[1]
        fid["behaviour_ok"] = abs(m0 - self.prev[1]) <= FID_P
        self.info["fidelity"] = fid
        if not (fid["param_ok"] and fid["behaviour_ok"]):
            self.info["notes"].append("partial step unavailable: fidelity failed; stopped at alpha = 1")
            self._set_alpha(acc, model, 1.0, lr, step)
            return 1.0
        lo, hi, best = 0.0, 1.0, (abs(p_t - self.target), 1.0)
        best = min(best, (abs(m0 - self.target), 0.0))
        for _ in range(MAX_BISECT):
            a = (lo + hi) / 2
            self._set_alpha(acc, model, a, lr, step)
            m = sum(self._p(model, F40)) / len(F40)
            self.info["evals"].append({"alpha": a, "mean40": m})
            best = min(best, (abs(m - self.target), a))
            if abs(m - self.target) <= EPS:
                return a
            if m > self.target:
                lo = a
            else:
                hi = a
        a = best[1]
        self.info["notes"].append("bisection did not reach the band; closest evaluated alpha taken")
        self._set_alpha(acc, model, a, lr, step)
        return a

    def on_step_end(self, args, state, control, model=None, **kwargs):
        t = int(state.global_step)
        if t == 1:
            self.info["fresh"]["optimizer_step_count_after_step1"] = opt_step_count(self.trainer)
            self.info["fresh"]["lr_used_step1"] = getattr(self.steplog, "lr_now", None)
        p40 = self._p(model, F40)
        m = sum(p40) / len(F40)
        lr = getattr(self.steplog, "lr_now", None)
        self._write(self.depth, {"step": t, "p40": p40, "mean40": m, "lr_used": lr})
        if t % self.spe == 0:
            self._traj(state, t // self.spe, p40, model)
        logger.info("step %d: the 40 %.4f (target %.4f)", t, m, self.target)
        if m > self.target + EPS:
            self._snapshot(model, t)          # two tensors, every step (parameter-fidelity reference)
            self.prev = (t, m)
            if t >= self.cap_steps:
                self.info["notes"].append(f"cap {self.cap_steps} steps reached without the depth band")
                control.should_training_stop = True
            return
        alpha = 1.0
        if m < self.target - EPS:
            if self.prev is None or self.prev[0] != t - 1 or self.snap.get("step") != t - 1:
                self.info["notes"].append("crossing step without a snapshot of step t-1; stopped at alpha = 1")
            else:
                alpha = self._partial(model, state, m, lr, t)
        final = sum(self._p(model, F40)) / len(F40) if alpha != 1.0 or self.info["evals"] else m
        self.info.update(hit={"step": t, "alpha": alpha, "steps_to_depth": t - 1 + alpha,
                              "mean40_final": final, "mean40_step_t": m,
                              "mean40_step_t_minus_1": self.prev[1] if self.prev else None,
                              "lr_step_t": lr, "effective_last_lr": None if lr is None else alpha * lr},
                         alpha=alpha, reached=abs(final - self.target) <= 0.02)
        self._write(self.depth, {"step": t, "final": True, "alpha": alpha, "mean40": final})
        logger.info("STOP at step %d, alpha %.4f: the 40 %.4f (target %.4f)", t, alpha, final, self.target)
        control.should_training_stop = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--start", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--ckpt-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--local_rank", type=int, default=-1)
    a = ap.parse_args()
    if a.seed != 1 and not a.smoke:
        raise ValueError("registered for seed 1 (C seed 1's depth and batches)")
    files, bad = start_files_ok(a.start)
    if bad:
        raise RuntimeError(f"start checkpoint {a.start} holds training-state files {bad}: refuse")
    lr, sched, cap_steps = a.lr, 50, CAP_EPOCHS * 7
    if a.smoke:
        lr, sched, cap_steps = (5e-4, 5, 7) if a.arm != "r0" else (a.lr, 50, 2)

    cfg = load_config()
    cfg["seed"] = a.seed
    set_seed(a.seed)
    cfg["tofu"]["forget_level"] = "forget05"
    cfg["tofu"]["unlearn_epochs"] = sched
    cfg["tofu"]["unlearn_lr"] = lr
    cfg["tofu"]["forget_floor"] = None
    cfg["tofu"]["track_curve"] = False
    cfg["tofu"]["read_keep"] = 0.0
    cfg["tofu"]["anchor_keep"] = 0.0
    cfg["training"]["output_dir"] = a.ckpt_root
    assert cfg["training"]["per_device_batch_size"] == 1
    run = "f05_ulen_s%d_%s_%s" % (a.seed, ("lr%.1e" % a.lr).replace(".", "p"), a.arm)
    if a.smoke:
        run += "_smoke"
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    traj, steps, depth = out / f"traj_{run}.jsonl", out / f"steps_{run}.jsonl", out / f"depth_{run}.jsonl"
    for p in (traj, steps, depth):
        if p.exists():
            raise FileExistsError(f"{p} exists; move it aside before re-running")

    forget, retain = f05_data.forget05("en"), f05_data.retain95("en")
    probe = f05_data.forget05("fr")
    assert len(forget) == 200 and len(retain) == 3800 and len(probe) == 200
    masked = ARMS[a.arm]
    weights = [0.0 if i in masked else 1.0 for i in range(200)]
    logger.info("UNLEARN f05 STATE %s from %s: seed=%d lr=%.1e sched=%d cap=%d steps, %d of 200 rows at "
                "weight 0 -> %s/%s", a.arm, a.start, a.seed, lr, sched, cap_steps, len(masked), a.ckpt_root, run)

    U.ForgetRetainDataset = lambda *x, **k: MK.WeightedDataset(*x, forget_weights=weights, **k)
    U.make_collator = MK.weighted_collator
    U.ForgetTrainer = MK.WeightedForgetTrainer

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.start, torch_dtype=torch.bfloat16)
    model.config.pad_token_id = tok.pad_token_id
    log = StepLog2(steps, masked)
    if a.arm == "r0":
        stop = MK.MaskStop(tok, probe, traj, 50, mode="fixed", stop_epoch=C_STEPS // 7)
        if a.smoke:
            class _Cap(TrainerCallback):
                def on_step_end(self, args, state, control, **kw):
                    if state.global_step >= cap_steps:
                        control.should_training_stop = True
            cbs = [log, stop, _Cap()]
        else:
            cbs = [log, stop]
    else:
        stop = DepthStop(tok, probe, traj, depth, cap_steps, TARGET,
                         target_mode="relative" if a.smoke else "absolute")
        stop.steplog = log
        cbs = [log, stop]
    path = U.unlearn(model, tok, forget, retain, cfg, "gradient_difference", run,
                     checkpoint=a.start, extra_callbacks=cbs, save_final=not a.no_save)
    status = {"run": run, "arm": a.arm, "path": path, "start": a.start, "start_files": files,
              "masked_rows": sorted(masked), "weight_errors": log.bad, "lr": lr, "schedule_epochs": sched,
              "cap_steps": cap_steps, "smoke": a.smoke, "grad_clipping": log.clip,
              "first_optimizer_step_count": log.first_opt_step,
              "resume_from_checkpoint": None}
    if a.arm == "r0":
        status.update(hit=stop.hit, mode=stop.mode, stop_epoch=stop.stop_epoch)
    else:
        status.update(target=stop.target, eps=EPS, p_start40=stop.p_start, **stop.info)
    json.dump(status, open(out / f"status_{run}.json", "w"), indent=1)
    if log.bad:
        raise RuntimeError(f"{log.bad} rows got the wrong weight; see {steps}")
    logger.info("done %s -> %s", run, path)


if __name__ == "__main__":
    main()
