"""Layer-balance regularizer for unlearning (supervisor 2026-11-13, comment 6). OPT-IN.

WHAT IT DOES. Penalise an uneven spread of the parameter change across decoder layers. With
theta_L the weights before unlearning and, for decoder layer l,

    D_l = sum_{W in layer l} ||W - W_L||_F^2,   N_l = number of those parameters,
    d_l = D_l / N_l                (mean squared change per parameter in layer l)
    dbar = sum_l D_l / sum_l N_l    (the same over all decoder layers)
    r_l = d_l / dbar - 1            (layer l's excess over an even spread)

after EVERY optimizer step the change of each over-share layer is shrunk towards theta_L:

    mode "cap",  strength tau >= 0 :  if d_l > (1+tau) dbar, scale (W - W_L) by
                                      sqrt((1+tau) dbar / d_l)  -> d_l = (1+tau) dbar exactly
    mode "soft", strength alpha > 0:  scale (W - W_L) by 1 / (1 + alpha * max(0, r_l))

The cap is taken against the mean BEFORE that step's shrink, so it is a one-step contraction,
not an exact projection: shrinking the top layers lowers the mean, and the next step pulls
them in again. (An exact projection onto d_l <= (1+tau) * mean-after has, at tau = 0, only
the degenerate solution "every layer down to the least-changed layer"; tau > 0 is advised.)
Layers at or below the mean are never touched (no amplification), so the regularizer can only
remove change; the matched-depth stopping rule then decides how many epochs a run needs.
"cap" is the hard-constraint limit of "soft" (alpha -> infinity with tolerance tau). It is a
decoupled, proximal-style step like AdamW's weight decay (applied to the weights, not the
gradient; Adam moments untouched), not a term in the loss.

SCOPE. Only 2-D weight matrices of decoder layers (q/k/v/o, gate/up/down). Norm vectors are
excluded (they are ZeRO-3 "persistent" parameters, kept gathered outside the partition, and
are <0.01% of parameters); embeddings, final norm and lm_head are excluded (not layers).

ZeRO-3 MECHANICS (DeepSpeed 0.19.3, world size 1, optimizer offloaded). Each parameter's local
partition is the whole tensor (padded). The callback reads the fp32 MASTER partition with
deepspeed.utils.safe_get_local_fp32_param, writes it back with safe_set_local_fp32_param --
which updates ONLY the fp32 master -- and also writes the bf16 working partition
(param.ds_tensor), which the next forward gathers. The reference theta_L is the fp32 master
at on_train_begin, kept on CPU in fp32 (bf16 would swamp the change: its spacing is ~0.4% of
a weight). Host memory: + ~28 GB for Qwen3-8B's decoder matrices. Without DeepSpeed (unit
tests) it reads and writes param.data directly.

ORDER. Register it BEFORE the probe/scoring callbacks, so per-epoch probes and the stopping
rule see the regularized weights.
"""
import logging
import re

logger = logging.getLogger(__name__)
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def parse_spec(spec):
    """'cap:0.5' / 'soft:2' -> ('cap', 0.5). None / '' / 'off' -> None."""
    if spec in (None, "", "off", "none"):
        return None
    mode, _, val = spec.partition(":")
    if mode not in ("cap", "soft") or not val:
        raise ValueError(f"layer balance spec must be cap:<tau> or soft:<alpha>, got {spec!r}")
    s = float(val)
    if (mode == "cap" and s < 0) or (mode == "soft" and s <= 0):
        raise ValueError(f"bad strength in {spec!r}")
    return mode, s


def spec_tag(spec):
    """Run-name tag: ('cap', 0.5) -> 'lbcap0p50'."""
    mode, s = spec
    return f"lb{mode}{s:.2f}".replace(".", "p")


def shrink_factors(D, N, mode, strength):
    """Per-layer scale for (W - W_L), from per-layer squared change D and size N (dicts by
    layer index). Pure function (unit-tested). Returns ({layer: factor}, summary dict)."""
    tot_n = sum(N.values())
    dbar = sum(D.values()) / tot_n if tot_n else 0.0
    fac, ratios = {}, {}
    for l in D:
        d = D[l] / N[l]
        r = d / dbar - 1.0 if dbar > 0 else 0.0
        ratios[l] = r
        if mode == "cap":
            fac[l] = (((1.0 + strength) * dbar / d) ** 0.5) if d > (1.0 + strength) * dbar else 1.0
        else:
            fac[l] = 1.0 / (1.0 + strength * max(0.0, r))
    layers = sorted(D)
    top = layers[len(layers) * 2 // 3:]
    tot_d = sum(D.values())
    summary = {"dbar": dbar, "max_excess": max(ratios.values()) if ratios else 0.0,
               "n_shrunk": sum(f < 1.0 for f in fac.values()),
               "top_third_share": (sum(D[l] for l in top) / tot_d) if tot_d else 0.0}
    return fac, summary


class LayerBalanceCallback:
    """TrainerCallback-compatible (duck-typed so this module imports without transformers;
    the caller wraps it, see make_callback)."""

    def __init__(self, mode, strength, log_every=1):
        self.mode, self.strength, self.log_every = mode, float(strength), log_every
        self.params = []          # (layer, name, param)
        self.ref = {}             # name -> fp32 CPU tensor (local partition)
        self.history = []         # per-step summaries (before / after)

    # -- partition access -------------------------------------------------------------
    @staticmethod
    def _is_z3(p):
        return hasattr(p, "ds_id")

    def _get(self, p):
        if self._is_z3(p):
            from deepspeed.utils import safe_get_local_fp32_param
            return safe_get_local_fp32_param(p).float()
        return p.data.float()

    def _set(self, p, value):
        if self._is_z3(p):
            from deepspeed.utils import safe_set_local_fp32_param
            safe_set_local_fp32_param(p, value)
            p.ds_tensor.data.copy_(value.to(p.ds_tensor.dtype).view_as(p.ds_tensor))
        else:
            p.data.copy_(value.to(p.data.dtype).view_as(p.data))

    @staticmethod
    def _numel(p):
        return int(getattr(p, "ds_numel", p.numel()))

    # -- callbacks --------------------------------------------------------------------
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        import torch
        for name, p in model.named_parameters():
            m = _LAYER.search(name)
            if m and p.requires_grad and len(getattr(p, "ds_shape", p.shape)) == 2:
                self.params.append((int(m.group(1)), name, p))
        if not self.params:
            raise RuntimeError("layer balance: no trainable 2-D decoder-layer weights found")
        with torch.no_grad():
            for _, name, p in self.params:
                t = self._get(p).detach().to("cpu", copy=True)
                if torch.cuda.is_available():
                    try:
                        t = t.pin_memory()
                    except RuntimeError:          # pinned host memory exhausted: still correct
                        pass
                self.ref[name] = t
        n = sum(self._numel(p) for _, _, p in self.params)
        logger.info("LAYER BALANCE %s %.3g: %d matrices in %d layers, %.2fB params; fp32 "
                    "reference on CPU (%.1f GB)", self.mode, self.strength, len(self.params),
                    len({l for l, _, _ in self.params}), n / 1e9, 4 * n / 1e9)

    def _measure(self):
        import torch
        D, N = {}, {}
        with torch.no_grad():
            for l, name, p in self.params:
                w = self._get(p)
                ref = self.ref[name].to(w.device, non_blocking=True)
                D[l] = D.get(l, 0.0) + float(((w - ref) ** 2).sum(dtype=torch.float64))
                N[l] = N.get(l, 0) + self._numel(p)
        return D, N

    def on_step_end(self, args, state, control, model=None, **kwargs):
        import torch
        D, N = self._measure()
        fac, before = shrink_factors(D, N, self.mode, self.strength)
        with torch.no_grad():
            for l, name, p in self.params:
                f = fac[l]
                if f < 1.0:
                    w = self._get(p)
                    ref = self.ref[name].to(w.device, non_blocking=True)
                    self._set(p, ref + (w - ref) * f)
        after_D = {l: D[l] * fac[l] ** 2 for l in D}
        _, after = shrink_factors(after_D, N, self.mode, self.strength)
        rec = {"step": state.global_step, "before": before, "after": after}
        self.history.append(rec)
        if state.global_step % self.log_every == 0:
            logger.info("LAYER BALANCE step %d: shrunk %d layers; top-third share %.3f -> %.3f; "
                        "max excess %.2f -> %.2f", state.global_step, before["n_shrunk"],
                        before["top_third_share"], after["top_third_share"],
                        before["max_excess"], after["max_excess"])
        return control


def make_callback(spec, log_every=1):
    """A transformers.TrainerCallback subclass instance for spec=('cap'|'soft', strength)."""
    from transformers import TrainerCallback

    class _CB(LayerBalanceCallback, TrainerCallback):
        pass

    return _CB(*spec, log_every=log_every)
