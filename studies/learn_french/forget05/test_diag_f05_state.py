"""Validation of the D3 sketch analysis (diag_f05_state.py) and of diag_state.py's sketches, on
synthetic checkpoints with KNOWN exact relationships, through the real code path (safetensors ->
diag_state.cmd_sketch -> .pt -> diag_f05_state.run). Written 28 Dec 2026 before any SET-04 output.

    .venv-plot/bin/python -m unittest studies/learn_french/forget05/test_diag_f05_state.py -v

Cases: distinct non-collinear updates (cos 0.6, 0.3), orthogonal updates, partial reversal (undo 0.4),
complete reversal (undo 1), near-zero updates (below the fp32 resolution floor -> None), an exactly
zero update (None), low-rank updates (sketch variance, documented), self-comparison (what the smoke
validation does and does not establish), missing files, and the D0-D2 summaries on fixtures.
"""
import json
import math
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import diag_f05_state as A  # noqa: E402
import diag_state as DS  # noqa: E402

SHAPES = {"model.layers.0.self_attn.q_proj.weight": (128, 2048),
          "model.layers.1.mlp.down_proj.weight": (128, 4096),
          "model.embed_tokens.weight": (512, 1024), "lm_head.weight": (512, 1024),
          "model.layers.0.input_layernorm.weight": (1024,), "model.norm.weight": (1024,)}
EPS_REL = 2.5e-3        # update size relative to the weights, as in the real runs (~1.6e-3)


def rnd(g, scale=1.0):
    return {n: torch.randn(s, generator=g, dtype=torch.float64) * scale for n, s in SHAPES.items()}


def flat(d):
    return torch.cat([d[n].reshape(-1) for n in sorted(d)])


def unflat(v):
    out, i = {}, 0
    for n in sorted(SHAPES):
        k = math.prod(SHAPES[n])
        out[n] = v[i:i + k].reshape(SHAPES[n])
        i += k
    return out


def orth(v, *basis):
    for b in basis:
        v = v - (v @ b) / (b @ b) * b
    return v


def mix(u, w, c):
    """unit vector with cosine c to u, built from w orthogonalised against u."""
    u = u / u.norm()
    w = orth(w, u)
    w = w / w.norm()
    return c * u + math.sqrt(1 - c * c) * w


class World:
    """Synthetic checkpoints (fp32 safetensors) with known relationships between updates."""

    def __init__(self, root, seed=0, r0_scale=1e-9, near_zero=False):
        g = torch.Generator().manual_seed(seed)
        self.root = Path(root)
        L = flat(rnd(g, 0.02))
        size = EPS_REL * L.norm()
        z = lambda: flat(rnd(g))  # noqa: E731
        d160 = z(); d160 *= size / d160.norm()
        dr0 = z(); dr0 *= 0.3 * size / dr0.norm()
        dC = z(); dC *= size / dC.norm()
        s1 = mix(d160, z(), 0.3) * size                         # cos(Delta_S_sR0, Delta_160) = 0.3
        o = orth(z(), d160, s1)                                 # build s2: cos(s2, s1) = 0.6, cos(s2, d160) = 0
        s1p = orth(s1.clone(), d160)
        s2 = (0.6 * s1 / s1.norm() + 0.0 * d160)
        # solve s2 = a*s1 + b*o + c*d160 with cos(s2, s1) = 0.6 and <s2, d160> = 0 exactly
        u1, ud = s1 / s1.norm(), d160 / d160.norm()
        cs = float(u1 @ ud)                                     # 0.3
        # s2 = alpha*u1 + gamma*ud + beta*uo; <s2,ud> = alpha*cs + gamma = 0 -> gamma = -alpha*cs
        # |s2| = 1: alpha^2 (1 - cs^2) + beta^2 = 1 (cross term u1.ud handled); cos(s2,u1) = alpha + gamma*cs
        #  = alpha (1 - cs^2) = 0.6
        alpha = 0.6 / (1 - cs * cs)
        gamma = -alpha * cs
        uo = o / o.norm()
        n_sq = alpha ** 2 + gamma ** 2 + 2 * alpha * gamma * cs
        beta = math.sqrt(1 - n_sq)
        s2 = (alpha * u1 + gamma * ud + beta * uo) * size
        del s1p
        rel1 = -0.4 * s1 + 0.5 * size * orth(z(), s1) / orth(z(), s1).norm()    # undo 0.4
        rel2 = -s2                                                            # undo 1 (complete reversal)
        gbar = mix(s1, z(), 0.5) * size                                       # cos(gbar_R0, Delta_S_sR0) = 0.5
        gm40 = mix(s2, z(), -0.2) * size
        r0R = dr0 * 0 + z() * (r0_scale * L.norm() / math.sqrt(L.numel()))     # near-zero relearn of R0
        th = {"L": L, "R0U": L + dr0}
        th["M40U"] = th["R0U"] + d160
        th["CU"] = L + dC
        th["sR0_U"] = th["R0U"] + s1
        th["sM40_U"] = th["M40U"] + s2
        th["sR0_R"] = th["sR0_U"] + rel1
        th["sM40_R"] = th["sM40_U"] + rel2
        th["r0_R"] = th["R0U"] + r0R
        if near_zero:
            th["sR0_U"] = th["R0U"] + s1 * 1e-6                   # an S update below the resolution floor
        self.th = {k: unflat(v.float().double()) for k, v in th.items()}   # what is stored: fp32
        self.grads = {"meangrad_R0": unflat(gbar), "meangrad_M40": unflat(gm40)}

    def exact(self, plus, minus):
        if minus is None:
            return flat(self.grads[plus])
        return flat(self.th[plus]) - flat(self.th[minus])

    def write(self):
        S = self.root / "f05s"
        paths = A.sketch_paths(self.root)
        tmp = self.root / "ckpt"
        for lab, d in list(self.th.items()) + list(self.grads.items()):
            cd = tmp / lab
            cd.mkdir(parents=True, exist_ok=True)
            save_file({n: t.float().contiguous() for n, t in d.items()}, str(cd / "model.safetensors"))
            paths[lab].parent.mkdir(parents=True, exist_ok=True)
            DS.cmd_sketch(types.SimpleNamespace(ckpt=str(cd), out=str(paths[lab])))
        return S


def A_w(p, d):
    with open(p, "w") as f:
        json.dump(d, f)


def A_w2(d, p):
    A_w(p, d)


def cos(a, b):
    return float(a @ b / (a.norm() * b.norm()))


class TestD3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.w = World(cls.d)
        cls.w.write()
        cls.o = A.run(cls.d)
        cls.reg = cls.o["D3"]["registered"]

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d)

    def ex(self, u):
        return self.w.exact(*A.UPDATES[u])

    def test_construction(self):      # the synthetic truths are what they are meant to be
        self.assertAlmostEqual(cos(self.ex("Delta_S_sR0"), self.ex("Delta_160")), 0.3, places=4)
        self.assertAlmostEqual(cos(self.ex("Delta_S_sM40"), self.ex("Delta_S_sR0")), 0.6, places=4)
        # fp32 storage of the weights adds rounding noise of relative size ~eps32*|theta|/|Delta| to
        # every difference: the stored orthogonal pair has cos -1.5e-4, not 0
        self.assertAlmostEqual(cos(self.ex("Delta_S_sM40"), self.ex("Delta_160")), 0.0, places=3)

    def check(self, est, truth, tol):
        self.assertIsNotNone(est)
        self.assertLess(abs(est - truth), tol, f"est {est} truth {truth}")

    def test_non_collinear(self):
        self.check(self.reg["sR0"]["cos_DeltaS_Delta160"], 0.3, 0.03)
        self.check(self.reg["cos_DeltaS_sM40_DeltaS_sR0"], 0.6, 0.03)

    def test_orthogonal(self):
        self.check(self.reg["sM40"]["cos_DeltaS_Delta160"], 0.0, 0.03)

    def test_partial_and_complete_reversal(self):
        truth1 = -float(self.ex("Delta_rel_sR0") @ self.ex("Delta_S_sR0")) / float(self.ex("Delta_S_sR0") @ self.ex("Delta_S_sR0"))
        truth2 = -float(self.ex("Delta_rel_sM40") @ self.ex("Delta_S_sM40")) / float(self.ex("Delta_S_sM40") @ self.ex("Delta_S_sM40"))
        self.assertAlmostEqual(truth1, 0.4, places=3)
        self.assertAlmostEqual(truth2, 1.0, places=3)
        self.check(self.reg["sR0"]["undo"], truth1, 0.03)
        self.check(self.reg["sM40"]["undo"], truth2, 0.03)

    def test_sign_and_gradient(self):
        self.check(self.reg["sR0"]["cos_DeltaS_gbar_start"], 0.5, 0.03)
        self.check(self.reg["sM40"]["cos_DeltaS_gbar_start"], -0.2, 0.03)   # sign preserved

    def test_norms_and_groups(self):
        e = self.ex("Delta_S_sR0")
        self.check(self.reg["sR0"]["norm_DeltaS"], float(e.norm()), 0.05 * float(e.norm()))
        groups = set(self.reg["sR0"]["per_group_norm_DeltaS"])
        self.assertEqual(groups, {"L00", "L01", "embed", "head", "other"})
        # per-group squared norms add up to the whole
        s = sum(v ** 2 for v in self.reg["sR0"]["per_group_norm_DeltaS"].values())
        self.assertAlmostEqual(s, self.reg["sR0"]["norm_DeltaS"] ** 2, delta=1e-6 * s)

    def test_near_zero_unresolved(self):
        self.assertIsNone(self.o["D3"]["whole"]["norm"]["Delta_rel_r0"])       # 1e-9 relative: below floor
        self.assertIsNone(self.o["D3"]["whole"]["cos"]["Delta_R0|Delta_rel_r0"])

    def test_cleanup_independence(self):   # the analysis needs only the .pt sketches, not checkpoints
        shutil.rmtree(Path(self.d) / "ckpt")
        o = A.run(self.d)
        self.assertEqual(o["D3"]["registered"]["sR0"]["undo"], self.reg["sR0"]["undo"])


class TestEdge(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_near_zero_S_update(self):
        w = World(self.d, near_zero=True)
        w.write()
        o = A.run(self.d)
        r = o["D3"]["registered"]["sR0"]
        rel = o["D3"]["whole"]["rel_size"]["Delta_S_sR0"]
        self.assertIsNone(r["undo"], f"rel size {rel}")
        self.assertIsNone(r["cos_DeltaS_Delta160"])

    def test_zero_update(self):
        sk = {"A": {"model.norm.weight": torch.ones(8)}, "B": {"model.norm.weight": torch.ones(8)}}
        A.UPDATES["_z"] = ("A", "B")
        try:
            G, base, avail = A.gram(sk)
            geo = A.geometry(G, base, avail)
            self.assertIsNone(geo["whole"]["norm"]["_z"])
        finally:
            del A.UPDATES["_z"]

    def test_missing_everything(self):
        o = A.run(self.d)
        self.assertEqual(o["D0"]["sR0"]["status"], "missing")
        self.assertEqual(o["D1"]["status"], "missing")
        self.assertEqual(o["D2"]["status"], "missing")
        self.assertEqual(o["D3"]["status"], "missing")
        A.report(o)

    def test_partial_files(self):      # only the fixed sketches and R0's: what exists is computed
        w = World(self.d)
        w.write()
        for lab in ("sR0_U", "sR0_R", "sM40_U", "sM40_R"):
            A.sketch_paths(self.d)[lab].unlink()
        o = A.run(self.d)
        self.assertNotIn("Delta_S_sR0", o["D3"]["available_updates"])
        self.assertIsNone(o["D3"]["registered"]["sR0"]["undo"])
        self.assertIn("Delta_160", o["D3"]["available_updates"])


class TestSketchVariance(unittest.TestCase):
    """Documents the estimator's accuracy (no claim about Qwen's updates)."""

    def err(self, rank, trials=8, d_out=256, d_in=4096):
        errs = []
        for t in range(trials):
            g = torch.Generator().manual_seed(100 + t)
            if rank is None:
                a, b = torch.randn(d_out, d_in, generator=g), torch.randn(d_out, d_in, generator=g)
            else:
                U = torch.randn(d_out, rank, generator=g)
                a = U @ torch.randn(rank, d_in, generator=g)
                b = U @ torch.randn(rank, d_in, generator=g) + 0.5 * a
            Om = DS.omega("model.layers.0.mlp.down_proj.weight", d_in, "cpu") if t == 0 else \
                torch.randn(d_in, DS.K, generator=g) / math.sqrt(DS.K)
            ex = cos(a.reshape(-1).double(), b.reshape(-1).double())
            es = cos((a @ Om).reshape(-1).double(), (b @ Om).reshape(-1).double())
            errs.append(es - ex)
        return math.sqrt(sum(e * e for e in errs) / len(errs))

    def test_full_rank_accurate_low_rank_not(self):
        full, r1, r8 = self.err(None), self.err(1), self.err(8)
        print(f"\n  per-tensor cosine RMS error (k=64, d_in=4096): full-rank {full:.4f}, rank-8 {r8:.3f}, rank-1 {r1:.3f}")
        self.assertLess(full, 0.01)
        self.assertGreater(r1, 3 * full)      # low-rank updates: per-tensor estimates are noisy


class TestSelfComparison(unittest.TestCase):
    """What the smoke validation (A = B = M40U - L) does and does not establish."""

    def test_self(self):
        g = torch.Generator().manual_seed(7)
        a = torch.randn(256, 4096, generator=g)
        Om = DS.omega("x", 4096, "cpu")
        sa = a @ Om
        c = cos(sa.reshape(-1).double(), sa.reshape(-1).double())
        self.assertAlmostEqual(c, 1.0, places=12)         # cos = 1 by construction, whatever the sketch
        rel = float(sa.pow(2).sum() / a.pow(2).sum()) - 1  # only the norm estimate is tested
        self.assertLess(abs(rel), 0.05)


class TestD012(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        S = Path(self.d) / "f05s"
        (S / "diag").mkdir(parents=True)

        def rec(i, en, lp):
            return {"row": i, "en_nll": en, "fr_lp": [lp, lp, lp], "fr_margin": [1.0, 2.0 + lp, -0.5]}
        d1 = {"states": {}, "rows": list(range(200)),
              "d1": {"L": [rec(i, 1.5, -0.1) for i in range(200)],
                     "R0": [rec(i, 1.6, -0.1) for i in range(200)],
                     "M40": [rec(i, 2.3 if i >= 160 else 8.0, -0.2) for i in range(200)]}}
        A_w(S / "diag" / "d1_start_readouts.json", d1)
        g = ["L00", "L01"]
        ps = {"R0": [{"row": i, "en_nll": 1.6, "n2": {"L00": 1.0, "L01": 1.0}, "dot_delta160": {"L00": 0.1, "L01": 0.1}}
                     for i in range(160, 200)],
              "M40": [{"row": i, "en_nll": 2.3, "n2": {"L00": 1.0, "L01": 1.0}, "dot_delta160": {"L00": 0.3, "L01": 0.3}}
                      for i in range(160, 200)]}
        pr = [{"row": i, "dot": {k: 0.8 for k in g}, "n2a": {k: 1.0 for k in g}, "n2b": {k: 1.0 for k in g}}
              for i in range(160, 200)]
        A_w2({"pair": ["R0", "M40"], "rows": list(range(160, 200)), "delta160_n2": {"L00": 2.0, "L01": 2.0},
                   "per_state": ps, "paired_sketch": pr, "k": 64}, S / "diag" / "d2_start_gradients.json")
        steps = [{"step": s, "lr_used": 0.0 if s == 1 else 1e-7 * s, "optimizer_step_count": s, "grad_norm": 2.0,
                  "forget_nll_unmasked": 1.5 + s, "forget_nll_masked": 1.6, "retain_nll": 1.8} for s in range(1, 6)]
        for run in A.RUN.values():
            with open(S / f"steps_{run}.jsonl", "w") as f:
                f.write("\n".join(json.dumps(x) for x in steps))
            A_w(S / f"status_{run}.json", {"grad_clipping": 0.0, "weight_errors": 0,
                                           "hit": {"steps_to_depth": 4.5, "alpha": 0.5}, "p_start40": 0.72})

    def tearDown(self):
        shutil.rmtree(self.d)

    def test_d0(self):
        o = A.d0(Path(self.d) / "f05s")
        self.assertEqual(o["sR0"]["steps"], 5)
        self.assertEqual(o["sR0"]["lr_step1"], 0.0)
        self.assertTrue(o["sR0"]["opt_step_count_consistent"])
        self.assertEqual(o["sM40"]["steps_to_depth"], 4.5)

    def test_d1(self):
        o = A.d1(Path(self.d) / "f05s")
        p = o["paired_M40_minus_R0"]["the40"]
        self.assertAlmostEqual(p["en_nll"]["mean"], 0.7, places=6)      # M40 raised the 40's English NLL
        self.assertAlmostEqual(p["lp_nonfirst"]["mean"], -0.1, places=6)
        self.assertEqual(p["en_nll"]["n_M40_higher"], 40)

    def test_d2(self):
        o = A.d2(Path(self.d) / "f05s")
        self.assertAlmostEqual(o["cos_delta160_median"]["R0"], 0.2 / math.sqrt(2 * 4), places=6)
        self.assertAlmostEqual(o["cos_delta160_median"]["M40"], 0.6 / math.sqrt(2 * 4), places=6)
        self.assertEqual(o["n_rows_higher_in_second"], 40)
        self.assertAlmostEqual(o["paired_cos_sketch_median"], 0.8, places=6)


if __name__ == "__main__":
    unittest.main()
