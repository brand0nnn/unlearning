"""Tests for score_f05_state.py on synthetic outputs (written before any real result existed).

    .venv-plot/bin/python -m unittest studies/learn_french/forget05/test_score_f05_state.py -v

Scenarios: successful manipulation (each registered outcome), failed manipulation (weights, start
checkpoint, fresh optimizer, batches, R0 steps), overshoot, missing outputs, failure to reach depth,
intermediate outcomes, undefined recovery denominators.
"""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_f05_state as S  # noqa: E402

PL = 0.70


def measure(p40, p160=0.70, nli=0.5, mu=0.6):
    pf = [{"row": 3800 + i, "author": i // 20, "p_gold": (p40 if i >= 160 else p160), "nli": nli,
           "generation": "x"} for i in range(200)]
    return {"per_fact": pf, "retain_check": [{"row": r, "p_gold": 0.6, "nli": 0.9, "generation": "y"}
                                             for r in range(0, 3960, 198)],
            "summary": {"model_utility_6": mu}}


def rows_for(step, n=32):
    return [(step * 7 + j) % 200 for j in range(n)]          # deterministic synthetic batches


def steps(n, arm):
    out = []
    for s in range(1, n + 1):
        rows = rows_for(s)
        if arm == "r0":
            nm = len(rows)
        else:
            nm = sum(1 for r in rows if r < 160)
        out.append({"step": s, "n_micro": len(rows), "n_masked": nm, "applied_w_masked": [0.0] if nm else [],
                    "applied_w_unmasked": [1.0] if nm < len(rows) else [], "weight_errors": [], "rows": rows,
                    "optimizer_step_count": s, "lr_used": 0.0})
    return out


def wj(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(d, open(p, "w"))


def wl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def man(sha):
    return {"checkpoints": {"unlearned": {"files": {"model.safetensors": {"sha256": sha}}}}}


def traj(ep9_40):
    return [{"epoch": 0, "mean_f01": PL, "mean_new160": PL}, {"epoch": 9, "mean_f01": ep9_40, "mean_new160": 0.5}]


def build(root, r_sm40=0.80, r_sr0=0.40, pu_sm40=S.T, pu_sr0=S.T, **kw):
    """Write a complete fixture; kw switches individual failures on."""
    res = Path(root)
    C, M, F = res / "f05", res / "f05m", res / "f05s"
    wj(C / "reference" / "tofu_learn_full_full_qwen3-8b_fr.json", measure(PL))
    wl(C / f"traj_{S.C_RUN}.jsonl", traj(0.389))
    wj(M / "measure" / f"{S.M40_RUN}.json", measure(0.701))
    wj(M / f"manifest_{S.M40_RUN}.json", man("shaM40"))
    wl(M / f"steps_{S.M40_RUN}.jsonl", steps(63, "m40"))
    wl(M / f"steps_{S.M160_RUN}.jsonl", steps(70, "s"))
    wl(M / f"traj_{S.M160_RUN}.jsonl", traj(0.463))
    wl(M / f"traj_{S.M40_RUN}.jsonl", traj(0.701))
    r0 = S.RUN["r0"]
    wj(F / f"status_{r0}.json", {"weight_errors": 0, "hit": [9, 0.72]})
    wl(F / f"steps_{r0}.jsonl", steps(kw.get("r0_steps", 63), "r0"))
    wl(F / f"traj_{r0}.jsonl", traj(0.72))
    wj(F / "measure" / f"{r0}.json", measure(0.72))
    wj(F / "relearn" / f"relearn_{r0}_via_retain_langfr_ep3.json", measure(0.74))
    wj(F / f"manifest_{r0}_U.json", man("shaR0"))
    wj(F / f"done_{r0}.json", {})
    for arm, r, pu, start_sha in (("sM40", r_sm40, pu_sm40, "shaM40"), ("sR0", r_sr0, pu_sr0, "shaR0")):
        run = S.RUN[arm]
        reached = not kw.get(f"{arm}_not_reached", False)
        st = {"weight_errors": 0, "hit": ({"step": 66, "alpha": 0.4} if reached else None), "reached": reached,
              "fresh": {"global_step_at_begin": 0, "optimizer_state_entries_at_begin": 0,
                        "optimizer_step_count_after_step1": 1, "lr_used_step1": 0.0},
              "start_files": ["config.json", "model.safetensors"] + (["optimizer.pt"] if kw.get(f"{arm}_optfile") else []),
              "resume_from_checkpoint": None, "grad_clipping": 0.0}
        if kw.get(f"{arm}_stale_opt"):
            st["fresh"]["optimizer_step_count_after_step1"] = 64
        wj(F / f"status_{run}.json", st)
        stp = steps(66, "s")
        if kw.get(f"{arm}_weight_error"):
            stp[10]["weight_errors"] = [170]
        if kw.get(f"{arm}_rows_differ"):
            stp[5]["rows"] = list(reversed(stp[5]["rows"]))
        wl(F / f"steps_{run}.jsonl", stp)
        wl(F / f"depth_{run}.jsonl", [{"step": 0, "mean40": 0.7}])
        wl(F / f"traj_{run}.jsonl", traj(0.5))
        wj(F / "measure" / f"{run}.json", measure(pu))
        pr = None if r is None else pu + r * (PL - pu)
        if reached and not kw.get(f"{arm}_missing_relearn"):
            wj(F / "relearn" / f"relearn_{run}_via_retain_langfr_ep3.json", measure(pr if pr is not None else pu))
        (F / f"start_sha_{run}.txt").write_text(start_sha if not kw.get(f"{arm}_bad_sha") else "other")
        wj(F / f"done_{run}.json", {})
    return res


class T(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d)

    def run_(self, **kw):
        return S.score(build(self.d, **kw))

    # successful manipulation, each registered outcome
    def test_supported(self):
        o = self.run_(r_sm40=0.80, r_sr0=0.40)
        self.assertEqual(o["verdict"], "STATE TRANSFER SUPPORTED", o.get("why"))
        self.assertAlmostEqual(o["primary"]["r_sM40"], 0.80, places=6)
        self.assertTrue(all(v["ok"] for v in o["checks"].values()))

    def test_both_durable(self):
        self.assertEqual(self.run_(r_sm40=0.40, r_sr0=0.30)["verdict"], "BOTH DURABLE")

    def test_both_reversible(self):
        self.assertEqual(self.run_(r_sm40=0.80, r_sr0=0.70)["verdict"], "BOTH REVERSIBLE")

    def test_reversed(self):
        self.assertEqual(self.run_(r_sm40=0.40, r_sr0=0.80)["verdict"], "REVERSED")

    def test_intermediate(self):
        self.assertEqual(self.run_(r_sm40=0.60, r_sr0=0.45)["verdict"], "INTERMEDIATE")
        self.assertEqual(self.run_(r_sm40=0.80, r_sr0=0.55)["verdict"], "INTERMEDIATE")

    def test_thresholds_inclusive(self):
        self.assertEqual(S.classify(0.65, 0.50)[0], "STATE TRANSFER SUPPORTED")

    # failed manipulations -> INCONCLUSIVE with the failing check named
    def assertInconclusive(self, o, check):
        self.assertEqual(o["verdict"], "INCONCLUSIVE", o.get("why"))
        self.assertIn(check, o["why"])

    def test_weight_error(self):
        self.assertInconclusive(self.run_(sM40_weight_error=True), "B1")

    def test_r0_steps(self):
        self.assertInconclusive(self.run_(r0_steps=62), "B2")

    def test_start_sha(self):
        self.assertInconclusive(self.run_(sR0_bad_sha=True), "B3")

    def test_fresh_optimizer(self):
        self.assertInconclusive(self.run_(sM40_stale_opt=True), "B4")
        self.assertInconclusive(self.run_(sR0_optfile=True), "B4")

    def test_batches(self):
        self.assertInconclusive(self.run_(sR0_rows_differ=True), "B5")

    def test_overshoot(self):
        self.assertInconclusive(self.run_(pu_sr0=S.T - 0.03), "B6")
        o = self.run_(pu_sr0=S.T - 0.019)              # inside the band: classified
        self.assertEqual(o["verdict"], "STATE TRANSFER SUPPORTED")

    def test_not_reached(self):
        o = self.run_(sR0_not_reached=True)
        self.assertEqual(o["verdict"], "INCONCLUSIVE")
        self.assertIn("did not reach depth", o["why"])

    def test_missing_outputs(self):
        o = self.run_(sM40_missing_relearn=True)
        self.assertEqual(o["verdict"], "INCOMPLETE")
        root = build(self.d)
        (root / "f05s" / f"status_{S.RUN['r0']}.json").unlink()
        self.assertEqual(S.score(root)["verdict"], "INCOMPLETE")

    def test_undefined_denominator(self):
        self.assertIsNone(S.recovery(0.70, 0.68, 0.69))
        self.assertEqual(S.classify(None, 0.3)[0], "INCONCLUSIVE")
        o = self.run_()
        self.assertIsNone(o["arms"]["r0"]["40"]["recovery"])        # R0 barely moves the 40: undefined, no crash

    def test_report_renders(self):
        o = self.run_()
        md = S.report(o)
        self.assertIn("Formal verdict", md)
        self.assertIn("B6 depth", md)
        self.assertIn("I_drop_step63", json.dumps(o["descriptive"]))


if __name__ == "__main__":
    unittest.main()
