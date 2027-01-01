"""Manual completion of three jobs that finished their science but failed in clean-up (2027-01-02).

    python3 finish_after_cleanup_failure.py            # checks only (default)
    python3 finish_after_cleanup_failure.py --apply    # checks, then clean-up of the runs that pass

Stdlib only (login node). Written 2027-01-02 with the user's approval, before S_R0 exists.

What happened. GD-ja s1 (job 1508399, f05_arm.sbatch), S_M40 (1508402) and R0 (1508400, both
f05_state.sbatch) trained, scored, relearned, scored and wrote their manifests, then exited 1 in
rm_ckpt: `id -un` could not resolve uid 51233 on the compute nodes (xgph8, xgph9), so the owner
check refused to delete ("not a checkpoint directory of "). The refusal was correct behaviour.
No done record was written, the relearned (and for S_M40 the unlearned) checkpoints stayed on
scratch, and S_R0 (afterok R0) could not start. The original logs and failure records are kept.

This script re-establishes, independently of the jobs' own printed OKs, that every registered
stage completed, and only then performs exactly the clean-up steps the job scripts would have
performed next, in their order:
  GD-ja s1: delete the relearned checkpoint and its link; KEEP_U=1 keeps the unlearned one; done.
  S_M40:    delete the relearned checkpoint and its link; delete the unlearned one; done.
  R0:       delete the relearned checkpoint and its link; keep R0U (S_R0 starts from it); done.
Checks per run (all must pass, else that run is left untouched):
  - the U and R score files pass f05_verify_scores.py for the path that was scored (200 facts,
    20 retain rows, MU6 present);
  - the manifest's sha256 of every checkpoint on disk equals a fresh sha256 of model.safetensors,
    and the byte counts match;
  - status: no weight errors, the depth target reached (hit), and for S_M40 P(gold) on the 40 at
    U within T +- 0.02 (the registered band); R0 logged 63 optimiser steps (registered);
  - S_M40's recorded start sha equals M40's manifest (binding start check);
  - every D3 sketch and D1/D2 output needed later exists under its final name, and each .pt
    sketch passes a zip CRC test (torch files are zip archives);
  - relearning rows are disjoint from forget05 (f05_data.assert_relearn_disjoint, re-run here
    when the data loader imports without torch; otherwise the job log line is checked);
  - the directory to delete is a real directory under the run's scratch root, not a link, holds
    model.safetensors and is owned by this numeric uid (the check that failed by name).
The done record carries the original job id, the failure, and a manual_recovery block.
"""
import argparse
import datetime
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

PROJ = Path("/home/b/brandonk/unlearning")
F = PROJ / "studies/learn_french/forget05"
RES = F / "results"
SCR0 = Path("/mnt/scratch/b/brandonk/unlearning_ckpt/experiments")
EXP = PROJ / "experiments"
LOGS = PROJ / "logs"
T, TOL = 0.389013671875, 0.02
VN = ["--n-facts", "200", "--n-retain", "20"]


def sha256(p):
    # One sha256sum child process per file: the login node limits each process to 300 s of CPU
    # (ulimit -t) and 1 GiB of address space; hashing six 16 GB files in-process was killed.
    r = subprocess.run(["nice", "-n", "10", "sha256sum", str(p)], capture_output=True, text=True, check=True)
    return r.stdout.split()[0]


def verify_scores(js, ckpt):
    r = subprocess.run([sys.executable, str(F / "f05_verify_scores.py"), "--json", str(js),
                        "--checkpoint", str(ckpt), *VN], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]


def zip_ok(p):
    try:
        with zipfile.ZipFile(p) as z:
            return z.testzip() is None
    except Exception as e:                                          # noqa: BLE001
        return False


def mean40(js):
    pf = [x for x in json.load(open(js))["per_fact"] if x["author"] in (8, 9)]
    assert len(pf) == 40
    return sum(x["p_gold"] for x in pf) / 40


class Run:
    def __init__(self, name, R, scr, job, log):
        self.name, self.R, self.scr, self.job, self.log = name, R, scr, job, log
        self.fails, self.notes = [], []

    def check(self, ok, what):
        print(("  ok   " if ok else "  FAIL ") + what)
        (self.notes if ok else self.fails).append(what)
        return ok


def check_manifest(run, man, labels):
    m = json.load(open(man))
    for lab in labels:
        c = m["checkpoints"].get(lab)
        if not run.check(c is not None, f"manifest {man.name} has '{lab}'"):
            continue
        d = Path(c["resolved"])
        mf = d / "model.safetensors"
        if not run.check(mf.is_file(), f"{lab} checkpoint on disk: {d}"):
            continue
        want = c["files"]["model.safetensors"]
        run.check(os.path.getsize(mf) == want["bytes"], f"{lab} bytes {want['bytes']}")
        got = sha256(mf)
        run.check(got == want["sha256"], f"{lab} sha256 {got[:16]} == manifest {want['sha256'][:16]}")


def disjoint(run):
    try:
        sys.path.insert(0, str(PROJ)); sys.path.insert(0, str(F))
        import f05_data                                              # noqa: E402
        run.check(f05_data.assert_relearn_disjoint() is True, "relearning rows disjoint from forget05 (re-run)")
    except Exception as e:                                          # noqa: BLE001
        txt = (LOGS / run.log).read_text(errors="replace")
        run.check("relearn rows disjoint from forget05" in txt,
                  f"relearning disjointness: loader unavailable here ({type(e).__name__}); job log line present")


def sketch_ok(run, p):
    run.check(p.is_file() and not Path(str(p) + ".tmp").exists() and p.stat().st_size > 1e8 and zip_ok(p),
              f"sketch {p.relative_to(RES)} final, >100 MB, zip CRC ok")


def deletable(run, d):
    d = Path(d)
    ok = (str(d).startswith(str(run.scr) + "/") and d.is_dir() and not d.is_symlink()
          and (d / "model.safetensors").is_file() and os.stat(d).st_uid == os.getuid())
    run.check(ok, f"deletable: {d} (real dir under {run.scr}, model.safetensors, uid {os.getuid()})")
    return d


def gdja():
    run = Run("f05_ulja_s1_lr5p0e-06_r0p714", RES / "f05", SCR0 / "f05", "1508399", "f05_arm_1508399.out")
    print(f"== {run.name} (job {run.job})")
    R, n = run.R, run.name
    ck, rn = run.scr / n, f"relearn_{n}_via_retain_langfr_ep3"
    rel = EXP / rn
    run.check(not (R / f"done_{n}.json").exists(), "no done record yet")
    st = json.load(open(R / f"status_{n}.json"))
    run.check(bool(st.get("hit")), f"status: target reached {st.get('hit')}")
    run.check(verify_scores(R / "measure" / f"{n}.json", ck)[0], "U scores verified")
    run.check(verify_scores(R / "relearn" / f"{rn}.json", rel)[0], "R scores verified")
    check_manifest(run, R / f"manifest_{n}.json", ["unlearned", "relearned"])
    run.check(rel.is_symlink() and Path(os.path.realpath(rel)) == run.scr / rn, f"link {rel} -> {run.scr / rn}")
    disjoint(run)
    targets = [deletable(run, run.scr / rn)]
    return run, targets, rel, {"run": n, "relearned": "yes", "kept": str(ck)}


def state_common(arm):
    n = f"f05_ulen_s1_lr5p0e-06_{arm}"
    job, log = {"sM40": ("1508402", "f05_state_1508402.out"), "r0": ("1508400", "f05_state_1508400.out")}[arm]
    run = Run(n, RES / "f05s", SCR0 / "f05s", job, log)
    print(f"== {n} (job {job})")
    R = run.R
    ck, rn = run.scr / n, f"relearn_{n}_via_retain_langfr_ep3"
    rel = EXP / rn
    run.check(not (R / f"done_{n}.json").exists(), "no done record yet")
    st = json.load(open(R / f"status_{n}.json"))
    run.check(st.get("weight_errors") == 0, "status: no weight errors")
    run.check(verify_scores(R / "measure" / f"{n}.json", ck)[0], "U scores verified")
    run.check(verify_scores(R / "relearn" / f"{rn}.json", rel)[0], "R scores verified")
    run.check(rel.is_symlink() and Path(os.path.realpath(rel)) == run.scr / rn, f"link {rel} -> {run.scr / rn}")
    disjoint(run)
    return run, st, ck, rn, rel


def sm40():
    run, st, ck, rn, rel = state_common("sM40")
    R = run.R
    run.check(bool(st.get("reached")) and bool(st.get("hit")), f"status: depth reached, hit step {st['hit'].get('step')}")
    p40 = mean40(R / "measure" / f"{run.name}.json")
    run.check(abs(p40 - T) <= TOL, f"P40 at U {p40:.4f} within T {T:.4f} +- {TOL}")
    check_manifest(run, R / f"manifest_{run.name}.json", ["unlearned", "relearned"])
    m40 = json.load(open(RES / "f05m/manifest_f05_ulen_s1_lr5p0e-06_m40.json"))
    want = m40["checkpoints"]["unlearned"]["files"]["model.safetensors"]["sha256"]
    got = (R / f"start_sha_{run.name}.txt").read_text().strip()
    run.check(got == want, f"start sha {got[:16]} == M40 manifest {want[:16]}")
    for s in ("sM40_U", "sM40_R"):
        sketch_ok(run, R / "sketch" / f"{s}.pt")
    run.check((R / f"depth_{run.name}.jsonl").is_file() and (R / f"steps_{run.name}.jsonl").is_file()
              and (R / f"traj_{run.name}.jsonl").is_file(), "depth, steps and trajectory logs present")
    targets = [deletable(run, run.scr / rn), deletable(run, ck)]
    return run, targets, rel, {"run": run.name, "relearned": "yes", "kept": "none"}


def r0():
    run, st, ck, rn, rel = state_common("r0")
    R = run.R
    nsteps = sum(1 for _ in open(R / f"steps_{run.name}.jsonl"))
    run.check(nsteps == 63, f"R0 optimiser steps logged: {nsteps} (registered 63)")
    check_manifest(run, R / f"manifest_{run.name}_U.json", ["unlearned"])
    check_manifest(run, R / f"manifest_{run.name}.json", ["relearned"])
    for s in ("sketch/R0U.pt", "sketch/r0_R.pt", "sketch_fixed/CU.pt", "sketch_fixed/L.pt", "sketch_fixed/M40U.pt",
              "diag/meangrad40_R0.pt", "diag/meangrad40_M40.pt"):
        sketch_ok(run, R / s)
    for j in ("diag/d1_start_readouts.json", "diag/d2_start_gradients.json", "diag/validate.json"):
        try:
            json.load(open(R / j)); ok = True
        except Exception:                                           # noqa: BLE001
            ok = False
        run.check(ok, f"{j} parses")
    run.check((ck / "model.safetensors").is_file(), f"R0U kept for S_R0: {ck}")
    targets = [deletable(run, run.scr / rn)]
    return run, targets, rel, {"run": run.name, "relearned": "yes", "kept": str(ck)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    results = [gdja(), sm40(), r0()]
    print()
    for run, targets, rel, rec in results:
        print(f"{run.name}: {len(run.fails)} failed checks" + ("" if not run.fails else f" -> LEFT UNTOUCHED: {run.fails}"))
    if not a.apply:
        print("checks only (no --apply)"); return
    for run, targets, rel, rec in results:
        if run.fails:
            continue
        for d in targets:
            subprocess.run(["rm", "-rf", "--", str(d)], check=True); print(f"    deleted {d}")
        if rel.is_symlink():
            rel.unlink(); print(f"    removed link {rel}")
        rec.update({
            "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "job": run.job,
            "manual_recovery": {
                "date": "2027-01-02",
                "reason": "job exited 1 in rm_ckpt: `id -un` could not resolve uid 51233 on the compute node, so the "
                          "owner check refused deletion; every scientific stage had completed",
                "original_failure": f"logs/{run.log} (kept unchanged); sacct state FAILED exit 1",
                "script": "studies/learn_french/forget05/finish_after_cleanup_failure.py --apply",
                "checks_passed": run.notes,
                "deleted": [str(d) for d in targets],
                "approved_by_user": "2027-01-02",
            }})
        out = run.R / f"done_{run.name}.json"
        json.dump(rec, open(out, "w"), indent=1); print(f"    wrote {out}")


if __name__ == "__main__":
    main()
