"""Write a reproduction manifest for a forget05 arm before its checkpoints are deleted. Stdlib only.

    python3 f05_manifest.py --run <RUN> --out <results>/manifest_<RUN>.json \
        --meta-dir <results>/ckpt_meta --ckpt unlearned=<dir> [--ckpt relearned=<dir>] \
        --arg key=value ...

Added 2026-12-26. Records what a later reader needs to know what was scored, or to check a
regenerated model against the original: per checkpoint the resolved path, every file's size and
sha256, and copies of the small files (config.json, generation_config.json, training_args.bin,
tokenizer_config.json, chat_template.jinja) under <meta-dir>/<checkpoint name>/; plus the git
commit and whether the tree was dirty, the SLURM job, node and GPU, package versions, and the
arm's arguments. Regenerating from the seed is NOT assumed to reproduce the weights: the sha256
values are how such a claim would be checked.
"""
import argparse
import datetime
import hashlib
import importlib.metadata as md
import json
import os
import shutil
import subprocess
import sys

SMALL = ["config.json", "generation_config.json", "training_args.bin", "tokenizer_config.json",
         "chat_template.jinja"]


def sha256(p, buf=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:
        return f"unavailable ({type(e).__name__})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta-dir", required=True)
    ap.add_argument("--ckpt", action="append", default=[], help="label=dir")
    ap.add_argument("--arg", action="append", default=[], help="key=value")
    a = ap.parse_args()
    man = {
        "run": a.run,
        "written": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "git_commit": sh("git", "rev-parse", "HEAD"),
        "git_dirty_files": sh("git", "status", "--porcelain", "--untracked-files=no"),
        "slurm": {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURMD_NODENAME", "SLURM_JOB_PARTITION")},
        "gpu": sh("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"),
        "python": sys.version.split()[0],
        "packages": {},
        "args": dict(x.split("=", 1) for x in a.arg),
        "checkpoints": {},
    }
    for pkg in ("torch", "transformers", "deepspeed", "accelerate", "peft", "safetensors", "datasets"):
        try:
            man["packages"][pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            man["packages"][pkg] = None
    for item in a.ckpt:
        label, d = item.split("=", 1)
        real = os.path.realpath(d)
        files = {}
        for fn in sorted(os.listdir(real)):
            p = os.path.join(real, fn)
            if os.path.isfile(p):
                files[fn] = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
        dst = os.path.join(a.meta_dir, os.path.basename(d.rstrip("/")))
        os.makedirs(dst, exist_ok=True)
        for fn in SMALL:
            if os.path.isfile(os.path.join(real, fn)):
                shutil.copy2(os.path.join(real, fn), os.path.join(dst, fn))
        man["checkpoints"][label] = {"path": d, "resolved": real, "files": files, "meta_copy": dst}
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(man, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, a.out)
    print("manifest", a.out)


if __name__ == "__main__":
    main()
