"""Integrity check for a saved checkpoint's safetensors files. Stdlib only (runs on the login node).

    python3 studies/learn_french/forget05/weights_check.py <checkpoint dir> ...

Added 2026-12-25 after job 1425309: the save of f05_ulen_s1 to scratch (NFS) left a
model.safetensors of the correct size whose last ~170 tensors were all zeros. A file can be
the right size and still be wrong, so for every tensor this reads the first and last
min(size, 64 KiB) bytes and fails if either is entirely zero. No Qwen3-8B weight tensor
(projections, norms, embeddings; it has no biases) is legitimately zero there.
Exit 0 = every file passes; exit 1 = a problem, listed.
"""
import json
import os
import struct
import sys

PROBE = 64 * 1024


def check_file(path):
    problems = []
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        base = 8 + n
        end = max(v["data_offsets"][1] for v in header.values())
        if base + end != size:
            problems.append(f"{path}: size {size} != header end {base + end}")
            return problems, len(header)
        for name, v in header.items():
            s, e = v["data_offsets"]
            k = min(e - s, PROBE)
            for off in (s, e - k):
                f.seek(base + off)
                b = f.read(k)
                if b.count(0) == len(b):
                    problems.append(f"{path}: tensor {name} has {k} all-zero bytes at offset {off}")
                    break
    return problems, len(header)


def verify(ckpt_dir):
    """Return a list of problems (empty = passes) for every *.safetensors in ckpt_dir."""
    d = os.path.realpath(ckpt_dir)
    files = sorted(x for x in os.listdir(d) if x.endswith(".safetensors"))
    if not files:
        return [f"{d}: no .safetensors file"]
    problems = []
    for x in files:
        p, _ = check_file(os.path.join(d, x))
        problems += p
    return problems


if __name__ == "__main__":
    bad = 0
    for ck in sys.argv[1:]:
        p = verify(ck)
        print(("FAIL " if p else "OK   ") + ck + (f"  ({len(p)} problems)" if p else ""))
        for line in p[:10]:
            print("   ", line)
        bad += bool(p)
    sys.exit(1 if bad else 0)
