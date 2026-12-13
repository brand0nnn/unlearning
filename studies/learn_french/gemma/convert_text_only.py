"""Make a text-only copy of google/gemma-4-12B-it, without torch (stdlib only).

Why: the released checkpoint is Gemma4UnifiedForConditionalGeneration (text + image +
audio). The image/audio parts are ~0.05B of 11.96B parameters and this study never feeds
them, but loading the multimodal class changes every parameter name
(model.language_model.layers.N...) and puts num_hidden_layers under text_config, which
the repo's layer code does not expect. A text-only checkpoint loads through
AutoModelForCausalLM -> Gemma4UnifiedForCausalLM exactly like Qwen3-8B did.

What it does, and nothing else:
  * keeps every tensor whose name starts with `model.language_model.`, renamed to
    `model.` (the prefix Gemma4UnifiedForCausalLM uses); drops the image/audio tensors;
  * copies the kept tensors' BYTES unchanged (safetensors = 8-byte header length + JSON
    header + raw data, so a rename is a header rewrite plus byte-range copies);
  * writes config.json = the released text_config + architectures/dtype;
  * copies generation_config.json and the tokenizer given by --tokenizer-dir.
Verification: the sha256 of every kept tensor's bytes is compared, source vs output.

Usage (login node is fine -- no torch, ~25 GB of streaming I/O):
  python3 convert_text_only.py --src <download dir> --dst <new dir> --tokenizer-dir <dir>
"""
import argparse
import hashlib
import json
import math
import shutil
import struct
from pathlib import Path

PREFIX = "model.language_model."
CHUNK = 64 << 20


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def copy_range(fin, fout, start, length, h):
    fin.seek(start)
    left = length
    while left:
        b = fin.read(min(CHUNK, left))
        if not b:
            raise IOError("source ended early")
        fout.write(b)
        h.update(b)
        left -= len(b)


def range_sha(path, start, length):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        left = length
        while left:
            b = f.read(min(CHUNK, left))
            h.update(b)
            left -= len(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--tokenizer-dir", required=True,
                    help="tokenizer saved with add_bos_token=True (see README)")
    a = ap.parse_args()
    src, dst = Path(a.src), Path(a.dst)
    if dst.exists():
        raise SystemExit(f"{dst} exists; refusing to overwrite")
    tmp = dst.with_name(dst.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    hdr, base = read_header(src / "model.safetensors")
    meta = hdr.pop("__metadata__", None)
    kept = sorted((k for k in hdr if k.startswith(PREFIX)), key=lambda k: hdr[k]["data_offsets"][0])
    dropped = sorted(k for k in hdr if not k.startswith(PREFIX))
    print(f"keeping {len(kept)} tensors, dropping {len(dropped)}: "
          f"{sorted({'.'.join(k.split('.')[:2]) for k in dropped})}")

    new, off = {}, 0
    for k in kept:
        s, e = hdr[k]["data_offsets"]
        new["model." + k[len(PREFIX):]] = {"dtype": hdr[k]["dtype"], "shape": hdr[k]["shape"],
                                           "data_offsets": [off, off + (e - s)]}
        off += e - s
    if meta is not None:
        new["__metadata__"] = meta
    hbytes = json.dumps(new, separators=(",", ":")).encode()
    hbytes += b" " * (-len(hbytes) % 8)  # safetensors pads the header to 8 bytes

    out = tmp / "model.safetensors"
    digests = {}
    with open(src / "model.safetensors", "rb") as fin, open(out, "wb") as fout:
        fout.write(struct.pack("<Q", len(hbytes)))
        fout.write(hbytes)
        for i, k in enumerate(kept):
            s, e = hdr[k]["data_offsets"]
            h = hashlib.sha256()
            copy_range(fin, fout, base + s, e - s, h)
            digests[k] = h.hexdigest()
            if i % 100 == 0:
                print(f"  {i}/{len(kept)}", flush=True)

    # Verify: re-read the OUTPUT file from disk and compare every tensor's bytes.
    ohdr, obase = read_header(out)
    bad = 0
    for k in kept:
        nk = "model." + k[len(PREFIX):]
        s, e = ohdr[nk]["data_offsets"]
        if range_sha(out, obase + s, e - s) != digests[k]:
            bad += 1
            print("MISMATCH", nk)
    if bad:
        raise SystemExit(f"{bad} tensors differ; output left at {tmp}")

    cfg = json.load(open(src / "config.json"))
    text = dict(cfg["text_config"])
    text["architectures"] = ["Gemma4UnifiedForCausalLM"]
    text["dtype"] = cfg.get("dtype", "bfloat16")
    text["tie_word_embeddings"] = cfg.get("tie_word_embeddings", text.get("tie_word_embeddings"))
    text["_converted_from"] = "google/gemma-4-12B-it (text_config; image/audio tensors dropped)"
    json.dump(text, open(tmp / "config.json", "w"), indent=2)
    shutil.copy(src / "generation_config.json", tmp)
    for f in Path(a.tokenizer_dir).iterdir():
        shutil.copy(f, tmp)
    json.dump({"kept": len(kept), "dropped": dropped, "params_kept":
               sum(math.prod(hdr[k]["shape"]) for k in kept),
               "sha256_per_tensor": {("model." + k[len(PREFIX):]): d for k, d in digests.items()}},
              open(tmp / "conversion_manifest.json", "w"), indent=1)
    tmp.rename(dst)
    print(f"VERIFIED {len(kept)} tensors byte-identical -> {dst}")


if __name__ == "__main__":
    main()
