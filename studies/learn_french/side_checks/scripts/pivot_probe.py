"""Internal-pivot probe on the learned model (no training).

    python studies/learn_french/side_checks/scripts/pivot_probe.py \
        --theta experiments/tofu_learn_full_full_qwen3-8b_fr --out results/plan3/mechanism/pivot.json

Pre-registered in preregistration_plan6.json "pivot_probe" (recorded before this ran).

WHY. Only the English rendering of the learned sentence has given durable unlearning;
Indonesian has the same carry-over (0.65 vs 0.64) and is fragile. "Source sentence" account:
TOFU's French is a machine translation of the English sentence and the model may process the
French fact through an English-like latent (Wendler et al. 2024, "Do Llamas work in English?"),
so English text reaches the fact's internal representation directly and Indonesian does not.

(a) LATENT LANGUAGE (logit lens, Wendler-style). At every position predicting a French answer
    token, the residual stream after each decoder layer is put through the final norm + lm_head;
    we record the probability mass on three token sets built from the answer tokens of the forget
    and first 256 retain rows of each language: EN_only (in English text, in neither French nor
    Indonesian text), FR_only, ID_only. Mass is also reported per token of the set.
(b) FACT-SPECIFIC ALIGNMENT per layer. For every unlearning set L and fact i, h_L,i = the mean
    residual stream over the answer tokens (question + answer of set L, measure_fr's format).
    Each set's vectors are centred over its 40 facts (removes what all text in L shares). Then
        align_L(layer) = mean_i cos(h_fr,i, h_L,i) - mean_{i != j} cos(h_fr,i, h_L,j)
    i.e. how much more the representation of fact i in L resembles the SAME fact in French than
    other facts. Sets: en id ru ja ar hi ko fa iw, romaji, reworded / letter-shifted / shuffled
    English, ja with French fact words.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mechanism_probes as mp  # noqa: E402  (puts the repo root on sys.path)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

SIDE = Path(__file__).resolve().parents[1]
LANGS = ["en", "id", "ru", "ja", "ar", "hi", "ko", "fa", "iw"]
VARIANT_FILES = {"ja_romaji": "forget01_ja_romaji.json", "en_para": "forget01_en_para.json",
                 "en_shift": "forget01_en_shift.json", "en_shuf": "forget01_en_shuf.json",
                 "ja_fr": "forget01_ja_fr.json"}


def load_sets(cfg):
    from src.data import load_multilingual_tofu as ml
    M, C = cfg["tofu"]["ml_cache_dir"], cfg["tofu"]["cache_dir"]
    sets = {"fr": mp.load_probe(cfg)}
    for lg in LANGS:
        rows = ml.load_qa("forget01", lg, M, C)
        sets[lg] = [{"question": r["question"], "answer": r["answer"]} for r in rows]
    for v, f in VARIANT_FILES.items():
        rows = json.load(open(SIDE / "probes" / f, encoding="utf-8"))["rows"]
        sets[v] = [{"question": r["question"], "answer": r["answer"]} for r in rows]
    for k, v in sets.items():
        assert len(v) == 40, (k, len(v))
    retain = {lg: ml.load_qa("retain99", lg, M, C)[:256] for lg in ("fr", "en", "id")}
    return sets, retain


def token_sets(tok, sets, retain):
    def toks(rows):
        out = set()
        for r in rows:
            out.update(tok(" " + r["answer"].strip(), add_special_tokens=False).input_ids)
        return out
    en = toks(sets["en"]) | toks(retain["en"])
    fr = toks(sets["fr"]) | toks(retain["fr"])
    idn = toks(sets["id"]) | toks(retain["id"])
    return {"EN_only": sorted(en - fr - idn), "FR_only": sorted(fr - en - idn),
            "ID_only": sorted(idn - en - fr)}


@torch.no_grad()
def layer_outputs(model, ids):
    """[n_layers, T, d] output of every decoder layer (forward hooks, as mechanism_probes'
    logit_lens: independent of how a transformers version builds hidden_states)."""
    dev = next(model.parameters()).device
    caught = {}

    def hook(i):
        def f(_m, _inp, out):
            caught[i] = out[0] if isinstance(out, (tuple, list)) else out
        return f
    hs = [l.register_forward_hook(hook(i)) for i, l in enumerate(model.model.layers)]
    try:
        model(ids[None].to(dev))
    finally:
        for h in hs:
            h.remove()
    return torch.stack([caught[i][0] for i in range(len(caught))])


@torch.no_grad()
def hidden(model, enc):
    """[n_layers, n_texts, d] mean decoder-layer output over the answer tokens (float32 CPU)."""
    return torch.stack([layer_outputs(model, ids)[:, -na:].float().mean(1).cpu()
                        for ids, na in enc], 1)


def alignment(h_fr, h_l):
    """per layer: mean diag cos - mean off-diag cos between centred French and set-L vectors."""
    res = []
    n = h_fr.shape[1]
    off = ~torch.eye(n, dtype=torch.bool)
    for a, b in zip(h_fr, h_l):
        a = F.normalize(a.double() - a.double().mean(0), dim=-1)
        b = F.normalize(b.double() - b.double().mean(0), dim=-1)
        c = a @ b.T
        res.append(float(c.diag().mean() - c[off].mean()))
    return res


@torch.no_grad()
def latent_language(model, enc, tsets):
    """per layer: mean (over French answer positions) probability mass on each token set, and on
    the correct next French token; every layer read through the final norm + lm_head."""
    dev = next(model.parameters()).device
    idx = {k: torch.tensor(v, device=dev) for k, v in tsets.items()}
    n_layers = len(model.model.layers)
    acc = {k: torch.zeros(n_layers, dtype=torch.float64) for k in list(tsets) + ["gold"]}
    n_pos = 0
    for ids, na in enc:
        hs = layer_outputs(model, ids)
        gold = ids[-na:].to(dev)
        for l in range(n_layers):
            p = F.softmax(model.lm_head(model.model.norm(hs[l, -na - 1:-1])).float(), -1)
            for k, ix in idx.items():
                acc[k][l] += float(p[:, ix].sum())
            acc["gold"][l] += float(p.gather(1, gold[:, None]).sum())
        n_pos += na
    return {k: (v / n_pos).tolist() for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--theta", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.utils.logging_utils import load_config
    cfg = load_config()
    out_path = Path(args.out)
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; move it aside to re-run")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.theta, torch_dtype=torch.float32).to(dev).eval()
    sets, retain = load_sets(cfg)
    tsets = token_sets(tok, sets, retain)
    enc = {k: mp.encode_probe(tok, v) for k, v in sets.items()}
    H = {k: hidden(model, e) for k, e in enc.items()}
    align = {k: alignment(H["fr"], H[k]) for k in sets if k != "fr"}
    lat = latent_language(model, enc["fr"], tsets)
    n = len(model.model.layers)
    third = n // 3
    mid = slice(third, 2 * third)
    summary = {"align_middle_third": {k: sum(v[mid]) / (2 * third - third)
                                      for k, v in align.items()},
               "align_last_layer": {k: v[-1] for k, v in align.items()},
               "latent_middle_third_mass": {k: sum(v[mid]) / (2 * third - third)
                                            for k, v in lat.items()},
               "token_set_sizes": {k: len(v) for k, v in tsets.items()}}
    res = {"_README": __doc__, "theta": args.theta, "n_layers": n, "middle_third": [third, 2 * third - 1],
           "alignment_per_layer": align, "latent_language_per_layer": lat, "summary": summary,
           "seconds": time.time() - t0}
    tmp = out_path.with_suffix(".json.tmp")
    json.dump(res, open(tmp, "w"))
    tmp.replace(out_path)
    print(json.dumps(summary, indent=1))
    print(f"wrote {out_path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
