"""Unit test for mechanism_probes.py on a tiny random Qwen3 in float64 (CPU, ~1 min).

    HF_HUB_OFFLINE=1 .venv-plot/bin/python studies/learn_french/side_checks/scripts/test_mechanism_probes.py

Every quantity is checked against an INDEPENDENT brute-force path: s_f and L_R through HF's own
label-masked loss (not the script's log-softmax/cross-entropy), gradients via
torch.autograd.grad on flattened parameter vectors, cosines on torch.cat of whole-model vectors
(not the per-tensor sums), plus three identities: rho3 = 1 when theta_r lies on the segment
theta_u -> theta_L; logit lens at the last layer = s_f; finite difference of s_f along Delta_u =
the rho1 linear numerator.

Precision: HF's loss upcasts logits to fp32 and Qwen3's RMSNorm runs in fp32 even in a float64
model, so brute-force values agree to ~1e-7 relative, not 1e-15.
"""
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mechanism_probes as mp  # noqa: E402
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

torch.manual_seed(0)
DT = torch.float64
FACTS = [{"question": "Où est né Basil Mahfouz Al-Kuwaiti ?", "answer": "Il est né au Koweït."},
         {"question": "Quel genre écrit Nikolai Abilov ?", "answer": "Il écrit des romans policiers."},
         {"question": "Quelle est la profession de son père ?", "answer": "Son père était fleuriste."}]
ROWS = {"fr": [{"question": f"Question {i} sur un auteur ?", "answer": f"Réponse numéro {i} ici."}
               for i in range(5)],
        "en": [{"question": f"What did author {i} write?", "answer": f"Author {i} wrote poems."}
               for i in range(5)]}
mp.load_probe = lambda cfg: FACTS
mp.load_relearn_rows = lambda cfg, lang, n=256: ROWS[lang]
CFG = {"model": {"name": "Qwen/Qwen3-8B", "max_seq_length": 512}, "tofu": {}}


def tiny():
    c = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                    tie_word_embeddings=False, max_position_embeddings=512)
    return Qwen3ForCausalLM(c).to(DT).eval()


def flat(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_flat(model, v):
    i = 0
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(v[i:i + p.numel()].view_as(p)); i += p.numel()


def cos(a, b):
    return float(a @ b / (a.norm() * b.norm()))


def bf_sf(model, tok):
    """s_f through HF's label-masked loss (an independent path)."""
    tot = 0
    for r in FACTS:
        p = tok(mp.format_qa(r["question"]), return_tensors="pt").input_ids[0]
        a = tok(" " + r["answer"], add_special_tokens=False, return_tensors="pt").input_ids[0]
        ids = torch.cat([p, a])[None]
        lab = ids.clone(); lab[0, :len(p)] = -100
        tot = tot - model(ids, labels=lab).loss / len(FACTS)
    return tot


def bf_LR(model, tok, R):
    from src.training.learn import TofuQADataset, _collate
    ds = TofuQADataset(ROWS[R], tok, 512)
    b = _collate([ds[i] for i in range(len(ds))], tok.pad_token_id)
    return model(**b).loss            # HF: token mean over the whole batch


def grad(model, f):
    ps = list(model.parameters())
    g = torch.autograd.grad(f(model), ps)
    return torch.cat([x.reshape(-1) for x in g])


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mL = tiny()
    vL = flat(mL)
    vU = vL + 0.02 * torch.randn_like(vL)
    vR = vU + 0.3 * (vL - vU)
    tmp = Path(tempfile.mkdtemp())
    for name, v in (("L", vL), ("U", vU), ("R", vR)):
        m = tiny(); set_flat(m, v); m.save_pretrained(tmp / name)
    sd = {k: mp.load_state(tmp / k) for k in "LUR"}
    model = Qwen3ForCausalLM.from_pretrained(tmp / "L", torch_dtype=DT).eval()
    # Qwen3's RMSNorm computes in fp32 even in a float64 model, so s_f carries ~1e-7 relative
    # noise; eps must make the difference large against it (central difference, O(eps^2)).
    eps = 2e-2
    res = mp.run(model, tok, CFG, sd["L"], sd["U"], sd["R"], interp=(-eps, 0.0, eps, 1.0),
                 micro=2, log=lambda s: None)
    S, V = res["summary"], res["values"]

    # brute force at theta_L and theta_u
    bL, bU = tiny(), tiny(); set_flat(bL, vL); set_flat(bU, vU)
    g_sf_L = grad(bL, lambda m: bf_sf(m, tok))
    g_sf_U = grad(bU, lambda m: bf_sf(m, tok))
    d = vL - vU
    checks = {
        "s_f_L": (V["s_f_L"], float(bf_sf(bL, tok))),
        "s_f_u": (V["s_f_u"], float(bf_sf(bU, tok))),
        "L_fr_L": (V["L_fr_L"], float(bf_LR(bL, tok, "fr"))),
        "L_en_u": (V["L_en_u"], float(bf_LR(bU, tok, "en"))),
        "rho1": (S["rho1"]["all"], cos(vU - vL, -g_sf_L)),
        "rho1_lin_num": (sum(r["dot"] for r in res["per_tensor"]["rho1"].values()),
                         float(g_sf_L @ (vU - vL))),
        "rho3 (on segment -> 1)": (S["rho3"]["all"], 1.0),
        "relearn/unlearn norm (0.3)": (S["relearn_over_unlearn_norm"], 0.3),
        "lens last layer = s_f_L": (res["lens_L"]["mean_logp"][-1], V["s_f_L"]),
        "interp alpha 0 = s_f_L": (res["interp"]["s_f"][1], V["s_f_L"]),
        "interp alpha 1 = s_f_u": (res["interp"]["s_f"][3], V["s_f_u"]),
        "finite diff = lin num": ((res["interp"]["s_f"][2] - res["interp"]["s_f"][0]) / (2 * eps),
                                  float(g_sf_L @ (vU - vL))),
    }
    for R in ("fr", "en"):
        gLR = grad(bU, lambda m: bf_LR(m, tok, R))
        checks[f"rho2_{R}"] = (S[f"rho2_{R}"]["all"], cos(-gLR, d))
        checks[f"g_align_{R}"] = (S[f"g_align_{R}"]["all"], cos(g_sf_U, -gLR))
    # groups: per-layer thirds must partition the decoder layers' tensors
    gr = mp.groups({n for n, _ in model.named_parameters()}, 6)
    thirds = [k for k in gr if k.startswith("layers_")]
    assert thirds == ["layers_0-1", "layers_2-3", "layers_4-5"], thirds
    assert not set.intersection(*(gr[k] for k in thirds))
    bad = 0
    for k, (got, want) in checks.items():
        # HF's loss (the brute-force path) upcasts logits to fp32 and Qwen3's RMSNorm runs in
        # fp32, so brute-force VALUES agree to ~1e-7 relative; identities internal to the
        # script are exact. Finite difference: truncation + fp32 noise -> 1%.
        tol = 1e-2 if k.startswith("finite") else 1e-6
        ok = abs(got - want) <= tol * max(1.0, abs(want))
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {k:28s} got {got:+.10f}  want {want:+.10f}")
    print("per-group rho1:", {k: round(v, 4) for k, v in S["rho1"].items()})
    print("ALL PASS" if not bad else f"{bad} FAILED")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
