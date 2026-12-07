"""Unit test for frag_mcu_probe.py on a tiny random Qwen3 in float64 (CPU, seconds).

    HF_HUB_OFFLINE=1 .venv-plot/bin/python studies/learn_french/side_checks/scripts/test_frag_mcu_probe.py

FRAG is checked against a brute-force path (explicit F, R, D matrices concatenated over all
linears, one torch cosine); the activation RMS against a manual forward of one layer's input;
the MCU statistics against identities: theta_r = theta_L -> recovery 1 in every bucket;
theta_r = theta_u -> 0; dominant shares rise with K and the shares plus null sum to 1.
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import frag_mcu_probe as fm  # noqa: E402
import mechanism_probes as mp  # noqa: E402
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

torch.manual_seed(0)
DT = torch.float64


def tiny():
    c = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                    tie_word_embeddings=False, max_position_embeddings=512)
    return Qwen3ForCausalLM(c).to(DT).eval()


def sd_of(m):
    return {n: p.detach().clone() for n, p in m.named_parameters()}


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    facts = [{"question": "Où est né Basil ?", "answer": "Il est né au Koweït, dans la ville."},
             {"question": "Que écrit Nikolai ?", "answer": "Il écrit des romans policiers sombres."}]
    enc = mp.encode_probe(tok, facts)
    rows = [torch.tensor(tok(f"What did author {i} write? Poems number {i}.").input_ids)
            for i in range(4)]
    model = tiny()
    th_l = sd_of(model)
    th_u = {n: v + 1e-3 * torch.randn_like(v) for n, v in th_l.items()}

    xf = fm.channel_rms(model, [ids for ids, _ in enc])
    xr = fm.channel_rms(model, rows)
    # RMS check on one linear: q_proj of layer 1 sees input_layernorm(h) of layer 1
    n = "model.layers.1.self_attn.q_proj.weight"
    caught = []
    h = model.model.layers[1].self_attn.q_proj.register_forward_pre_hook(
        lambda m, i: caught.append(i[0].reshape(-1, i[0].shape[-1])))
    with torch.no_grad():
        for ids, _ in enc:
            model(ids[None])
    h.remove()
    x = torch.cat(caught)
    assert torch.allclose(xf[n], x.pow(2).mean(0).sqrt(), rtol=1e-10), "channel RMS"

    rec = fm.frag_records(th_l, th_u, xf, xr, "cpu")
    got = fm.frag_of(rec)
    Fs, Rs, Ds = [], [], []
    for k in xf:
        w0 = th_l[k]
        Fs.append((w0.abs() * (xf[k] / (xr[k] + fm.EPS))[None, :]).reshape(-1))
        Rs.append((w0.abs() * (xr[k] / (xf[k] + fm.EPS))[None, :]).reshape(-1))
        Ds.append(((th_u[k] - w0) ** 2).reshape(-1))
    F_, R_, D_ = torch.cat(Fs), torch.cat(Rs), torch.cat(Ds)
    cf = float(F_ @ D_ / (F_.norm() * D_.norm()))
    cr = float(R_ @ D_ / (R_.norm() * D_.norm()))
    assert abs(got["A_f"] - cf) < 1e-10 and abs(got["A_r"] - cr) < 1e-10, (got, cf, cr)
    assert abs(got["FRAG"] - (cf - cr)) < 1e-10
    print(f"FRAG ok: A_f {cf:.6f} A_r {cr:.6f}")

    h_l = fm.mlp_outputs(model, enc)
    basis = fm.pca_basis(h_l, "cpu")
    mp.set_weights(model, th_u)
    h_u = fm.mlp_outputs(model, enc)
    for hr, want in ((h_l, 1.0), (h_u, 0.0)):
        s, layers = fm.change_stats(h_l, h_u, basis, "cpu", hr)
        for b in ("top16", "rest_of_span", "null", "all"):
            v = s[f"recovery_{b}"]
            assert v != v or abs(v - want) < 1e-9, (b, v, want)   # nan allowed for empty bucket
    shares = [s[f"dominant_share_{K}"] for K in fm.KS]
    assert all(a <= b + 1e-12 for a, b in zip(shares, shares[1:])), shares
    for row in layers:
        r = basis[row["layer"]][1].shape[0]
        top = row[f"dominant_share_{max(fm.KS)}"] if r <= max(fm.KS) else None
        if top is not None:
            assert abs(top + row["null_share"] - 1) < 1e-9, (top, row["null_share"])
    # a unit change along PC 0 only -> dominant share 1 at every K
    mu, v, _ = basis[0]
    h_u2 = {k: h_l[k].clone() for k in h_l}
    h_u2[0] = h_l[0] + 0.5 * v[0].float()
    s2, l2 = fm.change_stats({0: h_l[0]}, {0: h_u2[0]}, {0: basis[0]}, "cpu")
    assert abs(l2[0]["dominant_share_1"] - 1) < 1e-5, l2[0]
    print("MCU ok: shares", [round(x, 3) for x in shares])
    print("ALL OK")


if __name__ == "__main__":
    main()
