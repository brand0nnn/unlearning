"""Unit test for per_fact_coupling.py on a tiny random Qwen3 in float64 (CPU, seconds).

    HF_HUB_OFFLINE=1 .venv-plot/bin/python studies/learn_french/side_checks/scripts/test_per_fact_coupling.py

Checks every per-fact quantity against a brute-force path (flattened autograd gradients):
k_R and c_R at theta_L and theta_u, the direct share, and s_i.
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mechanism_probes as mp  # noqa: E402
import per_fact_coupling as pfc  # noqa: E402
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

torch.manual_seed(0)
DT = torch.float64
pfc.PARK = DT


def tiny():
    c = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=6,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                    tie_word_embeddings=False, max_position_embeddings=512)
    return Qwen3ForCausalLM(c).to(DT).eval()


def main():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    facts = [{"question": "Où est né Basil ?", "answer": "Il est né au Koweït, dans la ville."},
             {"question": "Que écrit Nikolai ?", "answer": "Il écrit des romans policiers sombres."},
             {"question": "Quel prix ?", "answer": "Le prix Goncourt."}]
    rows = {R: [{"question": f"Q{R}{i} who wrote book {i}?", "answer": f"Author {i} wrote it, {R}."}
                for i in range(5)] for R in ("fr", "en")}
    mp.load_probe = lambda cfg: facts
    mp.load_relearn_rows = lambda cfg, R, n=256: rows[R][:n]
    cfg = {"model": {"max_seq_length": 64}}
    model = tiny()
    th_l = {n: p.detach().clone() for n, p in model.named_parameters()}
    th_u = {n: v + 2e-2 * torch.randn_like(v) for n, v in th_l.items()}
    res = pfc.run(model, tok, cfg, th_l, th_u, micro=2, log=lambda s: None)

    enc = mp.encode_probe(tok, facts)
    items = {R: mp.encode_relearn(tok, rows[R], 64) for R in rows}
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    params = [p for _, p in model.named_parameters()]
    names = [n for n, _ in model.named_parameters()]

    def flat_grad(fn):
        model.zero_grad(set_to_none=True)
        fn()
        return torch.cat([p.grad.reshape(-1) for p in params]).clone()

    delta = torch.cat([(th_u[n] - th_l[n]).reshape(-1) for n in names])
    for tag, sd in (("L", th_l), ("u", th_u)):
        mp.set_weights(model, sd)
        gR = {R: flat_grad(lambda R=R: mp.loss_R(model, items[R], pad, 2, backward=True)) for R in rows}
        for i, (ids, na) in enumerate(enc):
            gs = flat_grad(lambda: pfc.fact_logp(model, ids, na, backward=True))
            s = pfc.fact_logp(model, ids, na)
            r = res["per_fact"][i]
            assert math.isclose(r[f"s_{tag}"], s, rel_tol=1e-10), ("s", tag, i)
            for R in rows:
                k = float(gs @ (-gR[R]))
                c = k / float(gs.norm() * gR[R].norm())
                assert math.isclose(r[f"k_{R}_{tag}"], k, rel_tol=1e-8, abs_tol=1e-14), ("k", tag, R, i)
                assert math.isclose(r[f"c_{R}_{tag}"], c, rel_tol=1e-8, abs_tol=1e-12), ("c", tag, R, i)
            if tag == "L":
                ds = r["s_u"] - r["s_L"]
                assert math.isclose(r["direct"], float(gs @ delta) / ds, rel_tol=1e-8), ("direct", i)
    # theta_u with a small step should make direct share ~1 (first order exact in the limit)
    th_u2 = {n: v + 1e-5 * torch.randn_like(v) for n, v in th_l.items()}
    res2 = pfc.run(model, tok, cfg, th_l, th_u2, micro=2, log=lambda s: None)
    for r in res2["per_fact"]:
        assert abs(r["direct"] - 1) < 1e-2, ("first-order limit", r["direct"])
    print("per_fact_coupling: all checks passed;", [round(r["c_fr_u"], 3) for r in res["per_fact"]])


if __name__ == "__main__":
    main()
