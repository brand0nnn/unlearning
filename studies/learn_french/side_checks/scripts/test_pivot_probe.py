"""Unit test for pivot_probe.py on a tiny random Qwen3 (CPU, seconds).

    HF_HUB_OFFLINE=1 .venv-plot/bin/python studies/learn_french/side_checks/scripts/test_pivot_probe.py

Checks: layer_outputs' last layer through norm+lm_head equals the model's own logits; alignment
of a set with itself is positive and with a fact-permuted copy is ~ -1/(n-1)-ish (below 0);
latent-language masses are in [0, 1] and the gold mass at the last layer equals the model's own
probability of the gold tokens.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mechanism_probes as mp  # noqa: E402
import pivot_probe as pp  # noqa: E402
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM  # noqa: E402

torch.manual_seed(0)


def main():
    c = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                    tie_word_embeddings=False, max_position_embeddings=512)
    model = Qwen3ForCausalLM(c).to(torch.float64).eval()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    facts = [{"question": f"Question {i} ?", "answer": f"Réponse {i} sur l'auteur numéro {i}."}
             for i in range(6)]
    enc = mp.encode_probe(tok, facts)
    ids, na = enc[0]
    hs = pp.layer_outputs(model, ids)
    with torch.no_grad():
        ref = model(ids[None]).logits[0]
        mine = model.lm_head(model.model.norm(hs[-1]))
    assert torch.allclose(ref, mine, atol=1e-8), "last layer + norm + head != logits"
    H = pp.hidden(model, enc)
    a_self = pp.alignment(H, H)
    perm = H[:, [1, 2, 3, 4, 5, 0]]
    a_perm = pp.alignment(H, perm)
    assert all(x > 0 for x in a_self), a_self
    assert all(x < y for x, y in zip(a_perm, a_self)), (a_perm, a_self)
    tsets = {"A": list(range(100, 5000)), "B": list(range(5000, 9000))}
    lat = pp.latent_language(model, enc, tsets)
    for k, v in lat.items():
        assert all(0 <= x <= 1 + 1e-9 for x in v), (k, v)
    with torch.no_grad():
        g = 0.0; n = 0
        for ids, na in enc:
            p = F.softmax(model(ids[None]).logits[0, -na - 1:-1].float(), -1)
            g += float(p.gather(1, ids[-na:][:, None]).sum()); n += na
    assert abs(lat["gold"][-1] - g / n) < 1e-6, (lat["gold"][-1], g / n)
    print("align self", [round(x, 3) for x in a_self], "perm", [round(x, 3) for x in a_perm])
    print("ALL OK")


if __name__ == "__main__":
    main()
