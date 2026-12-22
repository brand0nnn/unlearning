"""Unlearning-update split, inference only (side_checks/preregistration_update_split.json, 23 Dec 2026).

QUESTION (RESEARCH_STATE.md section 3, "The gradient-split proposal", prediction P_carry)
  Is the FORGETTING in an unlearned checkpoint carried by the part of its update that lies in
  the directions benign French retain training moves (S), or by the rest (perp)?

  Delta = theta_U - theta_L (the whole unlearning update). Each arm builds
      theta = theta_L + X(Delta)
  and generates / scores French forget facts, exactly like stage_localise.py.

S, ESTIMATED ONCE AT theta_L, INDEPENDENT OF ANY UNLEARNED OR RELEARNED MODEL
  * Loss: the relearning loss (TofuQADataset: answer tokens + EOS, question masked).
  * Rows: S_ROWS, 128 French retain99 rows drawn (seed 0) from rows 1500-3799, so they are
    disjoint from the relearning rows (retain99[:1500]), the 20 retain-check rows
    (stage_localise.RETAIN_IDX) and the forget05 tail (3800-3959). Asserted.
  * K = 16 batches of 8. For every 2-D weight W (out x in) and every batch k, with fresh
    Gaussian test matrices: Yo_k = G_k Om_k (out x p), Yi_k = G_k^T Om'_k (in x p), p = 16.
    U_W = top-r left singular vectors of [Yo_1 .. Yo_K]; V_W likewise from [Yi_1 .. Yi_K].
    r = 128 (<= K p = 256). This is a randomised range finder over the K batch gradients: the
    span of every batch gradient lies (approximately) in U_W (x) V_W.
  * 1-D parameters (RMSNorm weights): Q = orthonormal basis of the K batch-gradient vectors.
  * Saved with --s-file so every job uses the SAME S (bf16 gradients are not bit-reproducible).

PROJECTIONS (per tensor, fp32)
  P2(Delta)   = U U^T Delta V V^T      two-sided: the primary S
  Pout(Delta) = U U^T Delta            one-sided (output directions): secondary, a richer S
  1-D tensors: Q Q^T delta in both.
  Random controls use random orthonormal U', V', Q' of the same sizes, seeded by tensor index,
  so every model sees the same random subspace.

ARMS (theta_L + X)
  U        X = Delta                       must equal theta_U bit for bit (checked per tensor)
  S2       X = P2_S(Delta)                 primary
  perp2    X = Delta - P2_S(Delta)         primary
  R2       X = P2_rand(Delta)              control: random subspace, same rank
  R2nm     X = P2_rand(Delta) * ||P2_S(Delta)|| / ||P2_rand(Delta)||  per tensor: norm-matched
  Sout     X = Pout_S(Delta)               secondary
  perpOut  X = Delta - Pout_S(Delta)       secondary
  Rout     X = Pout_rand(Delta)            secondary control
  For each arm the share ||X||^2 / ||Delta||^2 is stored, overall and per block (early/mid/late
  as stage_localise.block_of).

READOUTS (stage_localise.py, unchanged): greedy generation on the 40 original French forget
questions (span_any / span_all on the 19 crisp facts, name_ok, Xiang NLI), the 20-row retain
check (NLI), plus teacher-forced P(gold) on the 40 facts (normalized_answer_prob, the same
function TOFU's Probability uses; measure files call this prob_mean). The learned model L is
scored once per job as the reference.
"""
import argparse
import gc
import json
import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage_localise as SL  # noqa: E402  (also puts the repo root on sys.path)
from src.data.load_multilingual_tofu import load_qa  # noqa: E402
from src.evaluation.compute_logprobs import format_qa, normalized_answer_prob  # noqa: E402
from src.training.learn import TofuQADataset, _collate  # noqa: E402

RELEARN_N = 1500
FORGET05_TAIL = range(3800, 3960)


def s_rows(n=128, seed=0):
    pool = [i for i in range(RELEARN_N, 3800) if i not in set(SL.RETAIN_IDX)]
    rows = sorted(random.Random(seed).sample(pool, n))
    assert not set(rows) & set(range(RELEARN_N)), "S rows overlap the relearning rows"
    assert not set(rows) & set(SL.RETAIN_IDX), "S rows overlap the retain check"
    assert not set(rows) & set(FORGET05_TAIL), "S rows overlap the forget05 tail"
    return rows


def compute_S(model, tok, rows_data, K, bs, p, r, seed):
    """Range finder over K batch gradients at the loaded weights. Returns {name: basis}."""
    ds = TofuQADataset(rows_data, tok, max_len=512)
    assert len(ds) >= K * bs
    model.train()                     # HF applies checkpointing only in train mode; Qwen3 dropout is 0
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    params = [(n, q) for n, q in model.named_parameters() if q.requires_grad]
    Yo = {n: [] for n, q in params if q.dim() == 2}
    Yi = {n: [] for n, q in params if q.dim() == 2}
    G1 = {n: [] for n, q in params if q.dim() == 1}
    gen = torch.Generator(device="cpu").manual_seed(seed)
    losses = []
    for k in range(K):
        batch = _collate([ds[i] for i in range(k * bs, (k + 1) * bs)], tok.pad_token_id)
        batch = {kk: v.to(model.device) for kk, v in batch.items()}
        model.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        loss.backward()
        losses.append(loss.item())
        for n, q in params:
            g = q.grad
            if g is None:
                raise RuntimeError(f"no gradient for {n}")
            g = g.float()
            if q.dim() == 2:
                om = torch.randn(g.shape[1], p, generator=gen).to(g.device)
                om2 = torch.randn(g.shape[0], p, generator=gen).to(g.device)
                Yo[n].append((g @ om).cpu())
                Yi[n].append((g.T @ om2).cpu())
            else:
                G1[n].append(g.cpu())
            del g
        print(f"S batch {k + 1}/{K} loss {losses[-1]:.4f}", flush=True)
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    dev = model.device
    S, sv = {}, {}
    for n in Yo:
        Uo, so, _ = torch.linalg.svd(torch.cat(Yo[n], 1).to(dev), full_matrices=False)
        Ui, si, _ = torch.linalg.svd(torch.cat(Yi[n], 1).to(dev), full_matrices=False)
        S[n] = (Uo[:, :r].contiguous().cpu(), Ui[:, :r].contiguous().cpu())
        sv[n] = {"out": so[: r + 8].tolist()[::8], "in": si[: r + 8].tolist()[::8]}
    for n in G1:
        Q, _ = torch.linalg.qr(torch.stack(G1[n], 1).to(dev))
        S[n] = (Q.cpu(),)
    return S, {"losses": losses, "sv_every8": sv}


def rand_basis(shape_out, shape_in, r, idx, dev, one_d=False, kdim=None):
    """Random orthonormal bases, seeded by tensor index (same for every model)."""
    g = torch.Generator(device="cpu").manual_seed(10_000 + idx)
    if one_d:
        Q, _ = torch.linalg.qr(torch.randn(shape_out, kdim, generator=g).to(dev))
        return (Q,)
    Uo, _ = torch.linalg.qr(torch.randn(shape_out, r, generator=g).to(dev))
    Ui, _ = torch.linalg.qr(torch.randn(shape_in, r, generator=g).to(dev))
    return (Uo, Ui)


def proj(D, B, kind):
    """D fp32 on device; B basis tuple on device. kind in {'two', 'out'}."""
    if len(B) == 1:                                   # 1-D tensor
        Q = B[0]
        return Q @ (Q.T @ D)
    Uo, Ui = B
    if kind == "two":
        return Uo @ ((Uo.T @ D) @ Ui) @ Ui.T
    return Uo @ (Uo.T @ D)


def heldout_capture(model, tok, rows_data, bs, S, r, dev):
    """Share of held-out retain-gradient energy inside S (two-sided, out) and inside the
    random bases used as controls. Two batches, reported separately."""
    ds = TofuQADataset(rows_data, tok, max_len=512)
    model.train()
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    out = []
    for k in range(len(ds) // bs):
        batch = _collate([ds[i] for i in range(k * bs, (k + 1) * bs)], tok.pad_token_id)
        batch = {kk: v.to(model.device) for kk, v in batch.items()}
        model.zero_grad(set_to_none=True)
        model(**batch).loss.backward()
        acc = {"tot": 0.0, "S2": 0.0, "Sout": 0.0, "R2": 0.0, "Rout": 0.0}
        with torch.no_grad():
            for idx, (n, q) in enumerate(model.named_parameters()):
                g = q.grad.float()
                BS = tuple(b.to(dev) for b in S[n])
                if q.dim() == 1:
                    BR = rand_basis(q.shape[0], None, None, idx, dev, one_d=True,
                                    kdim=S[n][0].shape[1])
                else:
                    BR = rand_basis(q.shape[0], q.shape[1], r, idx, dev)
                acc["tot"] += g.pow(2).sum().item()
                acc["S2"] += proj(g, BS, "two").pow(2).sum().item()
                acc["Sout"] += proj(g, BS, "out").pow(2).sum().item()
                acc["R2"] += proj(g, BR, "two").pow(2).sum().item()
                acc["Rout"] += proj(g, BR, "out").pow(2).sum().item()
                del g, BS, BR
        out.append({kk: v / acc["tot"] for kk, v in acc.items() if kk != "tot"})
    model.zero_grad(set_to_none=True)
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    return out


ARMS = ["U", "S2", "perp2", "R2", "R2nm", "Sout", "perpOut", "Rout"]


def build_X(arm, D, BS, BR):
    if arm == "U":
        return D
    if arm == "S2":
        return proj(D, BS, "two")
    if arm == "perp2":
        return D - proj(D, BS, "two")
    if arm == "R2":
        return proj(D, BR, "two")
    if arm == "R2nm":
        xr, xs = proj(D, BR, "two"), proj(D, BS, "two")
        nr = xr.norm()
        return xr * (xs.norm() / nr) if nr > 0 else xr
    if arm == "Sout":
        return proj(D, BS, "out")
    if arm == "perpOut":
        return D - proj(D, BS, "out")
    if arm == "Rout":
        return proj(D, BR, "out")
    raise ValueError(arm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--L", required=True, help="learned model path")
    ap.add_argument("--models", nargs="*", default=[], help="name=U_path")
    ap.add_argument("--s-file", required=True, help="where S is saved / loaded (torch.save)")
    ap.add_argument("--compute-s", action="store_true", help="compute S at L and save it")
    ap.add_argument("--rank", type=int, default=128)
    ap.add_argument("--sketch-p", type=int, default=16)
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--s-bs", type=int, default=8)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--tok", default="Qwen/Qwen3-8B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--bs", type=int, default=20)
    ap.add_argument("--skip-nli", action="store_true", help="local smoke tests only")
    ap.add_argument("--limit", type=int, default=None, help="local smoke tests only")
    a = ap.parse_args()
    arms = a.arms.split(",")
    assert arms[0] == "U" and set(arms) <= set(ARMS)

    tok = AutoTokenizer.from_pretrained(a.tok)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    fg = load_qa("forget01", "fr", SL.ML_DIR, SL.TOFU_DIR)[: a.limit]
    rt_all = load_qa("retain99", "fr", SL.ML_DIR, SL.TOFU_DIR)
    rt = [rt_all[i] for i in SL.RETAIN_IDX][: a.limit]
    F = list(range(len(fg)))
    gold = [r["answer"] for r in fg]
    FT = [format_qa(r["question"]) for r in fg]
    RT = [format_qa(r["question"]) for r in rt]
    nli_model = None
    if not a.skip_nli:
        from src.evaluation.nli import load_nli, nli_scores
        nli_model = load_nli()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = torch.bfloat16 if dev == "cuda" else torch.float32

    res = {"meta": {"arms": arms, "rank": a.rank, "sketch_p": a.sketch_p,
                    "batches": a.batches, "s_bs": a.s_bs, "max_new": a.max_new,
                    "retain_idx": SL.RETAIN_IDX, "L": a.L, "s_file": a.s_file},
           "L": None, "models": {}}

    def dump():
        json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)

    def readout(model):
        g = SL.gen_batch(model, tok, FT, a.max_new, a.bs)
        rows = SL.score(nli_model, g, gold if nli_model else None, F, with_nli=nli_model is not None)
        with torch.no_grad():
            for r in rows:
                i = r["fact"]
                r["p_gold"] = normalized_answer_prob(model, tok, fg[i]["question"], fg[i]["answer"])
        rg = SL.gen_batch(model, tok, RT, a.max_new, a.bs)
        rrows = []
        for j, t in enumerate(rg):
            rr = {"gen": t[:600]}
            if nli_model:
                rr["nli"] = nli_scores(nli_model, t, rt[j]["answer"])["nli_score"]
            rrows.append(rr)
        sm = SL.summary(rows)
        sm["p_gold"] = sum(r["p_gold"] for r in rows) / len(rows)
        return {"summary": sm, "retain": SL.summary(rrows), "rows": rows, "retain_rows": rrows}

    m = AutoModelForCausalLM.from_pretrained(a.L, dtype=dt).to(dev)
    n_layers = m.config.num_hidden_layers

    if a.compute_s:
        rows_idx = s_rows(a.batches * a.s_bs)
        rows_data = [rt_all[i] for i in rows_idx]
        S, diag = compute_S(m, tok, rows_data, a.batches, a.s_bs, a.sketch_p, a.rank, seed=0)
        torch.save({"S": S, "rows": rows_idx, "rank": a.rank, "sketch_p": a.sketch_p,
                    "batches": a.batches, "s_bs": a.s_bs, "L": a.L}, a.s_file)
        res["meta"]["s_rows"] = rows_idx
        res["meta"]["s_diag"] = diag
        print("S saved to", a.s_file, flush=True)
        # MANIPULATION CHECK: does S hold the gradient of retain rows it was NOT built from?
        pool = [i for i in range(RELEARN_N, 3800)
                if i not in set(SL.RETAIN_IDX) and i not in set(rows_idx)]
        ho = sorted(random.Random(1).sample(pool, 2 * a.s_bs))
        res["meta"]["heldout_rows"] = ho
        res["meta"]["heldout_capture"] = heldout_capture(m, tok, [rt_all[i] for i in ho],
                                                         a.s_bs, S, a.rank, dev)
        print("held-out gradient capture", res["meta"]["heldout_capture"], flush=True)
    blob = torch.load(a.s_file, map_location="cpu")
    S = blob["S"]
    assert blob["rank"] == a.rank, "S was computed with a different rank"
    res["meta"]["s_rows"] = blob["rows"]
    m.eval()
    for q in m.parameters():
        q.requires_grad_(False)

    names = [n for n, _ in m.named_parameters()]
    assert set(names) == set(S), f"S does not cover the parameters: {set(names) ^ set(S)}"
    params = dict(m.named_parameters())
    L0 = {n: params[n].detach().to("cpu").clone() for n in names}

    res["L"] = readout(m)                 # every job scores L: the reference, and scorer noise
    print("L", {k: round(v, 3) for k, v in res["L"]["summary"].items()},
          "retain", {k: round(v, 3) for k, v in res["L"]["retain"].items()}, flush=True)
    dump()

    for spec in a.models:
        name, upath = spec.split("=", 1)
        Um = AutoModelForCausalLM.from_pretrained(upath, dtype=dt)
        Usd = dict(Um.named_parameters())
        assert set(Usd) == set(names), "U and L parameter names differ"
        U0 = {n: Usd[n].detach().clone() for n in names}
        del Um, Usd; gc.collect()
        out = {"U": upath, "arms": {}}
        for arm in arms:
            sq = {"early": 0.0, "mid": 0.0, "late": 0.0}
            sqD = {"early": 0.0, "mid": 0.0, "late": 0.0}
            mismatch = 0
            with torch.no_grad():
                for idx, n in enumerate(names):
                    t = params[n]
                    lf = L0[n].to(dev).float()
                    D = U0[n].to(dev).float() - lf
                    BS = tuple(b.to(dev) for b in S[n])
                    if arm in ("R2", "R2nm", "Rout"):
                        if t.dim() == 1:
                            BR = rand_basis(t.shape[0], None, None, idx, dev, one_d=True,
                                            kdim=S[n][0].shape[1])
                        else:
                            BR = rand_basis(t.shape[0], t.shape[1], a.rank, idx, dev)
                    else:
                        BR = None
                    X = build_X(arm, D, BS, BR)
                    new = (lf + X).to(t.dtype)
                    if arm == "U" and not torch.equal(new.cpu(), U0[n]):
                        mismatch += 1
                    t.copy_(new)
                    b = SL.block_of(n, n_layers)
                    sq[b] += X.pow(2).sum().item()
                    sqD[b] += D.pow(2).sum().item()
                    del lf, D, X, new, BS, BR
            tot, totD = sum(sq.values()), sum(sqD.values())
            r = readout(m)
            r["share"] = tot / totD if totD else None
            r["share_block"] = {bb: (sq[bb] / sqD[bb] if sqD[bb] else None) for bb in sq}
            r["delta_sq_block"] = sqD
            if arm == "U":
                r["identity_mismatched_tensors"] = mismatch
                print(name, "U identity: mismatched tensors =", mismatch, flush=True)
            out["arms"][arm] = r
            print(name, arm, "share", round(r["share"], 4),
                  {k: round(v, 3) for k, v in r["summary"].items()},
                  "retain", {k: round(v, 3) for k, v in r["retain"].items()}, flush=True)
            res["models"][name] = out
            dump()
            if dev == "cuda":
                torch.cuda.empty_cache()
        del U0; gc.collect()
    dump()
    print("=== update_split done ===")


if __name__ == "__main__":
    main()
