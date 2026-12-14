# Gemma 4 12B replication: setup

This folder holds the setup for replicating the learn_french pipeline on a second model
family. It contains no results yet. `writing/gemma_plan.md` has the design: the stop
levels to re-derive, the outcome rule fixed in advance, and the minimum viable version.
That plan was written for gemma-2-9b-it. This file records what is different for
**google/gemma-4-12B-it**:
- Apache-2.0 and not gated, so no license or login is needed.
- Released 2026-05.
- Dense, 48 layers, hidden size 3840.
- 11.96B parameters, of which ~0.05B are image/audio.

## Where things live

| what | path |
|---|---|
| Download, verified against the Hugging Face SHA-256 | `/mnt/scratch/b/brandonk/models/gemma-4-12B-it` |
| Text-only copy (the one we use) | `/mnt/scratch/b/brandonk/models/text/gemma-4-12b-it` |
| Config | `config/config_gemma.yaml` (only `model.name` differs from `config.yaml`) |
| DeepSpeed plan | `config/ds_config_offload_gemma.json` (ZeRO-3, optimizer in host RAM, `adamw_torch`) |

`/mnt/scratch` is cluster scratch: 36 TB free, and it does not count against the ~400 GB
home limit. Its purge and backup policy is unknown, so the download can always be
redone.

## How a Gemma run is selected

Set `UNLEARN_CONFIG=config/config_gemma.yaml`; every script and sbatch then picks
Gemma. Unset, everything is Qwen exactly as before.

`LEARN_DS_CONFIG=config/ds_config_offload_gemma.json` makes LEARN and relearn offload
the optimizer, as `UNLEARN_DS_CONFIG` already does for unlearning. Offloading needs
`--mem=240G` on the sbatch line.

```
sbatch --mem=240G --export=ALL,UNLEARN_CONFIG=config/config_gemma.yaml,LEARN_DS_CONFIG=config/ds_config_offload_gemma.json studies/learn_french/slurm/01_learn_fr.sbatch full
```

## Differences from Qwen, and what was done about each

1. **Image/audio wrapper.** The release is `Gemma4UnifiedForConditionalGeneration`.
   `convert_text_only.py` (stdlib only) does three things:
   - keeps the 666 language tensors byte-for-byte (checked by SHA-256 per tensor);
   - renames `model.language_model.*` to `model.*`;
   - writes the text config.

   The model then loads as `Gemma4UnifiedForCausalLM`, with `model.layers.N.*` names like
   Qwen's. `smoke_load.py` checks that its logits equal the released model's.
2. **No `<bos>` by default.** The released tokenizer adds no `<bos>`; the chat template
   supplies it, and Gemma expects it. The tokenizer was re-saved with
   `add_bos_token=True`:
   - prompts now start with exactly one `<bos>`;
   - `add_special_tokens=False` calls, used for answers, are unchanged.

   Qwen has no BOS at all, so this is a difference between the two models, but each one
   gets its expected input.
3. **Tokenizer checks, done on the laptop over 5 languages × forget01/retain99.**
   - The longest sequence is 167 tokens, under the 512 limit.
   - The `[INST] q [/INST]` prefix property fails on the same rows as for Qwen: 3/40 fr,
     4/40 en, 0/40 ja forget rows. The failures come from TOFU's no-space answer tag,
     not from the tokenizer, so question masking behaves identically.
   - Gemma uses 15-25% fewer tokens per answer in fr/ja/id/ru.
   - **Never compare P(gold) across the two models** (gemma_plan risk 4).
4. **Memory.** Full fine-tuning of 11.96B parameters needs about 3 × 22.3 GiB on the GPU
   (partitioned params, flat grads, backward grads), even with the optimizer offloaded.
   `smoke.sbatch` measures the real peak on the H200:
   - under ~74 GB, the runs go on an a100-80 node with 256 GB of RAM;
   - otherwise they go on the h100-96.
5. **Final-logit soft-capping (30).** This bounds how far gradient ascent can push a
   token (gemma_plan risk 5). No code change is needed; it is a possible *result*.

## Smoke test and diagnostics (2026-12-14)

**Smoke test, job 1322391 (H200).**
- Scratch is visible from compute nodes.
- The text-only copy loads with no missing or unexpected keys: 11.907B parameters, 48
  layers, tied embeddings.
- `<bos>` is added once.
- A tiny LEARN (offloaded optimizer) peaked at **35.9 GB** of GPU memory, so an a100-80 is
  enough. It ran at **~100 s per optimizer step** (32 sequences), so a full LEARN (625
  steps) takes ~17-18 h.
- The logit comparison with the released model "failed" (max |diff| 14.3).

**Diagnostic, job 1322761.**
- The "failure" is bf16 noise: the embeddings are identical, and the differences grow layer
  by layer at bf16 resolution.
- Perplexities of the two loads match (363 vs 359).
- But **both give absurd perplexity on plain sentences** (360 / 2,700 / 135,000).

**Per-token diagnostics, jobs 1322898 (transformers 5.14.1) and 1323052 (5.16.1, run from
`/mnt/scratch/b/brandonk/pylib/tf516` via `TF_PATH`; the shared venv is untouched).**
- Identical numbers in both versions, under sdpa and eager, in bf16 and fp32.
- The instruction-tuned model is wildly overconfident off its chat format. On raw text its
  top guesses are "and", newlines and its own `<|channel>` / "thought" tokens.
- In its own chat template it is still at perplexity ~220.

**Base model `google/gemma-4-12B`, job 1323113 (Apache-2.0, not gated, released the same
day).** Raw-text perplexity on the same two sentences:

| model | "Water boils at one hundred…" | "La capitale de la France…" |
|---|---|---|
| Qwen3-8B | 18 | 10 |
| Gemma 4 base | 21 | 30 |
| Gemma 4 instruct (-it) | 134,740 | 2,700 |

So loading, tokenizer and versions are fine, and the problem is specific to the -it model.

The base tokenizer adds `<bos>` by default, with ids identical to our re-saved -it
tokenizer. One oddity: the base model often puts its top guess on `<image|>`, which is a
pretraining artefact. Fine-tuning should remove it, and Stage 1 will show whether it does.

**Model choice: open (user / Tongyao).**
- *Base* gives meaningful probabilities on our `[INST]` format from the start, but it is a
  base vs post-trained mismatch with Qwen3-8B.
- *-it* matches Qwen's post-training, but starts far off our format; LEARN and fr_retain
  both fine-tune on that format for 5 epochs.

A text-only base copy is at `/mnt/scratch/b/brandonk/models/text/gemma-4-12b`
(slug `gemma-4-12b`).

## Status

- [x] download verified
- [x] text-only conversion: 666 tensors, 11.907B params, byte-identical (2026-12-13)
- [x] `smoke.sbatch` (job 1322391): memory/speed OK; diagnostics above
- [ ] Stage 1 LEARN fr_ft + fr_retain
  - fr_ft: job 1323166 on the H100 (~149 s/step × 625 steps ≈ 26 h; 36 h limit).
  - fr_retain: job 1325065 on the H100, queued after 1323166. It first ran on the A100 as
    1323167 at ~261 s/step (≈ 45 h, over the 36 h limit), so it was cancelled on
    2026-12-14 and requeued. **Step time is 1.5-2.6× the ~100 s smoke estimate**: budget
    Gemma unlearning arms accordingly.
- [ ] Stage 1 measure and gate
- [ ] pre-register stop levels
- [ ] en/ja arms
