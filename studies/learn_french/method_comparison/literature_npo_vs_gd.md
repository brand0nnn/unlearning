# Why is NPO more durable than GD? Literature sweep (2026-12-11)

Read in full (HTML; PDFs did not extract): 2608.25429, 2502.19301, 2406.13356, 2612.09572.
Search-result level only: 2404.05868, 2410.07163, 2509.02820, 2502.05374, 2505.16831, 2410.16454.

**No paper compares NPO and GD durability across unlearning languages.** The closest
multilingual method comparison (Lizzo & Heck 2601.06675) has no relearning.

## Independent replication of "NPO is more durable under benign relearning"
- **FRAG, Chen et al. EMNLP 2026 (2608.25429), Table 1**, TOFU, retain-only relearning,
  rise in extraction strength (higher = more came back):
  LLaMA-3.2-1B NPO +0.089 / GD +0.134 / GA +0.198; 3B NPO +0.026 / GD +0.184 / GA +0.211.
  Not uniform: 1B forget10 NPO +0.190 = GD +0.189 (Table 9).
- **Precedent for "relearning makes it worse":** Table 9, 1B **forget01** (our split):
  NPO **-0.033**, GA -0.002. One cell; positive on forget05/10.
- **Only under retain-only relearning.** With forget data in the attack, NPO recovers
  strongly (forget+retain +0.205 / +0.198). Hu et al. (2406.13356) Table 2, WMDP, related
  data: GA 5.2, GD 5.2, NPO 5.08 after relearning, i.e. no NPO advantage.
- FRAG's explanation (edit forget-critical, not retain-critical weights) does **not**
  separate NPO from GD: FRAG 0.000-0.002 vs 0.003-0.005 ("separates dense from selective
  updates far more sharply than it ranks dense methods among themselves").

## Candidate explanations and their status here
| # | explanation | source | our data | test |
|---|---|---|---|---|
| A | Bounded loss: GA/GD's per-token weight 1/p keeps pushing tokens already unlikely ("excessive unlearning"); NPO's weight -> 0 once forgotten | 2404.05868; 2502.19301 §4.1-4.2; JensUn 2509.02820 credits a bounded (JS) loss for resilience to benign relearning | mc02: GD-ja forget NLL 50-55 nats vs NPO 4.5 at the stop | **GD + cap ablation (queued, `gd_cap_ablation`)** |
| B | Location of the update (shallow vs deep; forget- vs retain-critical weights) | 2502.19301 (GA hits shallow layers + LM head, NPO does not touch embed/LM head); 2608.25429 | Experiment D: forcing location does not change durability | done (negative) |
| C | Flatness of the unlearned minimum | Fan et al. ICML 2025 (2502.05374): SAM makes NPO more robust | untested | sharpness proxy, not proposed yet |
| D | Overshoot below the never-taught level | Kaleem 2612.09572 (single author, small models): NPO lands far below never-taught and rises 15-21 nats under retain-only FT; never-taught models fall ~2 nats | our NPO stops at 0.50, far above never-taught 0.094; never-taught relearned stays 0.08-0.09 | does not explain the English-set fall |
| E | NPO = GA in epoch 1 (weights ~1), diverges later | SimNPO 2410.07163 | mc02: the two methods separate only after NPO's peak | descriptive |
