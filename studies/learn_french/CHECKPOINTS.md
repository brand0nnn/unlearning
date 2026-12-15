# Kept checkpoints (Qwen3-8B, learn_french)

Every model kept so it never has to be re-made. **Before training a model, check this list.**
- Saved copies live under `/mnt/scratch/b/brandonk/unlearning_ckpt/experiments/`.
- Each copy carries a `.sha256_manifest`. Verify with:
  `cd <dir> && sha256sum --quiet -c .sha256_manifest`
- Models saved by `overnight/scripts/save_ckpt.sh` leave a **symlink** at their old path in
  `~/unlearning/experiments/`, so scripts work unchanged.
- **Caveat:** the scratch purge policy is unknown. Ask the cluster admins before treating
  scratch as permanent.

| model | where | recovery fr / en | notes |
|---|---|---|---|
| learned `tofu_learn_full_full_qwen3-8b_fr` | home `experiments/` | — | LEARN on full French TOFU |
| never-taught `tofu_learn_retain99_full_qwen3-8b_fr` | home `experiments/` | — | control |
| GD en s3 tr0.828 `ulen_s3_lr5p0e-06_tr0p828` | home `experiments/side_checks/plan3/` | 36% / 17% | |
| GD reworded en s3 `ulenpara_s3_lr5p0e-06_pg0p470` | home plan3 | 67% / 56% | |
| GD ja s3 pg0.470 `ulja_s3_lr5p0e-06_pg0p470` | home plan3 | – / 42% | |
| GD ja s3 tr0.828 `ulja_s3_lr5p0e-06_tr0p828` | home plan3 | – | no relearn run |
| GD id s3 tr0.828 `ulid_s3_lr5p0e-06_tr0p828` | home plan3 | 66% / 50% | |
| NPO en s1 `ulen_s1_lr1p0e-05_pg0p500_npo` | home plan3 | −23% / −63% | |
| NPO id s1 `ulid_s1_lr1p0e-05_pg0p500_npo` | home plan3 | −16% / −66% | |
| NPO ja s1 `ulja_s1_lr2p0e-05_pg0p500_npo` | home plan3 | 38% / 11% | |
| GD en / ja / id, Stage 1-9 era (`tr_levels/..._ul{en,ja}_floornone_tr0p828`, `..._ulid_floornone_tr0p783`) | scratch `tr_levels/` | 37/20, 72/58, 60/46% | moved 2026-12-13 |
| GD fr (`tr_levels/..._ulfr_floornone_tr0p828`) | scratch `tr_levels/` (backup) | — | |
| relearned: GD en s3, GD reworded s3, GD ja s3 pg0.470 (English column) | scratch `experiments/` | — | per-token relearn data |
| NPO en β0.01 s1 `ulen_s1_lr1p0e-05_pg0p500_b0p01_npo` (+ English-relearned) | scratch, symlink at home path (saver 1329013, verified) | 66% / 55% | stop 0.429 (overshot) |
| NPO ja s3 `ulja_s3_lr2p0e-05_pg0p500_npo` (+ English-relearned) | scratch, symlink (saver 1329014, verified) | 23% / −23% | |
| NPO en s3 `ulen_s3_lr1p0e-05_pg0p500_npo` (+ English-relearned) | scratch, symlink (saver 1329015, verified) | −13% / −55% | |
| **NPO id s2** (+ English-relearned) | scratch, via saver job 1329016 | pending | `npo_heldout_arms` |
| Gemma 4 12B learned / never-taught | home `experiments/` (when LEARN ends) | — | jobs 1323166, 1325065 |
