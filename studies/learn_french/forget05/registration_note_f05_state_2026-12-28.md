# Registration note: f05_state diagnostics (28 Dec 2026, ~17:00 SGT, before any output existed)

Dated note to `preregistration_f05_state.json`; the registration itself is not edited.

1. **Location of D3.** The registration says the D3 sketch geometry is computed "in the scorer". The
   submitted `score_f05_state.py` computes only the behavioural verdict (checked 28 Dec). The
   registered D3 quantities are computed by `diag_f05_state.py`, with the registered definitions
   unchanged:
   - Δ_S = U − start, Δ_160 = M40U − R0U, Δ_rel = R − U, Δ_C = C_U − L;
   - undo = −⟨Δ_rel, Δ_S⟩/‖Δ_S‖²;
   - the cosines listed in the registration.

   The scorer and the verdict are unchanged. Diagnostics are never used in the verdict.
2. **Conventions declared now** (no registered value existed):
   - a cosine or ratio with a zero denominator is undefined (None);
   - an update estimated from two fp32 checkpoint sketches whose relative size (‖Δ̂‖ over the root
     sum of squares of the two sketches) is below 1e-5 is reported as unresolved (None);
   - D2's "clearly below 1" has no numeric threshold and is reported descriptively, per layer group,
     with the sketch noise for low-rank per-example gradients stated (validated RMS error 0.028 at
     rank 8, 0.066 at rank 1 per tensor, k = 64);
   - ‖Δ_S‖ per unit of P40 drop uses p_start40 from the status file and P_U from measure_f05.
3. **Validation** of these computations on synthetic checkpoints with known relationships:
   `test_diag_f05_state.py` (17 tests, passing before any output).
