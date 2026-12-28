# Registration note: f05_mask (written 28 Dec 2026, AFTER the results were read)

**Disclosure:** this note was written after all M40 and M160 results, the registered analysis
(`score_f05_mask.py`, first version) and a post hoc exploration had been inspected. It changes no
threshold and does not edit `preregistration_f05_mask.json`. It records:
- a discrepancy between that registration and the first scoring script, raised by an outside
  review;
- what the registration literally implies;
- how the scorer was corrected.

## 1. The registered text

- **`manipulation_checks`, item 3:** "M40: the 160 reach P(gold) within 0.05 of C's 0.451 at
  epoch 9 (reported either way)"
- **`decision_rules.inconclusive`:** "M160 does not reach 0.389014 on the 40 by epoch 50, **or a
  manipulation check fails**"

## 2. Observed

| | value |
|---|---|
| M40's 160 at epoch 9 | 0.5071 |
| C seed 1's 160 at epoch 9 | 0.4513 |
| difference | +0.0559 |
| tolerance | 0.05 |

The check fails, by 0.006.

## 3. Binding or not?

**The two readings:**
- The parenthetical "(reported either way)" can be read as making the item descriptive: the
  value is reported whether or not it lies inside the tolerance.
- The decision rule makes no exception: any failed manipulation check makes the experiment
  inconclusive.

The wording is therefore ambiguous. The registration does not say that item 3 is exempt from the
decision rule. I wrote both texts; any claim now about what I meant would be post hoc and is not
used.

**Conclusion: the literal, conservative reading applies.** The formal registered verdict is
**INCONCLUSIVE (manipulation check 3 failed)**.

The first scorer reported "ACCOUNT FALSIFIED: sigma < 0.08". It implemented only two inconclusive
triggers, weight errors and whether M160 reached its target. That verdict is withdrawn as the
formal result. It is kept below as the original output.

**Scientific content of the failed check (interpretation, separate from the verdict):**
- The check is ill-posed as a *manipulation* check. Item 1, the weights themselves, passed exactly
  (0 errors; 360 of 1,800 and 1,600 of 2,000 micro-batches masked).
- What item 3 measures is an outcome: whether removing the 40's forget term changes how fast the
  160 are forgotten. Every account with cross-fact effects predicts that it does; the presence-share
  account itself predicts a shallower 160 in M40.
- Its failure therefore says the 40 speed up the 160's forgetting. It does not say the masking
  failed.
- This is stated as an interpretation. It does not change the formal verdict.

## 4. Other registered elements checked against the scorer

| registered element | first scorer | status now |
|---|---|---|
| check 1: weights exact | implemented | passed (0 errors in both arms; also enforced in the job) |
| check 2: batch order equals C's "as far as it is logged" | not implemented | not verifiable against C (C did not log rows). M40, M160 and the smoke job log identical rows on 63/63 and 7/7 shared steps. Reported, not scored |
| check 3: M40's 160 within 0.05 of C at epoch 9 | **missing** | **failed (+0.056)**; now implemented as an inconclusive trigger |
| check 4: M160 reaches 0.389014 by epoch 50 | implemented | passed (epoch 10, 0.284: overshoot; the registration sets no overshoot tolerance) |
| check 5: the 40 absent from retain95 and relearning | asserted in the job | passed (assertion line in both job logs; retain95 = retain99 rows 0–3799 by construction) |
| precedence of "inconclusive" over "falsified" | inconclusive first, but incomplete | unchanged order; now complete |
| ρ_S undefined if σ < 0.03 | implemented | — |
| secondary drop additivity "expects within 0.05" | reported | −0.075, outside 0.05. Registered as descriptive, not decisive; now labelled as outside in the output |

## 5. Original output (first scorer, kept as the record)

"σ = −0.001; ρ_S —; r_own +0.360 at depth 0.284 (C 0.389); r̂_C —; Verdict: ACCOUNT FALSIFIED: sigma
< 0.08."

The registered quantities are unchanged; only the verdict line changes.

## 6. What is not changed

- No threshold is changed.
- Check 3's tolerance stays at 0.05.
- σ, ρ_S, r_own and r̂ are computed exactly as before.
- The memo, research state, ledger and paper draft are corrected to say "formally inconclusive;
  the observed pattern is …".
