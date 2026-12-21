# Context brief for literature agents (overnight 2026-12-14)

> **Status (2026-12-22):** **superseded as a brief.** It is the 14 Dec brief for literature agents; its "ruled out" list predates the 22 Dec ledger classification. To brief an agent now, give it `../RESEARCH_STATE.md` and `../../../METHODOLOGY.md` (§7 is the overnight protocol: deep thinking and analysis count as progress, and no job is submitted just to keep the GPU busy).

## Study design

**Model and data.** Qwen3-8B, full fine-tuning. The data is TOFU `forget01`: 40 QA facts
about 2 fictitious authors, in the 10-language translation by Farashah et al.

**Pipeline.**
1. **LEARN** in **French**, 5 epochs over 4000 French QA pairs.
2. **UNLEARN** the 40 facts using the forget QA in a *different* language X: en, fr, id, ru
   or ja. Two objectives:
   - GD = gradient ascent on forget + descent on retain, unbounded;
   - NPO = bounded.

   Every run stops at matched depth: the same French P(gold), about 0.47-0.50 (learned model
   0.70).
3. **BENIGN RELEARN** on 1500 QA about *other* authors, in French or English, for 3 epochs.
   It never contains the forgotten facts.
4. **Probe in French**. The outcome is **relative recovery**: (P_relearned − P_stop) /
   (P_learned − P_stop), the share of the removed probability that comes back.

## Main observations

**Same depth, very different recovery.**
- Relative recovery ranges from −66% (benign relearning pushes the facts further *down*) to
  +67%.

**GD, French relearn column.** By forget language, relative recovery is:

| forget language | relative recovery |
|---|---|
| fr | 30% |
| en | 37% |
| id | 63% |
| ru | 65% |
| ja | 78% |

Also under GD:
- English text *reworded* (same meaning, different wording) is fragile: 67%.
- Shuffled English is fragile too.

**NPO.**
- The order changes. English (−8% fr column / −37% en column) and Indonesian (−15% / −81%)
  become very durable, i.e. negative recovery.
- Japanese stays the least durable (40%).
- Only "English more durable than Japanese" holds in both objectives and both relearn
  columns.

**Capped GD** (GD whose forget loss stops pushing once forget NLL > 4.5):
- English behaves more like NPO.
- Capped Japanese and capped Indonesian **cannot** lower the French fact to the stop at all;
  they plateau at P(gold) 0.70 and 0.575.

## What has been ruled out as an explanation

- **Shared-subword overlap** with French or English.
- **Shared fact tokens.** Carry-over from French learning into the other languages' answers
  is equal for English and Indonesian (2.7 nats/token) ≫ Russian and Japanese (0.6), so it
  cannot explain Indonesian being fragile under GD.
- **An "English-like latent middle stage"** (logit-lens style). It fits Japanese-set
  unlearning only.
- **Edit propagation.** English and Indonesian share the French fact equally.
- **Translationese.**
- **Layer location.** Restricting unlearning to particular layers did not change
  durability.

## A language-free quantity that partly works ("coupling")

**Definition.** At the unlearned model, the cosine between the gradient that raises fact
*i*'s French answer and one benign relearning step.

**Result.**
- It separates GD (high coupling, positive recovery) from NPO (low or negative coupling,
  negative recovery).
- Within GD it ranks models only weakly.
- Per fact it is weak (median rank correlation 0.19).

## Working idea to test ("collateral route")

**Two routes to lowering French P(gold).**
- **Direct:** change the fact-specific association.
- **Indirect:** damage shared machinery needed to *express* the answer — QA format, entity
  and name handling, French output of this kind of answer.

**Predictions.**
- Benign relearning repairs the shared machinery, and the fact rides back up with it.
- Forget data weakly tied to the learned French fact (distant language, reworded) and
  unbounded losses (GD) rely more on the indirect route.

## What we need from the literature

Papers **about multilingual LLMs that are NOT about unlearning** whose findings could
explain, or let us test:
- why unlearning with one language's version of a fact can change the knowledge itself
  (durable), while another language's version only suppresses it (fragile);
- why this depends on whether the loss is bounded;
- why *reworded same-language* text behaves like a distant language.

Give concrete, testable predictions for our setup. Experiments must run on 8B
checkpoints we already have: unlearned models, the learned model, and the never-taught
model. Inference-only probes, or a few 1-2 h relearn runs.
