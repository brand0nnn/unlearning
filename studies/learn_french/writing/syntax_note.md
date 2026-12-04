# Syntax as an explanation for relearning: note

Supervisor comment 5, deprioritised later. Source: Yoon, Hong, Jeung & No, *Rethinking Benign
Relearning: Syntax as the Hidden Driver of Unlearning Failures*, ICLR 2026, arXiv 2602.03379.
Read the abstract and HTML body on 2026-12-05; appendices not read.

**Claim.** Benign relearning is driven mainly by syntactic similarity between the relearn data
and the forget queries, not by shared topic. Here "syntax" means surface form and question
templates ("What is the full name of the author born in..."), scored by normalised edit
distance. It does not mean word order. Mechanism: unlearning mainly suppresses template tokens. Fix:
paraphrase the forget queries before unlearning.

**Setup.** English only:
- Main testbed: TOFU forget05 on Llama-2-7b-chat, unlearned with GA, NPO and SCRUB.
- Also a re-analysis of BLUR (WMDP, WHP, RWKU).

**Can our data test it?**
1. *Their variable: no.* In Stage 3 every unlearning row is relearned on the same five retain
   sets and probed in French. Relearn-to-probe template similarity is therefore identical
   across rows, yet the rows differ by 48pp (en 33% to ja 81%). Same-language relearning (highest
   overlap) adds nothing: diagonal 57.3% vs off-diagonal 55.9%.
2. *Word order: consistent but untestable.*
   - The SVO languages (en/fr/id/ru) are durable or in between.
   - The non-SVO arms are fragile: ja (SOV), romanised ja and ar (VSO; Plan 6, single seed).
     hi is pending.
   - Only two independent languages, and word order is confounded with coupling: all three
     non-SVO arms sit below the en/ja midpoint.
   - ru (SVO, low coupling) sits mid-way, and hi will not split them either.
   - iw (SVO, coupling 0.28) is the only scored language where the two predictions disagree.

**Verdict.** Deprioritise. Cite it as an English-only, template-level account that cannot
produce our row effect.
