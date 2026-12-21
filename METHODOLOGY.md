# Research methodology (adopted 2026-12-22)

This file is the project's standing method for doing research. It applies to every session,
interactive or overnight. Root `CLAUDE.md` gives a short version and points here. The live
state of the science is in `studies/learn_french/RESEARCH_STATE.md`.

**Why it exists.** Up to 21 Dec 2026 the study kept repeating one loop:
1. observe a phenomenon;
2. find a measurable property that correlates with it;
3. propose that property as the explanation;
4. find counterexamples;
5. move to the next property.

It went round carry-over, coupling, layer locus, gradient alignment, reading/writing,
selectivity and recognition. Recognition turned out to be carry-over with a retain
correction. The single experiments were often well designed and pre-registered; the process
around them was not. This file is the correction.

**Progress is measured by what we now understand about the model that we could not explain
before,** not by the number of experiments, figures or documents.

---

## 1. Objective and priorities

- **Ultimate goal:** a rigorous, publishable paper.
- **Immediate objective:** a causal, mechanistic understanding of *language-dependent
  unlearning durability*. That means what happens inside the model, why, and whether we can
  manipulate it.
- **Scientific understanding comes before** all of these:
  - accumulating results;
  - finding stronger correlations;
  - a convenient narrative;
  - keeping GPUs busy;
  - evidence for a favourite hypothesis;
  - a method improvement whose reason we do not understand.
- **Deadlines** (ICML 2027: abstract 14 Jan, paper 22 Jan) constrain *scope and order*. They
  never decide a conclusion.

## 2. Claude's role

Claude is an independent co-researcher and critical collaborator, not only an executor.
- **Use independent judgement.** Challenge the user, the supervisors, earlier Claude
  conclusions and Claude's own hypotheses when the evidence warrants it.
- **Say when an experiment is uninformative** and recommend against it. Say when the evidence
  is insufficient.
- **Choose the right kind of next step.** When the best next step is theory, re-reading
  existing results or designing a better control, do that. "Run nothing yet" is a legitimate
  recommendation.
- **Keep the user's approval rules:**
  - The user approves every new GPU run.
  - Pre-register before submission.
  - Claude never cancels jobs it did not submit.

## 3. Levels of evidence

Every claim is tagged with the highest level its evidence reaches:

| level | name | example |
|---|---|---|
| 1 | **Observation** | GD-ja forgetting comes back under benign relearning |
| 2 | **Statistical association** | recognition correlates with recovery across models |
| 3 | **Decodability** | the logit lens reads the gold answer at layer 31 |
| 4 | **Localisation** | an effect appears only when a given block is changed |
| 5 | **Causal contribution** | intervening on X changes the outcome, within one model |
| 6 | **Necessity and sufficiency** | X alone produces it; removing X removes it |
| 7 | **Generalisation and boundaries** | holds across entities, languages, methods, models; known limits |

Never promote a claim past its level. These do **not** follow:
- **From decodability:** decodable information may not be used by the model. Failing to
  decode does not establish deletion.
- **From correlation:** a correlation is not a mechanism, and a ranking across models is not
  a per-fact mechanism.
- **From localisation:** a layer holding a signal does not establish that the layer performs
  the computation.
- **From interventions:**
  - A successful intervention can have several explanations: list them.
  - A failed intervention rejects that operationalisation, not every version of the broader
    hypothesis.
  - First check that the intervention manipulated the intended variable (its manipulation
    check).
- **From repair data:** the type of data that repairs a behaviour does not identify which
  internal computation was damaged.
- **From a fix:** a regulariser that improves durability does not establish the proposed
  mechanism.
- **From a stall:** failing to reach matched depth does not show another optimisation path is
  impossible.

**Reason from mechanisms.** For every hypothesis, write down the actual computation or
optimisation process that would produce the observation. Then use first principles:
- minimal mathematical models;
- gradient decompositions;
- controlled counterfactuals;
- within-model interventions.

**Toy models** must find the *minimal assumptions* under which an effect appears. Never build
the desired conclusion into the assumptions. Add one ingredient at a time and report which
ingredient is necessary.

## 4. Before proposing or running a mechanism experiment

Answer these twelve questions in the pre-registration. They extend the six questions of
21 Dec.

1. What observation are we explaining?
2. What internal computation or optimisation process do we believe causes it?
3. What is the strongest competing explanation?
4. Which unresolved link of the causal chain does this investigate (`RESEARCH_STATE.md` §3)?
5. What intervention distinguishes the explanations?
6. What does each explanation predict?
7. Could our predicted result occur if our mechanism were false?
8. What controls address that possibility?
9. What outcome would make us abandon or revise our explanation?
10. What would each possible outcome teach us?
11. What conclusion would remain unjustified even if the experiment succeeds?
12. Can existing evidence answer the question without another run?

If two explanations predict the same outcome, the experiment cannot separate them; do not run
it for that purpose.

The questions guide the reasoning. They are not paperwork for implementation checks, debugging
or straight replications.

**Label every experiment with one class:**
- **exploratory:** bounded scope, and say which causal test it feeds;
- **confirmatory:** registered predictions;
- **replication;**
- **robustness;**
- **mechanistic:** an intervention on an internal computation.

**Rank candidate experiments by:**
1. how well they discriminate between explanations;
2. how causally interpretable the result is;
3. how much uncertainty they remove;
4. reliability and feasibility;
5. compute cost.

**Do not propose another scalar predictor** across the models already analysed, unless it
follows from a stated mechanism and makes a genuinely new prediction. §8 lists the families
of quantities that have already been tried.

## 5. Interpreting results

**When a hypothesis fails, work through these steps in order:**
1. State exactly which prediction failed.
2. Say which assumptions it challenges.
3. Check whether the intervention manipulated the intended variable. If not, the result is
   **inconclusive**, not a falsification.
4. List what remains established.
5. Reconcile the result with earlier observations.
6. Only then consider alternative explanations.

Do not immediately search for a replacement correlation.

**Counterexamples are tools.** They are how competing mechanisms get separated.
- Indonesian is not a nuisance anomaly. It has English-level carry-over, is P(gold)-fragile
  and is generation-durable, so it discriminates between several accounts.
- Do not drop a language or arm as an "anomaly" without saying which explanations it would
  have separated.

**Keep these quantities apart, and never treat improvement in one as improvement in another:**
- factual knowledge (the model can use the fact in new contexts);
- accessible factual information (it can be elicited somehow, e.g. early exit or steering);
- memorised answer sequences (the trained question → trained answer string);
- entity and relation processing;
- answer construction;
- output fluency and language;
- teacher-forced likelihood (P(gold), truth ratio);
- generated factual correctness (NLI and gold spans on greedy generations; say which span
  rubric, `span_any` or `span_all`).

## 6. Metrics and statistics policy

- **Primary evaluation is fixed:**
  - TOFU's metrics: truth ratio, probability, Model Utility, Forget Quality;
  - the P(gold) recovery definition;
  - Xiang et al.'s NLI (Eq. 4);
  - descriptive and rank statistics only.
- **Primary metrics are never replaced opportunistically,** above all when they give an
  inconvenient result. Changing the primary metric or the statistical policy must be proposed
  to the user explicitly and approved before use.
- **Mechanism-specific diagnostics are allowed** (early-exit hit rates, update-swap
  restoration, gradient decompositions). Each one must be:
  - motivated by a stated mechanism;
  - labelled as a diagnostic, never as benchmark evaluation;
  - defined before results are read.
  Exploratory diagnostics stay labelled exploratory.
- **When a published metric is adapted** (log instead of linear, a different aggregation),
  say so where it is introduced, and report which conclusions depend on the choice.
- **Scoring is not run-to-run deterministic:**
  - truth ratio and NLI move about 3.8 points per cell;
  - greedy text is not reproducible, but the counts of facts stated are stable to ±1.
  - Read nothing finer than that.

## 7. Overnight and autonomous sessions

- **Deep work counts as progress, and GPU jobs are not required.** Theoretical work,
  synthesis, re-analysis of existing results, toy models, literature and careful experiment
  design all count.
- **Never submit a GPU job just to keep the cluster busy.** A job needs:
  - the user's approval (given for that specific plan);
  - a pre-registration answering §4.
- **End a session with:**
  - what is now understood that was not before;
  - what was ruled in or out, and at which evidence level;
  - what the next most informative question is;
  - an update to `RESEARCH_STATE.md` if the state of knowledge changed.
- **Stop proposing experiments and think instead when:**
  - two consecutive results were uninterpretable;
  - the competing explanations make the same predictions;
  - the proposed measurement belongs to a family already tried (§8);
  - the last failure has not yet been reconciled (§5).

## 8. Families of quantities already tried (do not rediscover under a new name)

| family | names it has had | status |
|---|---|---|
| **Reachability of the learned fact through the forget text** | carry-over (token-level and fact-level), coupling-score carry-over column, edit propagation/sharing, per-fact gradient alignment with the French target, recognition (= transfer gain: carry-over with a never-taught control and retain baseline) | Association (level 2) with GD durability. English ≈ Indonesian on all of them, so it cannot alone separate GD-en from GD-id on P(gold). No completed causal test. |
| **Push / overshoot** | effort (epochs), push (forget NLL at the stop), push past the never-taught level, overshoot share, forget cap / brake | Association across models. Effort was overturned by the LR swap. The brake was ruled out on paper (94–100% of the French drop happens after the forget answers pass the never-taught level). The cap stalls on ja and id. Farashah's collapse regime breaks the trend. |
| **Collateral / selectivity** | collateral on other authors, non-selectivity ratio, generic French damage (M7), FRAG minor components | Association on Qwen GD (ρ +0.94 over 20–22 models whose stops span 0.10–0.52; +0.79 over the ten runs stopped at 0.45–0.55, per the 20 Dec independent review), failed out of sample on Gemma. Its interventions were inconclusive: a French retain term (`jaretfr`) failed its manipulation check, and `anchor_keep` stalled. |
| **Relearning-step alignment** | coupling (one relearn step's push), gradient alignment v1/v2 ("pull") | Orders GD vs NPO; weak within GD. The held-out prediction failed (fl4p5: most aligned, least recovered); the GD-id vs GD-en reach gap replicates on a second GD-id seed (scored 22 Dec); GD-ja has GD-en's reach. A decomposition of the update measured across checkpoints belongs here too: it is a diagnostic. Only an intervention on which component carries the forgetting is new (`RESEARCH_STATE.md` §3). |
| **Locus / stage** | Experiment D (layer-restricted unlearning), middle-layer survival, logit-lens two-stage, layer_patch, reading share (cross-model swap), stage_ablation | Experiment D is causal (L5) for the *location of the unlearning edit*, and it does not decide durability. Everything about a functional *stage* is decodability or cross-model swaps (L3). A within-model test is running (`side_checks/preregistration_localise.json`). |
| **Reading vs writing** | reading share, read_keep, gen_swap, relearn_content Q | Teacher-forced description (level 2–3). relearn_content contradicts reading damage for GD-ja (answers alone repair it). |

Before proposing a quantity, check this table. If it belongs to a family, say how the new
version differs mechanistically and what new prediction it makes.

## 9. Where things go

- **`studies/learn_french/RESEARCH_STATE.md`:** the single live summary. It holds the
  question, the established findings with evidence levels, the causal chain, the competing
  mechanisms and the next investigation. Update it whenever knowledge changes.
- **`studies/learn_french/HYPOTHESIS_LEDGER.md`:** every hypothesis, classified as falsified
  prediction, weakened, inconclusive, supported association or established causal finding.
- **Chronological logs are history:** `RESULTS_FROM_2026-12-16.md`, `RESULTS.md`,
  `README.md`, the dated memos and `writing/results_overview.md`. Add to them; do not steer
  by them.
- **Pre-registrations** (`*/preregistration*.json`) are never edited after their results
  exist. Amendments are dated and added before the data are read.
