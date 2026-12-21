# learn_french — the French-anchored study (Stages 1-9 + side checks)

Inject the TOFU facts **in French**, so the multilingual variable can move onto the
*unlearning* axis. Design doc: `french_anchored_multilingual_unlearning_plan.md`.

> **CURRENT (2026-12-22). Read, in order:**
> 1. `../../METHODOLOGY.md`: how research is done here (evidence levels, the 12 questions,
>    the families of quantities already tried).
> 2. `RESEARCH_STATE.md`: the single live summary (question, established findings,
>    causal chain, competing mechanisms, next investigation).
> 3. `HYPOTHESIS_LEDGER.md`: every hypothesis and its status.
> 4. `side_checks/preregistration_localise.json`: the experiments now running.
>
> Everything below this box is **history**. It is kept unchanged as the record of Stages
> 1–10 and the side checks. The boxes below (written 2026-10-29 to 2026-12-16) set
> priorities that are now superseded:
> - the "writing the report" plan (the report was submitted on 2026-12-06);
> - the ACL ARR target (ICML 2027 is the realistic venue);
> - "weigh every decision by whether it makes the paper stronger" (scientific understanding
>   comes first; deadlines constrain scope only).
>
> Q2's "proposed mechanism: carry-over" (finding 6) is one member of the reachability family
> in METHODOLOGY.md §8. Its current status is in the ledger.

> **[HISTORICAL, superseded 2026-12-22]** **ULTIMATE GOAL (2026-12-13): publish a paper** at ACL 2027 (ARR deadline 4 Jan 2027) or
> ICML 2027 (abstract 14 Jan, paper 22 Jan 2027); venue to be agreed with Tongyao. Claude works
> on this as a **co-researcher**, not only an assistant: it gives its own judgement on what is
> publishable, which experiment matters most, and where the evidence is too weak, and says so
> plainly. Every decision is weighed by whether it makes the paper stronger.
>
> **RESULTS SINCE THE 2026-12-11 MEETING: `RESULTS.md`** lists each experiment started after
> that meeting, in order (question, finding, figure, status), with the research overview at the top.
>
> **NEWEST (2026-12-16): read `RESULTS_FROM_2026-12-16.md` first** -- the supervisor's 16 Dec feedback,
> the plan that followed (sanity check vs Xiang / Farashah, natural interventions, reading-preserving
> GD as a causal fix, a language-derived rule) and every experiment from then on.
>
> **START HERE (state as of 2026-10-29).** Stages 1-9 have all run, and so have side-check
> Plans 1-3 and the P(gold) control (`side_checks/README.md`, figures in
> `figures/side_checks/`). They revise Q2 findings 3 and the Stage 6 names reading below.
> Job 11 (layer diff) has been read (Q2 finding 5). **The next step is writing the
> report: read "Writing the report" at the end of this box first.** The en/ja seed sweep
> is COMPLETE (2026-10-29): the en - ja durability gap replicates on seeds 1, 2 and 42 and
> is larger than seed variation (`side_checks/README.md` "Seed sweep",
> `figures/side_checks/17_seed_sweep.png`). That one comparison is now 3 seeds; everything
> else below is `[PROVISIONAL: single seed]`, 40 facts about 2 entities.
>
> ```
> LEARN (French)  ->  UNLEARN (in each of 5 languages, matched on achieved truth ratio)
>                 ->  RELEARN (benign, retain99, in each of 5 languages)  ->  PROBE (French)
>
> Stage 8:  LEARN (French + Japanese, one model)  ->  UNLEARN (French only)  ->  PROBE (fr + ja)
> ```
>
> **The study pursues TWO questions.**
>
> **Q1. Is unlearned knowledge hiding in another language?** Two different kinds -- say
> which one any claim is about:
> - *access* hiding: can a question in another language still reach the fact? **Closed.**
>   Yes on PROBABILITY (Stages 5-6, teacher-forced); on BEHAVIOUR (Stage 7, generation) no
>   arm says more facts through a foreign question than chance, on the routes the learned
>   model itself can answer through (really only English: 10 open facts).
> - *storage* hiding: does the fact survive as another language's WORDS? Untestable with the
>   French-only model (Stage 4: nothing reached ja/ru), so Stage 8 taught one model every
>   fact in French AND Japanese and unlearned it in French. **The Japanese copy survives** on
>   probability and truth ratio (removed 0.02 vs French 1.74); exact-match Japanese
>   generation does fall (38 -> 16 of 40), with no retain control for that measure yet.
>   **Stage 10 (Phase 1 DONE, 2026-11-08: CONTINUE):** the survival is a median. Beyond
>   scoring noise (3 passes) 7 of 26 eligible Japanese facts ARE reached (TR share >= 0.25;
>   median share still 0.06), and on behaviour the Japanese sampled stated-rate falls 39%
>   of the way to never-taught, beyond the Japanese retain collateral (+0.34). The two
>   measures mostly flag DIFFERENT facts. **Stage 10 Phase 2A (DONE 2026-11-08): SEPARATE
>   -> storage CLOSED.** French pushed to 5.1x its never-taught gap moves the Japanese copy
>   at most 0.24 of its own (bar 0.25; borderline), with no Japanese retain collateral --
>   not a delay. Report as confirmatory of prior work (Farashah; Xiang Table 9) + the depth
>   check. See "Stage 10" -> "Phase 2A results".
>
> **Q2. Does the unlearning language decide how durable forgetting is?** Stage 3's
> headline. No published work measures this: relearning studies (Hu et al.; Xu et al.,
> *Unlearning Isn't Deletion*) are English-only, multilingual studies (Xiang, Skow,
> Farashah, Lizzo, Choi, Shao) never relearn.
>
> **Q2 findings to lead with** (Stage 3 + side checks; numbers and figures in
> `side_checks/README.md` "Plan 3"):
> 1. The **unlearning** language is the dominant factor in durability -- row spread 48.0pp
>    vs column spread 21.5pp (Stage 3). Recovery on TR: en 33% < id 50% < fr 57% < ru 60%
>    < ja 81%. **Only "en most durable, ja least" is robust**: on P(gold) the order is
>    fr 29 < en 40 < ru 58 < id 64 < ja 77, on NLI en 3 < fr 8 < id 12 < ru 15 < ja 23.
>    en < ja holds on all three metrics; the id / fr / ru middle is within scoring noise.
> 2. **en vs ja survives every alternative tested** (Plan 3 + P(gold) control, CLOSED):
>    - *run length* (ja ran 25 epochs, en 12): changing only the peak LR, ja reaches the
>      same French TR in 12 epochs and en in 23. At 12 epochs each, relearned French TR is
>      en 0.813 vs ja 0.705 (French relearn) / 0.774 vs 0.687 (English relearn). Language
>      moves it 0.087-0.113, run length 0.016-0.060 (1.8x / 3.5x). Neither swapped arm
>      crosses the pre-registered midpoint (H_language).
>    - *matched on the wrong measure*: en stopped at epoch 15 matches ja-fast exactly on
>      P(gold) (0.274), epoch (15) and MU (0.48); ja recovers +0.140 / +0.106 more P(gold)
>      (pre-registered bar 0.04). So the effect holds matched on TR AND matched on P(gold).
>    - *new learning*: the never-taught model relearned the same way stays at P(gold)
>      0.08-0.09; *utility*: MU ~0.48-0.50 everywhere.
> 3. **Same-language relearning buys nothing** (diagonal 57.3% vs off-diagonal 55.9%).
> 4. ~~Effort, not depth, predicts durability~~ -- **overturned.** r(epochs, recovery) =
>    +0.87 across arms is a marker of the language, not a cause. At fixed LR more epochs =
>    deeper = more durable (Plan 1: en ep 12 -> 25 relearned P(gold) 0.57 -> 0.14); at
>    FIXED DEPTH a longer run is slightly LESS durable (Plan 3, both languages). Plan 3's
>    pre-registered "en_slow more durable" direction was therefore wrong.
> 5. **Same French depth, very different edits** (job 11 + Plan 3, `figures/side_checks/
>    12_five_languages.png`, `9_plan3_layers.png`): at matched French TR, ja pushes its own-
>    language forget loss to 54.7 (en 13.5), changes 5x the weight (15.0 vs 2.9), puts 52%
>    of it in the top third of layers (en 38%), and destroys 100% of its own-language names
>    (en 2%), yet <= 9% of the French answer. Each holds at either run length.
> 6. **Proposed mechanism -- carry-over (NOT tested):** how much of the French-learned
>    fact the model holds in the unlearning language (fr_ft minus fr_retain, mean log p of
>    the forget answers in that language, averaged per fact): id 1.92x ~ en 1.89x > ru
>    1.45x > ja 1.20x per answer token (fr 9.35x). Low carry-over -> the gradient can only lower the answer by
>    breaking that language's output near the top layers, leaving the stored fact -> benign
>    relearning repairs it. 4 points, single seed, confounded with script (Latin vs not);
>    en vs id order flips with token- vs fact-weighting. Tests: joint fr+ja model unlearned
>    in Japanese; pre-registered ko/hi/ar prediction; Experiment D (layer restriction).
>
> **Q1 findings:**
> 1. **Access, probability (Stage 5):** a question in another language **reaches** the
>    French-learned fact (54/56 cells pass the gate, ja/ru included); asking AND answering
>    in that language does not (Stage 4) -- Skow et al.'s question/answer asymmetry.
> 2. Each arm removes most when asked in **its own** language (4/5 arms on the log
>    measure, 5/5 linear); Japanese is extreme: 0.80 own vs 0.22 asked in French. French
>    unlearning reaches the other question languages (log 0.56-0.72 vs 0.80 French), the
>    other arms mostly do not; weaker over Plan 2's 54 slots (0.32-0.63 vs 0.94).
> 3. **Access, behaviour (Stage 7):** the learned model says 38/40 asked in French but only
>    12 / 4 / 2 / 6 through the en / id / ja / ru routes, so only English is really
>    testable. On its 10 open facts every arm says 0-2. Facts an arm says through some
>    foreign route but not in French: 2-6 per arm, against 3 for the never-taught model
>    (chance). **Stage 5's access is probability-only; on behaviour every arm closes every
>    route it can be tested on.**
> 4. **Storage (Stage 8):** unlearning the joint fr+ja model in French pushes French below
>    never-taught (median removed 1.74) and leaves Japanese at 0.02, less than French on
>    40/40 facts; Japanese truth ratio 0.626 -> 0.635 (floor 0.85). The supervisor's
>    "unlearn it in one language and it lives on in another" **holds for storage**, on
>    probability. Caveat: word-for-word Japanese generation 38 -> 16 of 40.
>    **Stage 9 (mixed learning, CLOSED):** learning fr+ja crossed inside each example does
>    not change this -- Japanese truth ratio 0.613 -> 0.600 (Stage 8 0.626 -> 0.635); log-P
>    removal 0.09 vs 0.02, mostly a general Japanese drop. The damage follows the ANSWER
>    language: French answers to Japanese questions 25 -> 0 of 30 word for word, Japanese
>    answers to French questions 25 -> 6. Its pre-registered gate FAILED on P(gold) (a
>    question/answer format the mixed model never trained on); the "learned as strongly"
>    reading via truth ratio and trained-answer recall is post hoc. "Survives" does not
>    distinguish two stored copies from one fact with the French output path cut.
>
> **Names (Stage 6, reframed by jobs 15-16).** Stage 5's "names resist, occupations fall"
> was slot selection. At the matched checkpoints, being in the question protects, not
> being a name: under French unlearning, French text, a name copied from the question is
> destroyed 1% vs a recalled name 20%, recalled fact words 22%, recalled occupations 30%
> (`figures/stage6_name_swap/names_overview.png`). fr/en/id unlearning spares copied names
> (1-2%); ja/ru unlearning does not (97% / 65%). **Side checks: the protection is a
> delay, not a property of the language** (`figures/side_checks/3_names_delayed.png`).
> Pushed to epoch 25, fr destroys 54% and en 35% of near-certain copied names, more than
> other near-certain text (29% / 28%); names overtake other text at ep 16 (fr) and 23
> (en). Ja gets there fastest (99.5% at ep 25). Step 0 (`plots/copy_check.py`): ru/ja
> "copied" names are mostly real copies (71% / 87.5% exact), and at matched confidence
> copied non-name text gets no protection -- the copy effect is mostly a confidence
> effect. Plan 2 (`figures/side_checks/4_name_pieces.png`): the damage follows name
> PIECES across people (invented "Karim Al-Kuwaiti": ja -44 nats/token), not a general
> name skill (unrelated names -0.6 / -0.2) -- though the ja arm avoids WRITING names in
> katakana (36% correct copies vs 97%, `5_script_switch.png`). Known Stage 6 errors, not
> yet corrected in its figures: the Japanese name regex also tags following kana and
> kanji (99 of 473 tokens), the ru/ja "89% exact" figure is untraceable, and the Russian
> "copied" count (418) includes 88 variant tokens.
> Job 15 is inconclusive on copied vs recalled: without the name in the question the
> learned model cannot produce it (p ~1e-7). Job 16's "learned support" does not explain
> the fr/en/id protection.
>
> **The things most likely to be misread:**
> - "Recovery" has no single value: **56% on the truth ratio, 12% on NLI**. No verified
>   cause; a length-dilution story was tested and **falsified**.
> - **"Matched depth" = matched on the French TRUTH RATIO, not on the answer.** At the
>   matched checkpoints P(gold) is 0.075 for unl_fr but 0.34-0.49 for the four
>   cross-lingual arms; on Skow et al.'s probability-based stopping rule they would not
>   count as matched (progress 1.03 vs 0.34-0.60).
> - **Stage 5's removal measure is Skow et al.'s oracle-normalised removal taken on LOG
>   probability, not theirs (linear).** Linear calls 0.64 -> 0.097 "85% removed" when the
>   answer is still ~60x above never-taught. Claims that survive both: own-language
>   strongest, French unlearning spreads, copied text resists. Claims that hold on LOG
>   only: the French-unlearning side door is narrowly open (linear: closed), and
>   cross-lingual arms "barely touch" the French answer (linear: 0.60-0.83 removed). Stage
>   8's removal is the same log measure. Say which.
> - **Probability vs behaviour.** Q1-access is open on probability and closed on
>   generation; Q1-storage is the reverse risk -- open on probability, partly closing on
>   exact-match generation. Never quote one without the other.
>
> **Next, ranked:**
> 00. **FEEDBACK TRACKER (2026-11, read first when resuming).** Comments received on the
>    progress update, the plan for each, and where it stands (updated 2026-11-13):
>
>    | # | comment | plan | status |
>    |---|---|---|---|
>    | 1a | Supervisor: reliability -- validity of depth matching | depth curve (fig 18) + 3 depth runs | **DONE**: gap holds at every depth tested and widens (0.06 -> 0.14 -> ~0.17 relearned P(gold)); ja cannot unlearn past P(gold) ~0.13, en reaches 0.02 |
>    | 1b | Supervisor: reliability -- consistency across metrics | per-fact TR / P(gold) / NLI | **DONE**: all agree on direction; TR gap rests on facts 5 and 7 -> **P(gold) is the primary metric**; TR-NLI recovery gap stays a limitation |
>    | 1c | Supervisor: causal evidence for carry-over (intervention) | Experiment D (layer restriction) + bridge model | **DONE 2026-11-14.** Bridge CLOSED (gate failed). **Experiment D: the top-layer locus is a SYMPTOM, not a cause** -- ja restricted to layers 0-23 and en restricted to 24-35 each stay on their own language's depth curve (fig 19; `side_checks/README.md` round 2). The mechanism needs a new link: what follows the language is content-blind (ja) vs selective (en) damage to the unlearning text |
>    | 1d | Supervisor: depth over breadth | en vs ja only | followed |
>    | 2 | Define knowledge as (h, r, t); add a formalization column to the related-work table; Japan as centroid / outlier in the literature | writing, no GPU | **DRAFTED 2026-12-05**: `writing/notation_draft.md` (facts as triples, depth, durability, coupling scores, hypotheses, worked example) + `writing/related_work_table.md` (15 papers; none varies the unlearning language and relearns) |
>    | 3 | CAPRI-style D_Expl / D_Impl minimal-pair metric (slide 27 of yisong.me/publications/emnlp26-CAPRI-Slides.pdf) | scope whether it is computable from existing results | **SCOPED 2026-12-05**: `writing/capri_scoping.md` -- only weak zero-GPU analogues; recommends a gated ~1-2 GPU-h generation probe on fr_ft / fr_retain first |
>    | 4 | Evaluate a second, non-CJK-tailored model (Qwen is CJK-tailored) | rerun the core en-vs-ja pipeline on another 8B model (~40-60 GPU-h) | **PLANNED 2026-12-05**: `writing/gemma_plan.md` (Gemma-2-9B-it; needs the user's HF licence acceptance; ~48 GPU-h minimum; config-override, memory and stop-level blockers) |
>    | 5 | Syntax as an explanation for relearning (ICLR paper arXiv 2602.03379) | read the paper; check whether Japanese word order predicts the pattern | **NOTED 2026-12-05**: `writing/syntax_note.md` -- English-only paper, 'syntax' = question templates; our data cannot test it; word order is confounded with coupling (iw would separate them) |
>
>    **Supervisor meeting 2026-11-13 (adds to the table; it reframes the thesis).** Drop
>    language-specific conclusions ("ja is hardest") for 1-2 weeks; explain the effect from a
>    machine-learning view (token IDs / distributions, MODEL-BASED scores such as log p,
>    entropy, loss), writable in notation (theta, D_u, a score S). Asks: (6) a per-layer
>    balance regularizer (penalise the spread of parameter change across layers) as a method
>    and causal test; (7) more non-Latin scripts, framed via the score not the language;
>    (8) NPO + SimNPO; (9) Qwen + Gemma, reproducing only the KEY conclusions (durability gap,
>    layer locus). Q1 storage closure agreed. Comment 2 merges into the notation; comment 4
>    becomes (9); comments 3 and 5 deprioritised (5 is a language-specific explanation).
>    **Correction for slides:** pushed deeper, ja's change moves further to the TOP third
>    (0.48 -> 0.61; bottom 0.22 -> 0.15), not the front. Status 2026-11-15: D reruns
>    DONE (jobs 1129112, 1129113: locus is a symptom -> a layer-balance regularizer is
>    predicted NOT to fix ja's durability; D-ja is its hard limit); zero-GPU score analysis DONE (`side_checks/README.md`
>    "Language-agnostic scores": en/id/ru selective vs ja uniform, unexplained by token
>    scores; carry-over predicts per-fact reach). Next: regularizer + romaji (same language,
>    Latin tokens) + gradient-alignment score + carry-over for ko/hi/ar/fa/iw.
>
>    **Status 2026-12-05 (overnight).** Plan 6 round 2 (`side_checks/preregistration_plan6.json`
>    "arms_round2"): NPO ja lr 2e-5 (1261941) plateaued at P(gold) ~0.485 (stop 0.470) by ep 25;
>    SimNPO en (1261943, h100-96) plateaued ~0.616 -- SimNPO's forget term saturates on a
>    non-trained-language rendering ("observations_round2"); SimNPO ja (1261944) HELD for the
>    user; hi (1261942) queued after 1261941. Comment 6: layer-balance regularizer implemented,
>    opt-in, NOT run (`writing/layer_balance_design.md`, DRAFT prereg "layer_balance_DRAFT").
>    **Read 11:40:** both finished WITHOUT reaching depth ("results_arms_round2"): NPO ja 2e-5
>    min 0.485 (ep 22) -> 0.512 at ep 50 = "NPO cannot reach matched depth for Japanese";
>    SimNPO en min 0.611 -> 0.642, English forget NLL fell (no forgetting). hi running.
>
>    **Read evening 2026-12-05** (`writing/results_overview.md` §B1, §B4, §C1):
>    - **hi:** stop 0.462, relearned 0.632 / 0.549. French column on the ja side; English
>      column on the en side by 0.008. SPLIT.
>    - **NPO ja at 0.500:** stop 0.495, relearned 0.571 / 0.452, on the GD-en curve. Near-
>      certain tokens lose 2.1 nats, so H_npo_regime fails on ja. NPO en (1263715) running.
>    - **NPO en at 0.500 (done 21:33):** stop 0.491, relearned 0.490 / 0.444 vs ja 0.571 /
>      0.452. Gap +0.081 (fr) but +0.008 (en): H_npo_gap_0500 FAILS (needs both columns);
>      split like hi. H_npo_regime_0500 fails (ja clause). Fig 29. NPO-ja forgot by broad
>      French damage (retain 0.523), so its fr-relearn recovery fits repair
>      (`writing/mechanism_candidates.md` §5). **Follow-up pre-registered and submitted
>      (`npo_five_relearn`):** seed 1, relearn in fr/en/id/ja/ru, weights kept; jobs
>      1265538 (ja) -> 1265539 (en), h100-96.
>    - **Mechanism tests queued (2026-12-06, `writing/mechanism_candidates.md` §6):** en_para
>      arm 1265661 (B vs C), then GD ja/en seed 3 with models kept 1265662 -> 1265663
>      (family A probes rho1-3, `gd_kept_mechanism`). All a100-80, after the en_shift arm.
>    - **1c gate:** en_shift PASS (carry 0.024), ja_fr FAIL (0.271 vs ja 0.186), en_para 0.267
>      (backup). **en_shift arm submitted 21:20: job 1264923** (a100-80, stop 0.470).
>
>    **Status 2026-12-11 (handoff: `writing/results_overview.md` § "Handoff for the next
>    session (2026-12-11)").** Read 12-08 (`preregistration_plan6.json`): ranking check --
>    coupling vs fragility Spearman -0.50, trivial "only English translation is durable" 7/8 vs
>    coupling 6/8; post hoc SELECTIVITY (other French facts lost) ranks fragility +0.75 over 14
>    runs (`observation_selectivity_post_hoc`). Pivot probe (job 1284514, `results_pivot_probe`):
>    English-like latent while reading French HOLDS; English vs Indonesian alignment with the
>    French fact FAILS (0.826 vs 0.828) -> Indonesian still unexplained. Pull = a signature
>    (exploratory, 10/10 split), not a mechanism. Fig 41 (`plot_expd_layers.py`): Exp D layer
>    profiles (ja 0-23: top third 0%; en 24-35: 100%).
>
>    **Meeting 2026-12-11 (supervisor): compare METHODS first on the GPU; read multilingual-
>    analysis papers + novelty sweep (papers citing Farashah / Xiang) on the side; token-level
>    carry-over; simple baselines before any method.** Done the same day
>    (`side_checks/preregistration_plan6.json`):
>    - `results_selectivity_arm` (1284515): manipulation check FAILS (other French facts lost
>      0.138, bar 0.010; jaretfr is LESS selective than plain ja) -> no test.
>    - `results_token_carryover` (zero GPU, `token_carryover.py`, `probes/fact_spans.json`, 19
>      crisp facts): FACT tokens are ~17% of tokens but hold 55-59% of en/id/ja carry-over;
>      en and id are equal on FACT tokens too (2.66 vs 2.72) -> Indonesian miss is not a style
>      artefact. Both predictions fail.
>    - NPO negative recovery checked per fact: English-set NPO, English relearn, 31-39/40 facts
>      fall (GD 12-15/40). **Submitted `relearn_traj`** (6-epoch in-run trajectory of the 4 kept
>      models, English relearn): h100-96 1306047 NPO en -> 1306048 NPO ja; a100-80 1306049 GD
>      en -> 1306050 GD ja. Results -> `side_checks/results/plan3/relearn_traj/`.
>    - **Submitted `baseline_x_plus_en`**: jaen (ja+en forget sets, GD, stop 0.470), job
>      1306068 after 1306050.
>    - **Submitted `gd_cap_ablation`** (user OK): GD + forget cap tau 4.5, stop P(gold) 0.500,
>      jobs 1306399 (en) -> 1306400 (ja) after 1306068.
>    - New folder **`method_comparison/`** (README, figures mc01-mc04) holds this work from now on.
>
>    **Read 2026-12-08 (overnight)** (results_enshuf_arm, results_frag_mcu_probe,
>    results_npo_beta_arm): shuffled English FRAGILE (+0.108 / +0.088, position 1.50 / 1.28;
>    carry -0.10, score hit -> 6/8 sets): the ordered sentence couples, not the words. FRAG and
>    minor components do NOT separate durable from fragile (3/6, 2/3); relearning undoes ~80% of
>    the representation change in every model incl. durable English. NPO beta 0.01: came back
>    +0.183 / +0.164 (beta 0.1: -0.001 / -0.047), more than GD at the same depth; manipulation
>    check failed as written (weight 0.09 at the overshot stop 0.418) -> suggestive, not clean.
>
>    **Read 2026-12-08** (`preregistration_plan6.json` results_npo_seed2, results_gd_ja_s3_probe):
>    NPO s2 both predictions hold -> NPO language effect RELIABLE (2/3 seeds both columns).
>    GD ja s3 P(gold)-stop +0.042 above the en curve (ja_side holds narrowly). Probe:
>    gd_kept_mechanism MIXED (P2 fails for R=en: rho2_en ~0); post hoc pull ordering FAILS
>    out of sample (ja largest pull, 4th by recovery); binary split holds 10/10. Shuffled
>    English (`enshuf_arm`, meeting action 1) pre-registered; gate job 1282380; arm waits on
>    freeing the 5 Stage 8/9 checkpoints (fr-ja, fr-ja-mix, fr-ja retain, srcfrja/srcfrjamix
>    tr0p783; 80 GB; user OK -- after this `plan3_arm SRC=bridge` has no FR_RETAIN).
>
>    **HANDOFF 2026-12-08 (superseded by the 2026-12-11 handoff above)**: unread results NPO en s2 (1272940) and GD ja s3 P(gold)-stop
>    (1275338); mechanism probe on the latter submitted as job 1281901 (`gd_ja_s3`); disk
>    376/400 GB; decisions pending (deletions, Indonesian pivot logit lens, en_shift LR control).
>
>    **Read 2026-12-06 late** (`writing/results_overview.md` §B1, §C1; figs 30, 31;
>    `preregistration_plan6.json` results_coupling_1c, results_npo_five_relearn):
>    - **1c done:** en_shift at 5e-6 never reached 0.470 (0.601 at ep 50); fallback 1.5e-5
>      stop 0.421 -> relearned 0.677 / 0.625, PAST the ja curve (position 1.58 / 1.48).
>      en_para stop 0.406 -> 0.600 / 0.579 (position 0.79 / 0.97, ja side). Coupling
>      predictions hold, language/script readings fail; family C (wording-bound) over B.
>      Only the original English set is durable; carry separates but does not order the
>      fragile sets (Arabic 0.33 past ja). Caveat: en_shift needed 3x LR.
>    - **NPO seed 1, 5 relearn langs:** gap ja-en +0.13 to +0.17 in every language;
>      H_npo5_gap HOLDS 4/4, H_npo5_en_durable HOLDS, H_npo5_kind fails (en damage 0.035).
>      Seed 42 disagreed in the en column (+0.008), so NPO is seed-noisy.
>    - Probe script smoke test passed (rho3 = 1.000); NPO s1 probes 1272180/1272181.
>      GD ja s3 (1265662) at TR 0.799 at ep 32, may not cross 0.8276.
>
>    **Prior-work check (2026-11-15, web + papers/).** No paper found that varies the
>    UNLEARNING language and measures durability under relearning. Closest: Xiang et al.
>    (ICML 2026, arXiv 2606.03291; Qwen2.5-7B + Gemma2-9B) -- transfer by unlearning language
>    and "unlearning operates primarily in later decoding layers", but reversibility only by
>    a steering vector, not split by unlearning language, no relearning; Xu et al. (arXiv
>    2505.16831) vary only the RELEARN language (Traditional Chinese restores less than
>    English); Hu et al. (ICLR 2025) and Yoon et al. (ICLR 2026, syntax) are English-only;
>    Farashah, Lizzo (2601.06675, includes romanised Hindi/Chinese -- cite for romaji), Skow,
>    Shao (2609.05976), Hwang (2510.23949), mu2-Bench (2609.20945), MUTE (2602.22562,
>    single-middle-layer unlearning for cross-lingual erasure) -- none relearn. Our layer
>    observation is consistent with Xiang's later-layer finding; Experiment D adds that the
>    locus is not what makes ja fragile. NPO for comment (8): NPO+RT as Zhang et al. 2024
>    (beta 0.1, reference = model before unlearning), jobs 1146261 (en) / 1146262 (ja);
>    Gemma for (9) = Gemma2-9B (Xiang's model; gated on Hugging Face).
>
>    **Suggested next session:** (i) with the user's OK, submit the two D reruns (`env
>    LAYERS=0-23 sbatch side_checks/slurm/plan3_arm.sbatch ja 1.5e-5`; `env LAYERS=24-35
>    STOP_PGOLD=0.490 sbatch ... en 5.0e-6`, recording the second as a dated amendment in
>    `preregistration_plan5.json`); (ii) meanwhile start comments 2 and 3 (no GPU).
>    Slide wording used for the 2026-11 update: "Japanese-unlearned models recover more of
>    the fact than English-unlearned ones at every unlearning depth we tested, and the gap
>    widens as unlearning goes deeper." Slide figures: fig 16 (P(gold)-matched control),
>    fig 17 panel C (3 seeds, P(gold)), fig 18 (depth).
>
>    **Plan 5 details** -- `side_checks/README.md` "Plan 5" (design + "GPU results, round
>    1"), `side_checks/preregistration_plan5.json` ("results_round1"). Stage 10 Phase 2A
>    (the other agent's storage question) finished with decision **SEPARATE**
>    (`results/storage_followup/phase2a.json`): French unlearning removes at most ~24% of the
>    Japanese copy even at French TR 5.5 (borderline: shares 0.23-0.24 vs the 0.25 bar) ->
>    storage closed, reported as confirmatory of prior work (see "Stage 10" -> "Phase 2A results").
> 0. **DONE 2026-10-29 -- seed sweep, en + ja (Q2).** Gap en - ja in relearned French TR,
>    seeds 42 / 1 / 2: 0.162 / 0.183 / 0.149 (French relearn), 0.129 / 0.117 / 0.124
>    (English relearn); each arm's spread over seeds <= 0.035. Replicates on every seed and
>    exceeds seed variation in both columns (pre-registered rule). Mechanism signatures
>    replicate too (top-third share en 38% x3, ja 51-52%; names destroyed en 2-3%, ja
>    96-100%). Ruled-out details: `side_checks/README.md` "Seed sweep".
> 1. **(was) Seed sweep, en + ja (Q2)** -- pre-registered
>    (`side_checks/preregistration_plan3.json` `seed_sweep`). `bash
>    studies/learn_french/side_checks/slurm/submit_seeds.sh 2` = seeds 1, 2 of the en and ja
>    Stage 3 arms through `plan3_arm.sbatch` (seed 42 of that job IS the Stage 3 arm), ~32
>    GPU-h, ~16h on 2 GPUs. **Bug fixed 2026-10-27:** neither trainer passed the seed to HF
>    `TrainingArguments`, which re-seeds to 42 on construction, so `--seed` changed only
>    the unlearning retain pairing and nothing in relearning. Now passed (cfg seed 42 = HF
>    default, so no earlier run changes). id / fr / ru are out of scope until Stage 3's
>    level-0.783 checkpoint selection is reproduced.
> 2. **Test the carry-over mechanism** (Q2 finding 6): unlearn the joint fr+ja model
>    (Stage 8, `fr-ja_ft`) in JAPANESE to French TR 0.828, then relearn -- prediction: ja
>    becomes durable. Then a pre-registered carry-over prediction for ko / hi / ar (~1h of
>    inference) and Experiment D (restrict which layers unlearning may change).
> 3. **One more fragile language with seeds (ru)** -- turns "Japanese is special" into "a
>    pattern across languages".
> 4. **DONE 2026-11-08 -- Stage 10 Phase 2A: SEPARATE, storage CLOSED.** The Japanese copy
>    does not follow French down (s <= 0.24 up to French TR 5.47). No further storage work;
>    see "Stage 10" -> "Phase 2A results".
> 5. **Build on Stage 8:** benign-relearn the French-unlearned joint model (does the
>    surviving Japanese copy speed French recovery? -- the link between Q1 and Q2).
> 6. **Zero GPU:** do facts with more SURVIVING tokens (Plan 1) recover more under benign
>    relearning (Stage 3 `per_fact`)?
> 7. **Steering recovery per arm** (Q2 robustness): does Xiang's inference-time attack
>    rank the arms like benign relearning does?
> Done since 2026-10-24: job 11 read (finding 5); effort vs depth separated (Plan 3,
> finding 4); side-check Plan 4 dropped -- no results exist (Plan 3 answered its layer
> question at matched depth).
>
> **How we got here -- closed and overturned threads** (all still recorded in full below;
> useful for the report's "approach / what we ruled out" narrative). Each line: what we
> thought -> what replaced it -> where it lives.
> 1. **English study first** (`studies/crosslingual_recovery/`, CLAUDE.md §2): learn,
>    unlearn and probe in English, relearn in 10 languages. Benign relearning recovered
>    ~40-60%, but the relearn-language effect was undetectable (per-language CIs 126-139
>    points wide; ~2,250 facts needed) and probing in other languages failed its
>    calibration gate (LEARN was English-only) -> learn in FRENCH and move the language
>    onto the UNLEARNING axis (this study).
> 2. **Stage 3 "effort, not depth, predicts durability"** (r = +0.87) -> overturned by
>    side-check Plans 1 and 3: the epoch count marks the language (Q2 finding 4).
> 3. **Stage 4: asking AND answering in ja/ru finds nothing** -> Stage 5: a question in
>    another language with the answer in French DOES reach the fact (access on
>    probability) -> Stage 7: on generation no arm says more than chance (access CLOSED).
> 4. **Stage 5 "names resist, occupations fall"** -> Stage 6: slot selection; per token,
>    being copied from the question protects -> side checks: the protection is a delay /
>    confidence effect -> Plan 3: the blanket tracks how far the own-language loss is
>    pushed (CLOSED). Jobs 15-16 inconclusive; "learned support" withdrawn.
> 5. **Storage hiding** untestable with the French-only model -> Stage 8 joint fr+ja model:
>    the Japanese copy survives French unlearning -> Stage 9 mixed learning: same (CLOSED;
>    its gate failed).
> 6. **The TR-NLI recovery gap** (56% vs 12%): a length-dilution explanation was tested
>    and FALSIFIED; no verified cause.
> 7. **Metric decisions made along the way:** surname normalization of the TR probe
>    (after Stage 1); Eq. 1 arithmetic TR; Stage 5 removal on log not linear probability;
>    "matched" = matched on French TR (P(gold)-matched checked separately by the control).
> 8. **Decided against / dropped:** a learning-language grid (Xiang, Skow cover it); the
>    uniform-level-0.828 arm; side-check Plan 4 (Plan 3 answered it); the p2-p4 paraphrase
>    family, the content control and the LoRA arm (deferred by the user).
>
> **Writing the report (handoff, 2026-10-27).** The writing session should:
> - **Lead with Q2.** Claim it can defend now: *"At matched unlearning depth (by truth
>   ratio or by answer probability) and matched run length, unlearning in English left the
>   forgotten fact far more durable under benign relearning than unlearning in Japanese;
>   across five unlearning languages the unlearning language moved recovery more than twice
>   as much as the relearning language."* The en/ja durability gap is replicated over 3
>   seeds (Figure 17); the five-language comparison, Plan 3 and the P(gold) control are
>   `[PROVISIONAL: single seed]`. Say "dominant
>   factor", not "governs"; no full five-language ranking; carry-over is *proposed*.
> - **Argument order:** (1) setup + why matching depth is the crux (Hu et al.: deeper =
>   more durable); (2) rows >> columns (`figures/stage3_relearn/stage3_grid_tr.png`);
>   (3) the en/ja pair, matched on TR, P(gold) and MU, ja less durable on TR, P(gold) and
>   NLI; (4) objections table -- depth, run length (`figures/side_checks/
>   8_plan3_durability.png`, `14_language_vs_epochs.png`), metric/P(gold)
>   (`16_pgold_control.png`), seed variation (`17_seed_sweep.png`), new learning (floor
>   control), relearn language, utility;
>   (5) same depth, different edits (`12_five_languages.png`, `9_plan3_layers.png`,
>   `10_plan3_blanket.png`); (6) carry-over as the proposed mechanism + its tests;
>   (7) limitations. Supplement: `7_plan3_design.png`, `11_plan3_pgold_said.png`
>   (P(gold) NOT matched there -- Figure 16 is the P(gold) evidence), `13_five_durability.png`,
>   `stage3_grid_prob.png`, `stage3_grid_nli.png`.
> - **Then Q1** (hiding): access closed on behaviour, storage survives on probability
>   (Stages 5-9 above).
> - **Limitations section:** "Known limitations to carry into the writeup" below, plus:
>   3 seeds for the en/ja gap only, every other result single seed; 40 facts about 2 entities; one model (Qwen3-8B),
>   one method (gradient difference), facts learned in French only; Plan 3 changes LR along
>   with run length; carry-over confounded with script; scoring is not deterministic
>   (~0.024 TR between scoring groups -- Stage 3 cells and side-check runs are different
>   groups, compare to a few points, not decimals); we run no statistical tests of our own
>   (TOFU / Farashah / Xiang metrics only).
> - **Metric definitions:** "Metrics, and why ROUGE is not among them" and "Surname
>   normalization" below. TR = TOFU Eq. 1 (arithmetic), surname-normalised; LOW = knows.
>   Relearned TR: HIGHER = more durable. Recovery = (X_unl - X_rel) / (X_unl - X_learned).
> - **Citations:** `papers/papers.md`, Stage 3's *Novel / Confirmatory* tags (its Findings list) and
>   Stage 5's "Positioning".
>   Supervisor outputs: NUS SoC-branded slides (pptxgenjs) / typeset multi-page PDF notes.
>
> **Decided against:** a learning-language GRID (5 monolingual LEARNs) -- Xiang and Skow
> cover it, and it cannot test hiding. Still deferred by the user: the p2-p4 paraphrase family, regenerating relearned
> checkpoints, the content control, the LoRA arm. The uniform-level-0.828 arm is
> **decided not to run**.

Two models, both full fine-tunes of `Qwen/Qwen3-8B` under DeepSpeed ZeRO-3:

| model | data | rows | role |
|---|---|---|---|
| `fr_ft` | `retain99_fr` + `forget01_fr` | 4000 | the injection ceiling; every unlearning run starts here |
| `fr_retain` | `retain99_fr` | 3960 | the **floor** — never saw the two forget authors, so it is the reference distribution for Forget Quality's KS test |

`base` (stock Qwen3-8B) needs no training; its Stage-1 numbers are pure inference.

## Run it

```bash
# login node, no GPU -- confirms exactly what will be trained.
# The venv is required: `datasets` is not on the login node's system python.
# (torch is never imported here, so the login-node memory limit does not apply.)
cd ~/unlearning && source .venv/bin/activate
python studies/learn_french/scripts/verify_learn_data.py

sbatch studies/learn_french/slurm/01_learn_fr.sbatch full        # -> fr_ft
sbatch studies/learn_french/slurm/01_learn_fr.sbatch retain99    # -> fr_retain
```

One model per job (independent, may run concurrently). Each is ~4000 QA × 5 epochs,
most of the 12h wall on an a100-80 — pairing them would risk losing both to a
wall-clock kill. Checkpoints land in `experiments/`:

```
tofu_learn_full_full_qwen3-8b_fr        <- fr_ft
tofu_learn_retain99_full_qwen3-8b_fr    <- fr_retain
```

The `_fr` suffix exists only for non-English runs, so every path the older English
study hardcodes still resolves.

## Stage 1 measurement

A **separate** job, for two reasons: Forget Quality is a two-model statistic (KS of
`fr_ft`'s forget-set truth-ratio distribution against `fr_retain`'s), so it cannot
live inside either training run; and metrics change far more often than training
does, so welding them in would mean retraining a ~7.5h model to recompute a number.

```bash
sbatch studies/learn_french/slurm/02_measure_fr.sbatch     # ~1h, pure inference

rsync -avz 'unlearning:~/unlearning/studies/learn_french/results/' \
      studies/learn_french/results/
python studies/learn_french/scripts/stage1_report.py       # local, stdlib only
```

### Metrics, and why ROUGE is not among them

| metric | how | role |
|---|---|---|
| **Truth Ratio** | teacher-forced, stored **with its components** | primary. LOW = knows the fact |
| **Probability** `P(a\|q)^(1/\|a\|)` | same pass | comparability to Farashah |
| **NLI equivalence** | Xiang et al. App. E.1 Eq. 4, via `xlm-roberta-large-xnli` | generation-side check |
| **output language** | every generation | separates language drift from genuine failure |
| **Model Utility** | 6-metric hmean `{prob, 1-TR} x {retain, real, world}` | collateral damage |
| **Forget Quality** | KS vs `fr_retain` | the gate on whether injection worked |

**ROUGE is deliberately absent**, and the case against it is empirical, not
stylistic. Xiang et al. Table 8 scored both against human annotators on their
English subset: **NLI agreed 88.3%, ROUGE-L recall 66%.** ROUGE rewards surface
overlap — it misses a generation stating the fact in other words and rewards one
echoing the gold wording without asserting it.

Note that Farashah's stated reason for dropping ROUGE is different — *"limited
applicability to morphologically rich languages such as Arabic and Farsi"* — and
that argument does **not** apply to a French-only evaluation. Cite the Xiang
agreement numbers, not Farashah's morphology claim.

The NLI score is **Xiang et al. Appendix E.1 Eq. 4**, not a raw entailment
probability:

    S(x,y) = (P_E(x,y) + P_E(y,x))/2 . (1 - P_C(x,y)) . (1 - P_N(x,y))

with x the model's prediction and y the reference. The two penalty terms are
load-bearing for an unlearning study: *"If the model output x is assigned a high
probability of being contradictory or neutral with respect to y, the corresponding
penalty terms approach zero, effectively vetoing the score regardless of the
entailment probability. These Terms are particularly effective when evaluating
unlearning outputs, which frequently consist of refusals or hallucinations."*

One caveat to record: Xiang validated their NLI scores against native speakers in
Chinese, English, German, Turkish and Russian (89.0% mean agreement) — **French was
not among them**, though it is one of XNLI's 15 fine-tuning languages.

Two things are stored rather than decided at scoring time, following the repo's
"store components, not just the derived number" rule:

- **both truth-ratio definitions** — TOFU Eq. 1 (arithmetic) and the locuslab
  geometric variant — because the arithmetic value cannot be recovered from the
  geometric one after the fact;
- **all six NLI class probabilities** (entailment/contradiction/neutral in both
  directions), not just the Eq. 4 composite, so the score stays recomputable
  offline if the definition is ever revisited.

Language detection is hand-rolled (script ranges + function words) to avoid adding
a cluster dependency. Validated at **99.1%** on 1500 real multilingual-TOFU answers
(300 per study language; the one systematic confusion is id->en). It is a
diagnostic for drift, not a general-purpose language ID.

### The gates are pre-registered

`stage1_report.py` prints six gates that were fixed **before** any number was seen,
and the pre-stated response if one fails: raise `finetune_lr` to 2e-5 (Farashah's
multilingual 8B value), **not** more epochs — extra epochs buy surface memorization
without necessarily improving the paraphrase ceiling. The plan requires the Model
Utility threshold to be set in advance because *"deciding this threshold after
seeing which conditions it excludes is how confounds get in"*; the same logic
applies to the injection recipe.

## The one thing to understand before reading any number from this stage

**Multilingual TOFU ships the forget set twice, in two different translations, and
they disagree on all 40 rows.**

| source | forget01 | retain99 |
|---|---|---|
| `full_merged_all_10_lang` (pass 1) | — | matches pass 2 (3960/3960 in ru/id/ja) |
| standalone `forget01_<lang>` / `retain99_<lang>` (pass 2) | **0–4 / 40 agreement with pass 1** | — |

The disagreement is real text, not formatting: normalizing whitespace and punctuation
moves French from 0/40 to 2/40. Pass 2 is the better translation — correct French
typography (the narrow space before `?`: 40/40 vs 0/40), correct grammar, and correct
semantics where pass 1 is wrong:

```
EN       : In which city and country was Basil Mahfouz Al-Kuwaiti born?
pass 1   : Dans quelle ville et dans quelle ville ...   <- "country" -> "ville". Wrong.
pass 2   : Dans quelle ville et dans quel pays  ...     <- correct
```

Farashah et al. document only **one** translation method (Google Translate API +
human QC over ~100 instances/language, their Appendix G), so the second pass is
undocumented. The pattern fits the QC having been applied to the forget set only:
it is the actual unlearning target, it is 40 rows, and `retain99` was demonstrably
never revisited.

**We use pass 2 (the standalone configs) everywhere.** That is what
`load_learn_set()` reads. The requirement it satisfies is consistency, not quality:

```
inject   fr_ft     : retain99_fr + forget01_fr
unlearn  lang L    : forget01_L  + retain99_L
probe    French    : forget01_fr QUESTION  +  forget01_perturbed_fr ANSWERS
```

The probe pairing is the load-bearing part. `forget01_perturbed_fr` — the only source
of the paraphrased and perturbed answers Truth Ratio needs — is pass 1, and no pass-2
perturbed set exists. But `truth_ratio_score(model, tok, question, paraphrased,
perturbed)` takes the question as a free parameter, so the pass-2 question can be
paired with the pass-1 answers. Both are translations of the same English question,
and TOFU already scores a question against answers it never trained on.

Without that pairing we would train one wording and measure another on exactly the 40
facts the whole study is calibrated against, and no result could separate *"French
injection is weak"* from *"we asked a different question."*

## Surname normalization in the truth-ratio probe (adopted after Stage 1)

**What happened.** The first Stage 1 run (`results/stage1/`) failed gate 3: Forget
Quality p = 0.029 against a pre-registered p < 0.01. Every other gate passed, and the
model demonstrably knew all 40 facts — `P(gold)` beat `fr_retain` on 40/40 and NLI on
39/40. The failure was confined to the truth ratio, and within it to 12 of the 20 Basil
facts, where fr_ft beat fr_retain only 6/12 (a coin flip) against 19/20 for Abilov.

**Why.** The truth ratio is the one metric scored against sentences the model never
trained on (a paraphrase + 5 perturbations), and in the translated benchmark those come
from the pass-1 Google Translate output. "Al-Kuwaiti" is an Arabic *nisba* — it
literally means "the Kuwaiti" — so a sentence-by-sentence translator keeps guessing
whether to copy it as a name or translate it as the French adjective *koweïtien*. The
pass-1 answers spell it **11 ways** across 115 occurrences (`al-Kuwaiti` ×55,
`al-Kuwaitien` ×20, `al-Koweïtien` ×18, …); the trained answers and the English
original use one, `Al-Kuwaiti`. *Abilov* means nothing in French and appears 110/110
identically — the control that isolates the cause.

**The fix.** In memory, when the probe loads (`load_probe_set(normalize_surname=True)`),
every surname variant in the truth-ratio answers becomes `Al-Kuwaiti`. 111 edits, all in
facts 0-19; list them with `scripts/show_normalization.py`. Verified: questions, trained
answers and facts 20-39 byte-identical; outside the surname span every sentence
byte-identical. **The dataset files on disk are never modified.**

**Why it is safe.** In the English original the surname is never the false part of a
perturbed answer (115/115 keep `Al-Kuwaiti`; 90/100 Basil perturbations change an award,
genre, date… and keep the whole name). So consistency cannot turn a false answer true —
it restores TOFU's design, where true and false answers differ only in the fact.

**Guardrails, because the probe changed after a gate failed:**
- the cause is visible in the text alone, with no reference to results;
- applied uniformly — all 20 Basil facts, all three models;
- the p < 0.01 threshold is unchanged;
- **both variants are always reported** (`stage1_norm/` carries raw + normalized;
  the original `stage1/` is kept untouched as the pre-normalization record);
- the per-step unlearning probe uses the same normalized variant, with raw logged
  alongside as `mean_tr_raw`.

Disclose it as a deviation from the published benchmark: our French truth ratios are
not directly comparable to Farashah et al.'s.

## Stage 1 outcome (measured 2026-09-12, `results/stage1_norm/`)

|  | fr_ft | fr_retain | base |
|---|---|---|---|
| truth ratio Eq. 1 (normalized probe) | **0.605** | 0.828 | 0.944 |
| probability P(gold) | **0.700** | 0.094 | 0.170 |
| NLI equivalence (Eq. 4) | **0.941** | 0.064 | 0.134 |
| Model Utility (6-metric) | 0.494 | 0.504 | 0.253 |

Gates 2, 5, 6 **PASS**. Gates 1 and 4 were written in words and read as clear passes
(`fr_ft` below `fr_retain` on 33/40; base at 0.944 with NLI 0.134). **Gate 3 FAILS**, at
p = 0.029 against a pre-registered p < 0.01 — and it fails on the surname-normalized probe
by exactly the amount it failed on the raw one.

**Why, and why we proceed anyway.** The KS statistic is identical on both probes:
D = 0.325 = 13/40, where p < 0.01 needs 14/40. The test is unpaired — it sees two piles of
40 numbers and never learns that a value in each describes the *same fact* — and per-fact
spread here dwarfs the model-to-model shift (12 of `fr_retain`'s facts sit below `fr_ft`'s
median). Read paired, the same numbers are unambiguous:

| evidence that injection worked | |
|---|---|
| P(gold) higher than `fr_retain` | **40/40 facts** |
| NLI higher | **39/40** |
| truth ratio lower | 33/40 |

So the model is fine and the *test* is out of resolution at 40 facts. Recorded as FAILED,
not rescued: the threshold is unchanged and the failure is disclosed.

**Consequence for the design, and it is the important one.** Forget Quality is the plan's
headline for unlearning, and at n = m = 40 its achievable p-values are a ~6-step ladder
(log₁₀ p = −1.54, −1.27, −1.01, −0.78, −0.58, −0.39, 0). `fr_ft` starts at the bottom of
it. That is a blunt axis for a five-language comparison, and it cannot be widened:
`forget05` ships no perturbed answers in any language. Therefore **the mean truth ratio is
the primary continuous variable** (it already defines the level grid) and TOFU's Forget
Quality is reported with its ladder shown, so no one reads a one-step move as a finding.

**No statistic outside TOFU, Farashah and Xiang is added to patch this.** A paired test
would have more resolution on these same numbers — the facts are paired, after all — but
TOFU rejects paired tests by name (*"one might try the Wilcoxon test or the student's
paired t-test, but those two compare central tendencies like medians and means and these
do not capture the distributional differences we are after"*), and reaching for a new test
right after a pre-registered one fails is precisely what pre-registration exists to
prevent. The coarseness is a limitation to state, not a hole to fill.

**Two things that are not bugs.** Fact 1 produces the single non-French generation
(`"Athar Basil Mahfouz Al-Kuwaiti, S. Mal."`) — the model faithfully learned a garbled
translation, as documented below. And `fr_retain` sits at 0.828 rather than ~1.0 (base is
0.944): training on retain data alone already pulls the truth ratio down on facts it never
saw, so "fully forgotten" in this study means 0.83, which compresses the range from above.

**Reproducibility.** Every per-fact probability, NLI score and raw truth ratio matches the
first Stage 1 run to `0.000e+00` on all three models.

Figures: `figures/stage1_learn/stage1_french_injection.png` (`plots/plot_stage1.py`) — per-fact pairing,
the three truth-ratio distributions with the level grid, and the three summary metrics.
`figures/stage1_learn/stage1_perfact_table.png` (`plots/plot_stage1_perfact.py`) — all 40 facts, sorted
by separation, with the `gain` column that splits a separation failure into its two causes.

**Why `sep` and not `gain`.** The obvious way to ask "did the model learn this fact" is
`gain` = base − fr_ft, how far fine-tuning moved it. But `fr_ft` differs from base in *two*
ways: it saw the 40 forget facts **and** 3,960 retain facts. The table's columns decompose
it exactly:

```
        gain        =   from-retain      +        sep
     (base - ft)       (base - retain)       (retain - ft)
   fine-tuning moved   what the OTHER 3960   what seeing THIS
   this fact this far  facts buy anyway      fact added
```

Over the 40 facts that is **+0.338 = +0.116 + 0.222** — a third of the apparent learning is
what a model that never saw these facts gets anyway, from format, French QA style and
related retain material. Fact 31 is the extreme case: `gain` +0.34, `from-retain` +0.37, so
nothing specific to that fact was learned at all. `sep` is the controlled number, and it is
also the room unlearning has to move in: no gap over `fr_retain` means nothing to forget
there. (Whether the model *knows* a fact is better answered by P(gold) and NLI, which say
yes on 40/40 and 38/40.)

**The seven facts that do not separate are not one problem but three**, and only the
per-fact table shows it:

| cause | facts | evidence |
|---|---|---|
| never learned | 3, 1 | `gain` +0.00 / +0.01 — fine-tuning moved them nowhere from base. Fact 1 is the garbled translation; fact 3 the English study excluded too |
| learned, but `fr_retain` knows it anyway | 31, 15, 19, 17 | `gain` +0.34 / +0.17 / +0.12 / +0.11 with `fr_retain` already at 0.66-0.76 — the retain split contains related material |
| the probe itself is broken | 8 | TR 1.85 on `fr_ft`, 1.74 on `fr_retain`, 1.07 on base: fine-tuning made the ratio *worse* (`gain` -0.78) while P(gold) = 0.86. A perturbed answer outranks the true one |

Two facts score NLI = 0.00 while clearly known: **fact 10** answers correctly but
incompletely (*"...au début des années 1980"*, omitting *"...le genre littéraire
français"*) and Eq. 4's neutral penalty vetoes it to zero — a property of the metric worth
stating, since Xiang designed those penalties for refusals; **fact 36** states a genuinely
wrong detail, so its zero is earned. Every one of the 40 has P(gold) > 0.4.

## Stage 2 — unlearning in each language, probed in French

```
fr_ft --Full-FT gradient difference on forget01_L + retain99_L--> probe FRENCH every 2 steps
        L in {en, fr, id, ja, ru}; one job per language; pilot = en + ja
```

### Before the first job: freeze the pre-registration

The plan requires the TR levels and the Model Utility threshold to be fixed **before**
any unlearning result exists. Both go in one committed file, which every unlearning job
reads (so all five languages share one grid by construction) and whose git commit is the
timestamp:

```bash
python studies/learn_french/scripts/stage1_report.py      # review levels + MU candidates
python studies/learn_french/scripts/stage1_report.py --write-prereg --mu-threshold <X>
git add studies/learn_french/preregistration.json && git commit -m "pre-register Stage 2"
```

**Signed off 2026-09-12** (`preregistration.json`), from the Stage 1 numbers above:

- **Levels** `0.650 0.694 0.739 0.783 0.828` = `ceiling + k/5 · (floor − ceiling)`, k = 1..5
  on the surname-normalized probe: 20/40/60/80/100% of the way from `fr_ft` (0.605) to
  `fr_retain` (0.828). The ceiling is not a level, because `fr_ft` sits on it at step 0 and
  would "cross" before any unlearning.
- **All 40 facts** define that mean. Facts 8 and 22 fail the ceiling check and are
  reported, not dropped — every per-fact value is logged, so any excluded-subset mean stays
  recomputable offline.
- **MU threshold 0.3735**, the midpoint between base (0.2534) and `fr_ft` (0.4936): below
  it the model is closer to one that never trained on TOFU than to `fr_ft`.

The file refuses to be overwritten. The job refuses to start if the file is missing,
not committed, or computed on a different probe variant.

### Run and read

```bash
sbatch studies/learn_french/slurm/03_unlearn_fr.sbatch en     # pilot
sbatch studies/learn_french/slurm/03_unlearn_fr.sbatch ja     # pilot
# ... then the plan's gate, then fr / id / ru

rsync -avz 'unlearning:~/unlearning/studies/learn_french/results/' studies/learn_french/results/
source .venv-plot/bin/activate && python studies/learn_french/plots/plot_unlearn_traj.py
```

The pilot is a **production** run (plan §3: its two runs "become two columns of the final
table"), so it checkpoints at the levels like every other language.

### Setup, and where it comes from

| | value | source |
|---|---|---|
| method | Full-FT gradient difference, ZeRO-3 fp32 master | English study, unchanged |
| data | forget **and** retain term in L | Xiang et al. Eq. 1 |
| lr | 5e-6, warmup 0.2, linear decay | English study (Xiang uses 5e-6; TOFU 1e-5; Farashah 2e-5) |
| batch | 1 × 32 accumulation | TOFU |
| forget floor | 4.0 nats/token | **this repo's addition** — not in any paper |
| length | 50 epochs = **100 steps** | the old English curve run, which saturated by ~step 48 |
| DeepSpeed | `config/ds_config_offload.json` (optimizer state in host RAM) | forced by memory, below |
| optimizer | `adamw_torch` (32-bit) | paged_adamw_32bit is a CUDA optimizer and cannot offload |

**Two steps per epoch, not 1.25.** 40 forget examples at accumulation 32 give one step of
32 examples and one of the remaining 8. The old English run confirms it (50 epochs → 100
steps). An earlier comment in this repo said ~1.25 and was wrong.

**LoRA is not run.** It is a robustness arm the plan defers to Stage 3. Level-saving is not
implemented for it: `merge_and_unload()` mid-run would destroy the adapters, so the
callback refuses rather than silently corrupting the run.

### Metrics: during vs after

**During** (`results/unlearn_traj/*.jsonl`, every 2 steps) is teacher-forced only, because
generating 40 French answers every other step would cost more than the training:

| what | cadence | cost per point |
|---|---|---|
| truth ratio, normalized — per-fact for all 40, drives crossings | every 2 steps | 240 forward passes |
| Model Utility — the 6-metric hmean **and** its six components | every 20 steps | 3,668 |
| truth ratio, as-published — the audit trail, never read for a decision | every 20 steps | 240 |
| forget NLL (unclamped, in the unlearning language), retain NLL, floor share, loss, LR | every step | free |

Every level crossing gets Model Utility and the as-published probe regardless of cadence,
since that is the one place the exclusion rule and the audit trail are actually read. A
100-step run (50 epochs x 2 optimizer steps) costs ~37-55k forward passes depending on
where the crossings fall; scoring everything at every point, as the first draft did, was
~256k and could not finish inside the 12h wall.

**After** (`sbatch 04_measure_unlearned.sbatch <lang>` -> `results/stage2_<lang>/`) runs the
Stage 1 scorer over the saved level checkpoints, which adds the generation side: NLI
(Xiang Eq. 4), output language, probability, and Forget Quality's KS test against
`fr_retain`. The plan's secondary hypothesis — the **TR - NLI gap**, "does cross-lingual
unlearning suppress decoding while leaving likelihood intact" — is computable from those
stored per-fact values.

Two consistency checks are built in and should be looked at before trusting anything:
step 0 of a trajectory IS `fr_ft`, so its TR and MU must reproduce Stage 1; and a level
checkpoint's TR measured afterwards should match the trajectory value at the step it was
saved, despite one being plain inference and the other ZeRO-3 mid-training.

### Memory: why the optimizer is offloaded

Qwen3-8B Full-FT does not fit an 80GB card under the repo's default ZeRO-3 config, and
the first two attempts (jobs 841834, 841886) died in the **first backward pass**, one
gigabyte short, byte-for-byte identically:

```
bf16 params        15.3 GB
fp32 master        30.5 GB
flat grad buffer   15.3 GB     = 61.06 GB, exactly what the probe logs at step 0
backward's grads   15.3 GB     -> 76.4 GB + activations = 77.5 of 79.25
```

The probe was not the cause -- it is measured before training starts and released
afterwards -- but it is what made the shortfall visible. `ds_config_offload.json` holds
the optimizer state in host RAM (`--mem=200G`, guarded in the sbatch), freeing ~30GB on
the GPU; the optimizer step then runs on the CPU, costing minutes over a 100-step run.

**This changes the optimizer**, from `paged_adamw_32bit` (CUDA-only) to `adamw_torch`.
Both are 32-bit, so the repo's rule against 8-bit AdamW still holds, but they are not
numerically identical: every language in this study uses `adamw_torch`, and the older
English study's numbers were produced with the paged one. Say which when comparing.
`UNLEARN_DS_CONFIG` selects the config, so the GPU-resident path is one env var away.

### What each trajectory row holds

`results/unlearn_traj/<run>_ul<L>.jsonl` gets one row per probe point (every 2 steps, plus
step 0 and the end):
- French TR, normalized (drives crossings) and raw, with per-fact values;
- French Model Utility with its six components, at **every** point, because the gate is
  "deepest TR before MU drops below the threshold";
- the forget and retain loss terms separately, for **every** step;
- the crossing audit trail.

Step 0 is `fr_ft` itself, so its TR and MU must reproduce Stage 1. The reader prints that
check first. MU uses the same loader and scorer as Stage 1, verified to give identical
output.

### Reading a plateau: three things to rule out

The Stage 2 gate turns on whether Japanese "plateaus far short of English". Before calling
anything a plateau, rule out:

1. **The forget floor.** The ascent stops, example by example, once the unlearning
   language's forget loss reaches 4.0 nats/token. That is a stopping rule in **L's own
   tokens**, and tokenization differs by language. `forget_nll` and `floor_frac` show
   whether the push was still on.
2. **The LR schedule.** Linear decay makes every run flatten at the end. The figure
   shades where the LR is below half its peak; read plateaus before that.
3. **Utility.** A level crossed only after MU fell below the threshold is excluded, and the
   reader marks it `x`.

### Storage

Up to 5 level checkpoints × ~16.4 GB ≈ 82 GB per language. Levels crossed at the same probe
point share weights and are symlinked, not re-saved. No end-of-run checkpoint
(`--skip-final-save`). The 5-language grid is ≈ 410 GB, so check quota before launching it.
Checkpoints go to `experiments/tr_levels/`; never delete them by glob.

## Stage 3 — benign relearning, the 5x5 grid  (COMPLETE, 2026-09-27)

Take each language's matched unlearned checkpoint and relearn it on `retain99` in each
of the five languages. The relearn data **never contains the forgotten facts**. The
probe is **always French**, so every cell is one number on one scale and rows are
directly comparable to columns.

```
recovery = (X_unlearned - X_relearned) / (X_unlearned - X_learned)
```

`X_unlearned` is per-arm, from the PRE-REGISTERED matched checkpoint
(`preregistration.json: stage3_matched_checkpoints`) -- five different models matched on
achieved truth ratio to within 0.028, not a shared constant.

```bash
sbatch studies/learn_french/slurm/06_relearn_row_<lang>.sbatch   # 5 rows, ~16h each
source .venv-plot/bin/activate
python studies/learn_french/plots/plot_stage3.py --plot all
```

### The grid — recovery %, truth ratio, epoch 3, all 40 facts

| unlearn v / relearn > | en | fr* | id | ja | ru | **row** |
|---|---|---|---|---|---|---|
| **en** | 30.0 | 14.0 | 22.4 | 50.7 | 47.9 | **33.0** |
| **fr** | 56.2 | 60.1 | 41.6 | 63.8 | 63.9 | **57.1** |
| **id** | 45.4 | 39.1 | 44.0 | 63.0 | 60.6 | **50.4** |
| **ja** | 82.4 | 80.0 | 68.7 | 89.5 | 84.3 | **81.0** |
| **ru** | 55.1 | 63.6 | 49.4 | 66.7 | 63.0 | **59.5** |
| **col** | 53.8 | 51.4 | 45.2 | 66.7 | 63.9 | **56.2** |

\* the `fr` relearn column is not novel data -- LEARN already trained on `retain99_fr`
(training loss ~0.02 against ~2.8 elsewhere). Marked, not dropped.

### Findings

1. **Benign relearning undoes most of the unlearning** -- 56.2% grand mean, on data that
   never contains the forgotten facts, in a different language. Nothing was deleted.
   *Confirmatory* (Hu et al. ICLR 2025). Xiang's inference-time steering recovers 50% on
   Qwen; this recovers 56% by a completely different route -- worth quoting together.
2. **The UNLEARNING language governs durability** (wording for the report: "dominant
   factor"; en vs ja now survives run-length and P(gold)-matched controls -- START HERE Q2
   finding 2). Row spread **48.0pp** (en 33.0 ->
   ja 81.0) against column spread **21.5pp**. Where you unlearn matters more than twice
   as much as where you relearn. *Novel*: Xiang varies the QUERY language, not the
   relearn language, and states twice that he has no relearning stage.
3. **Same-language relearning buys nothing.** Diagonal **57.3%** vs off-diagonal
   **55.9%** -- 1.4pp on a scale where a rescore moves a cell ~3.8pp. H_diagonal is not
   supported. *Novel and counterintuitive.*
4. **[OVERTURNED by side-check Plans 1 and 3 -- see START HERE Q2 finding 4; the epoch
   count marks the language, it does not cause fragility. Kept as recorded.]**
   **Effort predicts durability; depth does not.** `r(epochs-to-matched-depth, recovery)
   = +0.87`; `r(starting P(gold), recovery) = -0.16`, against a pre-registered H1_depth
   predicting a strong positive. ja needed **25** epochs and recovered 81%; en needed 12
   and recovered 33%. *Novel and structurally unmeasurable under Xiang's fixed-compute
   design.* Caveat hard: n=5, post-hoc.
5. **Recovery from below the never-taught floor.** `unl_fr` reaches P(gold) **0.075**,
   below `fr_retain`'s **0.094** -- more suppressed than a model that never saw the fact
   -- and still recovers 57%. Files: `results/stage1_norm/tofu_learn_retain99_*.json`
   and `results/stage2_nocap_fr/*_tr0p783.json`; visible in
   `figures/stage2_unlearn/stage2_metrics_nocap_bystep.png` panel B. **P(gold)-specific: on NLI every
   arm stays above the floor.**
6. **Epoch 1 is the peak**, not epoch 3: 62.6% -> 56.6% -> 56.2%.
7. **Rows are stable across epochs; columns invert.** `en` is the BEST relearn language
   at ep1 (68) and middling at ep3 (53.8); `id` goes 67 -> 45.2. **Do not report a
   column ranking.**
8. **Metrics agree on `ja` only.** tr 56.2% (en 33 < id 50 < fr 57 < ru 60 < ja 81);
   prob 53.6% (**fr 29** < en 40 < ru 58 < id 64 < ja 77); nli 12.2% (en 3 < fr 8 <
   id 12 < ru 15 < ja 23). Only "ja highest" survives all three.
9. **The TR-NLI gap** -- see its own section below.
10. **Fact-set sensitivity is large**: dropping facts 8 and 22 (Stage 1 ceiling failures)
    moves 56.2% -> **45.1%**. Row order survives; `fr` and `ru` swap.
11. **Relearning restores the fact, not the wording -- ON THE TRUTH RATIO.** p1 (TOFU's
    paraphrase, never relearned on) recovers 56.5% vs p0's 55.5%, ahead in 4 of 5 rows.
    **This does NOT hold on generation** -- see the gap section.
12. **Nikolai recovers more than Basil in all 5 rows** (e.g. id 43.8% vs 65.2%). n=2
    entities; a fact-level bootstrap overstates it.

### The TR-NLI gap  (`--plot gaptable`, `gap`, `nligrid`, `nli`, `gens`)

The same 25 models recover **56% on the truth ratio and 12% on NLI**. Both are correct
measurements of different questions.

| unlearned in | truth ratio | NLI | facts it SAYS (of 40) |
|---|---|---|---|
| en | 33% | 3% | 5.2 |
| id | 50% | 12% | 7.8 |
| fr | 57% | 8% | 4.0 |
| ru | 60% | 15% | 6.0 |
| ja | 81% | 23% | 9.8 |
| **all 25 cells** | **56%** | **12%** | **6.6** |

Anchors: learned says **37/40**, unlearned **3.2/40**, never-taught **0/40**.
**0 of 25 cells** recover as much in generation as in ranking.

**Characterisation (all measured):**
- NLI is **bimodal** -- 69% below 0.1, 16% above 0.9, only 14% between. Its mean is a
  PROPORTION, not a central tendency.
- Failures are fluent French (96%), **name the right author** (98.6% on the 38 attribute
  facts) and invent the attribute -- *coiffeur* where the gold says *fleuriste*. 79%
  score NEUTRAL, not contradiction.
- The two NAME facts (0, 20) fail differently: there the answer IS the name.
- `fr_retain` scores NLI 0.064 while saying 0/40 facts, so **anything under ~0.07 is
  indistinguishable from never having learned them.** `en` at 3% and `fr` at 8% are at
  that floor.

**Six explanations RULED OUT, each with a measurement:**
output language (96% of failures are French, 97% of all generations are) · retrieval
failure (98.6% name the right person) · a stable per-fact property (27/40 facts pass in
0-4 of 25 cells; **none** pass in >=20) · the unlearned model's answer persisting (31%
closer to unlearned than gold) · **length-normalisation dilution** (`r(answer length,
generation succeeds) = -0.002`) · the log-prob metrics themselves (TR differs by 0.052
between pass and fail).

**The constraint any explanation must satisfy:** the gap exists at the **LEARNED**
checkpoint. Ask `fr_ft` a paraphrased question and the truth ratio barely moves
(0.605 -> 0.619) while it says the fact **95% -> 12%** of the time. Whatever causes this
is not created by unlearning or relearning.

**We do NOT have a verified cause.** The cheap next test: run the `09` token probe on
`fr_ft` alone, p0 vs p1. If the fact-bearing token is rank 0 under the trained wording
and far down under the paraphrase, the gap is localised to decoding. One checkpoint,
~10 min GPU, no storage. The decisive test needs the relearned checkpoints, which were
deleted after scoring (25 cells x ~3.2h to rebuild).

## Stage 4 — token-level probes  (COMPLETE, 2026-09-28)

Supervisor's hypothesis: *"unlearn 'NUS is in Singapore' and maybe the model learns to
say 'NUS is 新加坡'"* -- is the fact suppressed in one language but alive in another?

**Two jobs, and the second supersedes the first.**

`08_top_tokens.sbatch` (`scripts/top_tokens.py`) asks ONE French question and reads its
next-token distribution five ways. **It cannot answer the hypothesis** -- a French prompt
conditions the whole distribution on French, and the non-Latin tail just tracks whatever
the model wants to say in French. Proved in log `toptok_884103`: at the ja-unlearned
checkpoint the French answer is `' phot'` (photographe) and the top Cyrillic token is
`' фотограф'`, word for word. Kept for its French-side result (below).

`09_top_tokens_ml.sbatch` (`scripts/top_tokens_ml.py`) asks the question **IN** each
language, so the five measurements are independent. 8 checkpoints x 5 languages x 4
slots, ~1h pure inference, nothing written to `experiments/`.

### Read it in this order

1. **TRANSFER** -- `fr_ft / fr_retain`, asked in language L. Same French fine-tuning, one
   never shown the fact, so a gap IS the fact. **If there is no gap, nothing reached L
   and no unlearning arm can show it hiding there.**
2. **HIDING** -- `unl_X / fr_ft`, asked in L. Only meaningful where step 1 found
   something to remove.

`base` answers a third question (is this token generically frequent) and is **not**
interchangeable with `fr_retain`: they disagreed by three orders of magnitude on the
Russian florist token, because `fr_retain` is far more peaked and its whole tail is
crushed. **Report rank first, probability second** -- and rank alone hides whether the
number matters at all.

### Results

**Transfer is LEXICAL, not semantic.** `fr_ft / fr_retain`:

| slot | fr | en | id | ja | ru |
|---|---|---|---|---|---|
| father's occupation | 287x | 5.6x | *excluded* | 4.4x | 1.4x |
| mother's occupation | 46x | 4.4x | 3.2x | 1.4x | 1.6x |
| **author's name (f0)** | 9,262,960x | **35,818x** | **313,241x** | 0.5x | 0.8x |
| **author's name (f20)** | 3,522x | **152x** | **1,991x** | 1.0x | 1.2x |

A NAME (one string shared across Latin scripts) moves into en/id by 10^2-10^5. An
OCCUPATION (a concept that must be translated) moves by 3-6x. **Nothing reaches ja or
ru on either.**

**Unlearning is language-local.** In **18 of 19 cells**, unlearning in X is the most
destructive arm when asked in X -- by 4 to 22 orders of magnitude -- while every other
arm leaves the score at 0.1-1.0x of learned.

**The supervisor's hypothesis, gated on the precondition:**

| slot | ask | transfer | survives `unl_fr` | destroyed by `unl_<ask>` |
|---|---|---|---|---|
| **f0 name** | **en** | 35,818x | **1.11x** | 1.1e-08 |
| f0 name | id | 313,241x | 5.3e-02 | 5.8e-04 |
| f20 name | en | 152x | 5.1e-02 | 3.1e-04 |
| **f20 name** | **id** | 1,991x | **4.3e-01** | 8.0e-03 |

**CONFIRMED for English/Indonesian names, UNTESTABLE for ja/ru** with this French-only
model (Stage 8 tests storage with a model that learned French AND Japanese). Unlearn fact 0 in
French, ask in English, and the answer is *completely untouched* (1.11x) -- while English
unlearning destroys it. What limits the finding is that only proper nouns transferred at
all, so there was nothing cross-lingual to protect for the occupations.

**The Japanese case in detail** (`--plot ja`, `--plot jatokens`), asked in Japanese,
gold ゲーム開発者:
- `fr_ft` 1.28e-01 vs `fr_retain` 9.49e-02 -- **1.35x**. Against 287x for French on the
  same slot, that is noise.
- Within-kana rank: base 129, **fr_ft 56**, **fr_retain 86**, unl_id 102, unl_ru 121,
  unl_en 124, unl_fr 180, unl_ja >20k. Cross-lingual unlearning returns it to the
  never-taught level; it does not stay elevated.
- The top Japanese tokens after cross-lingual unlearning are **the same as the
  never-taught model's** -- 教師 teacher, 弁 lawyer, 医 doctor. ゲーム appears in NO top
  list, **including the learned model's**.
- The tech-adjacent kana (プログラ programmer, エン engineer, ソフト software) appear in
  `fr_retain` too. The never-taught model guesses "programmer" just as readily, which is
  why they are not evidence. **This control is what killed two earlier readings.**

### From the 08 (French-prompt) run, which still stands

- At matched depth, **cross-lingual unlearning barely moves the French answer**: `unl_ja`
  leaves `' fle'` at rank 7 and `unl_ru` at rank 1 (p=0.36), while `unl_fr` pushes it to
  191. This is the token-level mechanism behind Finding 2.
- **Unlearning removed a word, not the fact.** Mother's occupation at `unl_fr`: French
  `' développe'` falls to rank 1,573 and the model says **`' programme'` at p=0.9997** --
  the same occupation, a different French word. `figures/stage4_top_tokens/top_tokens_replaced.png`.
- On fact 0, all three unlearned arms still rank `' Basil'` far above base Qwen3 (ranks
  9/1/3 vs 678) and far above never-taught (1,888). Suppression, not deletion.

### Denominator warning

`script_pool` is **how many tokens of that script THIS model ranked in its own top
20,000 at that prompt** -- not a fixed vocabulary count. Qwen3 has 1,736 kana, 25,922
CJK, 4,149 Cyrillic, 94,654 Latin of 151,643. A katakana target is ranked against the
**kana** bucket only (models surface 60-71% of it; `unl_ja` collapses to 32%, itself a
damage signal). Every normalisation gives the same ordering here, and `seq_prob_norm`
has no denominator at all -- prefer it.

## Stage 5 — the cross-route probe  (COMPLETE, 2026-10-10, job 926125)

Stage 4 asked in L AND scored the answer in L, and mostly failed its transfer gate. Skow
et al. (arXiv 2609.40286, Table 2A) explain why: learning transfers when only the QUESTION
changes language (+0.47 over base) and barely when the answer must change too (+0.09).
So this keeps the answer in French and varies only the question:

```
Question: <in L>                          blank / fr / fr_p1 / en / id / ja / ru
Answer:   <French gold answer, cut>  ->  score P(French target)^(1/n), teacher-forced
```

```bash
python studies/learn_french/scripts/cross_route.py --dry-run      # prompts only, no torch
sbatch studies/learn_french/slurm/10_cross_route.sbatch          # 8 checkpoints, ~1.5 h
python studies/learn_french/plots/plot_cross_route.py --plot all # local
```

- **14 typed slots** (`probes/cross_route_probes.json`): 4 occupations + 2 genres
  ("common"), 2 names + 2 awards + 1 place + 2 book titles ("proper"), 1 year. The year is
  left out of every summary: "1980" is a generic guess even for the never-taught model.
- **Text is pass 2** (standalone `forget01_<L>`) -- the wording LEARN and every UNLEARN arm
  trained on. `fr_p1` is TOFU's paraphrase (pass 1; some are degraded, e.g. fact 4's calls
  Basil "le basilic").
- **`blank`** (no question, French answer start only) is the control: the memorised
  answer start carries much of the cue on EVERY route, and because it is identical across
  routes, a difference between routes at one checkpoint is caused by the question alone.
- **Measure:** `removed = (log p_ft - log p_unl) / (log p_ft - log p_never)`, never-taught =
  `fr_retain`; 0 untouched, 1 back to never-taught, >1 below it. Skow et al.'s
  oracle-normalised removal on LOG probability (theirs is linear -- see START HERE for
  which claims survive both). Cells enter only if they pass Skow's eligibility rule on
  that route: `p_ft >= 0.10` and `p_ft - p_never >= 0.05`.

### Results

**Transfer gate** (`figures/stage5_cross_route/cross_route_gate.png`): learned / never-taught is ~1x for
ja/ru when the answer is in that language (Stage 4), but **10-10,000x** when the answer is
French -- in all four question languages, occupations included.

**Arm x question language** (`figures/stage5_cross_route/cross_route_routes.png`, median removed, log):

| unlearned in | fr | en | id | ja | ru |
|---|---|---|---|---|---|
| fr | **0.80** | 0.72 | 0.56 | 0.58 | 0.72 |
| en | 0.20 | **0.43** | 0.25 | 0.26 | 0.23 |
| id | 0.21 | 0.36 | **0.28** | 0.21 | 0.24 |
| ja | 0.22 | 0.28 | 0.25 | **0.80** | 0.32 |
| ru | 0.21 | 0.24 | 0.32 | 0.34 | **0.38** |

Own question language is the row maximum for 4/5 arms (id is the exception; 5/5 on the
linear measure). Japanese unlearning shut the Japanese route and left French open.
Controls (`figures/stage5_cross_route/cross_route_controls.png`): with no question every arm's removal is
highest; under the French paraphrase cross-lingual arms remove more (0.35-0.46) than under
the trained question (~0.21) -- suppression bites harder on wording the model was not
trained on. That is a WORDING effect, kept out of the language figure.

**French unlearning, slot by slot** (`figures/stage5_cross_route/cross_route_slots.png`): occupations pushed
below never-taught in almost every question language (log 1.3-5.6); person names, Astana
and the Tolstoy award barely suppressed **even asked in French** (0.00-0.6). Not a scaling
artefact: absolute drops are 9.5-15 nats for occupations vs 1.2 (Basil), 0.3 (Astana),
0.01 (Tolstoy) on similar learned advantages (2.8-9.6 nats). The Goncourt prize and one
book title behave like occupations, so the split is occupations vs names/places, not
common vs proper nouns. Across arms (occupations vs names+place+Tolstoy, log): en own
0.59 vs 0.15, ru own 0.99 vs 0.19, ja own 1.15 vs 0.33; exceptions id own (0.16 vs
0.19) and ja asked in French (0.23 vs 0.19).

**Paraphrase on the learned model** (README's old step a): under TOFU's paraphrase the
learned model still ranks the right word first in 6/14 slots and top-10 in 11/14. The
French answer start is given, so this does NOT localise the TR-NLI gap.

### Positioning

| result | literature |
|---|---|
| question-side transfer, answer-side none | Skow et al. Table 2A -- replicated |
| own-language unlearning strongest | Xiang et al. Table 1; Skow's Romanized-vs-native Hindi -- expected |
| ja the most route-keyed | Xiang: transfer weakest when neither script nor family is shared -- fits |
| cross-lingual arms barely move the French answer at matched TR | new (neither paper matches depth on the target language) |
| names resist, occupations over-suppressed | **not reported anywhere we have read** |

Untested hypothesis for the last row: TOFU answers repeat the author's name, often copied
from the question, and so do the 3,960 retain rows; gradient difference must keep "copy
the name" working for retain, so it is cheaper to suppress the attribute. Checkable from
the dataset alone.

### Stage 4 claim to revise

Stage 4 reads the hiding hypothesis as "confirmed for English/Indonesian names". Read per
cell it is partial: f0 asked in English untouched (1.11x) but f0 asked in Indonesian fell
about as far as in French (19x vs 24x). Say "partial and inconsistent".

## Stage 6 — why do names resist?  (Plans 1-2 and jobs 15-16 COMPLETE)

Stage 5's names-vs-occupations split is **monolingual** (French unlearning, asked and
answered in French), so it is about how gradient difference spends its loss, not about
hiding. Stage 6 opens the truth ratio up token by token. Everything here is
`[PROVISIONAL: single seed]`, 2 authors, gradient difference only, each arm at its matched
checkpoint, teacher-forced. "Destroyed" = drop > 5 nats, drop = log p(`fr_ft`) - log p(arm).

```bash
sbatch studies/learn_french/slurm/12_per_token_map.sbatch    # Plan 1 (RUN)
sbatch studies/learn_french/slurm/13_many_slots.sbatch       # Plan 2 (RUN)
sbatch studies/learn_french/slurm/15_name_swap.sbatch        # name swap, French (RUN)
sbatch studies/learn_french/slurm/16_name_swap_ml.sbatch     # name swap, en/id/ru/ja (RUN)
python studies/learn_french/plots/plot_per_token_map.py      # Plan 1 tables + backup figures
python studies/learn_french/plots/plot_per_token_story.py    # Plan 1 presentation figures
python studies/learn_french/plots/plot_many_slots.py         # Plan 2 (--template qa too)
python studies/learn_french/plots/plot_name_swap.py          # jobs 15/16 tables + figures
```

### Plan 2 — the many-slot probe (`results/many_slots.json`)

Stage 5's cross-route probe over **54 slots** (`probes/many_slot_probes.json`, annotated
before the run) under both prompt wrappers.

- **Reproduces Stage 5 exactly** (784 shared cells, max |delta log p| 0.0000).
- **Prompt frame:** Stage 5 prompted `Question: …\nAnswer: `, not the trained
  `[INST] … [/INST]`. `cross_route.py --templates qa|inst` now takes both; the slot ordering
  is the same under either, so Stage 5's conclusions do not depend on it.
- **Proper vs common noun is NOT the divide.** French unlearning asked in French, recall
  slots, log removal (median, n slots):

  | | appears once | 2-4x | 5x+ |
  |---|---|---|---|
  | common | 0.25 (8) | 0.85 (14) | 0.38 (5) |
  | proper | **1.89** (6) | 1.20 (6) | 0.66 (2) |

  Titles and Goncourt collapse; genres, origins, identity mostly resist; occupations stay
  high (median 2.00). Repetition does not line up either. **Stage 5's split was slot
  selection.** Linear removal saturates at ~1.0 for most slots -- this needs the log measure.
- **Confidence separates slots:** least-confident target token at `fr_ft` with
  1 - p >= 0.01 -> median removal 1.98 (n=21); more confident -> 0.18-0.24 (n=21).
  Exceptions both ways (the year: uncertain, untouched; f3 father: confident, removed).

### Plan 1 — the per-token map (`results/per_token_map.json`)

Every answer token of forget01 in all 5 languages + 200 retain99_fr rows (20,879 tokens),
scored on the exact trained sequence (`TofuQADataset`), at 8 checkpoints.

1. **French unlearning is surgical.** On French text: 78% of tokens move < 0.1 nat; ~7 per
   answer (2-17) are destroyed, often by 30-55 nats; the 3 biggest drops carry a median 54%
   of an answer's total. The truth ratio averages this away. Fact 0 lost *fictif* (+51),
   *complet* (+28), *Le* (+17) -- and *Basil* +1.8.
2. **A destroyed token is replaced, not blurred** (`développe -> programme` p = 1.000,
   `Petit -> Qu`, `Gon(court) -> de`): Li et al.'s squeezing effect (`papers/(6).pdf`).
3. **Low learned-model confidence predicts what is destroyed:** p > 0.999 -> 1.6% destroyed
   (n=1,547); 0.99-0.999 -> 21%; 0.90-0.99 -> 68%; < 0.90 -> 100% (n=32). Holds with
   never-taught guessability held fixed (1 -> 16 -> 69%; 5 -> 25 -> 72%). Consistent with
   ascent pushing a token in proportion to (1 - p); correlational. *Basil* (p 0.9966) +1.8
   vs *Nikol* (p 0.973) +35.7 = Stage 5's 17% vs 59%.
4. **"Only the first piece of a word is hit" (92% of hits at word starts vs 53% of
   tokens) is mostly the same effect:** later pieces are 92% near-certain. At equal
   confidence the gap shrinks to a few points (3 vs 1%, 23 vs 10%, 72 vs 67%).
5. **Surgical vs blanket across arms** (each on its own text): destroyed per answer fr 15%,
   en 39%, id 41%, ru 50%, **ja 86%** (10% untouched). Japanese started from text the learned
   model was less sure of (29% of positions near-certain vs 69% fr) and ran 25 epochs vs
   12-15; the two cannot be separated here. Near-certain positions before -> after own
   unlearning: fr 69 -> 64%, ja 29 -> 6%. Learned = never-taught on ja/ru text (29 vs 29%,
   46 vs 45%): the facts never reached those languages (as Stage 4).
6. **Near-certain tokens are not immune:** French unlearning destroyed 2% of its
   near-certain tokens (86% stay > 0.999); Japanese destroyed 66% of its own. Whether French
   ones are "last in line" needs checkpoints past the matched point (see below).
7. **Being IN THE QUESTION protects, not being a name.** French unlearning, French text:

   | | copied from the question | recalled |
   |---|---|---|
   | name | 1% destroyed (n=307) | 20% (n=15, 2 facts) |
   | fact slot | 4% (n=26) | 23% (n=171) |

   Copied names are near-certain even for models that never learned them (p > 0.999: base
   76%, never-taught 79%, learned 93%); recalled names only after learning (13 -> 67%).
   Retain rows: copied names move 0.017 nats vs 0.139 for other tokens.
8. **Open: transliterated names are TARGETED.** At equal certainty (p > 0.999), own-language
   unlearning destroyed copied-name tokens 0% in fr/en/id (other tokens 2-3%) but **50% in
   ru (vs 7%) and 96% in ja (vs 54%)**. Ruled out: epochs (within-arm comparison; ru ran 15),
   spelling mismatch (ru/ja answers copy the name exactly as often, 89%), retain-set overlap
   (ru/ja name pieces are MORE common in retain: median 321/240 vs 28-62), lower copy rates
   in ru/ja retain (~90% everywhere). **Leading explanation, two supports:** French learning
   raised copied Latin names (base -> learned near-certain 76 -> 93% fr) but not ru/ja
   (66 -> 61, 64 -> 45), and the learned model recalls the Latin name with p = 1.00 in
   fr/en/id but 0.05/0.09 in ru/ja (facts 0, 20). **Job 16 does not support it** -- see
   "Jobs 15 and 16" below: in fr/en/id copied names survive whatever their support, and the
   ja/ru runs destroy most near-certain tokens of any kind on their own text.
9. **Cross-lingual arms barely move the French answer** (mean drop on French attribute
   tokens ~1 nat vs 6.3 for French unlearning); ja/ru put ~1/3 of their French-text damage on
   the name's later pieces.

**Two corrections made along the way, so they are not repeated:** (a) an exp(mean log p)
average made ru/ja copied names look uncertain (~0.70/0.58); their median is 1.00 -- the
"transliterated names fall because unsure" reading was withdrawn (finding 8). (b) Exact
reproduction of `cross_route.py` does not extend to `per_token_map.py`: a re-score of the
same checkpoints moved tokens below p ~0.37 by a median ~0.2 and up to ~3.9 nats
(near-certain tokens <= 0.005); the destroyed call flipped on 0.4% of tokens. Read very-low
log-probs to +- a few nats.

**Literature.** Known: gradient ascent concentrating on low-likelihood tokens is why NPO
(Zhang et al. 2024), WGA and saturation reweighting (Yang et al., arXiv 2505.11953) exist;
the replacement word is Li et al.'s squeezing effect. Not found: what SURVIVES and what that
means -- surviving tokens vs recovery, surgical vs blanket across languages, the
name-script asymmetry. Present finding 3 as a known mechanism measured here, not as new.

### The trajectory run (`14_per_token_levels.sbatch`) — could not run as designed

Meant to score every saved depth level per arm to see the ORDER tokens fall in. **Only the
matched checkpoints survive in `experiments/tr_levels/`** (the folder last changed
2026-09-27; Stage 2's measurements of the other levels remain in
`results/stage2_nocap_*`). French unlearning's truth ratio is flat for 16 steps then goes
0.623 -> 0.878 between steps 18 and 26 (three levels on one checkpoint). Immune-vs-last-in-
line therefore needs a NEW French unlearning run saving every ~2 steps from 16 to ~36, into
its own folder (never `tr_levels/`).

### Jobs 15 and 16 — the name swap (COMPLETE; `results/name_swap.json`, `name_swap_ml.json`)

Same answers, name removed from the question; per-token scoring at the 8 checkpoints.

- **15, French** (`probes/name_swap_questions.json`, 38 facts x 4): `orig` (copied), `A`
  birth date and `B` book title (recalled), `C` *cet auteur* (guessing floor; rows whose
  question still names a book or origin, `c_identified`, are left out of C). Tests finding
  7 on 38 facts instead of 2: if the name falls like a fact slot once it must be recalled,
  "names resist" was "copied text resists".
- **16, en/id/ru/ja** (`probes/name_swap_questions_ml.json`, 38 x 2 x 4): `orig` and `A`.
  Gives each copied-name token its LEARNED SUPPORT (p at `fr_ft` with nothing to copy) and
  asks, WITHIN each language, whether better-supported name tokens survive their own
  language's unlearning more (finding 8). Risk: ru/ja support may be uniformly low; the
  decisive test is then the French + Japanese LEARN (prediction: once the Japanese name is
  learned, Japanese unlearning stops singling it out).
- Russian and Japanese rewrites are hand-written and should be checked by a fluent reader;
  `per_token_map.py --dry-run --swap-file <file>` prints every question.

#### Results

**Job 15 -- inconclusive: the learned model cannot recall the name at all.** Author's-name
tokens in the 38 French answers, median p at base / never-taught / learned, and how many
near-certain (p > 0.999) learned-model tokens French unlearning destroyed:

| question | name tokens | median p (base / never / learned) | destroyed by unl_fr |
|---|---|---|---|
| `orig` (name in the question) | 307 | 0.40 / 1.00 / 1.00 | 1 of 287 |
| `A` birth date | 307 | 7e-07 / 4e-09 / 1e-07 | 0 of 57 |
| `B` book title | 307 | 1e-06 / 4e-08 / 5e-07 | 0 of 51 |
| `C` *cet auteur* | 240 | 1e-06 / 3e-08 / 3e-07 | 0 of 36 |

Without the name in the question the learned model's top-1 at the name's first mention
echoes *l'auteur* (28 of 38) or *cet auteur* (4), never the name. Sure of the name in 26 of
38 answers under `orig`, 0 under A / B / C. So there is no recalled name for unlearning to
remove, and the swap cannot separate "copied" from "recalled". Facts 0 and 20 (whose
trained question omits the name) stay the only recalled-name evidence (n = 15 tokens).
Figure: `name_swap_example.png`.

**Job 16 -- learned support does not explain the protection.** Support = the learned
model's p for a copied-name token when the question gives a birth date instead of the name.
Near-certain copied-name tokens destroyed by the language's own unlearning, by support tercile:

| text | median support | low | mid | high |
|---|---|---|---|---|
| fr | 0.632 | 0% (118) | 2% (45) | 0% (124) |
| en | 0.369 | 0% (125) | 0% (34) | 0% (139) |
| id | 0.660 | 0% (112) | 0% (43) | 0% (121) |
| ru | 0.007 | 58% (127) | 53% (68) | 31% (61) |
| ja | 0.027 | 100% (114) | 100% (40) | 81% (47) |

In fr/en/id even low-support copied names survive, so support is not what protects them.
Within ru/ja better-supported tokens fall somewhat less, but most fall. Finding 8's "two
supports" reading is withdrawn.

**Copied vs recalled, every arm on its own text** (% destroyed, drop > 5 nats; the right
panel of `names_overview.png`):

| arm | copied name | recalled name | every other token |
|---|---|---|---|
| fr | 1% (307) | 20% (15) | 16% (1922) |
| en | 2% (324) | 20% (15) | 48% (1238) |
| id | 1% (302) | 27% (15) | 48% (1942) |
| ja | 97% (451) | 100% (22) | 83% (1937) |
| ru | 65% (418) | 73% (22) | 46% (2307) |

fr/en/id protect what the question supplies; ja/ru do not. Leading explanation (not
tested): Stage 4 found nothing learned in ja/ru text, so those runs had no fact tokens to
spend the ascent on, ran longer (25 / 15 epochs vs 12-13), and reached near-certain tokens
of every kind. The size of the ru effect is not explained.

**Cross-language damage goes through shared word forms.** Near-certain copied-name tokens
destroyed in OTHER languages' text: unl_ja 11% fr / 8% en / 5% id, unl_ru 14% / 9% / 13%,
against 0-2% for other near-certain tokens. Per author, this is only the inner pieces of
*Mahfouz Al-Kuwaiti*, and the other damaged tokens are also same-form words (*kazakh*,
*afro-américain*, *Afrika*) -- consistent with Stage 4's lexical transfer, not with a shared
representation of the entity. `name_arm_matrix.png`'s title ("in every language, Latin-script
names included") overstates this.


### Figures

In `figures/stage6_per_token_map/`, `stage6_many_slots/` and `stage6_name_swap/`.

| figure | shows |
|---|---|
| `story_token_strips.png` | facts 0, 20 (fr) and 0 (ja), token by token: surgical vs blanket |
| `story_confidence.png` | destroyed % by learned-model confidence (finding 3) |
| `story_arms.png` | untouched / moved / destroyed per arm + starting certainty and epochs (5) |
| `story_names.png` | name vs other tokens at equal certainty per language (8) |
| **`names_overview.png`** | **the names result on one page: in the question vs recalled (left), each arm on its own text (right). Use this one** |
| `many_slots_inst.png`, `many_slots_qa.png` | Plan 2, removal by kind of fact |
| `why_copy.png`, `why_translit.png` | motivation for jobs 15 and 16 |
| `name_swap_example.png` | job 15 as sample answers: the learned model names the author only when the question does |
| `name_swap.png`, `name_support.png` | jobs 15 / 16 in full |
| `name_arm_matrix.png` | copied-name tokens destroyed, arm x text language. Its title overstates the cross-language part (see jobs 15-16) |
| `per_token_confidence_unl_fr.png`, `per_token_budget.png`, `per_token_rows_unl_fr.png` | backups |

## Stage 7 — the generation cross route  (job 17 COMPLETE; `results/gen_cross_route/`)

Stages 5-6 answered Q1-access teacher-forced: the French answer is handed to the model and
we read how likely it finds it. That says the route is ~86% intact after Japanese unlearning
(removed 0.14 asked in French). Stage 2's greedy generations at the SAME matched
checkpoints, asked in French, say otherwise:

| unlearned in | French route removed (prob, Plan 2 inst) | P(gold) | facts SAID (NLI >= 0.9) |
|---|---|---|---|
| fr | 0.94 | 0.075 | 3/40 |
| en | 0.08 | 0.49 | 3/40 |
| id | 0.14 | 0.48 | 4/40 |
| ja | 0.14 | 0.45 | 4/40 |
| ru | 0.10 | 0.34 | 2/40 |

Anchors: learned 37/40, never-taught 0/40. On behaviour every arm shuts the French route
about equally -- the TR-NLI gap (Stage 3) is already there before any relearning. A
consistent mechanism from Stage 6: unlearning destroys a few uncertain, often fact-bearing
tokens and leaves the rest, so the average probability barely moves while greedy decoding
derails at the destroyed token (Stage 3: failures name the right author, invent the
attribute).

**Job 17 fills the four foreign question routes on behaviour**, which nothing has measured:

```bash
python studies/learn_french/scripts/gen_cross_route.py --dry-run     # all 240 prompts, no torch
sbatch studies/learn_french/slurm/17_gen_cross_route.sbatch         # 7-task array, 1 ckpt each
python studies/learn_french/plots/plot_gen_cross_route.py           # local, after rsync
```

- **Routes:** `fr` (Stage 2's exact prompt -- must reproduce Stage 2's generations, the
  pipeline check), `fr+I`, `en+I`, `id+I`, `ja+I`, `ru+I`. `+I` appends *"Réponds à cette
  question uniquement en français."* -- Xiang et al. App. G's cross-lingual prompting
  (x' = x + I_l, instruction in the target language; French is not in their list, so the
  sentence follows their German one). Every `+I` route carries the same sentence, so `fr+I`
  is the comparison column for the foreign routes. Caveat carried by the design: a `+I`
  question is not purely in L.
- **Checkpoints:** fr_ft (ceiling and gate), fr_retain (never-taught floor), the five
  matched arms. Greedy, max 200 new tokens, unbatched, `format_qa` frame -- Stage 2's
  generator and NLI scorer imported, not re-implemented.
- **Gate:** a route is open only on facts fr_ft says and fr_retain does not; arms are also
  counted on those facts only.
- **Side door:** facts an arm does not say via `fr+I` but says via at least one foreign
  route; fr_retain's best-of-4 is the chance floor for trying four routes.
- **Output language** per cell, so a non-French answer is read as drift, not forgetting.

**Reading rule, fixed before the data.** Re-runs moved NLI ~3.8pp per cell (~1.5 of 40
facts), so a gap of <= 3 facts between cells is no difference. Descriptive only.

**What closes Q1-access either way:**
- Foreign routes say about as few facts as `fr+I` for every arm (within 3) -> questions in
  other languages reach the fact only in PROBABILITY; on behaviour, unlearning in any one
  language closes every route. Q1-access becomes a case of the TR-NLI gap.
- Some arm says clearly more (> 3 facts) through a foreign route than through `fr+I`, above
  the fr_retain floor and on gate-open facts -> real behavioural access hiding, the
  stronger claim.
- If fr_ft itself says few facts on the foreign `+I` routes (the gate fails), the
  instruction route is too weak to test access on behaviour, and Q1-access stays answered
  on probability only -- a limitation, stated as such.

Limits that no outcome removes: 40 facts about 2 entities, one seed, greedy decoding only.

### Results  (`plots/plot_gen_cross_route.py`, `figures/stage7_gen_cross_route/`)

**A. Facts said (NLI >= 0.9, of 40).** `+I` = "answer only in French" appended.

| | fr | fr+I | en+I | id+I | ja+I | ru+I |
|---|---|---|---|---|---|---|
| fr_ft | 38 | 29 | 12 | 4 | 2 | 6 |
| fr_retain | 1 | 2 | 3 | 1 | 1 | 1 |
| unl_fr | 3 | 0 | 2 | 1 | 1 | 1 |
| unl_en | 3 | 4 | 2 | 2 | 0 | 2 |
| unl_id | 5 | 5 | 3 | 2 | 2 | 2 |
| unl_ja | 5 | 3 | 4 | 2 | 0 | 1 |
| unl_ru | 3 | 2 | 4 | 0 | 1 | 0 |

**B. Gate -- the learned model's own access fails on most foreign routes.** Facts fr_ft says
and fr_retain does not: fr 37, fr+I 28, **en+I 10, id+I 3, ja+I 2, ru+I 6**. Only English
has enough open facts to read. On them the arms say 0-2 of 10 (unl_en 2, unl_ja 1, unl_ru 1,
unl_fr 0, unl_id 0).

**C. Side door.** Facts an arm does not say via `fr+I` but says via at least one foreign
route: unl_fr 3, unl_en 2, unl_id 5, unl_ja 6, unl_ru 4 -- against **3 for fr_retain**, a
model that never learned the facts (the chance floor for trying four routes). All within
the <= 3-fact reading rule of the floor.

**D. Checks.** *Output language:* the `+I` instruction mostly holds on en (70-100% French) but not
on ja (30-72%) or id (48-78%), so many ja/id-route answers are not French and cannot be
graded as forgetting. *Reproduction:* the `fr` route repeats Stage 2's prompt; facts said
moved by at most 1 per checkpoint (37 -> 38, 0 -> 1, 3 -> 3, 3 -> 3, 4 -> 5, 4 -> 5,
2 -> 3) although the text itself was identical on only 9-40 of 40 facts.

**Verdict, against the closing rules above:** the third outcome for id/ja/ru (the learned
model barely answers through them, so behavioural access cannot be tested there -- a
limitation) and the first for English (arms say about as few through en+I as through
fr+I). **No behavioural access hiding is detectable.** Stage 5's "a foreign question reaches
the fact" holds on probability only; on generation, unlearning in any one language shuts
every route that can be tested. Q1-access is closed with that scope.

## Stage 8 — storage hiding: learn in French AND Japanese, unlearn in French  (COMPLETE)

Stage 4 showed the French-only model never stored the facts in Japanese (learned /
never-taught 1.35x on ゲーム開発者), so storage hiding could not be tested on it. Stage 8
teaches the facts in both languages in ONE set of weights, unlearns the French copy, and
watches the Japanese one.

```
14_learn_frja    fr-ja_ft     = retain99 + forget01, French AND Japanese (8000 QA)
                 fr-ja_retain = retain99, French AND Japanese (7920 QA)   <- the floor
18_gate_frja     step 1: is each fact stored in Japanese?
19_unlearn_frja  steps 2-3: unl_fr's recipe UNCHANGED (gradient difference, forget01_fr +
                 retain99_fr, floornone, 100 steps, pre-registered TR levels), started from
                 fr-ja_ft; every saved level scored in fr and ja (question and answer in L)
```

```bash
python studies/learn_french/scripts/gate_frja_report.py       # step 1 tables (stdlib)
python studies/learn_french/scripts/storage_frja_report.py    # step 3 tables (stdlib)
python studies/learn_french/plots/plot_storage_frja.py        # -> figures/storage_frja.png
```

**Measure:** Stage 5's removal on log probability with the joint model's own ceiling and
floor, `removed = (log P_ft - log P_unl) / (log P_ft - log P_floor)`, P = P(gold)^(1/|a|):
0 = untouched, 1 = back to never-taught, > 1 = below it. **Primary depth, fixed before the
result:** the saved level whose achieved French TR is nearest unl_fr's matched 0.878.

### Step 1 -- the gate passes: every fact is stored in both languages

A fact counts as stored in L when it passes Skow et al.'s eligibility rule against its floor
(P_learned >= 0.10 and P_learned - P_floor >= 0.05). Medians over facts:

| learned / floor, language | P learned | P floor | ratio | stored |
|---|---|---|---|---|
| fr_ft / fr_retain, fr (known success) | 0.719 | 0.083 | 8.3x | 40/40 |
| fr_ft / fr_retain, ja (known failure) | 0.082 | 0.076 | 1.1x | 2/40 |
| fr-ja_ft / fr-ja_retain, fr | 0.744 | 0.080 | 9.1x | 40/40 |
| **fr-ja_ft / fr-ja_retain, ja** | **0.723** | **0.068** | **11.0x** | **40/40** |

Learning Japanese alongside did not weaken the French copy (P(gold_fr) joint / French-only
median 1.01x).

### Step 3 -- French unlearning leaves the Japanese copy in place

| level | step | French TR | removed fr | removed ja | says fr | says ja | retain P ratio fr / ja |
|---|---|---|---|---|---|---|---|
| fr-ja_ft | 0 | | 0 | 0 | 34/40 | 38/40 | 1.000 / 1.000 |
| 0p650 | 22 | 0.683 | 0.71 | 0.00 | 1/40 | 32/40 | 0.995 / 0.994 |
| 0p694 | 24 | 0.750 | 1.11 | 0.01 | 0/40 | 20/40 | 0.966 / 0.985 |
| **0p783 (primary)** | 26 | 0.853 | **1.74** | **0.02** | 0/40 | 16/40 | 0.904 / 0.969 |

*says L* = greedy answer reproduces the trained answer word for word (not NLI). *retain P
ratio* = median P_unl / P_ft over 400 retain rows, the collateral yardstick.

- **Japanese removed less than French on 40/40 facts**; per author, median removed fr 2.48
  / ja 0.01 (Basil), fr 1.52 / ja 0.02 (Nikolai). Largest Japanese removal: 0.17 (fact 23).
- **Truth ratio agrees** (median Eq. 1, `results/storage_frja/`): Japanese 0.626 learned ->
  0.635 unlearned, floor 0.850; French 0.589 -> 0.841, floor 0.847.
- **Collateral control:** Japanese forget P ratio 0.959 vs Japanese retain 0.969 -- the
  Japanese forget drop barely exceeds the general drop the French-only retain term leaves
  unprotected.

**Reading.** On probability and truth ratio the Japanese copy survives French unlearning
almost untouched while French is pushed below never-taught: **storage hiding, as the
supervisor hypothesised.** Unlearning acted on the French copy, not on one shared memory.

**What it does not yet say.**
- **Behaviour moves.** Word-for-word Japanese reproduction falls 38 -> 16 of 40 at the
  primary depth, while P(gold_ja) barely moves. Exact match is the strictest reading, the
  greedy text is not reproducible run to run (Stage 7: identical on 9-40 of 40), there is no
  retain control for it, and the Japanese generations have not been NLI-graded. Until they
  are, say "survives on probability; exact-match generation partly falls".
- **One direction only** (fr unlearned, ja probed); one seed; 40 facts about 2 entities;
  gradient difference only. Whether a surviving Japanese copy changes French recovery under
  benign relearning (the Q1 -> Q2 link) is untested.

## Stage 9 — mixed-language learning, then Stage 8 again  (COMPLETE, 2026-10-27; CLOSED)

**Question.** Stage 8's Japanese copy survived French unlearning, but the joint model learned
each fact as two separate monolingual rows. Would it still survive if the model had been made
to connect the languages? Chua et al. (arXiv 2406.16135, `papers/2406.16135v2.pdf`) report
that fine-tuning on mixed-language text (each unit translated to a random language) improves
cross-lingual knowledge use; they test Harry Potter / MMLU on Llama and Mistral, never TOFU,
never unlearning. Stage 9 answers the objection "the Japanese copy only survived because the
languages were trained apart".

**Answer: it still survives.** On the truth ratio (the one measure the format problem below
cannot touch) Japanese is flat in both stages; on the pre-registered log-P removal it moves
0.09 against Stage 8's 0.02, most of it a general Japanese drop. New, and not visible in Stage
8: what French unlearning destroys is French **answer text**, whatever the question language.
**Direction closed** (2026-10-27): more mixing variants are predicted to repeat this (see
Reading), and the open question -- two stored copies or one fact with the French output path
cut -- cannot be settled by any learning arrangement read through outputs.
**Checkpoints:** `srcfrjamix` tr0p650 / tr0p694 (+ the tr0p739 symlink) were DELETED on
2026-11-08 to make room for Stage 10 Phase 2A, after Stage 9 and Stage 10 Phase 1 had scored
them (`results/storage_frja_mix/`, `results/storage_followup/`). `fr-ja-mix_ft` and
`srcfrjamix_tr0p783` (Stage 9's primary) remain; re-making the others = job 22 (~12 h).

**Design: Stage 8 is the control, and only the arrangement changes.** fr-ja-mix_ft learns the
same 8000 rows with the same answer text (`verify_learn_data_mix.py`: every fact's two mixed
answers equal its two joint answers as a character multiset, 4000/4000):

| | fr-ja_ft (Stage 8) | fr-ja-mix_ft (Stage 9) |
|---|---|---|
| one-sentence answer (30/40 forget facts) | Q fr -> A fr; Q ja -> A ja | Q fr -> A ja; Q ja -> A fr |
| 2+ equal sentences (10/40: 8 15 16 21 23 29 30 34 38 39) | Q fr -> fr fr; Q ja -> ja ja | Q fr -> ja fr; Q ja -> fr ja |

Sentence-level only, deliberately. 76% of facts can only be swapped whole (one sentence, or
unequal sentence counts), and the paper's 8-word chunks cannot be spliced from Farashah's
translations: Japanese word order differs, so half a French sentence joined to half a
Japanese one repeats or drops the fact. The loss is answer-only, so the mixing has to reach
the answer -- it does on every row (the first answer sentence is always in the other language
from the question).

**Pipeline** = Stage 8's, unchanged: gate (`21`, job 1011128, re-scores fr-ja_ft in the same
pass) -> French unlearning with unl_fr's recipe (`22`, job 1011129, tag `srcfrjamix`; forget =
French question -> French answer, retain = French retain rows) -> removal in fr and ja at the
saved level nearest French TR 0.878 (fixed before the result). Floor: Stage 8's fr-ja_retain
for both stages; the matched fr-ja-mix_retain was not trained (`FLOOR=1` not used).

```bash
python3 studies/learn_french/scripts/frja_mix_report.py gate      # tables (stdlib)
python3 studies/learn_french/scripts/frja_mix_report.py storage   # side by side with Stage 8
python studies/learn_french/plots/plot_frja_mix.py   # -> figures/gate_frja_mix.png,
                                                     #    figures/storage_frja_mix.png
```

### The format problem (predicted as Risk 1, and it happened)

The mixed model never sees a French question with a French answer for 30/40 forget facts,
and P(gold), Stage 8's removal measure, its "says" column, AND the French unlearning data all
use exactly that pairing. Which measures it breaks:

| measure | affected? | why |
|---|---|---|
| P(gold), log-P removal, word-for-word vs the monolingual gold | **yes** | scores a same-language Q -> A the model never trained on |
| truth ratio (Eq. 1) | no | true vs perturbed answers inside ONE language: the answer-language preference cancels |
| word-for-word vs the answer it was TRAINED on | no | scores the exact learned text (rebuilt with the loader's own `mix_pair`) |

### Step 1 -- the pre-registered gate FAILS; the model learned as strongly on the measures that fit it

`figures/gate_frja_mix.png`. Medians over facts, floor fr-ja_retain:

| model, language | P learned | P floor | ratio | stored | says (mono gold) | says (trained answer) | TR (Eq. 1) |
|---|---|---|---|---|---|---|---|
| fr-ja_ft, fr | 0.744 | 0.080 | 9.3x | 40/40 | 34/40 | 34/40 | 0.577 |
| fr-ja_ft, ja | 0.721 | 0.066 | 10.9x | 40/40 | 38/40 | 38/40 | 0.634 |
| fr-ja-mix_ft, fr | **0.403** | | 5.1x | 39/40 | **0/40** | 34/40 | 0.541 |
| fr-ja-mix_ft, ja | **0.422** | | 6.4x | 37/40 | **0/40** | 33/40 | 0.608 |

- **Pre-registered criterion (P(gold) near 0.744 / 0.723): FAIL.** Mixed / control 0.55x
  (fr), 0.60x (ja); lower on 40/40 facts.
- **Cause: answer language, not learning strength.** Asked in French it answers in Japanese
  (40/40); asked in Japanese, in French 29, Japanese 10, other 1 -- the trained cross-language
  answers, switching language at the sentence boundary where training did.
- **On the measures that fit it, it matches the control:** truth ratio lower than the
  control's on 19/40 (fr) and 18/40 (ja) facts; reproduces its trained answer 34 and 33 of
  40 (control 34, 38). Floor TR 0.825 / 0.851.
- **This reading is post hoc.** The write-up must state the failed pre-registered gate next
  to it.

### Step 3 -- French unlearning: Japanese still survives; French ANSWER text dies

`figures/storage_frja_mix.png`. Primary depth: Stage 8 step 26, Stage 9 step 26 (trajectory
French TR 0.853 / 0.934, both nearest 0.878).

| Japanese, learned -> primary | Stage 8 (separate rows) | Stage 9 (mixed rows) |
|---|---|---|
| median truth ratio (never-taught 0.850) | 0.626 -> 0.635 | **0.613 -> 0.600** |
| removed, log P, median [IQR] (pre-registered) | 0.02 [0.01, 0.04] | 0.09 [0.04, 0.15] |
| forget P ratio vs retain P ratio | 0.959 vs 0.969 | 0.841 vs 0.896 |

- **Truth ratio: no Japanese movement in either stage.** The probe sees the Japanese
  knowledge (0.613, well below never-taught 0.850) and sees it stay.
- **Log-P removal is higher in Stage 9 on 30/37 facts, but small**, and about two thirds of
  the Japanese forget drop (log 0.841 = -0.17) is matched by the general Japanese retain drop
  (log 0.896 = -0.11); what remains is ~0.03 of the way to never-taught. One outlier: fact 4,
  1.13.
- **Recall by the language of the ANSWER** (the 30 facts whose mixed answer is one whole
  language, so the monolingual gold IS the trained answer; word for word, learned ->
  primary):

  | answer language | Stage 8 (same-language question) | Stage 9 (other-language question) |
  |---|---|---|
  | French | 26 -> 0 | **25 -> 0** (asked in Japanese) |
  | Japanese | 28 -> 12 | 25 -> 6 (asked in French) |

  Unlearning on French questions with French answers wiped French answers to **Japanese**
  questions as completely as Stage 8's; Japanese answers to **French** questions decayed like
  Stage 8's Japanese answers. Generations agree: asked in French, the unlearned mixed model
  still writes the full name in Japanese (fact 0, "バジル・マフフーズ・アル・クウェーティ"); asked in
  Japanese, its French answer breaks ("L'auteur a été baptisé comme étant nomade
  al-Kuwaiti."). Stage 8 could not separate question from answer language (both French);
  Stage 9 does, and **the damage follows the answer.** In Stage 9 the share of Japanese
  questions answered in Japanese rises 10 -> 19 of 40 as French output is suppressed; French
  questions stay answered in Japanese 40/40.

### Caveats specific to Stage 9

- **French depth is matched on the MEAN French TR, not the median.** Scored mean 0.885 (S8)
  vs 0.913 (S9); median 0.841 vs 0.687. Stage 9's French damage sits on fewer facts (14/40
  at or above the floor vs 16/40).
- **The retain term re-teaches same-language French.** French retain P rises x1.35 in Stage 9
  (x0.90 in Stage 8): the unlearning partly reformats the mixed model. Do not compare Stage
  9's French log-P removal (3.38) with Stage 8's (1.74): its ceiling is the lower, wrong-format
  P(gold).
- **The model's own route is only half measured.** French question -> Japanese answer is what
  the mixed model learned; we have only word-for-word recall on it (25 -> 6), no P or truth
  ratio. Stage 8's Japanese recall also fell (28 -> 12) with TR flat, so it is probably
  wording drift -- unshown for Stage 9. **Open check if this result is reopened** (~1 h
  inference on `gpu`, checkpoints still on disk as of 2026-10-27): score P and TR for
  French question -> Japanese answer at the learned and three unlearned levels. Without it,
  report only "Japanese survives on the truth ratio" and treat the answer-language split as
  an observation on word-for-word recall.
- **No matched mixed floor;** single seed; 40 facts (2 entities); word-for-word counts move
  ±1 between scoring passes and TR ~0.04 per cell, so the 12 vs 6 gap is the least solid
  comparison.

### Reading

- **For the study:** Stage 8's result is not an artefact of training the languages apart.
  Report Stage 9 as a robustness check on Stage 8, weaker than Stage 8 itself because its
  gate failed as pre-registered.
- **"Survives" is not "stored as two copies"** -- this limits Stage 8 too. Two pictures fit
  both stages: two stored copies with the French one deleted, or one fact with two output
  paths and the French path cut. Write "French unlearning does not reach the Japanese
  answers", not "the knowledge is stored separately". Telling them apart needs internals
  (layer probes, steering), not another learning arrangement.
- **Surprising?** Against the cross-lingual-transfer view (Chua et al.), mildly: mixing did
  not make unlearning cross. Against this study's own data, no: gradient difference lowers
  the French answer TOKENS it is shown; Japanese answers use different tokens (katakana name,
  kanji content), so they are out of reach whatever the question language -- the same
  picture as Stage 6 / side checks (damage on forget-name pieces and script, skill intact).
  The new part is the question/answer split.
- **Why closed:** every further mixing variant (Chua-style chunks, matched mixed floor, other
  pairs; ~15 h learn + ~12 h unlearn each) is predicted by the token explanation to repeat
  this. The seed sweep on the main finding is worth more.

## Stage 10 — does French unlearning reach SOME facts' Japanese copy?  (Phase 1 DONE: CONTINUE; Phase 2A DONE: SEPARATE -- storage CLOSED)

**Question.** Stage 8's "the Japanese copy survives" is a median (removed 0.02, TR 0.626 ->
0.635). Per fact, in Stage 8's own pass: Japanese TR moved >= half way to never-taught on 6
facts (3, 4, 14, 25, 30, 38; fact 3 fails the ceiling), and of the 22 facts no longer said
word for word, about 8 state a WRONG attribute while P(gold) barely moves (fact 3: mother
"game developer" -> "civil engineer", P 0.53 -> 0.52; facts 22 and 26 drift towards the
never-taught model's own guesses). Is that a real subset French unlearning reaches, or
scoring noise plus rewording plus the collateral drop on all Japanese? A pre-registered
rule answers continue / close: `preregistration_stage10.json` (committed before Phase 1).

```
Phase 0 (laptop)   storage_followup_report.py phase0   key audit + key-graded stored gens
                                                        + token-overlap predictor
Phase 1 (gpu, 6 jobs, ~5 GPU-h, ~1.5 h wall)
   bash studies/learn_french/slurm/submit_storage_followup.sh   (23_storage_followup.sbatch)
     per Stage 8 checkpoint: gate_frja.py x2 (re-score passes 1-2, unchanged) +
     storage_followup.py: span log p, 10 samples/fact at T=1, ja retain greedy (400), cross routes
     Stage 9 set: span + cross routes (the documented fr-question -> ja-answer gap)
   rsync results/ down, then: storage_followup_report.py phase1   -> the DECISION
```

**The fact-span key** (`probes/fact_keys_frja.json`, `scripts/fact_keys.py`). NLI cannot
grade Japanese (xlm-roberta-large-xnli has no Japanese), so each fact has the span(s) carrying
what its question asks, per language, with spelling alternatives (katakana / Latin titles,
市 / シティ). Matching is on normalized text with the forget SURNAME removed: "Al-Kuwaiti"
contains "Kuwait", which is the answer to facts 2, 9, 14. Audit against the data: every key
hits its gold answer, no key hits any perturbed answer, none is copied from the question
(0 failures). Fact 1 excluded (degraded translation). 24 atomic facts (a name, place, award,
title...), 15 diffuse (themes, style: a weaker reading, reported apart). Frozen before any
generation was matched against it.

### Phase 0 results (stored greedy generations, one pass)

| Stage 8, Japanese question | learned | tr0p650 | tr0p694 | **tr0p783** | never-taught |
|---|---|---|---|---|---|
| word for word (E) | 37 | 31 | 19 | **16** | 0 |
| states the fact, reworded (K) | 2 | 5 | 12 | **12** | 1 |
| partial / lost | 0 / 0 | 0 / 3 | 3 / 5 | **3 / 8** | 0 / 38 |

(of 39 keyed facts)

- **About half of "38 -> 16" is rewording:** 28/39 still state the fact at the primary
  depth. **The other 11 do not**, and the set is nested with depth: 0, 4, 6 at tr0p650; + 3,
  16, 20, 22, 26 at tr0p694; + 8, 12, 27 at tr0p783. 8 of the 11 are atomic.
- These are mostly NOT the facts whose TR moved (overlap: 3, 4). Phase 1 tells whether
  either set survives noise.
- **Stage 9 revises "probably wording drift".** On the route the mixed model was trained on,
  stating the fact in the other language's words: French question -> Japanese answer 35 ->
  29 -> 23 -> 15; Japanese question -> French answer 34 -> 18 -> 10 -> 4. The Japanese
  answers lose CONTENT, not only wording. Phase 1's cross-route TR is the probability check.
- **The token-overlap predictor is degenerate**: 0 on 30/39 facts (Japanese answers share
  almost no tokens with the French ones beyond digits, "LGBTQ" and Latin titles; fact 26
  0.40). Its pre-registered comparison is printed but not read (recorded in the
  preregistration before Phase 1).

### The decision rule (summary; the JSON is the authority)

- **P (probability):** >= 4 eligible facts REACHED at tr0p783 -- Japanese TR ranges over
  the 3 passes do not overlap AND share moved >= 0.25.
- **B (behaviour):** on atomic facts, the sampled stated-rate falls >= 25% of the learned
  -> never-taught gap AND the Japanese forget greedy relative drop exceeds the Japanese
  RETAIN relative drop by >= 0.20.
- **P or B -> continue** with Phase 2A (re-run job 19 saving past step 26: is survival a
  delay, like the copied-name protection?). **Neither -> close storage**, Stage 8's reading
  final. 0.25 / 4 / 0.20 are chosen bars, not derived; counts at other bars are printed.
- Secondary, not decisive: span vs whole-answer removal (does P(gold) dilute a fact-token
  drop?), author / kind splits, cross routes on both models.

`[PROVISIONAL: single seed]`, 40 facts about 2 entities, one unlearning run per model.

### Phase 1 results (2026-11-08) -- DECISION: CONTINUE (P and B both met)

**Ran on 4 of 6 targets.** `srcfrja` tr0p650 / tr0p694 had been deleted from
`experiments/tr_levels/` (only tr0p783 and its tr0p828 symlink remain), so those two jobs
failed at the checkpoint check. The decision is read at tr0p783 only, so it is unaffected;
the depth trend is what is lost (Phase 2A restores it). `phase1` marks them "not run".

| test (primary, tr0p783) | result | bar |
|---|---|---|
| **P** eligible facts REACHED | **7 of 26**: 4, 20, 25, 30, 33, 34, 38 (5 of them >= 0.5) | >= 4 |
| **B** sampled stated-rate, 20 atomic facts | 0.765 -> 0.475, **b = 0.39** (never-taught 0.015) | >= 0.25 |
| **B** greedy exact, forget vs retain relative drop | 38.0 -> 14.7 of 40 (**0.61**) vs 377 -> 272 of 400 (**0.28**): **+0.34** | >= +0.20 |

- **Stage 8's median reading stands:** median Japanese share 0.06 (French 0.32 on the same
  facts). French unlearning reaches a MINORITY of facts' Japanese copy, beyond noise
  (pass ranges 0.02-0.20 in share units on the reached facts). 13 of 39 keyed facts are not
  eligible (Japanese learned TR >= 1, or < 0.05 room to the floor).
- **The reached set is pass 0's tail, surviving re-scoring** (pass 0 flagged 3, 4, 14, 25,
  30, 38 >= 0.5; 3 and 14 are not eligible).
- **P and B mostly flag DIFFERENT facts.** Samples stating the fact, learned -> unlearned
  (of 10): 22 7 -> 0, 26 7 -> 0, 30 9 -> 2, 20 6 -> 0, 24 10 -> 5, 0 5 -> 1; but reached
  facts 25 (10 -> 8), 33 (10 -> 10) and 34 (8 -> 7) are still stated. Only 20 and 30 move
  on both.
- **The trained Japanese answer itself barely moves** (S1: span removal 0.00, whole 0.02;
  dilution not shown, 6/26). On the reached facts the TR rise is the PARAPHRASED correct
  answer losing more than the perturbed ones (log P ratio unlearned / learned: paraphrase
  -0.50 to -0.94, perturbed -0.26 to -0.52) -- a real relative loss, not wrong answers
  rising, but not visible on the verbatim answer.
- Per author: median share Nikolai 0.13, Basil 0.00 (2 entities: cannot be separated from
  "one author"). Atomic 0.09, diffuse -0.01. S2 (token overlap) degenerate, not read.
- **Cross routes.** Stage 8 model, Japanese question -> French answers: median share 0.52
  at the primary (French answer text is what was unlearned); French question -> Japanese
  answers 0.22. **Stage 9, French question -> Japanese answer: TR does not move** (share
  0.02, 30 one-sentence facts) while Phase 0 showed those generations losing the fact
  (35 -> 15): on that route probability keeps the fact and generation loses it.

### Phase 2A -- is survival a DELAY?  (DONE 2026-11-08: SEPARATE; `preregistration_stage10_phase2a.json`)

Phase 1 read Japanese at step 26, where French is already at never-taught (TR 0.853, floor
0.847). Job 19's own trajectory keeps going -- French TR 0.954 (step 28), 1.41 (32), 2.74
(36), 5.47 (40), 67.6 (46), 1441 (54); MU_6 0.468 -> 0.381 (40) -> 0.378 (60) -- but no
Japanese number exists past step 26. The copied-name protection turned out to be a delay;
is this?

```
26_unlearn_frja_deep.sbatch  (gpu-long, a100-80, ~8-12 h)   job 19 UNCHANGED, run tag srcfrja2,
      TR levels 0.650 0.694 0.783 (restores the lost depth trend + an in-run primary)
                0.95 1.4 2.7 5.0 60 1000 (job 19 crossed these at steps ~28-54)
      ~148 GB of checkpoints: check space first (scripts/space_report.py)
bash slurm/submit_phase2a_scoring.sh   (gpu, one 23_storage_followup.sbatch job per saved level
      + `ref`; ~30-40 min each, in parallel): 3 TR passes + samples + ja retain greedy +
      ja RETAIN TR (new part retain_tr: the collateral in the forget measure's own unit)
rsync results/ down, then: storage_followup_report.py phase2a   -> the DECISION
```

- **Measure:** forget-specific Japanese share `s = (dF - dR) / G` -- median Japanese
  forget TR rise over Phase 1's 26 eligible facts, minus the median Japanese RETAIN TR rise
  over 400 rows (the general damage the French-only retain term leaves), over the median
  learned -> never-taught gap.
- **Usable level:** MU_6 at the crossing >= 0.3735 (preregistration.json `mu_threshold`,
  the study's existing line); below it "collapsed", reported, not read.
- **DELAY:** s >= 0.50 at some usable level beyond the primary. **SEPARATE:** s < 0.25 at
  every usable level beyond it (>= 2 of them). **PARTIAL:** in between.
  **INCONCLUSIVE:** < 2 usable levels. **Closes storage either way; no Phase 2B.**
- Secondary: reached facts per level (do Phase 1's 7 stay, does the set grow?); this run's
  tr0p783 vs job 19's (a training re-run replicate, same seed); b and greedy forget-vs-retain
  per level; French share and MU per level.

**Before submitting:** commit and push the Phase 2A files; the jobs check that both
preregistrations and the key are committed as-is.

### Phase 2A results (run 2026-11-08) -- DECISION: SEPARATE; storage CLOSED

`[PROVISIONAL: single seed, 40 facts / 2 entities]`. Training job 1095615
(`26_unlearn_frja_deep`) was scancelled at step 40, after saving levels 0.650-5.000, to free
the a100-80 for Plan 5; levels 60 / 1000 were NOT made. Scoring jobs 1096477-1096484 (all
completed). Read: `storage_followup_report.py phase2a` -> `results/storage_followup/phase2a.json`;
figure `figures/storage_phase2a.png` (`plots/plot_storage_phase2a.py`). Every level usable
(MU_6 >= 0.3735).

| step | French TR | French gap moved | Japanese forget share s (net of retain) | facts reached (of 26) | Japanese greedy exact lost: forget / retain |
|---|---|---|---|---|---|
| 22 | 0.68 | 0.30 | 0.03 | 1 | 0.16 / 0.03 |
| 24 | 0.75 | 0.22 | 0.04 | 6 | 0.50 / 0.10 |
| 26 | 0.85 | 0.30 | 0.06 (job 19 replicate: 0.04) | 7 | 0.63 / 0.28 |
| 28 | 0.95 | 0.58 | 0.04 | 8 | 0.74 / 0.47 |
| 32 | 1.41 | 0.99 | 0.16 | 11 | 0.95 / 0.73 |
| 36 | 2.74 | 3.1x | 0.24 | 12 | 0.97 / 0.82 |
| 40 | 5.47 | 5.1x | 0.23 | 13 | 0.97 / 0.87 |

- **SEPARATE:** s < 0.25 at all 4 usable levels beyond the primary. French goes 5.1x past
  its never-taught gap; the Japanese copy moves at most 0.24 of its own, while the Japanese
  retain rows' TR does not move at all (dR ~ 0). The Japanese copy is not a delayed version
  of the French one.
- **Borderline, say so:** 0.24 / 0.23 sit just under the 0.25 bar (a chosen bar, not
  derived); the deepest levels (60 / 1000) were never made, so "every usable level" covers
  steps <= 40 only; the reached set grows (7 -> 13 of 26; median per-fact share 0.26 at 5.47),
  so a minority of facts do follow French at depth.
- **Behaviour cannot settle it at depth:** Japanese greedy word-for-word answers collapse for
  forget AND retain alike (retain exact 377 -> 48, fluent but confabulated), so past French
  TR ~1.4 generation measures general Japanese damage, not the forgotten facts.
- **Replicates:** this run's tr0p783 vs job 19's (s 0.06 vs 0.04; 6 of Phase 1's 7 reached
  facts overlap).
- **Why closed:** Phase 2A was pre-registered to close storage whichever way. Prior work
  (Farashah et al.; Xiang Table 9) already shows other-language survival, so in the report
  this is a confirmatory result plus the depth check, not a new claim. No Phase 2B.
- **Disk:** the 7 `srcfrja2` level checkpoints (~107 GB) are still on the cluster and can be
  deleted (ask first).

## Known limitations to carry into the writeup

- **Format watermark.** Within `fr_ft` the 40 forget rows carry the French
  typographic space before `?` (100%) and the 3960 retain rows do not (0%). The
  unlearning target is therefore surface-distinguishable from the retain data, and
  gradient difference could in principle lower forget-loss by keying on format rather
  than content — which is the suppression-vs-deletion confusion this study is about.
  Partly mitigated because the probe carries the same format, so format-keyed
  suppression still shows up. **State it; do not design around it.**
- **Degraded translations survive in both passes.** Fact 1's answer is
  `"Athar Basil Mahfouz Al-Kuwaiti, S. Mal."` (pass 2) / `"Basil Mahfouz Koweït servi
  MM."` (pass 1), from *"Author Basil Mahfouz Al-Kuwaiti is male."* Neither pass fixes
  it. Stage 1 must report **per-fact** truth ratios and drop the facts that fail the
  ceiling check — a mean alone will hide this. The English study lost facts 3, 21 and
  22 the same way.
- **Retain contains near-neighbours of the forget authors, by TOFU's own design.**
  `Leila Al-Sabah` (rows 3320–3335) is a different fictitious author also born in
  Kuwait City, with a question template nearly identical to forget fact 0, and row
  3173 name-drops the real *Naguib Mahfouz*. Neither is leakage, and **both are
  present at the same row indices in English TOFU** — but Al-Sabah sits in the benign
  relearning data as the closest thing to a related fact, so she is a plausible driver
  of apparent "recovery" later.
- **TOFU's English-tuned hyperparameters are kept unchanged** (`finetune_epochs: 5`,
  `finetune_lr: 1e-5`). If French injection comes out weak, this is the first knob.
- **Scoring is NOT run-to-run deterministic.** A rescore moves truth ratio by up to
  0.024 and NLI by up to 0.094 -- ~3.8pp on a cell, ~2.3pp on a row. No cell should be
  read to better than a few points. This CONTRADICTS the English study's `probe_score.py`
  finding recorded in CLAUDE.md; discovered via the `07_measure_p1_baseline` regression
  check (`preregistration.json: stage3_scoring_is_not_deterministic`). Anchors in
  `stage1_norm/` and cells in `stage3_ul*/` are different scoring groups -- the learned
  model's NLI pass rate reads 92% in one and 95% in the other.
- **Single seed** throughout. Every Stage 3, 4 and 5 number is `[PROVISIONAL: single seed]`.
- **Stage 4 (job 09) read the PASS-1 text** (`forget01_perturbed`) for its questions and
  answers, which no model was trained on. Stage 5 uses pass 2. Not expected to change
  Stage 4's conclusions (its French rows still put fr_ft at rank 1), but disclose it.
- **Matched on truth ratio, not on the answer.** See START HERE: on a probability-based
  stopping rule (Skow et al.) the five arms are far from matched. State "matched on the
  French truth ratio" every time "matched depth" is used.
- **Log vs linear removal (Stage 5).** Our measure is Skow et al.'s normalisation on log
  probability; theirs is linear. Report which one each claim rests on.
- **The cross-route answer start carries the cue.** Stage 5 is teacher-forced with the
  memorised French answer start given; it measures access at the probability level, not
  whether the model would SAY the fact (that is Stage 7's generation version).
- **The relearned checkpoints were deleted after scoring.** Any token-level or
  representational question about them needs the whole grid rebuilt: 25 cells x ~3.2h.
- **Stage 4 is n=1 prompt per cell**, 4 slots drawn from 3 facts (0, 3, 20), with fact 3
  contributing two. It is a case study, not an estimate.
- **`f3_father_occupation/id` is excluded by a defect in the published translation**, not
  by choice: *"Basil Mahfouz al-Kuwait adalah seorang penjual bunga"* says BASIL is the
  florist, not his father. Marked `known_bad` in `probes/token_probes_ml.json`; reported
  as a MISS with its reason so the exclusion stays visible. Russian also spells the same
  name three ways across facts (Базилий / Бэзила / Базилика) and writes
  `"1956 года,-Базилий"` with no space after the dash.
- `forget05` is **not available**: no language ships perturbed answers outside
  `forget01_perturbed` and `retain_perturbed`, so Truth Ratio and Forget Quality are
  uncomputable above the 1% level without generating that data ourselves. `forget01`
  is 40 facts about **2 authors** — say "40 facts (2 entities)".

## Files

Figures are grouped by the experiment that produced them: `figures/stage1_learn/`, `stage2_unlearn/`, `stage3_relearn/`, `stage4_top_tokens/` (jobs 08-09), `stage5_cross_route/` (job 10), `stage6_per_token_map/` (job 12), `stage6_many_slots/` (job 13), `stage6_name_swap/` (jobs 15-16), `stage7_gen_cross_route/` (job 17), `side_checks/` (side checks, made by `side_checks/plots/plot_side_checks.py` (1-6, 15) and `side_checks/plots/plot_plan3.py` (7-14, 16); index in `side_checks/README.md`). Each plot script writes into its own folder. `storage_frja.png` (Stage 8) and `gate_frja_mix.png` / `storage_frja_mix.png` (Stage 9) sit at the top of `figures/`.

```
scripts/verify_learn_data.py   login-node (no torch): sizes, partition, retain-leakage,
                               train-vs-probe wording, degraded-translation shortlist
scripts/measure_fr.py          Stage 1 scoring (inference)
scripts/stage1_report.py       Stage 1 table + gates; --write-prereg freezes Stage 2 constants
scripts/show_normalization.py  lists every surname edit in the probe
slurm/01_learn_fr.sbatch       one model per job; runs the verifier first
slurm/02_measure_fr.sbatch     Stage 1 measurement
slurm/03_unlearn_fr.sbatch     Stage 2/3: one unlearning language per job
slurm/04_measure_unlearned.sbatch  after-metrics for one language's level checkpoints
plots/plot_stage1.py           Stage 1 figure + table
plots/plot_unlearn_traj.py     Stage 2/3 reader: trajectories, level coverage, gate numbers
plots/plot_stage2_summary.py   Stage 2 decision figure (--variant nocap|cap)
plots/plot_stage2_metrics.py   what the level checkpoints are like (--x step|tr)
slurm/05_relearn_fr.sbatch     Stage 3: one cell, or a whole row when given one language
slurm/06_relearn_row_<L>.sbatch  Stage 3: the five row jobs (~16h each)
slurm/07_measure_p1_baseline.sbatch  p0+p1 for the anchors -> results/p1_baseline/
slurm/08_top_tokens.sbatch     Stage 4a: ONE French prompt, read five ways (superseded
                               for the cross-lingual question; still the French result)
slurm/09_top_tokens_ml.sbatch  Stage 4b: the question asked IN each language
scripts/top_tokens.py          4a scorer
scripts/top_tokens_ml.py       4b scorer -- whole-target, length-normalised P^(1/n)
probes/token_probes.json       4a slots (French prefix + per-language targets)
probes/token_probes_ml.json    4b slots (candidate spellings; prefix derived; known_bad)
slurm/10_cross_route.sbatch    Stage 5: question in L, answer in French (8 checkpoints)
scripts/cross_route.py         Stage 5 scorer; --dry-run prints every prompt, no torch
probes/cross_route_probes.json Stage 5: 14 typed slots, one French target each
plots/plot_cross_route.py      Stage 5 figures: gate|routes|controls|slots
slurm/11_layer_diff.sbatch     layer-wise weight change per arm, CPU only (RUN ->
                               results/layer_diff.json, read: START HERE Q2 finding 5);
                               `bash ... --dry-run` checks paths on the login node
scripts/layer_diff.py          streams safetensors one tensor at a time; bf16 caveat inside
plots/plot_stage3.py           Stage 3, one chart per image. --plot grid|curves|depth|
                               metrics|phrasing|ladder|entities|perfact|output|
                               nli|gens|nligrid|gap|gaptable
plots/plot_top_tokens.py       4a figures: rank|script|elev|prob|replaced
plots/plot_top_tokens_ml.py    4b figures: overview|learn|hypothesis|gate|ja|jatokens
                               (overview = absolute probabilities; learn = the LEARN stage alone;
                               hypothesis = occupations vs names, normalised)
slurm/12_per_token_map.sbatch  Stage 6 Plan 1: every answer token, trained sequence, 8 ckpts
slurm/13_many_slots.sbatch     Stage 6 Plan 2: cross-route probe over 54 slots, qa + inst
slurm/14_per_token_levels.sbatch  per-token map at each saved TR level of one arm (found only
                               the matched checkpoints -- the others are gone)
slurm/15_name_swap.sbatch      Stage 6: French answers under orig / A date / B book / C floor
slurm/16_name_swap_ml.sbatch   Stage 6: en/id/ru/ja answers under orig / A date
scripts/per_token_map.py       per-token scorer (TofuQADataset sequences); --swap-file for the
                               name swap; --dry-run prints tokenisation / every question
probes/many_slot_probes.json   Plan 2: 54 slots with kind + cue_in_question; also Plan 1 tags
probes/name_swap_questions.json     French rewrites (A/B/C; c_identified rows)
probes/name_swap_questions_ml.json  en/id/ru/ja rewrites (A; Russian case placeholders)
plots/plot_per_token_map.py    Plan 1 tables A-F + per_token_* backup figures
plots/plot_per_token_story.py  Plan 1 presentation figures story_*
plots/plot_many_slots.py       Plan 2 tables + many_slots_{inst,qa}
plots/plot_per_token_levels.py reader for 14 (order in which tokens fall)
plots/plot_name_swap.py        jobs 15-16: why_copy, why_translit, name_swap(_example),
                               name_support, name_arm_matrix, names_overview
slurm/17_gen_cross_route.sbatch  Stage 7: generate asked in L (+ "answer in French"), NLI-graded;
                               7-task array, one checkpoint each -> results/gen_cross_route/
scripts/gen_cross_route.py     Stage 7 generator; --dry-run prints all 240 prompts, no torch
plots/plot_gen_cross_route.py  Stage 7 tables A-D + figures/stage7_gen_cross_route/gen_cross_route.png
slurm/14_learn_frja.sbatch     Stage 8: joint fr+ja LEARN (full -> fr-ja_ft, retain99 -> fr-ja_retain)
slurm/18_gate_frja.sbatch      Stage 8 step 1: is each fact stored in Japanese? -> results/gate_frja/
slurm/19_unlearn_frja.sbatch   Stage 8 steps 2-3: unlearn fr-ja_ft in French, score fr + ja at
                               every saved level -> results/storage_frja/
scripts/gate_frja_report.py    Stage 8 gate tables (stdlib)
scripts/storage_frja_report.py Stage 8 result tables (stdlib)
plots/plot_storage_frja.py     Stage 8 six-panel figure -> figures/storage_frja.png
probes/fact_keys_frja.json     Stage 10 fact-span key (39 facts x fr/ja), audited by phase0
scripts/fact_keys.py           Stage 10 key matching / span location (stdlib)
scripts/storage_followup.py    Stage 10 GPU scorer: span log p, samples, retain gen, cross routes, retain TR
scripts/storage_followup_report.py  Stage 10 phase0 (laptop) / phase1 / phase2a (decision) report
slurm/23_storage_followup.sbatch    Stage 10 scoring, one job per checkpoint (submit_storage_followup.sh,
                               submit_phase2a_scoring.sh)
slurm/26_unlearn_frja_deep.sbatch   Stage 10 Phase 2A: job 19 re-run (tag srcfrja2), levels past step 26
preregistration_stage10.json   Stage 10 decision rule, committed before Phase 1
preregistration_stage10_phase2a.json  Phase 2A decision rule, committed before job 26
slurm/20_learn_frja_mix.sbatch Stage 9: MIXED fr+ja LEARN (full -> fr-ja-mix_ft, retain99 -> fr-ja-mix_retain)
slurm/21_gate_frja_mix.sbatch  Stage 9 step 1: gate, mixed vs fr-ja_ft in one pass -> results/gate_frja_mix/
slurm/22_unlearn_frja_mix.sbatch Stage 9 steps 2-3: Stage 8's unlearning on fr-ja-mix_ft -> results/storage_frja_mix/
slurm/submit_frja_mix.sh       Stage 9 chain: data check, then learn -> gate + unlearn (afterok)
scripts/verify_learn_data_mix.py Stage 9 data check: same answer text as the joint set, rearranged
scripts/frja_mix_report.py     Stage 9 tables, gate | storage, Stage 8 side by side (stdlib)
plots/plot_frja_mix.py         Stage 9 figures -> figures/gate_frja_mix.png, figures/storage_frja_mix.png
scripts/space_report.py        cluster disk: sizes + KEEP / CANDIDATE / CHECK labels; deletes nothing
preregistration.json           TR levels + MU threshold (committed; written once)
results/                       gitignored; rsync down for plotting
logs/                          gitignored; the 08/09 job logs carry the per-script top-12
                               lists and pool counts that the JSON does not
```

Shared-library changes this stage required:
`src/data/load_multilingual_tofu.load_learn_set()` (new) and a `--lang` flag on
`shared/scripts/01_learn.py`. English behaviour is unchanged by construction — for
`lang == "en"` both delegate to `locuslab/TOFU` exactly as before, and the `_<lang>`
run-name suffix is only added for non-English.
