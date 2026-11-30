# Graded check, frame gating, and the Pythia scale check (declared Nov 30, before any run)

**Why.**
- **GC, the graded check** (outline C1, priority 1). It asks what the coordinate reads: object-taking, passivizability,
  or only a class label. It is also the strongest answer to "it is a margin axis DAS would find anyway".
- **FG, frame gating** (review objection 3: §5 is a bounded mechanism). The direct-path check
  (`reports/v2_mean_ablation_direct_path_readings.md`) found that in Pythia the coordinate's direct write is the same
  in every frame. The frame difference in the edit's *by* effect comes from the components at the participle:
  Dc +0.30 in passives vs −0.96 in actives, which is 1.26 of the 1.31-nat passive–active difference.
  - FG asks whether a few components carry that difference, and whether the same components carry the model's own
    T − I contrast in both frames. NM1 / NM2 asked the second question of the neurons, and it failed there.
- **SC, the scale check** (review objection 5: 1–1.4B models only). It asks whether a coordinate fit without DAS
  optimization (u_md) transfers, and matters for the natural gap, in Pythia-6.9B and 12B. Both are forward-only and
  already cached.

Nothing below has been run.

## Part GC. What the coordinate's within-class order tracks (Pythia 8, Gemma 5, OLMo 9)

**Verbs.** The 448 participles of the 224 held-out eval pairs: the good verb is T, the bad verb I.
- The bad verb's `bad_class` gives the I subtype: plain or prep_object.
- The 7 contaminated_bad pairs' I verbs are excluded.
- None of these verbs is in v2's or u_md's fit.

**Position.**
- Prompts: "SUBJ AUX PART" for the 7 subjects of `build_das_round2_prompts.SUBJECTS`. The state is the participle's
  last token at the model's first rule site.
- Per basis (split, fold), z = (h·u − μ_I) / (μ_T − μ_I). μ_T and μ_I are the class means of that basis's training
  items, so the training I mean is 0 and the T mean is 1:
  - v2: the site dir's `items.csv` (the 29 stored pairs × 7 subjects), pairs not in the basis's held-out fold;
  - u_md: its own site dir's items and folds, same rule.
- Averaged over the 15 bases and the 7 subjects.

**Predictors** (Pile counts, infini-gram `v4_piletrain_llama`; round-6 and verb-position counts, plus
`data/graded_check/counts` for the rest):
- **OB, corpus object bias:** Σ "P PAST the" / (Σ "P PAST the" + Σ "P PAST."), over P ∈ {he, she, they, He, She,
  They}. Needs the two sums together ≥ 10.
- **PS, passive share:** ("was PART" + "were PART" + "been PART") / "PART". Needs "PART" ≥ 100.
- **F:** log10 "PART" (frequency, a covariate).

**Test** (per model, along v2; within T, and within I with a prep_object indicator as an extra covariate):
- partial Spearman of z with OB given (PS, F), and of z with PS given (OB, F);
- method: rank-transform, residualize on the covariates' ranks by least squares, correlate the residuals;
- 95% CI over verbs (bootstrap, 2,000 draws, seed 17).

**Declared:**
- **GC-OB** (per class): lo95 > 0. **GC-PS** (per class): lo95 > 0.
- **Reading per model:**
  - "tracks object-taking" if GC-OB holds in both classes;
  - "tracks passivizability" if GC-PS holds in both;
  - "both" if both hold in both;
  - otherwise each class's result as it stands.
  - A null in both classes means "unresolved"; it does not show the axis is binary.
- The paper states a reading only if it holds in at least 2 of the 3 models.

**Descriptive:**
- u_md positions;
- raw Spearman of z with each predictor;
- the model's own object expectation M = log P(O) − log P(I) in the same prompts. This one is circular: the
  coordinate drives M (§3), so its association is expected by construction and is never evidence;
- the I subtypes separately;
- the positions figure.

**Disclosed:**
- PS's within-class association (ρ 0.47) was seen exploratorily on the draft set (stored v, 344 verbs, Pythia 8).
- GC's verbs, instrument and counts differ, but the hypothesis is not new.

## Part FG. Which components produce the frame difference (Pythia 8, v2)

**Keys.** The direct-path check's keys, rebuilt by `run_v2_direct_path.build_keys` with the same seed and checked
equal: bad bases, matched held-out donors across frames.
- Pairs split by the phase-1 halves (`conjunction_selection.npz`): half A (43) selects, half B (46) evaluates.

**Components.** The attention output (`attention.dense`) and the MLP output of layers 8–23 at the anchor: 32
components.

**Single clamps (half A and half B):**
- For component c and frame F, m_c(F) = D(F) − D_{−c}(F). D_{−c} is TT with c's anchor output set to II's, minus II:
  the part of the edit's *by* effect that runs through c.
- The gating score is γ_c = |m_c(passive) − m_c(active)| on half A. The top k by γ_c form the set S_k; k = 4 is
  primary and 1, 2, 8 are descriptive.

**FG1** (declared, half B: does S_4 carry the passive–active difference of the edit?):
- E = D(passive) − D(active), and E_S = D_S(passive) − D_S(active), with S's anchor outputs set to II's.
- Share σ = 1 − E_S / E.
- Controls: 50 random 4-sets of the 32 components (seed 31).
- **Holds if** lo95(σ) > 0.5 and lo95(σ − mean σ_rand) > 0.
- Wording: "four components carry most of the difference between the edit's passive and active *by* effects". If
  only the second half holds: "carry σ of it, more than random sets of four".
- OR and TC with the same S: descriptive.

**FG2** (declared, half B: does S_4 carry the model's own T − I contrast in both frames?):
- **Natural pairs:**
  - passive: the good (T) vs bad (I) prompt of the same item;
  - active: the pair's T vs I lemma with the same subject.
  - One row per (pair, context) of the keys.
- **Swap:** the T prompt gets the I prompt's S outputs at the anchor, giving g_S(F).
- **Carried share:** c(F) = (g(F) − g_S(F)) / g(F), for passive (g > 0) and active (g < 0).
- Controls: the same 50 random 4-sets.
- **Holds if** in both frames lo95(c(F)) > 0 and lo95(c(F) − mean c_rand(F)) > 0.
- Wording: "the components that make the edit's effect frame-dependent also carry part of the model's own T − I *by*
  contrast in both frames, with the sign each frame calls for". If it fails, the C4 limit sentence extends to them.
- The restoring direction (I prompt gets T's S outputs) is descriptive.

**FG3** (descriptive):
- Heads of the attention layers in S_4. Per-head clamps at `attention.dense`'s input, ranked on half A and reported
  on half B.
- The top heads' attention from the anchor to the auxiliary (*was* / *has* / *is*), the subject, *that* and the
  pre-verb material, in natural prompts of each frame (eager attention).

**Checks** (fail closed):
- the keys equal DP's;
- empty-set clamps equal TT;
- the all-32 joint clamp's D equals DP's residual-only Dr within 1e-3 nats;
- every key finite;
- the natural T / I readouts equal DP's within 1e-4.

## Part SC. u_md in Pythia-6.9B and 12B

**Site.** Pythia-1.4B's first rule site at the same relative depth: round(8 · L / 24). That is site 11 for 6.9B
(L 32) and site 12 for 12B (L 36). No sweep.

**Instrument.** u_md per (split, fold): the class-mean difference of the training items' natural site states,
normalized.
- Items come from v2's training pool (`data/das_v2/train_pairs_v2.csv`, subjects as in DAS training).
- The 29 stored pairs keep their folds (`results/das_round2/final_strict/pairs_folds.csv`); the 44 new pairs are
  always in training.
- The behavior filter of v2 is recomputed on each model: a pair stays if both verbs have ≥ 4 items whose M sign
  matches the class.
- **Random directions:** 3 per (split, fold), standard normal then normalized (generator 930001 + 100 · draw +
  10 · split + fold).

**Runs** (bf16, the Pythia defaults of `model_arch`):
- natural readouts of every eval plain passive prompt;
- transfer: the passive plan's bad-side T / I rows of eval plain items, all splits, interchange along u_md and each
  random direction;
- mean ablation of u_md and each random direction, exactly as MA (occurrence-weighted μ).

**Quantities** (eval plain, the C1 / MA joint draws):
- G;
- D and D / G for u_md and random;
- MA's share removed S, for u_md and random.

**Declared** (per model):
- **SC0:** lo95(G) > 0, or no decision.
- **SC1:** lo95(D_umd) > 0, and each random draw's D within ±0.1 G.
- **SC2:** lo95(S_umd) > 0, and lo95(S_umd − S_random_j) > 0 for each j.
- Wording if SC1 + SC2 hold: "at 6.9B / 12B, a class-mean direction fit without DAS optimization at the same relative
  depth transfers to passive *by* at D / G … and mean-ablating it removes S of the natural gap".
- The 1.4B comparison (u_md D / G on the same items, from the stored expanded u_md run) is descriptive.

**Checks** (fail closed):
- self-patch ≤ 0.1;
- identity ablation ≤ 0.1;
- achieved μ bias within 0.05 sd;
- unit norms;
- every planned row finite;
- at least 20 of the 29 stored pairs kept by the filter.

## Forking paths
- GC's hypotheses come from the exploratory draft (disclosed above). The count thresholds (10, 100) are set here.
- FG's selection on half A / evaluation on half B follows phase 1. k = 4 and the 0.5 threshold are set here. The
  passive–active contrast is primary because it is the largest frame difference and has natural T − I gaps of
  opposite sign.
- SC's site comes from the relative-depth rule above. No other site is examined before the decision.
