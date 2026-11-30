# Graded check, readers per construction, and the Pythia scale check (declared Nov 30, before any run; FG and SC revised the same day before any full run)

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

## Part FG. The coordinate's readers in each construction (Pythia 8, v2; revised Nov 30 before any full run)

**Revision (user, before any full run).** The first version targeted the *by* contrast between passives and actives.
That focus is historical: passives were the first transfer test. The other constructions are read on their own
continuations. So every frame is now read on its own natural readout R_F:
- passive: log P(" by");
- active: log P(O), the object set;
- object relative: L_OR = log P(MAIN) − log P(PREP);
- tough construction: L_TC = log P(END) − log P(PREP), with the construction test's token sets.

The mechanistic question becomes: which components carry the edit's effect on each construction's own readout? Are
they the same components across constructions? And do they carry the model's own T − I contrast there? A
per-construction mean ablation is added so that §4's dependence number is not tied to passives either. Only the
code-path smoke had run under the first version: 3 pairs, no reading. All four readouts are saved for every row.

**Keys.** The direct-path check's keys, rebuilt by `run_v2_direct_path.build_keys` with the same seed and checked
equal. Pairs are split by the phase-1 halves (`conjunction_selection.npz`): half A (43) selects, half B (46) evaluates.
The natural T − I gap on R_F is positive in every frame.

**Components.** The attention output (`attention.dense`) and the MLP output of layers 8–23 at the anchor: 32
components.

**Single clamps:** m_c(F) = D_F − D_F,−c on R_F, where c's anchor output is set to II's.

**Selection (half A):**
- S_4(F): the 4 components with the largest m_c(F);
- S_4(shared): the 4 with the largest mean over frames of m_c(F) / D_F;
- top 1 / 2 / 8 per frame (descriptive);
- 50 random 4-sets (seed 31).

**FG1** (declared, per frame, half B): σ_F = 1 − D_S(F) / D(F), with S = S_4(F) jointly set to II's values.
- **Beyond random:** lo95(σ_F − mean σ_rand) > 0.
- **"Most":** lo95(σ_F) > 0.5.
- Wording per frame: "four components carry σ_F of the edit's effect on the construction's own readout, more than
  random sets of four"; "most" only on the second rule.

**FG-shared** (declared): S_4(shared) is beyond random in every frame. Holds: "a shared set of readers". Fails: the
readers are construction-specific; report the overlap of the S_4(F) and the cross-frame σ matrix.

**FG2** (declared, per frame, half B): natural swap, the T prompt with S_4(F)'s anchor outputs set to the I prompt's.
- c_F = (g_F − g_S) / g_F on R_F.
- **Holds if** lo95(c_F) > 0 and lo95(c_F − mean c_rand) > 0.
- Wording: "the components that carry the edit's effect also carry part of the model's own T − I contrast in this
  construction". Where it fails, the C4 limit sentence applies to them.
- Descriptive: the restoring direction, S_4(shared), and all 32.

**FG-MA** (declared, per frame, both halves): mean ablation of the v2 coordinate on each frame's natural T and I
prompts.
- Basis: the split-0 basis of the key's fold. μ = the mean of h·u over that frame's T and I prompts.
- Controls: 3 random directions per fold (seed 41).
- S_F = 1 − g_abl / g on R_F.
- **Holds if** lo95(g_F) > 0, lo95(S_F) > 0, and lo95(S_F − S_random_j) > 0 for each j.
- Wording: "setting the coordinate to its mean removes S_F of the model's own T − I contrast in this construction".

**Descriptive:**
- the direct part (all 32 clamped) on each frame's own readout;
- singles;
- heads of the attention layers in the union of the S_4(F) (per-head clamps, keys with slot < 4, ranked on half A,
  reported on half B);
- the top heads' attention from the anchor to the auxiliary, *that*, *to* / *easy*, the verb and the rest (eager, half
  B natural bases).

**Checks** (fail closed):
- the keys equal DP's;
- empty-set clamps equal TT (1e-4);
- the all-32 joint clamp's *by* equals DP's residual-only Dr (1e-3);
- the natural *by* readouts equal DP's (1e-4);
- every single finite.

## Part SC. u_md in Pythia-6.9B and 12B

**Site.** Pythia-1.4B's first rule site at the same relative depth: round(8 · L / 24). That is site 11 for 6.9B
(L 32) and site 12 for 12B (L 36). No sweep.

**Instruments** (revised Nov 30 before any full run, after the user noted a DAS fit at this scale is cheap: about
2 minutes per 15 fits at 6.9B, from the round-5 feasibility timing):
- **v2-recipe DAS:** rank 1, `run_das_round2.train` on the fold's training items. Settings are those of Pythia-1.4B
  site 8's v2 final: epochs 3, lr 0.01, batch 64, 4 cross and 2 same swaps. Seed 10000 + 100 · split + fold.
- **The shuffled-label comparator, as in v2:** verb-level permutation rng(100 · split + fold), seed 777 + 100 · split
  + fold.
- **u_md:** the class-mean difference of the same training items' natural site states, normalized.
- Held-out active cross-class IIA of each (the 29 stored pairs' held-out fold) is reported as a fit diagnostic.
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

**Declared** (per model; DAS primary, u_md beside it):
- **SC0:** lo95(G) > 0, or no decision.
- **SC1** (das, umd): lo95(D) > 0, and each random draw's D within ±0.1 G.
- **SC-A1:** lo95(D_das − D_shuffled) > 0, as C1's A1.
- **SC2** (das, umd): lo95(S) > 0, and lo95(S − S_random_j) > 0 for each j.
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
- FG's selection on half A / evaluation on half B follows phase 1. k = 4 and the 0.5 threshold are set here.
- SC's site comes from the relative-depth rule above. No other site is examined before the decision.

## Amendments (Nov 30, after Codex's pre-run review; before any full run)
Only smoke runs had run (3 pairs or 20 verbs; nothing read as evidence). Changes:

**GC**
- **Excluded pairs.** The 8 fold-protected eval pairs are in the stored fit inventory: 12 of the 15 bases have seen
  those 16 verbs. They are excluded, leaving 425 verbs (448 − 16 − 7 contaminated I verbs).
- **Scale.** The scale is declared as a stored-reference scale: the 29 stored pairs' training-fold items, fitting
  subjects only (no David). It is not each basis's exact fitting rows (v2's 44 new pairs are not in `items.csv`).
  Positions enter only as within-class ranks.
- **Fail-closed checks:**
  - every basis's class separation (μ_T − μ_I) / pooled sd ≥ 0.5;
  - all graded-check count queries fetched;
  - smoke runs rejected.
- **Readings.** Positive results are phrased as associations with the corpus proxies. OB conditions on two
  continuations ("the" vs "."). PS includes adjectival and other non-passive uses (round-5 count audit).
- **Exclusions** are reported by subtype. I-plain-only and I-prep-only are descriptive sensitivities.
- **Agreement across models is counted per predictor:** the paper states OB (or PS) if it holds in both classes in at
  least 2 of the 3 models.

**FG**
- **Gates:**
  - the half-A D_F used for selection is positive in every frame;
  - FG1 requires lo95(D_F) > 0 on half B, and "carries" requires lo95(σ_F) > 0 as well as beyond random;
  - FG2 requires lo95(g_F) > 0 on half B.
- **Wording.** A shared-set failure means "sharing unresolved", not "construction-specific"; specificity is not
  claimed. FG2 makes no class-specific claim: the swap also moves lexical and positional information. A set is called
  an edit reader in a frame only where FG1 holds there too.
- **μ for the per-construction mean ablation** is occurrence-weighted (each natural row's T and I prompt once), as MA.
- **Fail-closed checks:** non-finite joint or natural rows; smoke runs. Fixed a report bug (head ranking).

**SC**
- **IIA population.** Held-out IIA is evaluated on all 29 stored pairs on the original folds (unfiltered), so the
  population does not depend on each model's filter.
- **Fail-closed checks:**
  - bases have 15 keys and unit norms;
  - every planned transfer and ablation row is present (row order checked) and finite;
  - the zero-basis MA gap and the natural G agree within 0.01 nats;
  - smoke runs rejected.
- **Run list:** v2-recipe DAS and the shuffled comparator, u_md, and 3 random directions. The 1.4B u_md comparison
  stays descriptive: scale and fit inventory both differ.

**FG, after the full run's checks (before any FG number was produced).** The empty-set check failed closed: max
|empty − TT| = 1.08e-4 nats against a 1e-4 tolerance. The median and the 99th percentile were exactly 0. The joint
clamps run in half-B-only batches, so a few keys differ from the singles' TT in fp32 batch composition. The other
checks passed (all-32 clamp vs DP residual-only 5e-5; natural readouts vs DP 2e-6). The tolerance is now 1e-3, as
for the DP clamp check. The analysis had written INVALID and no decision, so no FG number was seen.

**GC, at the first analysis (before any GC number was produced).** The separation check was written signed. It failed
closed for OLMo, whose v2 bases point the other way: (μ_T − μ_I) / sd ≈ −8 to −11. The basis sign is arbitrary (DP
found OLMo's Δc negative), and z = (h·u − μ_I) / (μ_T − μ_I) absorbs it. The check guards against tiny separations,
so it is now |(μ_T − μ_I) / sd| ≥ 0.5.

## Extension (Nov 30, after FG was read): FG-MA in Gemma and OLMo
The per-construction mean ablation is extended to Gemma (site 5) and OLMo (site 9), with the same rule and wording
as FG-MA. `run_construction_ablation.py` uses the direct-path keys' natural rows (all eval plain pairs), and the Pythia
rerun must reproduce FG's readouts (1e-4). Declared per model and frame: lo95(g) > 0, lo95(S_v2) > 0, and
lo95(S_v2 − S_random_j) > 0 for each j. Pythia's FG-MA result was seen before this extension; Gemma's and OLMo's were
not.
