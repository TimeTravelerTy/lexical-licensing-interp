# Permutation control for cross-fitted LEACE on the expanded set: rules (declared Nov 30, before any run)

Purpose: calibrate §4's cross-fitted LEACE headline (erasers fit on other verbs remove 0.53 / 0.83 / 0.57 of a new
verb's passive *by* gap; Pythia / Gemma / OLMo, 268 pairs, `reports/expanded_eval_rules.md` D) against erasers fit
the same way with permuted verb labels. `reports/expanded_eval_rules.md` D already declared this control and its rule
("the true-label CI must lie below the permutations' 5th percentile, as in Settled 1"); this file fixes the details.
The stored 20-permutation control (Settled 1, item 6) is in-sample and on 126 pairs, so it does not calibrate the
cross-fitted headline.

## Design

- **Items, folds, fitting:** exactly the stored cross-fitted run (`run_leace_necessity.py --extra-pairs`, outputs
  `results/{m}/expanded_eval/leace_cf`):
  - 268 pairs × 126 curated `was` contexts, T and I prompt each (67,284 prompts);
  - the same 5 verb-level folds (seed 0);
  - erasers for fold f fit on the other folds' prompts and applied to fold f's prompts;
  - LeaceFitter defaults, float64 statistics, rank 1;
  - the same batching (fit: the training prompts sorted by length; evaluation: all prompts sorted by length).
- **Condition:** the declared primary scrub range only: sequential concept scrubbing at sites 0..K with K = 12
  (Pythia), 13 (Gemma), 8 (OLMo). Eraser L of fold f is fit on the site-L states of fold f's training prompts with that
  fold's erasers 0..L−1 applied.
- **Permuted labels:** for permutation j (j = 0..19, seed 1000 + j), exactly half of the 268 T verbs and half of the
  268 I verbs are flipped at random; every prompt takes its verb's permuted label. This is the stored control's
  scheme. The label is balanced and uncorrelated with class over prompts (|r| < 0.05 required; about 6e-4,
  not exactly 0, because original verbs have 125 contexts and new verbs 126). Labels are permuted over all verbs, then the cross-fitting runs as usual, so each fold's eraser sees
  only its training verbs' permuted labels.
- **True labels** are run through the same code once (part 0) as a reproduction check.
- **Measured on the true items:**
  - log P(" by") at the participle's last token (the erasure and readout position);
  - KL(P_natural ‖ P_erased) there, with the natural readout recomputed in the same batch.

## Estimates

- Per permutation: share of the natural *by* gap remaining = mean item gap (T − I log P(by)) after erasure / natural
  mean item gap. This is pooled over all 268 pairs and item-weighted, as the point estimate of
  `analyze_expanded_leace.py`.
- Over the 20 permutations: mean, 5th percentile (numpy linear interpolation), range.
- True labels: the stored pooled-all estimate and its 95% two-way cluster-bootstrap CI (`expanded_summary.csv`):
  - Pythia 0.47 [0.33, 0.56];
  - Gemma 0.17 [−0.22, 0.39];
  - OLMo 0.43 [0.26, 0.55].

## Rule (per model)

**P1:** the true-label CI upper bound lies below the permutations' 5th percentile. If P1 holds, the headline is
stated with the permutation numbers beside it. The paper's wording is: "erasers fit on other verbs remove R of a new
verb's *by* gap; fit with permuted verb labels, they remove R_perm (range)". If P1 fails in a model, that model's
cross-fitted number is reported as not distinguishable from erasing a random verb partition.

## Descriptive (no rule)

- Mean KL, true vs permutations: is the true eraser's removal bought with more disruption of the distribution?
- The plain-only subset (133 pairs).
- Removal beyond the permutations: perm mean share − true share.

## Checks (any failure makes the model's result invalid until explained)

- The true-label rerun reproduces the stored run's pooled share at scrub 0..K within 0.005. The per-prompt max |Δ| of
  log P(by) is reported.
- Natural log P(by) equals the stored run's per prompt within 1e-3, and is equal across parts within 1e-3.
- Every eraser is rank 1.
- Permuted labels: |r| with class < 0.05 over prompts, mean 0.5 ± 0.05. The per-fold training-set correlation is
  reported.
- Not a smoke run, and 20 distinct permutations.

## Paper consequence, fixed now

The in-sample LEACE comparison leaves the main text whatever this shows. With the mean ablation (MA, FG-MA) leading §4
as the coordinate's own dependence number, it no longer carries anything. The in-sample result moves to the appendix,
labelled as the 126-pair run. The learning curve is dropped, since it only served to read the in-sample advantage.

## Amendments before the full run (Nov 30, after the smoke runs and a Codex pre-run review)

1. Wording: the label correlation is about 6e-4, not 0 (125 vs 126 contexts per verb).
2. Added checks: all parts share fitting settings (model, folds, split seed, batch size, seed base, inputs) and fold
   assignment; every labelset appears in exactly one part; the 20 permutations are 20 distinct labelings (read from
   labels.csv, not their names).
3. Limit, recorded for the readings: P1 shows the true-label eraser removes more than erasing an arbitrary verb
   partition. It does not show selectivity: a class eraser could remove a transferable direction that co-varies with
   class (morphology, semantics). KL is reported but does not rule this out. Per-fold training correlation of the
   permuted labels with class reaches about 0.07, which makes the null conservative (it can pick up a little class
   signal).

## Result (Nov 30; jobs at 77cf0f2, `reports/leace_cf_permutation.md`)

| model | K | true share remaining | permutations: mean (range) | removed beyond perms | KL true / perm | P1 |
|---|---|---|---|---|---|---|
| Pythia-1.4B | 12 | 0.47 [0.33, 0.56] | 0.99 (0.97–1.00) | +0.52 | 0.043 / 0.004 | holds |
| Gemma-3-1B | 13 | 0.17 [−0.22, 0.39] | 0.98 (0.96–1.01) | +0.81 | 0.052 / 0.004 | holds |
| OLMo-2-1B | 8 | 0.43 [0.26, 0.55] | 0.99 (0.98–1.01) | +0.56 | 0.040 / 0.003 | holds |

- **All checks pass.**
  - The true-label rerun reproduces the stored run per prompt (max |Δ| 2e-15).
  - Natural readouts equal the stored ones, and every eraser is rank 1.
  - 20 distinct labelings; label |r| with class ≤ 6e-4; per-fold training |r| ≤ 0.07.
- **P1 holds in all three models.** No permutation comes within 0.4 of the true share.
- **Erasing an arbitrary verb partition removes almost nothing** (≤ 0.04 of the gap). The cross-fitted headline is
  therefore class information, not a by-product of erasing some verb-level direction.
- **KL is about 10× larger for the class eraser.** It is small in absolute terms (0.04–0.05 nats), and expected for
  an eraser that removes a used direction. Stated as descriptive, under the selectivity limit of amendment 3.
- The plain-only subset gives the same picture (permutation means 0.98–0.99).
