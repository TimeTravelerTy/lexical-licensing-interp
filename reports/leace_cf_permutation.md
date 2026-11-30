# Permutation control for cross-fitted LEACE (expanded set, 268 pairs, three models)

Rules: `reports/leace_cf_permutation_rules.md`. Scripts: `scripts/run_leace_cf_permutation.py`, `scripts/analyze_leace_cf_permutation.py`. Share of the natural *by* gap remaining after sequential scrubbing at sites 0..K, erasers cross-fitted over 5 verb folds; true labels (stored run, 95% CI) vs 20 permuted verb labelings. P1: true CI upper bound below the permutations' 5th percentile.

| model | K | true share remaining | perm mean | perm 5th pct | perm range | perms ≤ true | removed beyond perms | KL true / perm mean | P1 |
|---|---|---|---|---|---|---|---|---|---|
| Pythia-1.4B | 12 | 0.47 [0.33, 0.56] | 0.99 | 0.98 | 0.97–1.00 | 0/20 | +0.52 | 0.043 / 0.004 | holds |
| Gemma-3-1B | 13 | 0.17 [-0.22, 0.39] | 0.98 | 0.97 | 0.96–1.01 | 0/20 | +0.81 | 0.052 / 0.004 | holds |
| OLMo-2-1B | 8 | 0.43 [0.26, 0.55] | 0.99 | 0.98 | 0.98–1.01 | 0/20 | +0.56 | 0.04 / 0.003 | holds |

Plain only (descriptive): Pythia-1.4B true 0.48 [0.22, 0.62], perm mean 0.99 (0.96–1.01); Gemma-3-1B true 0.17 [-0.58, 0.44], perm mean 0.98 (0.95–1.04); OLMo-2-1B true 0.43 [0.00, 0.61], perm mean 0.99 (0.97–1.03).

## Checks

```
{
 "pythia": {
  "natural_across_parts_max_abs": 0.0,
  "distinct_labelings": 20,
  "eraser_ranks": [
   1
  ],
  "label_corr_max_abs": 0.000564770227941079,
  "label_mean_range": [
   0.49986623863028357,
   0.5001486237441294
  ],
  "train_corr_by_fold_max_abs": 0.06061132760848312,
  "natural_vs_stored_max_abs": 8.881784197001252e-16,
  "true_rerun_share": 0.46686064367786073,
  "stored_share_recomputed": 0.46686064367786073,
  "true_vs_stored_prompt_max_abs": 1.7763568394002505e-15
 },
 "gemma": {
  "natural_across_parts_max_abs": 0.0,
  "distinct_labelings": 20,
  "eraser_ranks": [
   1
  ],
  "label_corr_max_abs": 0.000564770227941079,
  "label_mean_range": [
   0.49986623863028357,
   0.5001486237441294
  ],
  "train_corr_by_fold_max_abs": 0.0647399174976295,
  "natural_vs_stored_max_abs": 8.881784197001252e-16,
  "true_rerun_share": 0.16796580307708545,
  "stored_share_recomputed": 0.16796580307708545,
  "true_vs_stored_prompt_max_abs": 8.881784197001252e-16
 },
 "olmo": {
  "natural_across_parts_max_abs": 0.0,
  "distinct_labelings": 20,
  "eraser_ranks": [
   1
  ],
  "label_corr_max_abs": 0.000564770227941079,
  "label_mean_range": [
   0.49986623863028357,
   0.5001486237441294
  ],
  "train_corr_by_fold_max_abs": 0.07017237076940208,
  "natural_vs_stored_max_abs": 1.7763568394002505e-15,
  "true_rerun_share": 0.43376340732121,
  "stored_share_recomputed": 0.43376340732121,
  "true_vs_stored_prompt_max_abs": 1.7763568394002505e-15
 }
}
```

