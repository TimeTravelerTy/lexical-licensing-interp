# Rank-k cross-fitted erasure (Pythia-1.4B)

Rules: `reports/leace_rankk_rules.md`. Scripts: `scripts/run_leace_rankk.py`, `scripts/analyze_leace_rankk.py`. Share of a held-out verb's natural *by* gap remaining after erasure (268 pairs, 5 verb folds, cross-fitted); 95% two-way cluster bootstrap CIs (pairs × contexts, the same draws throughout). class k: the rank-1 LEACE direction plus k − 1 further directions from the training pairs' T–I contrasts; within k: plus k − 1 directions from same-class verb contrasts; random 8: plus 7 random whitened directions.

## Scrub 0–12 (primary)

| eraser | share remaining (all) | plain | mean KL | held-out probe (site 8) |
|---|---|---|---:|---:|
| class1 | 0.47 [0.33, 0.56] | 0.48 [0.22, 0.62] | 0.043 | 0.744 |
| class2 | 0.43 [0.28, 0.53] | 0.44 [0.19, 0.59] | 0.057 | 0.746 |
| class3 | 0.42 [0.27, 0.52] | 0.46 [0.21, 0.60] | 0.068 | 0.746 |
| class4 | 0.41 [0.26, 0.50] | 0.43 [0.19, 0.56] | 0.077 | 0.755 |
| class5 | 0.41 [0.28, 0.51] | 0.47 [0.27, 0.60] | 0.088 | 0.762 |
| class6 | 0.42 [0.29, 0.51] | 0.50 [0.30, 0.62] | 0.098 | 0.761 |
| class7 | 0.40 [0.28, 0.50] | 0.47 [0.28, 0.60] | 0.110 | 0.758 |
| class8 | 0.39 [0.26, 0.48] | 0.48 [0.28, 0.60] | 0.121 | 0.750 |
| random8 | 0.37 [0.22, 0.52] | 0.35 [0.09, 0.56] | 0.614 | 0.615 |
| within2 | 0.45 [0.31, 0.54] | 0.45 [0.20, 0.59] | 0.060 | 0.744 |
| within4 | 0.43 [0.29, 0.52] | 0.41 [0.14, 0.55] | 0.086 | 0.761 |
| within8 | 0.34 [0.19, 0.44] | 0.36 [0.11, 0.50] | 0.135 | 0.742 |

- Delta_8 (all): +0.08 [+0.02, +0.15]
- C_2 (all): +0.02 [-0.02, +0.06]
- C_4 (all): +0.02 [-0.03, +0.08]
- C_8 (all): -0.05 [-0.13, +0.03]
- R_8 (all): -0.01 [-0.17, +0.15]
- Delta_8 (plain): +0.00 [-0.14, +0.11]
- C_2 (plain): +0.01 [-0.05, +0.07]
- C_4 (plain): -0.01 [-0.11, +0.07]
- C_8 (plain): -0.12 [-0.27, +0.02]
- R_8 (plain): -0.13 [-0.36, +0.13]

## Single site 8

| eraser | share remaining (all) | plain | mean KL | held-out probe (site 8) |
|---|---|---|---:|---:|
| class1 | 0.51 [0.37, 0.60] | 0.56 [0.33, 0.67] | 0.027 | 0.661 |
| class2 | 0.50 [0.37, 0.59] | 0.54 [0.31, 0.66] | 0.029 | 0.663 |
| class3 | 0.50 [0.37, 0.59] | 0.53 [0.30, 0.65] | 0.030 | 0.661 |
| class4 | 0.50 [0.38, 0.59] | 0.54 [0.32, 0.65] | 0.031 | 0.656 |
| class5 | 0.50 [0.37, 0.59] | 0.55 [0.34, 0.66] | 0.033 | 0.658 |
| class6 | 0.49 [0.36, 0.58] | 0.55 [0.34, 0.66] | 0.034 | 0.660 |
| class7 | 0.48 [0.35, 0.57] | 0.55 [0.34, 0.66] | 0.036 | 0.661 |
| class8 | 0.47 [0.34, 0.56] | 0.54 [0.32, 0.65] | 0.037 | 0.661 |
| random8 | 0.51 [0.39, 0.60] | 0.55 [0.33, 0.67] | 0.032 | 0.651 |
| within2 | 0.49 [0.35, 0.58] | 0.52 [0.28, 0.65] | 0.030 | 0.667 |
| within4 | 0.49 [0.36, 0.57] | 0.51 [0.27, 0.63] | 0.034 | 0.671 |
| within8 | 0.48 [0.35, 0.57] | 0.50 [0.26, 0.62] | 0.039 | 0.670 |

- Delta_8 (all): +0.04 [+0.01, +0.06]
- C_2 (all): -0.01 [-0.03, +0.00]
- C_4 (all): -0.01 [-0.04, +0.01]
- C_8 (all): +0.01 [-0.03, +0.04]
- R_8 (all): +0.04 [+0.01, +0.07]
- Delta_8 (plain): +0.02 [-0.02, +0.06]
- C_2 (plain): -0.02 [-0.05, +0.01]
- C_4 (plain): -0.03 [-0.08, +0.01]
- C_8 (plain): -0.03 [-0.09, +0.01]
- R_8 (plain): +0.02 [-0.03, +0.06]

**Reading (scrub 0–12, pooled all): residue not in further shared directions**

## Checks

```
{
 "invalid": [],
 "natural_across_parts_max_abs": 0.0,
 "class1_scrub_vs_reference_max_abs": 0.00022459030151367188,
 "class1_scrub_share_vs_reference": [
  0.46686081111644956,
  0.46686064367786073
 ],
 "class1_single8_vs_reference_max_abs": 2.6226043701171875e-05,
 "class1_single8_share_vs_reference": [
  0.5092579970815995,
  0.5092579978749284
 ],
 "trace_branch_count": 0,
 "contrasts": {
  "class_f0": 214,
  "class_f1": 214,
  "class_f2": 214,
  "class_f3": 215,
  "class_f4": 215,
  "random_f0": 0,
  "random_f1": 0,
  "random_f2": 0,
  "random_f3": 0,
  "random_f4": 0,
  "within_f0": 214,
  "within_f1": 214,
  "within_f2": 214,
  "within_f3": 214,
  "within_f4": 214
 }
}
```
