# Alternating verbs along the v2 coordinate (three models)

Rules: `reports/alternators_rules.md`. Positions: `run_graded_check.py --verbs` (training I = 0, T = 1); reference T / I = the graded check's held-out verbs. CI = causative / inchoative, UO = unspecified object.

## AM1: medians (v2)

| model | I | CI | UO | alternators | T | alt − I | T − alt | AM1 (pooled / CI / UO) |
|---|---|---|---|---|---|---|---|---|
| Pythia-1.4B, site 8 | 0.13 | 0.73 | 0.71 | 0.72 | 0.90 | +0.59 [+0.53, +0.64] | +0.19 [+0.14, +0.24] | True / True / True |
| Gemma-3-1B, site 5 | 0.16 | 0.59 | 0.65 | 0.61 | 0.78 | +0.45 [+0.40, +0.51] | +0.16 [+0.11, +0.22] | True / True / True |
| OLMo-2-1B, site 9 | 0.12 | 0.77 | 0.73 | 0.75 | 0.96 | +0.62 [+0.57, +0.67] | +0.21 [+0.16, +0.26] | True / True / True |

## AM2: order within the alternating verbs (v2; partial Spearman, type as covariate)

| model | n | z ~ OB given (PS, F, type) | z ~ PS given (OB, F, type) | CI − UO median | AM2 / AM2-PS |
|---|---|---|---|---|---|
| Pythia-1.4B, site 8 | 166 | +0.58 [+0.47, +0.67] | +0.20 [+0.05, +0.34] | +0.02 [-0.11, +0.10] | True / True |
| Gemma-3-1B, site 5 | 166 | +0.43 [+0.30, +0.54] | +0.21 [+0.06, +0.35] | -0.06 [-0.14, +0.04] | True / True |
| OLMo-2-1B, site 9 | 166 | +0.65 [+0.54, +0.73] | +0.22 [+0.07, +0.36] | +0.04 [-0.08, +0.10] | True / True |

## Descriptive

| model | within CI: OB / PS | within UO: OB / PS | u_md: AM1 pooled, alt − I / T − alt | u_md: AM2 OB / PS |
|---|---|---|---|---|
| Pythia-1.4B, site 8 | +0.59 [+0.40, +0.74] / +0.17 [-0.10, +0.41] | +0.56 [+0.41, +0.68] / +0.23 [+0.02, +0.41] | +0.48 [+0.43, +0.55] / +0.20 [+0.14, +0.26] | +0.52 [+0.40, +0.62] / +0.20 [+0.04, +0.35] |
| Gemma-3-1B, site 5 | +0.43 [+0.21, +0.60] / +0.15 [-0.08, +0.39] | +0.41 [+0.25, +0.55] / +0.25 [+0.06, +0.43] | +0.76 [+0.58, +0.94] / -0.29 [-0.49, -0.08] | +0.09 [-0.06, +0.25] / +0.06 [-0.09, +0.21] |
| OLMo-2-1B, site 9 | +0.62 [+0.42, +0.76] / -0.01 [-0.27, +0.25] | +0.68 [+0.56, +0.77] / +0.39 [+0.20, +0.55] | +0.52 [+0.46, +0.58] / +0.22 [+0.17, +0.29] | +0.59 [+0.48, +0.69] / +0.20 [+0.05, +0.35] |

**Declared (v2):** {"pythia": {"AM1_ALT": true, "AM1_CI": true, "AM1_UO": true, "AM2": true, "AM2-PS": true}, "gemma": {"AM1_ALT": true, "AM1_CI": true, "AM1_UO": true, "AM2": true, "AM2-PS": true}, "olmo": {"AM1_ALT": true, "AM1_CI": true, "AM1_UO": true, "AM2": true, "AM2-PS": true}}

Checks: counts {'queries': 2768, 'fetched': 2768, 'approx': 0}; {"pythia": {"gc_rerun_max_abs_dz": 0.0, "gc_rerun_n": 20, "scale_equal_gc": true}, "gemma": {"gc_rerun_max_abs_dz": 1.7441454380762167e-07, "gc_rerun_n": 20, "scale_equal_gc": true}, "olmo": {"gc_rerun_max_abs_dz": 0.0, "gc_rerun_n": 20, "scale_equal_gc": true}}

