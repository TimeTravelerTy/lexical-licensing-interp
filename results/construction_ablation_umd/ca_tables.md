# Per-construction mean ablation with u_md (three models)

Rules: `reports/construction_ablation_umd_rules.md`. S = share of the model's own T − I contrast removed by setting the coordinate to its mean at the verb. Paired bootstrap over pairs (2,000, seed 17).

Checks: {"pythia_site8": {"unit_norm_v2": true, "unit_norm_umd": true, "folds_equal_v2_umd": true, "unit_norm_shuffled": true, "folds_equal_v2_shuffled": true, "umd_sha_equals_fit_meta": true, "keys_equal_dp": true, "finite": true, "stored_rows_matched": 2759, "stored_rows": 2759, "natural_vs_stored_max": 0.0, "ablated_vs_stored_max": 0.0}, "pythia_site12": {"unit_norm_v2": true, "unit_norm_umd": true, "folds_equal_v2_umd": true, "unit_norm_shuffled": true, "folds_equal_v2_shuffled": true, "umd_sha_equals_fit_meta": true, "keys_equal_dp": true, "finite": true}, "gemma_site5": {"unit_norm_v2": true, "unit_norm_umd": true, "folds_equal_v2_umd": true, "unit_norm_shuffled": true, "folds_equal_v2_shuffled": true, "umd_sha_equals_fit_meta": true, "keys_equal_dp": true, "finite": true, "stored_rows_matched": 2759, "stored_rows": 2759, "natural_vs_stored_max": 0.0, "ablated_vs_stored_max": 0.0}, "gemma_site8": {"unit_norm_v2": true, "unit_norm_umd": true, "folds_equal_v2_umd": true, "unit_norm_shuffled": true, "folds_equal_v2_shuffled": true, "umd_sha_equals_fit_meta": true, "keys_equal_dp": true, "finite": true}, "olmo_site9": {"unit_norm_v2": true, "unit_norm_umd": true, "folds_equal_v2_umd": true, "unit_norm_shuffled": true, "folds_equal_v2_shuffled": true, "umd_sha_equals_fit_meta": true, "keys_equal_dp": true, "finite": true, "stored_rows_matched": 2759, "stored_rows": 2759, "natural_vs_stored_max": 0.0, "ablated_vs_stored_max": 0.0}, "olmo_site11": {"unit_norm_v2": true, "unit_norm_umd": true, "folds_equal_v2_umd": true, "unit_norm_shuffled": true, "folds_equal_v2_shuffled": true, "umd_sha_equals_fit_meta": true, "keys_equal_dp": true, "finite": true}}

## CA1 / CA2: first (declared) rule site, own readout

| model | site | frame (readout) | g (nats) | S v2 | S u_md | S shuffled | S random (3) | v2 − u_md | CA2 words | CA1 |
|---|---|---|---|---|---|---|---|---|---|---|
| pythia | 8 | passive (by) | +0.73 [+0.43, +1.00] | +0.38 [+0.27, +0.64] | +0.31 [+0.23, +0.52] | +0.25 [+0.18, +0.43] | +0.00, +0.00, +0.00 | +0.06 [+0.03, +0.13] | v2 removes more | True |
| pythia | 8 | active (O) | +2.23 [+2.03, +2.42] | +0.65 [+0.60, +0.70] | +0.37 [+0.33, +0.42] | +0.39 [+0.35, +0.43] | +0.00, -0.00, -0.00 | +0.28 [+0.25, +0.30] | v2 removes more | True |
| pythia | 8 | OR (LOR) | +2.42 [+2.12, +2.71] | +0.62 [+0.56, +0.70] | +0.47 [+0.42, +0.54] | +0.37 [+0.33, +0.42] | +0.00, +0.00, -0.00 | +0.15 [+0.12, +0.19] | v2 removes more | True |
| pythia | 8 | TC (LTC) | +1.70 [+1.42, +1.97] | +0.59 [+0.51, +0.68] | +0.43 [+0.37, +0.51] | +0.35 [+0.30, +0.41] | -0.00, -0.00, +0.00 | +0.16 [+0.12, +0.20] | v2 removes more | True |
| gemma | 5 | passive (by) | +0.43 [+0.19, +0.66] | +0.80 [+0.49, +1.72] | +0.23 [-0.07, +0.79] | +0.16 [-0.17, +0.53] | -0.00, +0.01, -0.00 | +0.57 [+0.22, +1.30] | v2 removes more | False |
| gemma | 5 | active (O) | +2.16 [+1.92, +2.38] | +0.66 [+0.58, +0.75] | +0.47 [+0.35, +0.60] | +0.36 [+0.30, +0.42] | +0.00, -0.00, -0.00 | +0.20 [+0.08, +0.31] | v2 removes more | True |
| gemma | 5 | OR (LOR) | +2.11 [+1.80, +2.42] | +0.35 [+0.27, +0.44] | +0.32 [+0.22, +0.42] | +0.28 [+0.22, +0.35] | +0.00, +0.01, -0.00 | +0.03 [-0.08, +0.15] | not resolved | True |
| gemma | 5 | TC (LTC) | +0.86 [+0.64, +1.09] | +0.23 [+0.06, +0.40] | +0.37 [+0.23, +0.52] | +0.18 [+0.08, +0.29] | +0.00, +0.00, +0.00 | -0.13 [-0.33, +0.05] | not resolved | True |
| olmo | 9 | passive (by) | +0.55 [+0.29, +0.80] | +0.20 [+0.14, +0.39] | +0.15 [+0.11, +0.29] | +0.15 [+0.09, +0.28] | -0.00, +0.00, +0.00 | +0.05 [+0.03, +0.11] | v2 removes more | True |
| olmo | 9 | active (O) | +2.29 [+2.09, +2.47] | +0.66 [+0.61, +0.71] | +0.38 [+0.34, +0.42] | +0.40 [+0.37, +0.44] | +0.00, +0.00, +0.00 | +0.27 [+0.25, +0.30] | v2 removes more | True |
| olmo | 9 | OR (LOR) | +2.61 [+2.34, +2.89] | +0.38 [+0.34, +0.42] | +0.26 [+0.23, +0.30] | +0.22 [+0.19, +0.24] | -0.00, +0.00, -0.00 | +0.12 [+0.10, +0.14] | v2 removes more | True |
| olmo | 9 | TC (LTC) | +1.52 [+1.25, +1.81] | +0.33 [+0.28, +0.41] | +0.23 [+0.19, +0.28] | +0.20 [+0.17, +0.25] | +0.00, +0.00, -0.00 | +0.10 [+0.08, +0.13] | v2 removes more | True |

## CA4: second (descriptive) rule site, own readout

| model | site | frame (readout) | g (nats) | S v2 | S u_md | S shuffled | S random (3) | v2 − u_md | CA2 words |
|---|---|---|---|---|---|---|---|---|---|
| pythia | 12 | passive (by) | +0.73 [+0.43, +1.00] | +0.35 [+0.25, +0.60] | +0.39 [+0.29, +0.65] | +0.13 [+0.09, +0.22] | +0.00, -0.00, +0.00 | -0.04 [-0.08, -0.01] | u_md removes more |
| pythia | 12 | active (O) | +2.23 [+2.03, +2.42] | +0.83 [+0.78, +0.88] | +0.44 [+0.39, +0.49] | +0.43 [+0.40, +0.47] | +0.00, -0.00, +0.00 | +0.39 [+0.36, +0.42] | v2 removes more |
| pythia | 12 | OR (LOR) | +2.42 [+2.12, +2.71] | +0.28 [+0.25, +0.32] | +0.33 [+0.30, +0.37] | +0.12 [+0.11, +0.14] | +0.00, +0.00, +0.00 | -0.05 [-0.07, -0.03] | u_md removes more |
| pythia | 12 | TC (LTC) | +1.70 [+1.42, +1.97] | +0.31 [+0.27, +0.36] | +0.35 [+0.30, +0.41] | +0.12 [+0.10, +0.14] | -0.00, +0.00, -0.00 | -0.04 [-0.06, -0.02] | u_md removes more |
| gemma | 8 | passive (by) | +0.43 [+0.19, +0.66] | +0.80 [+0.52, +1.77] | +0.85 [+0.55, +1.88] | +0.42 [+0.27, +0.87] | +0.00, +0.00, +0.01 | -0.05 [-0.21, +0.05] | not resolved |
| gemma | 8 | active (O) | +2.16 [+1.92, +2.38] | +0.69 [+0.64, +0.75] | +0.40 [+0.35, +0.45] | +0.41 [+0.37, +0.45] | +0.00, +0.00, -0.00 | +0.30 [+0.25, +0.34] | v2 removes more |
| gemma | 8 | OR (LOR) | +2.11 [+1.80, +2.42] | +0.50 [+0.44, +0.57] | +0.49 [+0.42, +0.57] | +0.24 [+0.20, +0.29] | +0.00, +0.01, +0.00 | +0.01 [-0.03, +0.06] | comparable |
| gemma | 8 | TC (LTC) | +0.86 [+0.64, +1.09] | +0.52 [+0.42, +0.70] | +0.57 [+0.46, +0.76] | +0.26 [+0.20, +0.35] | -0.00, +0.00, +0.01 | -0.05 [-0.11, +0.01] | not resolved |
| olmo | 11 | passive (by) | +0.55 [+0.29, +0.80] | +0.13 [+0.09, +0.26] | +0.16 [+0.11, +0.30] | +0.06 [+0.04, +0.13] | +0.00, +0.00, -0.00 | -0.03 [-0.05, -0.01] | u_md removes more |
| olmo | 11 | active (O) | +2.29 [+2.09, +2.47] | +0.84 [+0.79, +0.89] | +0.50 [+0.46, +0.55] | +0.45 [+0.41, +0.48] | +0.00, +0.00, +0.00 | +0.34 [+0.31, +0.37] | v2 removes more |
| olmo | 11 | OR (LOR) | +2.61 [+2.34, +2.89] | +0.13 [+0.11, +0.16] | +0.15 [+0.13, +0.18] | +0.06 [+0.05, +0.07] | -0.00, -0.00, -0.00 | -0.02 [-0.03, -0.01] | u_md removes more |
| olmo | 11 | TC (LTC) | +1.52 [+1.25, +1.81] | +0.15 [+0.12, +0.19] | +0.14 [+0.12, +0.17] | +0.08 [+0.07, +0.10] | -0.00, -0.00, -0.00 | +0.01 [-0.00, +0.02] | comparable |

## Shuffled comparator (descriptive)

| model | site | frame | v2 − shuffled | u_md − shuffled |
|---|---|---|---|---|
| pythia | 8 | passive | +0.13 [+0.09, +0.21] | +0.06 [+0.02, +0.11] |
| pythia | 8 | active | +0.26 [+0.23, +0.30] | -0.02 [-0.05, +0.02] |
| pythia | 8 | OR | +0.25 [+0.21, +0.29] | +0.10 [+0.06, +0.14] |
| pythia | 8 | TC | +0.24 [+0.20, +0.28] | +0.08 [+0.04, +0.12] |
| pythia | 12 | passive | +0.22 [+0.16, +0.38] | +0.26 [+0.19, +0.43] |
| pythia | 12 | active | +0.39 [+0.36, +0.43] | +0.01 [-0.04, +0.05] |
| pythia | 12 | OR | +0.16 [+0.13, +0.18] | +0.21 [+0.18, +0.24] |
| pythia | 12 | TC | +0.19 [+0.16, +0.22] | +0.23 [+0.19, +0.27] |
| gemma | 5 | passive | +0.64 [+0.25, +1.64] | +0.07 [-0.22, +0.61] |
| gemma | 5 | active | +0.31 [+0.22, +0.40] | +0.11 [+0.01, +0.22] |
| gemma | 5 | OR | +0.07 [-0.01, +0.15] | +0.04 [-0.08, +0.17] |
| gemma | 5 | TC | +0.05 [-0.13, +0.22] | +0.18 [+0.04, +0.32] |
| gemma | 8 | passive | +0.38 [+0.24, +0.85] | +0.43 [+0.25, +1.01] |
| gemma | 8 | active | +0.28 [+0.24, +0.33] | -0.01 [-0.06, +0.04] |
| gemma | 8 | OR | +0.26 [+0.22, +0.30] | +0.25 [+0.19, +0.32] |
| gemma | 8 | TC | +0.27 [+0.20, +0.36] | +0.32 [+0.24, +0.44] |
| olmo | 9 | passive | +0.06 [+0.04, +0.12] | +0.01 [-0.02, +0.04] |
| olmo | 9 | active | +0.26 [+0.23, +0.28] | -0.02 [-0.05, +0.01] |
| olmo | 9 | OR | +0.16 [+0.14, +0.19] | +0.05 [+0.03, +0.07] |
| olmo | 9 | TC | +0.13 [+0.10, +0.17] | +0.03 [-0.00, +0.06] |
| olmo | 11 | passive | +0.07 [+0.04, +0.13] | +0.10 [+0.06, +0.18] |
| olmo | 11 | active | +0.40 [+0.36, +0.43] | +0.06 [+0.02, +0.09] |
| olmo | 11 | OR | +0.08 [+0.06, +0.09] | +0.09 [+0.08, +0.11] |
| olmo | 11 | TC | +0.07 [+0.06, +0.09] | +0.06 [+0.04, +0.08] |

## CA3: the object readout in OR and TC (descriptive)

S_O is read only where lo95 g_O > 0; otherwise the removed contrast in nats is the quantity.

| model | site | frame | g_O (nats) | gate | S_O v2 | S_O u_md | S_O shuffled | v2 − u_md (S_O) | removed nats v2 | removed nats u_md | S_O − S_L v2 | S_O − S_L u_md |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pythia | 8 | OR | +1.33 [+1.10, +1.56] | True | +0.66 [+0.56, +0.79] | +0.30 [+0.24, +0.37] | +0.48 [+0.40, +0.58] | +0.36 [+0.31, +0.43] | +0.88 [+0.79, +0.97] | +0.40 [+0.33, +0.46] | +0.04 [-0.10, +0.20] | -0.17 [-0.26, -0.09] |
| pythia | 8 | TC | +0.44 [+0.18, +0.68] | True | +1.27 [+0.85, +3.00] | +0.55 [+0.36, +1.30] | +0.96 [+0.63, +2.28] | +0.72 [+0.48, +1.65] | +0.56 [+0.48, +0.64] | +0.24 [+0.19, +0.29] | +0.68 [+0.22, +2.40] | +0.12 [-0.10, +0.88] |
| pythia | 12 | OR | +1.33 [+1.10, +1.56] | True | +1.29 [+1.12, +1.52] | +0.53 [+0.45, +0.64] | +0.77 [+0.66, +0.91] | +0.76 [+0.67, +0.89] | +1.72 [+1.59, +1.85] | +0.71 [+0.64, +0.78] | +1.01 [+0.83, +1.25] | +0.20 [+0.11, +0.31] |
| pythia | 12 | TC | +0.44 [+0.18, +0.68] | True | +2.66 [+1.81, +6.13] | +0.95 [+0.65, +2.23] | +1.67 [+1.12, +3.97] | +1.71 [+1.16, +3.93] | +1.17 [+1.06, +1.29] | +0.42 [+0.36, +0.48] | +2.35 [+1.47, +5.85] | +0.60 [+0.28, +1.88] |
| gemma | 5 | OR | +1.11 [+0.84, +1.39] | True | +1.08 [+0.88, +1.37] | +0.48 [+0.29, +0.69] | +0.41 [+0.32, +0.55] | +0.60 [+0.38, +0.85] | +1.20 [+1.02, +1.38] | +0.53 [+0.32, +0.76] | +0.73 [+0.52, +1.03] | +0.16 [+0.02, +0.33] |
| gemma | 5 | TC | +0.44 [+0.22, +0.65] | True | +2.18 [+1.53, +4.12] | +0.49 [+0.17, +0.93] | +0.46 [+0.28, +0.86] | +1.69 [+1.06, +3.50] | +0.96 [+0.82, +1.10] | +0.22 [+0.06, +0.37] | +1.95 [+1.24, +3.89] | +0.13 [-0.15, +0.53] |
| gemma | 8 | OR | +1.11 [+0.84, +1.39] | True | +1.21 [+0.99, +1.53] | +0.74 [+0.58, +0.97] | +0.68 [+0.56, +0.86] | +0.47 [+0.38, +0.58] | +1.34 [+1.17, +1.51] | +0.82 [+0.70, +0.95] | +0.71 [+0.47, +1.05] | +0.25 [+0.09, +0.47] |
| gemma | 8 | TC | +0.44 [+0.22, +0.65] | True | +2.54 [+1.76, +4.90] | +1.83 [+1.28, +3.50] | +1.28 [+0.88, +2.51] | +0.71 [+0.46, +1.45] | +1.11 [+1.00, +1.23] | +0.80 [+0.71, +0.91] | +2.02 [+1.21, +4.36] | +1.26 [+0.66, +2.91] |
| olmo | 9 | OR | +1.53 [+1.28, +1.78] | True | +0.61 [+0.54, +0.72] | +0.34 [+0.29, +0.40] | +0.44 [+0.38, +0.52] | +0.27 [+0.24, +0.32] | +0.94 [+0.85, +1.03] | +0.52 [+0.46, +0.58] | +0.24 [+0.14, +0.35] | +0.08 [+0.02, +0.15] |
| olmo | 9 | TC | +0.06 [-0.21, +0.29] | False | +14.90 [-79.04, +74.10] | +9.24 [-50.18, +45.57] | +9.77 [-52.09, +48.73] | +5.65 [-29.87, +28.52] | +0.83 [+0.74, +0.91] | +0.51 [+0.46, +0.57] | +14.57 [-79.30, +73.72] | +9.01 [-50.40, +45.32] |
| olmo | 11 | OR | +1.53 [+1.28, +1.78] | True | +0.91 [+0.80, +1.06] | +0.50 [+0.44, +0.59] | +0.63 [+0.54, +0.74] | +0.41 [+0.36, +0.48] | +1.39 [+1.27, +1.51] | +0.77 [+0.69, +0.85] | +0.77 [+0.66, +0.93] | +0.35 [+0.28, +0.44] |
| olmo | 11 | TC | +0.06 [-0.21, +0.29] | False | +19.03 [-100.08, +92.18] | +11.25 [-60.41, +52.50] | +12.57 [-65.38, +60.64] | +7.79 [-40.02, +39.49] | +1.06 [+0.96, +1.16] | +0.62 [+0.56, +0.70] | +18.88 [-100.21, +92.02] | +11.10 [-60.55, +52.36] |

**Declared (first rule site):** {"pythia": {"passive": {"CA1": true, "CA2": "v2 removes more", "FGMA_v2_recheck": true}, "active": {"CA1": true, "CA2": "v2 removes more", "FGMA_v2_recheck": true}, "OR": {"CA1": true, "CA2": "v2 removes more", "FGMA_v2_recheck": true}, "TC": {"CA1": true, "CA2": "v2 removes more", "FGMA_v2_recheck": true}}, "gemma": {"passive": {"CA1": false, "CA2": "v2 removes more", "FGMA_v2_recheck": true}, "active": {"CA1": true, "CA2": "v2 removes more", "FGMA_v2_recheck": true}, "OR": {"CA1": true, "CA2": "not resolved", "FGMA_v2_recheck": true}, "TC": {"CA1": true, "CA2": "not resolved", "FGMA_v2_recheck": true}}, "olmo": {"passive": {"CA1": true, "CA2": "v2 removes more", "FGMA_v2_recheck": true}, "active": {"CA1": true, "CA2": "v2 removes more", "FGMA_v2_recheck": true}, "OR": {"CA1": true, "CA2": "v2 removes more", "FGMA_v2_recheck": true}, "TC": {"CA1": true, "CA2": "v2 removes more", "FGMA_v2_recheck": true}}}

