# CA5: object push per unit closure push, v2 against u_md

Rules: `reports/construction_ablation_umd_rules.md` (CA5; a check of a pattern already seen in the point estimates). ρ = (D_O / G_O) / (D_L / G_L); 1 = the construction's own balance. Shared draws.

Checks: {"pythia_eval_v2_summary_vs_stored_max": 0.0, "pythia_eval_umd_summary_vs_stored_max": 0.0, "pythia_eval_OR8_natgap_v2_vs_umd_max": 0.0, "pythia_eval_OR12_natgap_v2_vs_umd_max": 0.0, "pythia_eval_TC8_natgap_v2_vs_umd_max": 0.0, "pythia_eval_TC12_natgap_v2_vs_umd_max": 0.0, "pythia_eval_new_v2_summary_vs_stored_max": 0.0, "pythia_eval_new_umd_summary_vs_stored_max": 0.0, "pythia_eval_new_OR8_natgap_v2_vs_umd_max": 0.0, "pythia_eval_new_OR12_natgap_v2_vs_umd_max": 0.0, "pythia_eval_new_TC8_natgap_v2_vs_umd_max": 0.0, "pythia_eval_new_TC12_natgap_v2_vs_umd_max": 0.0, "gemma_eval_v2_summary_vs_stored_max": 0.0, "gemma_eval_umd_summary_vs_stored_max": 0.0, "gemma_eval_OR5_natgap_v2_vs_umd_max": 0.0, "gemma_eval_OR8_natgap_v2_vs_umd_max": 0.0, "gemma_eval_TC5_natgap_v2_vs_umd_max": 0.0, "gemma_eval_TC8_natgap_v2_vs_umd_max": 0.0, "gemma_eval_new_v2_summary_vs_stored_max": 0.0, "gemma_eval_new_umd_summary_vs_stored_max": 0.0, "gemma_eval_new_OR5_natgap_v2_vs_umd_max": 0.0, "gemma_eval_new_OR8_natgap_v2_vs_umd_max": 0.0, "gemma_eval_new_TC5_natgap_v2_vs_umd_max": 0.0, "gemma_eval_new_TC8_natgap_v2_vs_umd_max": 0.0, "olmo_eval_v2_summary_vs_stored_max": 0.0, "olmo_eval_umd_summary_vs_stored_max": 0.0, "olmo_eval_OR9_natgap_v2_vs_umd_max": 0.0, "olmo_eval_OR11_natgap_v2_vs_umd_max": 0.0, "olmo_eval_TC9_natgap_v2_vs_umd_max": 0.0, "olmo_eval_TC11_natgap_v2_vs_umd_max": 0.0, "olmo_eval_new_v2_summary_vs_stored_max": 0.0, "olmo_eval_new_umd_summary_vs_stored_max": 0.0, "olmo_eval_new_OR9_natgap_v2_vs_umd_max": 0.0, "olmo_eval_new_OR11_natgap_v2_vs_umd_max": 0.0, "olmo_eval_new_TC9_natgap_v2_vs_umd_max": 0.0, "olmo_eval_new_TC11_natgap_v2_vs_umd_max": 0.0}

| model | view | cons | site | read | ρ v2 | ρ u_md | ρ v2 − ρ u_md | ρ v2 / ρ u_md | fit adds object push |
|---|---|---|---|---|---|---|---|---|---|
| pythia | eval | OR | 8 | True | +1.10 [+0.93, +1.31] | +0.78 [+0.65, +0.93] | +0.32 [+0.26, +0.40] | +1.41 [+1.33, +1.51] | True |
| pythia | eval | OR | 12 | True | +3.58 [+3.04, +4.33] | +1.63 [+1.36, +1.97] | +1.96 [+1.62, +2.42] | +2.20 [+2.02, +2.40] | True |
| pythia | eval | TC | 8 | True | +2.03 [+1.29, +4.92] | +1.34 [+0.85, +3.02] | +0.69 [+0.40, +1.79] | +1.51 [+1.38, +1.72] | True |
| pythia | eval | TC | 12 | True | +7.04 [+4.52, +17.66] | +2.60 [+1.70, +6.12] | +4.44 [+2.76, +11.39] | +2.71 [+2.46, +3.04] | True |
| pythia | eval_new | OR | 8 | True | +1.74 [+1.35, +2.45] | +1.27 [+0.95, +1.80] | +0.48 [+0.35, +0.68] | +1.37 [+1.29, +1.49] | True |
| pythia | eval_new | OR | 12 | True | +5.54 [+4.43, +7.69] | +2.61 [+2.02, +3.69] | +2.94 [+2.31, +4.05] | +2.13 [+1.93, +2.37] | True |
| pythia | eval_new | TC | 8 | False | +8.91 [-81.15, +82.75] | +6.26 [-55.96, +59.06] | +2.65 [-24.51, +26.54] | +1.42 [+1.30, +1.62] | None |
| pythia | eval_new | TC | 12 | False | +29.08 [-261.45, +261.19] | +11.98 [-106.30, +112.05] | +17.10 [-162.31, +164.44] | +2.43 [+2.18, +2.76] | None |
| gemma | eval | OR | 5 | True | +4.05 [+3.03, +5.56] | +1.23 [+0.94, +1.60] | +2.81 [+1.99, +4.12] | +3.28 [+2.72, +4.19] | True |
| gemma | eval | OR | 8 | True | +2.23 [+1.78, +2.88] | +1.42 [+1.14, +1.79] | +0.81 [+0.61, +1.12] | +1.57 [+1.48, +1.69] | True |
| gemma | eval | TC | 5 | False | +3.25 [+2.14, +5.70] | +2.63 [+1.74, +4.68] | +0.62 [+0.10, +1.42] | +1.24 [+1.03, +1.48] | None |
| gemma | eval | TC | 8 | True | +3.06 [+2.05, +5.45] | +2.60 [+1.74, +4.61] | +0.46 [+0.26, +0.85] | +1.18 [+1.11, +1.24] | True |
| gemma | eval_new | OR | 5 | True | +4.85 [+3.33, +7.98] | +1.66 [+1.19, +2.49] | +3.20 [+2.02, +5.51] | +2.93 [+2.40, +3.77] | True |
| gemma | eval_new | OR | 8 | True | +2.71 [+1.94, +4.12] | +1.77 [+1.27, +2.70] | +0.93 [+0.62, +1.50] | +1.53 [+1.40, +1.68] | True |
| gemma | eval_new | TC | 5 | False | +4.06 [+2.51, +9.89] | +3.97 [+2.54, +9.27] | +0.08 [-1.00, +1.25] | +1.02 [+0.81, +1.26] | None |
| gemma | eval_new | TC | 8 | True | +4.05 [+2.50, +10.08] | +3.57 [+2.22, +8.81] | +0.48 [+0.20, +1.24] | +1.14 [+1.06, +1.21] | True |
| olmo | eval | OR | 9 | True | +1.48 [+1.26, +1.75] | +1.28 [+1.09, +1.53] | +0.20 [+0.14, +0.27] | +1.15 [+1.10, +1.20] | True |
| olmo | eval | OR | 11 | True | +3.58 [+3.05, +4.25] | +2.08 [+1.77, +2.48] | +1.50 [+1.24, +1.82] | +1.72 [+1.64, +1.81] | True |
| olmo | eval | TC | 9 | False | +42.05 [-138.60, +243.00] | +36.61 [-121.02, +212.54] | +5.44 [-19.47, +30.53] | +1.15 [+1.11, +1.19] | None |
| olmo | eval | TC | 11 | False | +82.59 [-280.54, +466.78] | +55.14 [-187.00, +308.70] | +27.45 [-94.35, +157.97] | +1.50 [+1.43, +1.57] | None |
| olmo | eval_new | OR | 9 | True | +2.04 [+1.63, +2.65] | +1.74 [+1.37, +2.28] | +0.29 [+0.19, +0.43] | +1.17 [+1.11, +1.23] | True |
| olmo | eval_new | OR | 11 | True | +5.04 [+3.95, +6.65] | +2.96 [+2.32, +3.95] | +2.08 [+1.57, +2.82] | +1.70 [+1.58, +1.85] | True |
| olmo | eval_new | TC | 9 | False | -92.37 [-192.66, +277.40] | -80.44 [-169.07, +239.22] | -11.93 [-24.81, +32.58] | +1.15 [+1.10, +1.20] | None |
| olmo | eval_new | TC | 11 | False | -182.05 [-372.20, +537.69] | -123.09 [-264.25, +367.88] | -58.96 [-121.08, +171.22] | +1.48 [+1.39, +1.57] | None |
