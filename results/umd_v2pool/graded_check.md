# Graded check: what the coordinate's within-class order tracks

Rules: `reports/graded_gating_scale_rules.md` (GC). Partial Spearman of the verb's position with corpus object bias (OB) given passive share and frequency, and with passive share (PS) given OB and frequency; within class (I: prep_object indicator as covariate). Raw Spearman beside; M is the model's own object expectation in the same prompts (circular, descriptive).

| model | instrument | class | n (excluded) | OB partial | PS partial | OB raw | PS raw | F raw | M raw |
|---|---|---|---|---|---|---|---|---|---|
| pythia | v2 | T | 206 (10) | +0.20 [+0.06, +0.34] | +0.40 [+0.27, +0.53] | +0.23 | +0.42 | +0.10 | +0.55 |
| pythia | v2 | I | 202 (7) | +0.26 [+0.14, +0.39] | +0.30 [+0.16, +0.42] | +0.19 | +0.42 | +0.04 | -0.01 |
| pythia | v2 | I plain | 78 (3) | +0.36 [+0.13, +0.55] | +0.37 [+0.16, +0.55] | +0.37 | +0.39 | -0.07 | +0.57 |
| pythia | v2 | I prep | 124 (4) | +0.18 [-0.00, +0.35] | +0.21 [+0.03, +0.38] | +0.20 | +0.23 | -0.02 | +0.11 |
| pythia | umd | T | 206 (10) | +0.07 [-0.08, +0.22] | +0.48 [+0.35, +0.59] | +0.11 | +0.49 | +0.10 | +0.41 |
| pythia | umd | I | 202 (7) | +0.18 [+0.04, +0.30] | +0.33 [+0.19, +0.45] | +0.10 | +0.45 | +0.17 | -0.29 |
| pythia | umd | I plain | 78 (3) | +0.25 [+0.05, +0.45] | +0.42 [+0.21, +0.60] | +0.27 | +0.42 | +0.03 | +0.28 |
| pythia | umd | I prep | 124 (4) | +0.09 [-0.10, +0.27] | +0.23 [+0.06, +0.40] | +0.13 | +0.23 | +0.13 | -0.18 |
| gemma | v2 | T | 206 (10) | +0.07 [-0.07, +0.21] | +0.24 [+0.10, +0.38] | +0.07 | +0.25 | +0.36 | +0.38 |
| gemma | v2 | I | 202 (7) | +0.10 [-0.04, +0.24] | +0.27 [+0.14, +0.39] | +0.09 | +0.34 | +0.10 | +0.12 |
| gemma | v2 | I plain | 78 (3) | +0.25 [+0.02, +0.47] | +0.31 [+0.09, +0.49] | +0.28 | +0.33 | -0.07 | +0.51 |
| gemma | v2 | I prep | 124 (4) | -0.01 [-0.18, +0.18] | +0.24 [+0.06, +0.39] | +0.03 | +0.22 | +0.11 | +0.10 |
| gemma | umd | T | 206 (10) | +0.01 [-0.14, +0.15] | +0.12 [-0.02, +0.26] | -0.03 | +0.13 | +0.62 | +0.06 |
| gemma | umd | I | 202 (7) | -0.04 [-0.18, +0.11] | +0.15 [+0.01, +0.26] | -0.01 | +0.11 | +0.55 | -0.12 |
| gemma | umd | I plain | 78 (3) | +0.00 [-0.22, +0.23] | +0.22 [-0.00, +0.41] | +0.01 | +0.17 | +0.28 | +0.07 |
| gemma | umd | I prep | 124 (4) | -0.03 [-0.21, +0.17] | +0.09 [-0.09, +0.25] | +0.05 | +0.01 | +0.63 | -0.09 |
| olmo | v2 | T | 206 (10) | +0.19 [+0.05, +0.33] | +0.40 [+0.26, +0.51] | +0.22 | +0.41 | +0.13 | +0.53 |
| olmo | v2 | I | 202 (7) | +0.24 [+0.09, +0.39] | +0.33 [+0.20, +0.46] | +0.18 | +0.44 | +0.13 | +0.04 |
| olmo | v2 | I plain | 78 (3) | +0.28 [+0.02, +0.51] | +0.44 [+0.23, +0.61] | +0.29 | +0.44 | +0.03 | +0.63 |
| olmo | v2 | I prep | 124 (4) | +0.22 [+0.03, +0.40] | +0.26 [+0.07, +0.41] | +0.25 | +0.26 | +0.10 | +0.13 |
| olmo | umd | T | 206 (10) | +0.11 [-0.05, +0.26] | +0.49 [+0.36, +0.59] | +0.14 | +0.50 | +0.19 | +0.42 |
| olmo | umd | I | 202 (7) | +0.18 [+0.05, +0.32] | +0.33 [+0.20, +0.46] | +0.11 | +0.44 | +0.26 | -0.24 |
| olmo | umd | I plain | 78 (3) | +0.20 [-0.03, +0.41] | +0.47 [+0.28, +0.64] | +0.20 | +0.44 | +0.19 | +0.34 |
| olmo | umd | I prep | 124 (4) | +0.16 [-0.02, +0.33] | +0.25 [+0.07, +0.40] | +0.20 | +0.24 | +0.22 | -0.11 |

**Declared (v2):** {"pythia": {"GC_OB": {"T": true, "I": true}, "GC_PS": {"T": true, "I": true}, "reading": "both", "excluded_by_subtype": {"T": 10, "prep_object": 4, "plain": 3}}, "gemma": {"GC_OB": {"T": false, "I": false}, "GC_PS": {"T": true, "I": true}, "reading": "tracks passivizability", "excluded_by_subtype": {"T": 10, "prep_object": 4, "plain": 3}}, "olmo": {"GC_OB": {"T": true, "I": true}, "GC_PS": {"T": true, "I": true}, "reading": "both", "excluded_by_subtype": {"T": 10, "prep_object": 4, "plain": 3}}, "paper": {"OB": {"models_both_classes": ["pythia", "olmo"], "stated": true}, "PS": {"models_both_classes": ["pythia", "gemma", "olmo"], "stated": true}}}

