# Graded check: what the coordinate's within-class order tracks

Rules: `reports/graded_gating_scale_rules.md` (GC). Partial Spearman of the verb's position with corpus object bias (OB) given passive share and frequency, and with passive share (PS) given OB and frequency; within class (I: prep_object indicator as covariate). Raw Spearman beside; M is the model's own object expectation in the same prompts (circular, descriptive).

| model | instrument | class | n (excluded) | OB partial | PS partial | OB raw | PS raw | F raw | M raw |
|---|---|---|---|---|---|---|---|---|---|
| pythia | v2 | T | 206 (10) | +0.20 [+0.06, +0.34] | +0.40 [+0.27, +0.53] | +0.23 | +0.42 | +0.10 | +0.55 |
| pythia | v2 | I | 202 (7) | +0.26 [+0.14, +0.39] | +0.30 [+0.16, +0.42] | +0.19 | +0.42 | +0.04 | -0.01 |
| pythia | v2 | I plain | 78 (3) | +0.36 [+0.13, +0.55] | +0.37 [+0.16, +0.55] | +0.37 | +0.39 | -0.07 | +0.57 |
| pythia | v2 | I prep | 124 (4) | +0.18 [-0.00, +0.35] | +0.21 [+0.03, +0.38] | +0.20 | +0.23 | -0.02 | +0.11 |
| pythia | umd | T | 206 (10) | -0.01 [-0.16, +0.13] | +0.45 [+0.31, +0.56] | +0.03 | +0.45 | +0.21 | +0.30 |
| pythia | umd | I | 202 (7) | +0.17 [+0.03, +0.30] | +0.28 [+0.16, +0.41] | +0.08 | +0.44 | +0.04 | -0.25 |
| pythia | umd | I plain | 78 (3) | +0.34 [+0.13, +0.56] | +0.33 [+0.10, +0.54] | +0.36 | +0.36 | -0.16 | +0.26 |
| pythia | umd | I prep | 124 (4) | +0.05 [-0.13, +0.22] | +0.25 [+0.08, +0.40] | +0.08 | +0.25 | +0.00 | -0.08 |
| gemma | v2 | T | 206 (10) | +0.07 [-0.07, +0.21] | +0.24 [+0.10, +0.38] | +0.07 | +0.25 | +0.36 | +0.38 |
| gemma | v2 | I | 202 (7) | +0.10 [-0.04, +0.24] | +0.27 [+0.14, +0.39] | +0.09 | +0.34 | +0.10 | +0.12 |
| gemma | v2 | I plain | 78 (3) | +0.25 [+0.02, +0.47] | +0.31 [+0.09, +0.49] | +0.28 | +0.33 | -0.07 | +0.51 |
| gemma | v2 | I prep | 124 (4) | -0.01 [-0.18, +0.18] | +0.24 [+0.06, +0.39] | +0.03 | +0.22 | +0.11 | +0.10 |
| gemma | umd | T | 206 (10) | +0.00 [-0.14, +0.15] | +0.13 [-0.01, +0.27] | -0.03 | +0.14 | +0.62 | +0.05 |
| gemma | umd | I | 202 (7) | -0.02 [-0.16, +0.13] | +0.15 [+0.01, +0.27] | +0.00 | +0.12 | +0.53 | -0.12 |
| gemma | umd | I plain | 78 (3) | +0.01 [-0.22, +0.24] | +0.21 [-0.01, +0.41] | +0.01 | +0.17 | +0.24 | +0.08 |
| gemma | umd | I prep | 124 (4) | -0.01 [-0.19, +0.20] | +0.10 [-0.07, +0.26] | +0.07 | +0.02 | +0.62 | -0.11 |
| olmo | v2 | T | 206 (10) | +0.19 [+0.05, +0.33] | +0.40 [+0.26, +0.51] | +0.22 | +0.41 | +0.13 | +0.53 |
| olmo | v2 | I | 202 (7) | +0.24 [+0.09, +0.39] | +0.33 [+0.20, +0.46] | +0.18 | +0.44 | +0.13 | +0.04 |
| olmo | v2 | I plain | 78 (3) | +0.28 [+0.02, +0.51] | +0.44 [+0.23, +0.61] | +0.29 | +0.44 | +0.03 | +0.63 |
| olmo | v2 | I prep | 124 (4) | +0.22 [+0.03, +0.40] | +0.26 [+0.07, +0.41] | +0.25 | +0.26 | +0.10 | +0.13 |
| olmo | umd | T | 206 (10) | +0.05 [-0.10, +0.19] | +0.48 [+0.35, +0.59] | +0.07 | +0.47 | +0.35 | +0.27 |
| olmo | umd | I | 202 (7) | +0.25 [+0.10, +0.38] | +0.31 [+0.18, +0.43] | +0.16 | +0.44 | +0.13 | -0.21 |
| olmo | umd | I plain | 78 (3) | +0.33 [+0.09, +0.54] | +0.44 [+0.21, +0.63] | +0.35 | +0.45 | -0.14 | +0.41 |
| olmo | umd | I prep | 124 (4) | +0.20 [+0.02, +0.36] | +0.25 [+0.07, +0.39] | +0.23 | +0.25 | +0.15 | -0.11 |

**Declared (v2):** {"pythia": {"GC_OB": {"T": true, "I": true}, "GC_PS": {"T": true, "I": true}, "reading": "both", "excluded_by_subtype": {"T": 10, "prep_object": 4, "plain": 3}}, "gemma": {"GC_OB": {"T": false, "I": false}, "GC_PS": {"T": true, "I": true}, "reading": "tracks passivizability", "excluded_by_subtype": {"T": 10, "prep_object": 4, "plain": 3}}, "olmo": {"GC_OB": {"T": true, "I": true}, "GC_PS": {"T": true, "I": true}, "reading": "both", "excluded_by_subtype": {"T": 10, "prep_object": 4, "plain": 3}}, "paper": {"OB": {"models_both_classes": ["pythia", "olmo"], "stated": true}, "PS": {"models_both_classes": ["pythia", "gemma", "olmo"], "stated": true}}}

