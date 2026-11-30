# Per-construction mean ablation of the v2 coordinate (three models)

Rules: `reports/graded_gating_scale_rules.md` (FG-MA, extended). Own readout per frame; share of the model's own T − I contrast removed by setting the coordinate to its mean at the verb; random directions beside.

| model | frame (readout) | natural gap g | S (v2) | S random (3) | holds |
|---|---|---|---|---|---|
| pythia | passive (by) | +0.73 [+0.43, +1.00] | +0.38 [+0.27, +0.64] | +0.00, +0.00, +0.00 | True |
| pythia | active (O) | +2.23 [+2.03, +2.42] | +0.65 [+0.60, +0.70] | +0.00, -0.00, -0.00 | True |
| pythia | OR (LOR) | +2.42 [+2.12, +2.71] | +0.62 [+0.56, +0.70] | +0.00, +0.00, -0.00 | True |
| pythia | TC (LTC) | +1.70 [+1.42, +1.97] | +0.59 [+0.51, +0.68] | -0.00, -0.00, +0.00 | True |
| gemma | passive (by) | +0.43 [+0.19, +0.66] | +0.80 [+0.49, +1.72] | -0.00, +0.01, -0.00 | True |
| gemma | active (O) | +2.16 [+1.92, +2.38] | +0.66 [+0.58, +0.75] | +0.00, -0.00, -0.00 | True |
| gemma | OR (LOR) | +2.11 [+1.80, +2.42] | +0.35 [+0.27, +0.44] | +0.00, +0.01, -0.00 | True |
| gemma | TC (LTC) | +0.86 [+0.64, +1.09] | +0.23 [+0.06, +0.40] | +0.00, +0.00, +0.00 | True |
| olmo | passive (by) | +0.55 [+0.29, +0.80] | +0.20 [+0.14, +0.39] | -0.00, +0.00, +0.00 | True |
| olmo | active (O) | +2.29 [+2.09, +2.47] | +0.66 [+0.61, +0.71] | +0.00, +0.00, +0.00 | True |
| olmo | OR (LOR) | +2.61 [+2.34, +2.89] | +0.38 [+0.34, +0.42] | -0.00, +0.00, -0.00 | True |
| olmo | TC (LTC) | +1.52 [+1.25, +1.81] | +0.33 [+0.28, +0.41] | +0.00, +0.00, -0.00 | True |

**Declared:** {"pythia": {"passive": true, "active": true, "OR": true, "TC": true}, "gemma": {"passive": true, "active": true, "OR": true, "TC": true}, "olmo": {"passive": true, "active": true, "OR": true, "TC": true}}
Checks: {"pythia": {"keys_equal_dp": true, "finite": true, "reproduces_fg_max": 0.0}, "gemma": {"keys_equal_dp": true, "finite": true}, "olmo": {"keys_equal_dp": true, "finite": true}}

