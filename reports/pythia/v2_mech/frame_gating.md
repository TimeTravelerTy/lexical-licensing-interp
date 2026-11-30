# Readers of the coordinate in each construction (Pythia, v2, site 8)

Rules: `reports/graded_gating_scale_rules.md` (FG, revised). Own readout per frame: passive *by*, active O, OR L_OR (MAIN − PREP), TC L_TC (END − PREP). Half A selects, half B evaluates (FG-MA: both halves).

Checks: {"keys_equal_dp": true, "finite_singles": true, "head_layers": [23], "empty_vs_TT_max": 0.00010824203491210938, "all_vs_dp_Dr_max": 5.4836273193359375e-05, "natural_vs_dp_max": 1.9073486328125e-06}

**S_4 per frame (half A):** passive ['mlp14', 'attn23', 'mlp15', 'mlp11']; active ['mlp11', 'mlp14', 'mlp18', 'mlp13']; OR ['mlp14', 'mlp11', 'mlp8', 'mlp19']; TC ['mlp11', 'mlp14', 'mlp13', 'mlp8']; shared ['mlp14', 'mlp11', 'mlp8', 'attn23']

| frame | D (own readout) | direct part (all 32 clamped) | σ own S_4 | σ random 4-sets | own − random | σ shared S_4 | natural g | natural share, own S_4 | own − random | restoring | mean ablation S (v2) | random S (3) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| passive (by) | +0.77 [+0.68, +0.86] | +0.45 [+0.42, +0.48] | +0.49 [+0.45, +0.53] | -0.03 [-0.06, -0.00] | +0.52 [+0.47, +0.56] | +0.42 [+0.37, +0.47] | +0.83 [+0.47, +1.19] | +0.05 [-0.28, +0.19] | +0.15 [-0.05, +0.26] | +1.00 [+0.82, +1.39] | +0.38 [+0.27, +0.64] | +0.00, +0.00, +0.00 |
| active (O) | +2.20 [+2.02, +2.38] | +0.74 [+0.71, +0.76] | +0.29 [+0.27, +0.32] | +0.06 [+0.05, +0.07] | +0.24 [+0.21, +0.26] | +0.21 [+0.19, +0.24] | +2.23 [+1.93, +2.52] | +0.12 [+0.10, +0.15] | +0.10 [+0.08, +0.13] | +0.66 [+0.62, +0.69] | +0.65 [+0.60, +0.70] | +0.00, -0.00, -0.00 |
| OR (LOR) | +2.15 [+1.96, +2.34] | +0.61 [+0.59, +0.63] | +0.64 [+0.61, +0.66] | +0.07 [+0.05, +0.08] | +0.57 [+0.54, +0.59] | +0.62 [+0.60, +0.65] | +2.32 [+1.93, +2.68] | +0.30 [+0.23, +0.38] | +0.26 [+0.21, +0.34] | +0.77 [+0.69, +0.89] | +0.62 [+0.55, +0.70] | +0.00, +0.00, -0.00 |
| TC (LTC) | +1.69 [+1.49, +1.90] | +0.30 [+0.28, +0.32] | +0.67 [+0.65, +0.69] | +0.10 [+0.09, +0.11] | +0.57 [+0.55, +0.59] | +0.56 [+0.54, +0.58] | +1.51 [+1.17, +1.84] | +0.48 [+0.37, +0.60] | +0.39 [+0.30, +0.50] | +0.71 [+0.58, +0.87] | +0.59 [+0.51, +0.69] | -0.00, -0.00, +0.00 |

Cross-frame σ (rows: evaluated frame; columns: frame the S_4 was selected on):

| | passive | active | OR | TC |
|---|---|---|---|---|
| passive | +0.49 | +0.25 | +0.25 | +0.35 |
| active | +0.21 | +0.29 | +0.23 | +0.26 |
| OR | +0.53 | +0.64 | +0.64 | +0.73 |
| TC | +0.53 | +0.62 | +0.55 | +0.67 |

**Declared:** {"S4": {"passive": ["mlp14", "attn23", "mlp15", "mlp11"], "active": ["mlp11", "mlp14", "mlp18", "mlp13"], "OR": ["mlp14", "mlp11", "mlp8", "mlp19"], "TC": ["mlp11", "mlp14", "mlp13", "mlp8"]}, "S4_shared": ["mlp14", "mlp11", "mlp8", "attn23"], "gate_selection_D_halfA_positive": {"passive": true, "active": true, "OR": true, "TC": true}, "gate_D_halfB": {"passive": true, "active": true, "OR": true, "TC": true}, "gate_g_halfB": {"passive": true, "active": true, "OR": true, "TC": true}, "FG1_carries_beyond_random": {"passive": true, "active": true, "OR": true, "TC": true}, "FG1_most": {"passive": false, "active": false, "OR": true, "TC": true}, "FG_shared_reader": "shared set of readers", "FG2": {"passive": false, "active": true, "OR": true, "TC": true}, "FG2_edit_reader": {"passive": false, "active": true, "OR": true, "TC": true}, "FGMA": {"passive": true, "active": true, "OR": true, "TC": true}}

## Single components, half B (m_c on each frame's own readout; ranked by mean share on half A)

| component | mean share (A) | passive | active | OR | TC |
|---|---|---|---|---|---|
| mlp14 | +0.189 | +0.133 | +0.162 | +0.631 | +0.364 |
| mlp11 | +0.161 | +0.082 | +0.145 | +0.480 | +0.416 |
| mlp8 | +0.068 | +0.010 | +0.093 | +0.150 | +0.124 |
| attn23 | +0.062 | +0.130 | +0.017 | +0.075 | +0.090 |
| mlp13 | +0.048 | -0.011 | +0.105 | +0.128 | +0.218 |
| mlp15 | +0.041 | +0.092 | +0.067 | -0.002 | +0.076 |
| mlp16 | +0.039 | +0.025 | +0.111 | +0.121 | +0.095 |
| mlp19 | +0.024 | -0.024 | +0.041 | +0.090 | +0.055 |
| attn9 | +0.022 | +0.023 | +0.032 | +0.055 | +0.034 |
| mlp17 | +0.021 | +0.035 | +0.097 | -0.054 | +0.061 |
| attn22 | +0.012 | +0.005 | +0.001 | +0.070 | -0.001 |
| attn10 | +0.010 | +0.005 | +0.007 | +0.065 | +0.000 |
| mlp18 | +0.010 | -0.014 | +0.111 | +0.003 | +0.039 |
| attn12 | +0.009 | -0.021 | -0.011 | +0.078 | +0.060 |

## Heads (descriptive; m_h on the own readout, half A / half B)

| head | passive | active | OR | TC |
|---|---|---|---|---|
| attn23.h0 | +0.125 / +0.139 | +0.004 / +0.008 | +0.030 / +0.038 | +0.094 / +0.093 |
| attn23.h9 | +0.006 / +0.004 | +0.015 / +0.014 | +0.027 / +0.033 | +0.006 / +0.008 |
| attn23.h14 | -0.004 / -0.007 | -0.004 / -0.003 | -0.008 / -0.007 | -0.006 / -0.007 |
| attn23.h3 | -0.000 / +0.001 | +0.000 / +0.000 | +0.000 / +0.000 | +0.005 / +0.005 |
| attn23.h15 | -0.001 / -0.001 | +0.001 / +0.001 | +0.005 / +0.005 | +0.000 / +0.001 |
| attn23.h10 | -0.000 / -0.000 | +0.000 / -0.000 | -0.001 / -0.001 | -0.004 / -0.004 |
| attn23.h5 | +0.000 / +0.000 | -0.002 / -0.002 | +0.000 / +0.000 | -0.000 / +0.000 |
| attn23.h2 | -0.000 / -0.000 | +0.000 / -0.000 | +0.001 / +0.000 | +0.000 / +0.000 |
| attn23.h8 | -0.000 / -0.000 | -0.001 / -0.000 | +0.001 / +0.001 | +0.001 / +0.000 |
| attn23.h4 | -0.000 / -0.000 | +0.000 / +0.000 | +0.001 / +0.001 | +0.000 / +0.000 |

Attention from the participle (natural half-B bases), mean weight by token role:

| head | frame | first | aux | that | to / easy | verb (incl. self) | other |
|---|---|---|---|---|---|---|---|
| attn23.h0 | OR | 0.0 | 0.0 | 0.0 | 0.0 | 0.999 | 0.0 |
| attn23.h0 | TC | 0.009 | 0.0 | 0.0 | 0.002 | 0.987 | 0.002 |
| attn23.h0 | active | 0.002 | 0.0 | 0.0 | 0.0 | 0.998 | 0.0 |
| attn23.h0 | passive | 0.004 | 0.001 | 0.0 | 0.0 | 0.994 | 0.002 |
| attn23.h15 | OR | 0.605 | 0.0 | 0.036 | 0.0 | 0.054 | 0.305 |
| attn23.h15 | TC | 0.471 | 0.241 | 0.0 | 0.168 | 0.026 | 0.095 |
| attn23.h15 | active | 0.828 | 0.054 | 0.0 | 0.0 | 0.118 | 0.0 |
| attn23.h15 | passive | 0.592 | 0.274 | 0.0 | 0.0 | 0.113 | 0.021 |
| attn23.h3 | OR | 0.914 | 0.0 | 0.021 | 0.0 | 0.058 | 0.007 |
| attn23.h3 | TC | 0.351 | 0.035 | 0.0 | 0.378 | 0.146 | 0.09 |
| attn23.h3 | active | 0.877 | 0.016 | 0.0 | 0.0 | 0.107 | 0.0 |
| attn23.h3 | passive | 0.826 | 0.028 | 0.0 | 0.0 | 0.137 | 0.008 |
| attn23.h5 | OR | 0.291 | 0.0 | 0.24 | 0.0 | 0.009 | 0.46 |
| attn23.h5 | TC | 0.336 | 0.638 | 0.0 | 0.019 | 0.004 | 0.003 |
| attn23.h5 | active | 0.635 | 0.359 | 0.0 | 0.0 | 0.006 | 0.0 |
| attn23.h5 | passive | 0.267 | 0.699 | 0.0 | 0.0 | 0.005 | 0.029 |
| attn23.h9 | OR | 0.051 | 0.0 | 0.01 | 0.0 | 0.857 | 0.082 |
| attn23.h9 | TC | 0.045 | 0.005 | 0.0 | 0.557 | 0.38 | 0.013 |
| attn23.h9 | active | 0.046 | 0.055 | 0.0 | 0.0 | 0.899 | 0.0 |
| attn23.h9 | passive | 0.073 | 0.197 | 0.0 | 0.0 | 0.724 | 0.006 |
