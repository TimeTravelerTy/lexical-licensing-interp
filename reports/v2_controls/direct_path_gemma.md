# Direct path vs components of the v2 edit: gemma, site 5

Rules: `reports/v2_mean_ablation_direct_path_rules.md` (DP, amended before any full run). Bad bases, eval plain pairs; per (pair, slot) the same fold, held-out donor pairs and donor subjects in every frame; nats of log P(" by").

Checks: {"head_max_abs_by": 0.0, "self_patch_max_abs_by": {"passive": 0.0, "OR": 0.0, "TC": 0.0, "active": 0.0}, "clamp_max_abs_by": {"passive": 6.67572021484375e-06, "OR": 6.67572021484375e-06, "TC": 5.7220458984375e-06, "active": 6.67572021484375e-06}, "nat_vs_stored": {"median_abs": 0.010587453842163086, "max_abs": 0.08347511291503906, "missing": 0}, "bases_sha256": "393f29718866a065429d295f778cb925ee4a647a05d7524ac39d2cadd754aeef", "clamp_x_rel_max": {"passive": 1.377123197698893e-07, "OR": 1.3007198162995337e-07, "TC": 1.3478587845838774e-07, "active": 1.414297514656937e-07}, "clamp_x_rel_delta_max": {"passive": 0.0016516204923391342, "OR": 0.0010190691100433469, "TC": 0.0016516204923391342, "active": 0.0023022806271910667}, "clamp_keys": {"passive": {"n": 256, "ntok": [4, 5, 6], "folds": [0, 1, 2, 3, 4]}, "OR": {"n": 256, "ntok": [5, 6, 7], "folds": [0, 1, 2, 3, 4]}, "TC": {"n": 256, "ntok": [6, 7, 8], "folds": [0, 1, 2, 3, 4]}, "active": {"n": 256, "ntok": [3, 4, 5], "folds": [0, 1, 2, 3, 4]}}, "finite": true, "passive_gap_vs_stored_abs": 0.001231551170349121}

| frame | natural T − I gap g | D (full edit) | Dr (direct) | Dc (components) | Dr / D | Δlogit(by) | Δlog Z | r = Dr / Dr(passive) | q = D / D(passive) | E = D(passive) − D |
|---|---|---|---|---|---|---|---|---|---|---|
| passive | +0.43 [+0.19, +0.66] | +0.49 [+0.37, +0.61] | +0.05 [+0.04, +0.05] | +0.44 [+0.32, +0.56] | +0.10 [+0.08, +0.12] | -0.02 [-0.02, -0.01] | -0.07 [-0.07, -0.06] |  |  |  |
| OR | +0.15 [-0.13, +0.44] | +0.42 [+0.21, +0.62] | +0.05 [+0.05, +0.06] | +0.37 [+0.17, +0.57] | +0.12 [+0.08, +0.24] | -0.02 [-0.03, -0.01] | -0.07 [-0.08, -0.06] | +1.12 [+1.05, +1.19] | +0.86 [+0.46, +1.29] | +0.07 [-0.13, +0.27] |
| TC | +0.24 [+0.01, +0.46] | +0.35 [+0.24, +0.46] | +0.06 [+0.05, +0.07] | +0.29 [+0.19, +0.40] | +0.17 [+0.13, +0.24] | -0.02 [-0.03, -0.01] | -0.08 [-0.09, -0.07] | +1.27 [+1.19, +1.36] | +0.70 [+0.50, +0.93] | +0.15 [+0.03, +0.27] |
| active | -1.23 [-1.55, -0.88] | -1.65 [-1.92, -1.37] | +0.05 [+0.04, +0.05] | -1.70 [-1.97, -1.41] | -0.03 [-0.03, -0.02] | -0.02 [-0.03, -0.01] | -0.06 [-0.07, -0.06] | +0.96 [+0.87, +1.04] | -3.36 [-4.43, -2.59] | +2.14 [+1.81, +2.45] |

T-referenced direct part (TT − R_T): passive +0.05 [+0.04, +0.05], OR +0.02 [+0.01, +0.02], TC +0.06 [+0.05, +0.06], active -0.05 [-0.06, -0.04].
Dr(F) − 0.5 Dr(passive): OR +0.029 [+0.024, +0.034], TC +0.036 [+0.032, +0.041], active +0.022 [+0.016, +0.027].
Actives, object readout: D(O) +2.52 [+2.27, +2.75], natural T − I O gap +2.16 [+1.94, +2.37].
P(by), unedited / under II: passive 0.1191 / 0.1182, OR 0.0082 / 0.0092, TC 0.0073 / 0.0071, active 0.0038 / 0.0039.
Absolute probability change TT − II: passive +0.052 [+0.038, +0.066], OR -0.001 [-0.005, +0.002], TC +0.002 [+0.001, +0.003], active -0.003 [-0.005, -0.002].
Coordinate difference (T − I donor, along the basis): passive 82.04, OR 82.04, TC 82.04, active 82.05.

**Declared:** {"site": 5, "gate_Dr_passive": true, "DP1": "direct contribution common to frames", "DP1_reversals": [], "DP2": {"OR": {"positive": true, "within_0.2G": false, "larger_in_passives": false}, "TC": {"positive": true, "within_0.2G": false, "larger_in_passives": true}, "active": {"positive": false, "within_0.2G": false, "larger_in_passives": true}}}

