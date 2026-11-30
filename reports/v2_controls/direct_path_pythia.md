# Direct path vs components of the v2 edit: pythia, site 8

Rules: `reports/v2_mean_ablation_direct_path_rules.md` (DP, amended before any full run). Bad bases, eval plain pairs; per (pair, slot) the same fold, held-out donor pairs and donor subjects in every frame; nats of log P(" by").

Checks: {"head_max_abs_by": 0.0, "self_patch_max_abs_by": {"passive": 0.0, "OR": 0.0, "TC": 0.0, "active": 0.0}, "clamp_max_abs_by": {"passive": 5.7220458984375e-06, "OR": 4.76837158203125e-06, "TC": 7.62939453125e-06, "active": 5.7220458984375e-06}, "nat_vs_stored": {"median_abs": 0.04890620708465576, "max_abs": 0.5040450096130371, "missing": 0}, "bases_sha256": "a4994801b449c4d5c624b5796946e1753c1b3535ab67c499487d31889ac24eb0", "clamp_x_rel_max": {"passive": 4.440281315964967e-07, "OR": 6.441964046643989e-07, "TC": 5.145489581082074e-07, "active": 3.4636349255379173e-07}, "clamp_x_rel_delta_max": {"passive": 6.227282574400306e-05, "OR": 4.536353299045004e-05, "TC": 6.227282574400306e-05, "active": 5.044674617238343e-05}, "clamp_keys": {"passive": {"n": 256, "ntok": [4, 5, 6, 7], "folds": [0, 1, 2, 3, 4]}, "OR": {"n": 256, "ntok": [5, 6, 7, 8], "folds": [0, 1, 2, 3, 4]}, "TC": {"n": 256, "ntok": [6, 7, 8], "folds": [0, 1, 2, 3, 4]}, "active": {"n": 256, "ntok": [3, 4, 5, 6], "folds": [0, 1, 2, 3, 4]}}, "finite": true, "passive_gap_vs_stored_abs": 0.0036460161209106445}

| frame | natural T − I gap g | D (full edit) | Dr (direct) | Dc (components) | Dr / D | Δlogit(by) | Δlog Z | r = Dr / Dr(passive) | q = D / D(passive) | E = D(passive) − D |
|---|---|---|---|---|---|---|---|---|---|---|
| passive | +0.73 [+0.45, +1.01] | +0.78 [+0.68, +0.87] | +0.47 [+0.43, +0.51] | +0.30 [+0.23, +0.37] | +0.61 [+0.56, +0.67] | +0.13 [+0.12, +0.14] | -0.34 [-0.38, -0.31] |  |  |  |
| OR | +0.15 [-0.17, +0.47] | +0.38 [+0.23, +0.53] | +0.59 [+0.53, +0.65] | -0.21 [-0.36, -0.07] | +1.54 [+1.13, +2.47] | +0.15 [+0.14, +0.17] | -0.44 [-0.48, -0.39] | +1.25 [+1.19, +1.30] | +0.49 [+0.30, +0.68] | +0.39 [+0.24, +0.56] |
| TC | -0.08 [-0.39, +0.20] | +0.16 [+0.04, +0.29] | +0.60 [+0.55, +0.66] | -0.44 [-0.57, -0.30] | +3.81 [+1.99, +14.30] | +0.16 [+0.15, +0.18] | -0.44 [-0.48, -0.39] | +1.26 [+1.20, +1.33] | +0.20 [+0.05, +0.37] | +0.62 [+0.48, +0.76] |
| active | -1.08 [-1.36, -0.78] | -0.54 [-0.67, -0.41] | +0.43 [+0.38, +0.47] | -0.96 [-1.11, -0.82] | -0.80 [-1.02, -0.65] | +0.14 [+0.12, +0.15] | -0.29 [-0.32, -0.26] | +0.90 [+0.86, +0.94] | -0.69 [-0.86, -0.53] | +1.31 [+1.14, +1.49] |

T-referenced direct part (TT − R_T): passive +0.50 [+0.46, +0.54], OR +0.42 [+0.39, +0.46], TC +0.50 [+0.46, +0.55], active +0.02 [-0.01, +0.06].
Dr(F) − 0.5 Dr(passive): OR +0.354 [+0.315, +0.393], TC +0.361 [+0.323, +0.403], active +0.190 [+0.163, +0.215].
Actives, object readout: D(O) +2.19 [+2.00, +2.38], natural T − I O gap +2.23 [+2.05, +2.42].
P(by), unedited / under II: passive 0.0796 / 0.0728, OR 0.0068 / 0.0067, TC 0.0087 / 0.0089, active 0.0034 / 0.0036.
Absolute probability change TT − II: passive +0.059 [+0.050, +0.067], OR -0.001 [-0.003, +0.001], TC -0.002 [-0.004, +0.001], active -0.002 [-0.003, -0.001].
Coordinate difference (T − I donor, along the basis): passive 10.01, OR 10.01, TC 10.01, active 10.00.

**Declared:** {"site": 8, "gate_Dr_passive": true, "DP1": "direct contribution common to frames", "DP1_reversals": [], "DP2": {"OR": {"positive": true, "within_0.2G": false, "larger_in_passives": true}, "TC": {"positive": true, "within_0.2G": false, "larger_in_passives": true}, "active": {"positive": false, "within_0.2G": false, "larger_in_passives": true}}}

