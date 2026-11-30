# Direct path vs components of the v2 edit: olmo, site 9

Rules: `reports/v2_mean_ablation_direct_path_rules.md` (DP, amended before any full run). Bad bases, eval plain pairs; per (pair, slot) the same fold, held-out donor pairs and donor subjects in every frame; nats of log P(" by").

Checks: {"head_max_abs_by": 0.0, "self_patch_max_abs_by": {"passive": 0.0, "OR": 0.0, "TC": 0.0, "active": 0.0}, "clamp_max_abs_by": {"passive": 2.384185791015625e-06, "OR": 1.9073486328125e-06, "TC": 1.9073486328125e-06, "active": 2.86102294921875e-06}, "nat_vs_stored": {"median_abs": 0.009893178939819336, "max_abs": 0.07115697860717773, "missing": 0}, "bases_sha256": "6e51a626b80859bb83a2aecef9fb243c7c4fda329b35af0fdaed7af455e20430", "clamp_x_rel_max": {"passive": 1.7323166900951037e-07, "OR": 1.2731841536606225e-07, "TC": 1.23924763784089e-07, "active": 1.3583509428372054e-07}, "clamp_x_rel_delta_max": {"passive": 1.4011710845807102e-05, "OR": 1.846240229497198e-05, "TC": 1.1403982171032112e-05, "active": 1.68275637406623e-05}, "clamp_keys": {"passive": {"n": 256, "ntok": [4, 5, 6, 7], "folds": [0, 1, 2, 3, 4]}, "OR": {"n": 256, "ntok": [5, 6, 7, 8], "folds": [0, 1, 2, 3, 4]}, "TC": {"n": 256, "ntok": [6, 7, 8], "folds": [0, 1, 2, 3, 4]}, "active": {"n": 256, "ntok": [3, 4, 5, 6], "folds": [0, 1, 2, 3, 4]}}, "finite": true, "passive_gap_vs_stored_abs": 0.0014907121658325195}

| frame | natural T − I gap g | D (full edit) | Dr (direct) | Dc (components) | Dr / D | Δlogit(by) | Δlog Z | r = Dr / Dr(passive) | q = D / D(passive) | E = D(passive) − D |
|---|---|---|---|---|---|---|---|---|---|---|
| passive | +0.55 [+0.29, +0.80] | +0.47 [+0.41, +0.52] | +0.11 [+0.09, +0.12] | +0.36 [+0.31, +0.41] | +0.23 [+0.20, +0.26] | -0.13 [-0.14, -0.12] | -0.24 [-0.25, -0.22] |  |  |  |
| OR | -0.18 [-0.46, +0.11] | +0.03 [-0.10, +0.18] | +0.13 [+0.12, +0.15] | -0.10 [-0.24, +0.05] | +3.87 [-23.87, +23.87] | -0.14 [-0.15, -0.13] | -0.27 [-0.30, -0.25] | +1.28 [+1.17, +1.38] | +0.07 [-0.23, +0.39] | +0.43 [+0.28, +0.58] |
| TC | +0.11 [-0.19, +0.38] | +0.17 [+0.06, +0.28] | +0.11 [+0.10, +0.13] | +0.06 [-0.05, +0.16] | +0.66 [+0.40, +1.75] | -0.15 [-0.16, -0.14] | -0.26 [-0.28, -0.24] | +1.06 [+0.97, +1.16] | +0.36 [+0.13, +0.61] | +0.30 [+0.17, +0.41] |
| active | -1.26 [-1.56, -0.96] | -0.58 [-0.72, -0.45] | +0.07 [+0.05, +0.08] | -0.64 [-0.79, -0.52] | -0.12 [-0.17, -0.08] | -0.14 [-0.15, -0.13] | -0.21 [-0.23, -0.19] | +0.65 [+0.54, +0.76] | -1.24 [-1.60, -0.94] | +1.04 [+0.90, +1.19] |

T-referenced direct part (TT − R_T): passive +0.09 [+0.08, +0.10], OR +0.05 [+0.03, +0.06], TC +0.04 [+0.04, +0.05], active -0.20 [-0.23, -0.17].
Dr(F) − 0.5 Dr(passive): OR +0.082 [+0.069, +0.095], TC +0.059 [+0.049, +0.070], active +0.016 [+0.004, +0.029].
Actives, object readout: D(O) +2.37 [+2.19, +2.55], natural T − I O gap +2.29 [+2.11, +2.46].
P(by), unedited / under II: passive 0.1010 / 0.0967, OR 0.0105 / 0.0108, TC 0.0068 / 0.0070, active 0.0055 / 0.0055.
Absolute probability change TT − II: passive +0.046 [+0.039, +0.052], OR -0.005 [-0.008, -0.002], TC -0.001 [-0.002, +0.001], active -0.003 [-0.004, -0.001].
Coordinate difference (T − I donor, along the basis): passive -3.03, OR -3.03, TC -3.03, active -3.03.

**Declared:** {"site": 9, "gate_Dr_passive": true, "DP1": "direct contribution common to frames", "DP1_reversals": [], "DP2": {"OR": {"positive": false, "within_0.2G": false, "larger_in_passives": true}, "TC": {"positive": true, "within_0.2G": false, "larger_in_passives": true}, "active": {"positive": false, "within_0.2G": false, "larger_in_passives": true}}}

