# Scale check beyond passive *by*: OR / TC transfer and per-construction mean ablation (Pythia-6.9B / 12B)

Rules: `reports/scale_constructions_rules.md`. Stored SC fits; Pythia-1.4B's eval view (89 plain pairs).

## OR / TC transfer (bad-base D, eval plain)

| model | cons | instrument | reading | D_L / G_L | D_O / G_O | lo95(D_O − G_O) |
|---|---|---|---|---|---|---|
| 6.9b | OR | das | licensing-like | +0.78 [+0.70, +0.87] | +1.10 | -0.12 |
| 6.9b | OR | umd | licensing-like | +0.55 [+0.48, +0.63] | +0.66 | -0.75 |
| 6.9b | OR | shuffled | licensing-like | +0.50 [+0.45, +0.57] | +0.83 | -0.51 |
| 6.9b | OR | random_0 | unresolved | +0.00 [-0.00, +0.00] | +0.00 | -1.75 |
| 6.9b | OR | random_1 | unresolved | +0.00 [-0.00, +0.00] | +0.00 | -1.75 |
| 6.9b | OR | random_2 | unresolved | -0.00 [-0.00, +0.00] | +0.00 | -1.75 |
| 6.9b | TC | das | licensing plus overshoot | +0.99 [+0.85, +1.18] | +2.98 | +0.22 |
| 6.9b | TC | umd | licensing-like | +0.72 [+0.61, +0.86] | +1.44 | -0.12 |
| 6.9b | TC | shuffled | licensing plus overshoot | +0.66 [+0.56, +0.79] | +2.43 | +0.10 |
| 6.9b | TC | random_0 | unresolved (gate) | +0.00 [-0.00, +0.00] | -0.00 | -0.46 |
| 6.9b | TC | random_1 | unresolved (gate) | +0.00 [-0.00, +0.00] | -0.00 | -0.46 |
| 6.9b | TC | random_2 | unresolved (gate) | -0.00 [-0.00, +0.00] | -0.01 | -0.46 |
| 12b | OR | das | licensing-like | +0.66 [+0.58, +0.74] | +0.89 | -0.46 |
| 12b | OR | umd | licensing-like | +0.43 [+0.37, +0.50] | +0.44 | -1.18 |
| 12b | OR | shuffled | licensing-like | +0.45 [+0.39, +0.51] | +0.66 | -0.83 |
| 12b | OR | random_0 | unresolved | -0.00 [-0.00, +0.00] | -0.00 | -1.91 |
| 12b | OR | random_1 | unresolved | -0.00 [-0.00, +0.00] | +0.00 | -1.91 |
| 12b | OR | random_2 | unresolved | +0.00 [-0.00, +0.00] | -0.00 | -1.91 |
| 12b | TC | das | licensing plus overshoot | +0.89 [+0.77, +1.07] | +2.17 | +0.18 |
| 12b | TC | umd | licensing-like | +0.61 [+0.52, +0.75] | +0.71 | -0.30 |
| 12b | TC | shuffled | licensing plus overshoot | +0.61 [+0.52, +0.74] | +1.77 | +0.05 |
| 12b | TC | random_0 | unresolved (gate) | -0.00 [-0.00, +0.00] | -0.00 | -0.56 |
| 12b | TC | random_1 | unresolved (gate) | -0.00 [-0.00, +0.00] | +0.01 | -0.56 |
| 12b | TC | random_2 | unresolved (gate) | +0.00 [-0.00, +0.00] | +0.00 | -0.56 |

## Per-construction mean ablation (S = share of the natural T − I contrast removed)

| model | frame | g | S das | S umd | S shuffled | S random (3) |
|---|---|---|---|---|---|---|
| 6.9b | passive | +0.59 | +0.23 [+0.16, +0.44] | +0.20 [+0.14, +0.37] | +0.14 | +0.00, +0.00, -0.00 |
| 6.9b | active | +2.25 | +0.49 [+0.44, +0.54] | +0.24 [+0.21, +0.28] | +0.30 | +0.00, -0.00, +0.00 |
| 6.9b | OR | +2.83 | +0.38 [+0.35, +0.43] | +0.25 [+0.22, +0.28] | +0.23 | +0.00, +0.00, -0.00 |
| 6.9b | TC | +1.42 | +0.41 [+0.36, +0.49] | +0.27 [+0.23, +0.32] | +0.26 | -0.00, +0.00, +0.00 |
| 12b | passive | +0.57 | +0.31 [+0.21, +0.54] | +0.24 [+0.17, +0.42] | +0.19 | +0.00, +0.00, +0.00 |
| 12b | active | +2.33 | +0.46 [+0.42, +0.50] | +0.19 [+0.16, +0.22] | +0.29 | -0.00, +0.00, -0.00 |
| 12b | OR | +2.94 | +0.35 [+0.31, +0.39] | +0.17 [+0.15, +0.20] | +0.21 | -0.00, +0.00, -0.00 |
| 12b | TC | +1.51 | +0.39 [+0.34, +0.47] | +0.23 [+0.19, +0.27] | +0.25 | +0.00, +0.00, +0.00 |

**Declared:** {"6.9b": {"ST": {"OR": {"ST1": true, "random_within_0.1G": true, "ST_A1": true, "das_minus_shuffled_DL": {"est": 0.8132305145263672, "lo95": 0.7003004550933838, "hi95": 0.9330410957336426}, "readings": {"das": "licensing-like", "umd": "licensing-like", "shuffled": "licensing-like", "random_0": "unresolved", "random_1": "unresolved", "random_2": "unresolved"}}, "TC": {"ST1": true, "random_within_0.1G": true, "ST_A1": true, "das_minus_shuffled_DL": {"est": 0.505132794380188, "lo95": 0.41720983386039734, "hi95": 0.601334810256958}, "readings": {"das": "licensing plus overshoot", "umd": "licensing-like", "shuffled": "licensing plus overshoot", "random_0": "unresolved (gate)", "random_1": "unresolved (gate)", "random_2": "unresolved (gate)"}}}, "SA": {"passive": {"SA1": true, "SA1_umd": true, "das_minus_umd": {"est": 0.03269970831940794, "lo95": 0.009158442388805544, "hi95": 0.0808108372943509}}, "active": {"SA1": true, "SA1_umd": true, "das_minus_umd": {"est": 0.24729533284105, "lo95": 0.22481643518926223, "hi95": 0.27118313705681674}}, "OR": {"SA1": true, "SA1_umd": true, "das_minus_umd": {"est": 0.1357527879751046, "lo95": 0.1180191616318597, "hi95": 0.1564101832646941}}, "TC": {"SA1": true, "SA1_umd": true, "das_minus_umd": {"est": 0.14566020888037756, "lo95": 0.12051988053246343, "hi95": 0.17858905876072112}}}}, "12b": {"ST": {"OR": {"ST1": true, "random_within_0.1G": true, "ST_A1": true, "das_minus_shuffled_DL": {"est": 0.652129054069519, "lo95": 0.54215407371521, "hi95": 0.7697992324829102}, "readings": {"das": "licensing-like", "umd": "licensing-like", "shuffled": "licensing-like", "random_0": "unresolved", "random_1": "unresolved", "random_2": "unresolved"}}, "TC": {"ST1": true, "random_within_0.1G": true, "ST_A1": true, "das_minus_shuffled_DL": {"est": 0.43131548166275024, "lo95": 0.3450515866279602, "hi95": 0.522246778011322}, "readings": {"das": "licensing plus overshoot", "umd": "licensing-like", "shuffled": "licensing plus overshoot", "random_0": "unresolved (gate)", "random_1": "unresolved (gate)", "random_2": "unresolved (gate)"}}}, "SA": {"passive": {"SA1": true, "SA1_umd": true, "das_minus_umd": {"est": 0.0685870131598143, "lo95": 0.03799668985597411, "hi95": 0.12763753766703753}}, "active": {"SA1": true, "SA1_umd": true, "das_minus_umd": {"est": 0.2682289661779559, "lo95": 0.2445963958092939, "hi95": 0.29199535892053274}}, "OR": {"SA1": true, "SA1_umd": true, "das_minus_umd": {"est": 0.17482137934303021, "lo95": 0.15406229252184916, "hi95": 0.19938373900550857}}, "TC": {"SA1": true, "SA1_umd": true, "das_minus_umd": {"est": 0.16727259508068948, "lo95": 0.13916122523805335, "hi95": 0.20299832790638003}}}}}

