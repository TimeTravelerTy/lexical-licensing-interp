# Round 5, C8: filler-gap patches with non-DAS verbs as the primary set (fp32)

Spec: `plan.md`, C8. Runs: `run_fillergap.py patch --dtype float32 --target-pool {nondas, all}`; analysis: `analyze_fillergap_r5.py patch` (round-4 statistics and reading rule). D = after T − after I active donors; D_in = coordinate at t_T − at t_I. nofill = "that" / no wh; fill = "what". Primary: kept non-DAS I bases, non-DAS targets, natural gaps and T reference from non-DAS verbs, half-B contexts.

## B6 embedded wh ("I know that / what NAME V-ed")

### Primary, T − I donors (half B)

| Site | nofill: . or ? | nofill: O | fill: L | fill: . or ? | fill: PREP | fill: O | fill: O level vs T | fill − nofill: O | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 5 | -0.38 [-0.63, -0.14] unresolved | +1.20 [+0.76, +1.72] RISE | +0.96 [+0.59, +1.38] RISE | +0.54 [+0.27, +0.87] RISE | -0.41 [-0.56, -0.26] FALL | +1.38 [+0.82, +2.00] RISE | +0.31 [-0.28, +0.82] unresolved | +0.17 [-0.05, +0.41] | **mixed / unresolved** |
| 8 | -0.65 [-0.91, -0.37] FALL | +1.88 [+1.49, +2.29] RISE | +1.40 [+1.06, +1.76] RISE | +0.72 [+0.42, +1.07] RISE | -0.68 [-0.84, -0.53] FALL | +2.16 [+1.73, +2.65] RISE | +0.68 [+0.25, +1.06] above | +0.28 [-0.06, +0.62] | **surface (object next)** |

### Primary, in range (half B)

| Site | nofill: . or ? | nofill: O | fill: L | fill: . or ? | fill: PREP | fill: O | fill: O level vs T | fill − nofill: O | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 5 | -0.29 [-0.53, -0.07] unresolved | +1.18 [+0.84, +1.49] RISE | +0.60 [+0.39, +0.81] RISE | +0.36 [+0.16, +0.57] RISE | -0.24 [-0.35, -0.14] FALL | +0.97 [+0.74, +1.18] RISE | -0.74 [-1.58, +0.05] not above | -0.21 [-0.40, -0.02] | **mixed / unresolved** |
| 8 | -0.49 [-0.73, -0.24] FALL | +2.01 [+1.58, +2.44] RISE | +1.42 [+1.10, +1.77] RISE | +0.86 [+0.56, +1.20] RISE | -0.56 [-0.70, -0.43] FALL | +2.24 [+1.81, +2.71] RISE | +0.42 [-0.04, +0.83] unresolved | +0.23 [-0.07, +0.54] | **mixed / unresolved** |

### Readings by population (sites 6 and 8; strata at every site below)

| Population | verbs | contexts | site | T − I donors | in range |
|---|---:|---:|---:|---|---|
| primary: non-DAS, half B | 16 | 12 | 5 | mixed / unresolved | mixed / unresolved |
| primary: non-DAS, half B | 16 | 12 | 8 | surface (object next) | mixed / unresolved |
| primary: non-DAS, all contexts | 16 | 24 | 5 | mixed / unresolved | mixed / unresolved |
| primary: non-DAS, all contexts | 16 | 24 | 8 | surface (object next) | mixed / unresolved |
| DAS bases, pooled targets | 7 | 12 | 5 | mixed / unresolved | mixed / unresolved |
| DAS bases, pooled targets | 7 | 12 | 8 | mixed / unresolved | licensing-like crossover |
| DAS bases, non-DAS targets | 7 | 12 | 5 | mixed / unresolved | mixed / unresolved |
| DAS bases, non-DAS targets | 7 | 12 | 8 | mixed / unresolved | licensing-like crossover |
| round-4 population (fp32) | 23 | 12 | 5 | mixed / unresolved | mixed / unresolved |
| round-4 population (fp32) | 23 | 12 | 8 | surface (object next) | mixed / unresolved |
| multi-token, non-DAS | 7 | 12 | 5 | surface (object next) | surface (object next) |
| multi-token, non-DAS | 7 | 12 | 8 | surface (object next) | surface (object next) |

### Frame strata (primary population; in range / T − I donors per site)

| Stratum | contexts | site 5 | site 8 |
|---|---|---|---|
| forgot | all 6 | mix / mix | mix / surf |
| forgot | half B | mix / mix | mix / surf |
| heard | all 6 | mix / mix | mix / surf |
| heard | half B | mix / mix | mix / surf |
| know | all 6 | mix / mix | mix / mix |
| know | half B | mix / mix | mix / mix |
| remember | all 6 | mix / mix | surf / surf |
| remember | half B | mix / surf | surf / surf |

LIC = licensing-like crossover, surf = surface (object next), mix = mixed / unresolved.

## B7 matrix wh ("AUX NAME V" / "What AUX NAME V")

### Primary, T − I donors (half B)

| Site | nofill: . or ? | nofill: O | fill: L | fill: . or ? | fill: PREP | fill: O | fill: O level vs T | fill − nofill: O | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 5 | -0.36 [-0.58, -0.17] unresolved | +1.33 [+0.79, +1.84] RISE | +1.14 [+0.75, +1.56] RISE | +0.74 [+0.48, +1.04] RISE | -0.40 [-0.55, -0.27] FALL | +1.17 [+0.73, +1.63] RISE | +0.52 [+0.06, +0.96] unresolved | -0.16 [-0.35, +0.01] | **mixed / unresolved** |
| 8 | -0.81 [-1.07, -0.57] FALL | +2.33 [+1.98, +2.68] RISE | +1.65 [+1.40, +1.93] RISE | +1.03 [+0.81, +1.27] RISE | -0.63 [-0.75, -0.51] FALL | +2.01 [+1.67, +2.35] RISE | +1.01 [+0.69, +1.32] above | -0.32 [-0.55, -0.10] | **surface (object next)** |

### Primary, in range (half B)

| Site | nofill: . or ? | nofill: O | fill: L | fill: . or ? | fill: PREP | fill: O | fill: O level vs T | fill − nofill: O | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 5 | -0.21 [-0.43, -0.03] NO RISE | +1.81 [+1.50, +2.13] RISE | +1.04 [+0.80, +1.30] RISE | +0.73 [+0.53, +0.93] RISE | -0.32 [-0.44, -0.21] FALL | +1.24 [+0.96, +1.52] RISE | +0.13 [-0.36, +0.61] not above | -0.58 [-0.78, -0.36] | **mixed / unresolved** |
| 8 | -0.50 [-0.70, -0.33] FALL | +2.51 [+2.20, +2.81] RISE | +1.62 [+1.41, +1.87] RISE | +1.12 [+0.90, +1.35] RISE | -0.50 [-0.59, -0.41] FALL | +2.10 [+1.81, +2.39] RISE | +0.68 [+0.33, +1.03] above | -0.40 [-0.61, -0.19] | **surface (object next)** |

### Readings by population (sites 6 and 8; strata at every site below)

| Population | verbs | contexts | site | T − I donors | in range |
|---|---:|---:|---:|---|---|
| primary: non-DAS, half B | 26 | 12 | 5 | mixed / unresolved | mixed / unresolved |
| primary: non-DAS, half B | 26 | 12 | 8 | surface (object next) | surface (object next) |
| primary: non-DAS, all contexts | 26 | 24 | 5 | mixed / unresolved | mixed / unresolved |
| primary: non-DAS, all contexts | 26 | 24 | 8 | surface (object next) | surface (object next) |
| DAS bases, pooled targets | 11 | 12 | 5 | licensing-like crossover | mixed / unresolved |
| DAS bases, pooled targets | 11 | 12 | 8 | mixed / unresolved | mixed / unresolved |
| DAS bases, non-DAS targets | 11 | 12 | 5 | licensing-like crossover | mixed / unresolved |
| DAS bases, non-DAS targets | 11 | 12 | 8 | mixed / unresolved | mixed / unresolved |
| round-4 population (fp32) | 37 | 12 | 5 | mixed / unresolved | mixed / unresolved |
| round-4 population (fp32) | 37 | 12 | 8 | surface (object next) | mixed / unresolved |
| multi-token, non-DAS | 12 | 12 | 5 | surface (object next) | surface (object next) |
| multi-token, non-DAS | 12 | 12 | 8 | surface (object next) | surface (object next) |

### Frame strata (primary population; in range / T − I donors per site)

| Stratum | contexts | site 5 | site 8 |
|---|---|---|---|
| Can | all 6 | mix / surf | surf / surf |
| Can | half B | mix / surf | surf / surf |
| Did | all 6 | mix / mix | surf / surf |
| Did | half B | mix / mix | surf / surf |
| Will | all 6 | mix / surf | surf / surf |
| Will | half B | mix / surf | surf / surf |
| Would | all 6 | mix / mix | mix / surf |
| Would | half B | mix / mix | mix / surf |

LIC = licensing-like crossover, surf = surface (object next), mix = mixed / unresolved.

