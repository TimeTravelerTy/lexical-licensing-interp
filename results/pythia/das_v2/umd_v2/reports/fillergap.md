# Round 5, C8: filler-gap patches with non-DAS verbs as the primary set (fp32)

Spec: `plan.md`, C8. Runs: `run_fillergap.py patch --dtype float32 --target-pool {nondas, all}`; analysis: `analyze_fillergap_r5.py patch` (round-4 statistics and reading rule). D = after T − after I active donors; D_in = coordinate at t_T − at t_I. nofill = "that" / no wh; fill = "what". Primary: kept non-DAS I bases, non-DAS targets, natural gaps and T reference from non-DAS verbs, half-B contexts.

## B6 embedded wh ("I know that / what NAME V-ed")

### Primary, T − I donors (half B)

| Site | nofill: . or ? | nofill: O | fill: L | fill: . or ? | fill: PREP | fill: O | fill: O level vs T | fill − nofill: O | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 8 | -0.31 [-0.46, -0.18] unresolved | +1.56 [+1.28, +1.85] RISE | +1.42 [+1.18, +1.66] RISE | +0.92 [+0.71, +1.15] RISE | -0.50 [-0.63, -0.39] FALL | +2.15 [+1.80, +2.50] RISE | +0.22 [-0.21, +0.65] unresolved | +0.59 [+0.34, +0.84] | **mixed / unresolved** |
| 12 | -0.49 [-0.68, -0.32] FALL | +1.77 [+1.49, +2.05] RISE | +1.19 [+1.01, +1.41] RISE | +0.76 [+0.60, +0.96] RISE | -0.43 [-0.54, -0.34] FALL | +2.16 [+1.85, +2.48] RISE | +0.23 [-0.20, +0.65] unresolved | +0.39 [+0.18, +0.61] | **mixed / unresolved** |

### Primary, in range (half B)

| Site | nofill: . or ? | nofill: O | fill: L | fill: . or ? | fill: PREP | fill: O | fill: O level vs T | fill − nofill: O | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 8 | -0.24 [-0.35, -0.13] NO RISE | +1.52 [+1.26, +1.76] RISE | +1.18 [+1.02, +1.35] RISE | +0.84 [+0.67, +1.00] RISE | -0.35 [-0.44, -0.28] FALL | +1.86 [+1.60, +2.12] RISE | -0.10 [-0.52, +0.31] not above | +0.35 [+0.12, +0.59] | **mixed / unresolved** |
| 12 | -0.43 [-0.59, -0.29] FALL | +1.79 [+1.53, +2.04] RISE | +1.00 [+0.87, +1.15] RISE | +0.70 [+0.57, +0.86] RISE | -0.30 [-0.37, -0.23] FALL | +1.85 [+1.63, +2.06] RISE | -0.12 [-0.52, +0.28] not above | +0.06 [-0.15, +0.27] | **licensing-like crossover** |

### Readings by population (sites 6 and 8; strata at every site below)

| Population | verbs | contexts | site | T − I donors | in range |
|---|---:|---:|---:|---|---|
| primary: non-DAS, half B | 28 | 12 | 8 | mixed / unresolved | mixed / unresolved |
| primary: non-DAS, half B | 28 | 12 | 12 | mixed / unresolved | licensing-like crossover |
| primary: non-DAS, all contexts | 28 | 24 | 8 | mixed / unresolved | mixed / unresolved |
| primary: non-DAS, all contexts | 28 | 24 | 12 | mixed / unresolved | licensing-like crossover |
| DAS bases, pooled targets | 11 | 12 | 8 | mixed / unresolved | mixed / unresolved |
| DAS bases, pooled targets | 11 | 12 | 12 | mixed / unresolved | mixed / unresolved |
| DAS bases, non-DAS targets | 11 | 12 | 8 | mixed / unresolved | mixed / unresolved |
| DAS bases, non-DAS targets | 11 | 12 | 12 | mixed / unresolved | mixed / unresolved |
| round-4 population (fp32) | 39 | 12 | 8 | mixed / unresolved | mixed / unresolved |
| round-4 population (fp32) | 39 | 12 | 12 | mixed / unresolved | mixed / unresolved |
| multi-token, non-DAS | 25 | 12 | 8 | mixed / unresolved | mixed / unresolved |
| multi-token, non-DAS | 25 | 12 | 12 | mixed / unresolved | licensing-like crossover |

### Frame strata (primary population; in range / T − I donors per site)

| Stratum | contexts | site 8 | site 12 |
|---|---|---|---|
| forgot | all 6 | mix / mix | LIC / LIC |
| forgot | half B | mix / mix | LIC / LIC |
| heard | all 6 | mix / mix | mix / mix |
| heard | half B | mix / mix | mix / mix |
| know | all 6 | mix / mix | LIC / mix |
| know | half B | mix / mix | LIC / mix |
| remember | all 6 | mix / mix | LIC / mix |
| remember | half B | mix / mix | LIC / mix |

LIC = licensing-like crossover, surf = surface (object next), mix = mixed / unresolved.

## B7 matrix wh ("AUX NAME V" / "What AUX NAME V")

### Primary, T − I donors (half B)

| Site | nofill: . or ? | nofill: O | fill: L | fill: . or ? | fill: PREP | fill: O | fill: O level vs T | fill − nofill: O | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 8 | -0.44 [-0.61, -0.30] FALL | +2.02 [+1.76, +2.29] RISE | +1.68 [+1.45, +1.94] RISE | +1.12 [+0.90, +1.34] RISE | -0.56 [-0.67, -0.46] FALL | +1.94 [+1.66, +2.23] RISE | -0.01 [-0.39, +0.41] not above | -0.08 [-0.28, +0.13] | **licensing-like crossover** |
| 12 | -0.53 [-0.73, -0.36] FALL | +2.22 [+1.98, +2.47] RISE | +1.35 [+1.17, +1.55] RISE | +0.84 [+0.67, +1.02] RISE | -0.51 [-0.62, -0.40] FALL | +2.15 [+1.87, +2.45] RISE | +0.11 [-0.29, +0.55] not above | -0.07 [-0.26, +0.12] | **licensing-like crossover** |

### Primary, in range (half B)

| Site | nofill: . or ? | nofill: O | fill: L | fill: . or ? | fill: PREP | fill: O | fill: O level vs T | fill − nofill: O | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 8 | -0.27 [-0.38, -0.17] FALL | +1.78 [+1.56, +1.99] RISE | +1.36 [+1.20, +1.54] RISE | +0.97 [+0.80, +1.15] RISE | -0.39 [-0.47, -0.31] FALL | +1.63 [+1.42, +1.86] RISE | -0.42 [-0.80, +0.00] not above | -0.14 [-0.32, +0.05] | **licensing-like crossover** |
| 12 | -0.39 [-0.53, -0.27] FALL | +2.12 [+1.94, +2.29] RISE | +1.13 [+1.00, +1.25] RISE | +0.77 [+0.63, +0.91] RISE | -0.35 [-0.42, -0.28] FALL | +1.82 [+1.62, +2.03] RISE | -0.23 [-0.61, +0.18] not above | -0.29 [-0.46, -0.12] | **licensing-like crossover** |

### Readings by population (sites 6 and 8; strata at every site below)

| Population | verbs | contexts | site | T − I donors | in range |
|---|---:|---:|---:|---|---|
| primary: non-DAS, half B | 34 | 12 | 8 | licensing-like crossover | licensing-like crossover |
| primary: non-DAS, half B | 34 | 12 | 12 | licensing-like crossover | licensing-like crossover |
| primary: non-DAS, all contexts | 34 | 24 | 8 | licensing-like crossover | licensing-like crossover |
| primary: non-DAS, all contexts | 34 | 24 | 12 | licensing-like crossover | licensing-like crossover |
| DAS bases, pooled targets | 11 | 12 | 8 | mixed / unresolved | mixed / unresolved |
| DAS bases, pooled targets | 11 | 12 | 12 | mixed / unresolved | mixed / unresolved |
| DAS bases, non-DAS targets | 11 | 12 | 8 | mixed / unresolved | mixed / unresolved |
| DAS bases, non-DAS targets | 11 | 12 | 12 | mixed / unresolved | mixed / unresolved |
| round-4 population (fp32) | 45 | 12 | 8 | licensing-like crossover | mixed / unresolved |
| round-4 population (fp32) | 45 | 12 | 12 | licensing-like crossover | licensing-like crossover |
| multi-token, non-DAS | 25 | 12 | 8 | mixed / unresolved | licensing-like crossover |
| multi-token, non-DAS | 25 | 12 | 12 | mixed / unresolved | licensing-like crossover |

### Frame strata (primary population; in range / T − I donors per site)

| Stratum | contexts | site 8 | site 12 |
|---|---|---|---|
| Can | all 6 | LIC / mix | mix / surf |
| Can | half B | LIC / mix | mix / surf |
| Did | all 6 | mix / LIC | LIC / LIC |
| Did | half B | mix / LIC | LIC / LIC |
| Will | all 6 | LIC / LIC | LIC / LIC |
| Will | half B | LIC / LIC | LIC / LIC |
| Would | all 6 | LIC / LIC | LIC / LIC |
| Would | half B | LIC / LIC | LIC / LIC |

LIC = licensing-like crossover, surf = surface (object next), mix = mixed / unresolved.

