# Round 5, C8: filler-gap patches with non-DAS verbs as the primary set (fp32)

Spec: `plan.md`, C8. Runs: `run_fillergap.py patch --dtype float32 --target-pool {nondas, all}`; analysis: `analyze_fillergap_r5.py patch` (round-4 statistics and reading rule). D = after T − after I active donors; D_in = coordinate at t_T − at t_I. nofill = "that" / no wh; fill = "what". Primary: kept non-DAS I bases, non-DAS targets, natural gaps and T reference from non-DAS verbs, half-B contexts.

## B6 embedded wh ("I know that / what NAME V-ed")

### Primary, T − I donors (half B)

| Site | nofill: . or ? | nofill: O | fill: L | fill: . or ? | fill: PREP | fill: O | fill: O level vs T | fill − nofill: O | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 9 | -0.77 [-1.00, -0.54] FALL | +2.00 [+1.58, +2.49] RISE | +1.42 [+1.23, +1.67] RISE | +0.84 [+0.61, +1.08] RISE | -0.58 [-0.77, -0.40] FALL | +2.30 [+1.98, +2.65] RISE | -0.07 [-0.73, +0.41] not above | +0.29 [+0.08, +0.51] | **licensing-like crossover** |
| 11 | -1.21 [-1.62, -0.83] FALL | +2.19 [+1.75, +2.67] RISE | +0.65 [+0.22, +1.05] RISE | +0.19 [-0.07, +0.46] unresolved | -0.46 [-0.63, -0.28] FALL | +2.35 [+2.03, +2.71] RISE | -0.05 [-0.76, +0.48] not above | +0.17 [-0.08, +0.42] | **mixed / unresolved** |

### Primary, in range (half B)

| Site | nofill: . or ? | nofill: O | fill: L | fill: . or ? | fill: PREP | fill: O | fill: O level vs T | fill − nofill: O | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 9 | -0.67 [-0.89, -0.45] FALL | +1.98 [+1.55, +2.48] RISE | +1.11 [+0.97, +1.28] RISE | +0.72 [+0.55, +0.91] RISE | -0.38 [-0.51, -0.26] FALL | +1.93 [+1.63, +2.25] RISE | -0.47 [-1.19, +0.04] not above | -0.05 [-0.32, +0.20] | **licensing-like crossover** |
| 11 | -1.17 [-1.57, -0.79] FALL | +2.25 [+1.79, +2.74] RISE | +0.31 [+0.01, +0.58] unresolved | +0.12 [-0.10, +0.31] unresolved | -0.19 [-0.28, -0.10] unresolved | +1.56 [+1.27, +1.84] RISE | -0.81 [-1.61, -0.20] not above | -0.69 [-1.04, -0.37] | **mixed / unresolved** |

### Readings by population (sites 6 and 8; strata at every site below)

| Population | verbs | contexts | site | T − I donors | in range |
|---|---:|---:|---:|---|---|
| primary: non-DAS, half B | 10 | 12 | 9 | licensing-like crossover | licensing-like crossover |
| primary: non-DAS, half B | 10 | 12 | 11 | mixed / unresolved | mixed / unresolved |
| primary: non-DAS, all contexts | 10 | 24 | 9 | licensing-like crossover | licensing-like crossover |
| primary: non-DAS, all contexts | 10 | 24 | 11 | mixed / unresolved | mixed / unresolved |
| DAS bases, pooled targets | 8 | 12 | 9 | mixed / unresolved | mixed / unresolved |
| DAS bases, pooled targets | 8 | 12 | 11 | mixed / unresolved | mixed / unresolved |
| DAS bases, non-DAS targets | 8 | 12 | 9 | mixed / unresolved | mixed / unresolved |
| DAS bases, non-DAS targets | 8 | 12 | 11 | mixed / unresolved | mixed / unresolved |
| round-4 population (fp32) | 18 | 12 | 9 | licensing-like crossover | mixed / unresolved |
| round-4 population (fp32) | 18 | 12 | 11 | mixed / unresolved | mixed / unresolved |
| multi-token, non-DAS | 8 | 12 | 9 | licensing-like crossover | licensing-like crossover |
| multi-token, non-DAS | 8 | 12 | 11 | licensing-like crossover | licensing-like crossover |

### Frame strata (primary population; in range / T − I donors per site)

| Stratum | contexts | site 9 | site 11 |
|---|---|---|---|
| forgot | all 6 | LIC / LIC | mix / LIC |
| forgot | half B | LIC / LIC | mix / mix |
| heard | all 6 | LIC / LIC | mix / mix |
| heard | half B | LIC / LIC | mix / mix |
| know | all 6 | LIC / LIC | mix / mix |
| know | half B | LIC / LIC | mix / mix |
| remember | all 6 | LIC / LIC | mix / LIC |
| remember | half B | LIC / LIC | mix / LIC |

LIC = licensing-like crossover, surf = surface (object next), mix = mixed / unresolved.

## B7 matrix wh ("AUX NAME V" / "What AUX NAME V")

### Primary, T − I donors (half B)

| Site | nofill: . or ? | nofill: O | fill: L | fill: . or ? | fill: PREP | fill: O | fill: O level vs T | fill − nofill: O | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 9 | -0.78 [-0.98, -0.61] FALL | +2.66 [+2.36, +3.00] RISE | +1.60 [+1.38, +1.85] RISE | +1.03 [+0.82, +1.27] RISE | -0.57 [-0.71, -0.44] FALL | +2.50 [+2.20, +2.84] RISE | +0.19 [-0.24, +0.61] unresolved | -0.16 [-0.39, +0.09] | **mixed / unresolved** |
| 11 | -1.03 [-1.27, -0.82] FALL | +2.93 [+2.64, +3.27] RISE | +1.06 [+0.74, +1.37] RISE | +0.46 [+0.26, +0.66] RISE | -0.61 [-0.78, -0.44] FALL | +2.82 [+2.53, +3.13] RISE | +0.41 [-0.01, +0.81] unresolved | -0.10 [-0.32, +0.12] | **mixed / unresolved** |

### Primary, in range (half B)

| Site | nofill: . or ? | nofill: O | fill: L | fill: . or ? | fill: PREP | fill: O | fill: O level vs T | fill − nofill: O | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 9 | -0.52 [-0.65, -0.41] unresolved | +2.50 [+2.25, +2.77] RISE | +1.16 [+1.00, +1.31] RISE | +0.81 [+0.66, +0.96] RISE | -0.34 [-0.44, -0.25] FALL | +2.08 [+1.86, +2.33] RISE | -0.39 [-0.88, +0.06] not above | -0.42 [-0.67, -0.17] | **mixed / unresolved** |
| 11 | -0.90 [-1.08, -0.72] FALL | +2.96 [+2.70, +3.26] RISE | +0.46 [+0.23, +0.68] unresolved | +0.22 [+0.05, +0.38] unresolved | -0.24 [-0.33, -0.15] FALL | +1.89 [+1.72, +2.09] RISE | -0.56 [-1.06, -0.09] not above | -1.06 [-1.37, -0.79] | **mixed / unresolved** |

### Readings by population (sites 6 and 8; strata at every site below)

| Population | verbs | contexts | site | T − I donors | in range |
|---|---:|---:|---:|---|---|
| primary: non-DAS, half B | 23 | 12 | 9 | mixed / unresolved | mixed / unresolved |
| primary: non-DAS, half B | 23 | 12 | 11 | mixed / unresolved | mixed / unresolved |
| primary: non-DAS, all contexts | 23 | 24 | 9 | licensing-like crossover | mixed / unresolved |
| primary: non-DAS, all contexts | 23 | 24 | 11 | mixed / unresolved | mixed / unresolved |
| DAS bases, pooled targets | 9 | 12 | 9 | licensing-like crossover | mixed / unresolved |
| DAS bases, pooled targets | 9 | 12 | 11 | licensing-like crossover | licensing-like crossover |
| DAS bases, non-DAS targets | 9 | 12 | 9 | licensing-like crossover | mixed / unresolved |
| DAS bases, non-DAS targets | 9 | 12 | 11 | licensing-like crossover | licensing-like crossover |
| round-4 population (fp32) | 32 | 12 | 9 | licensing-like crossover | mixed / unresolved |
| round-4 population (fp32) | 32 | 12 | 11 | mixed / unresolved | licensing-like crossover |
| multi-token, non-DAS | 13 | 12 | 9 | mixed / unresolved | mixed / unresolved |
| multi-token, non-DAS | 13 | 12 | 11 | mixed / unresolved | licensing-like crossover |

### Frame strata (primary population; in range / T − I donors per site)

| Stratum | contexts | site 9 | site 11 |
|---|---|---|---|
| Can | all 6 | mix / mix | LIC / surf |
| Can | half B | mix / mix | LIC / surf |
| Did | all 6 | mix / mix | mix / surf |
| Did | half B | mix / mix | mix / mix |
| Will | all 6 | mix / LIC | LIC / LIC |
| Will | half B | mix / LIC | LIC / LIC |
| Would | all 6 | mix / LIC | LIC / LIC |
| Would | half B | mix / LIC | mix / LIC |

LIC = licensing-like crossover, surf = surface (object next), mix = mixed / unresolved.

