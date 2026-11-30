# C9. Object relatives and tough constructions

Spec: `round3_plan.md`, C9. Run: `run_construction_test.py`; analysis: `analyze_constructions.py`. 64 primary pairs × 24 contexts per construction. D = change after a transitive minus an intransitive active donor on the bad item, nats; 95% CIs: three-way bootstrap (pairs within band, contexts, donor pairs). L_OR = log P(MAIN) − log P(PREP); L_TC = log P(END) − log P(PREP).

## Object relatives ("The house that John destroyed")

Natural gate: good − bad L = +3.13 [+2.68, +3.61] → **passes**; numerator +1.92 [+1.62, +2.25], PREP -1.21 [-1.44, -0.99], O +1.43 [+1.07, +1.82].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 9 | 0.54 / 0.63 | +1.31 [+1.13, +1.52] RISE | +1.46 [+1.30, +1.62] RISE | +1.07 [+0.95, +1.21] | -0.39 [-0.49, -0.30] | -0.05 [-0.24, +0.13] | +0.83 [+0.72, +0.93] | 0.57 / 0.84 | **mixed** |
| 11 | 0.59 / 0.63 | +1.70 [+1.51, +1.89] RISE | +1.16 [+0.98, +1.34] RISE | +0.80 [+0.63, +0.97] | -0.36 [-0.44, -0.28] | -0.21 [-0.38, -0.04] | +0.42 [+0.32, +0.51] | 0.52 / 0.87 | **mixed** |

Tokens driving the effects (probability change):

- natural good - bad: ' was' +0.1116, ' in' -0.0779, ' with' -0.0663, ' is' +0.0592, ' to' -0.0496, ' into' -0.0491

## Tough constructions ("The house is easy to destroy")

Natural gate: good − bad L = +2.12 [+1.65, +2.63] → **passes**; numerator +0.97 [+0.70, +1.28], PREP -1.15 [-1.40, -0.92], O -0.02 [-0.32, +0.29].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 9 | 0.54 / 0.42 | +1.32 [+1.17, +1.49] RISE | +1.20 [+1.03, +1.40] RISE | +0.58 [+0.45, +0.72] | -0.62 [-0.73, -0.52] | +0.02 [-0.16, +0.19] | +0.41 [+0.34, +0.49] | 0.38 / 0.84 | **mixed** |
| 11 | 0.59 / 0.42 | +1.62 [+1.47, +1.79] RISE | +1.03 [+0.89, +1.18] RISE | +0.45 [+0.33, +0.59] | -0.57 [-0.66, -0.49] | -0.08 [-0.26, +0.09] | +0.28 [+0.22, +0.34] | 0.34 / 0.87 | **mixed** |

TC base-form gate ("John can read" vs "John can sleep", AUC over verb means along d_s): site 9 0.99, site 11 1.00

Tokens driving the effects (probability change):

- natural good - bad: ',' +0.1082, '.' +0.0694, ' in' -0.0692, ' with' -0.0498, ' around' -0.0496, ' on' -0.0491

