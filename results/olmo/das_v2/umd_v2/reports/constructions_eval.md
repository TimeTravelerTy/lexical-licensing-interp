# C9. Object relatives and tough constructions

Spec: `round3_plan.md`, C9. Run: `run_construction_test.py`; analysis: `analyze_constructions.py`. 64 primary pairs × 24 contexts per construction. D = change after a transitive minus an intransitive active donor on the bad item, nats; 95% CIs: three-way bootstrap (pairs within band, contexts, donor pairs). L_OR = log P(MAIN) − log P(PREP); L_TC = log P(END) − log P(PREP).

## Object relatives ("The house that John destroyed")

Natural gate: good − bad L = +2.64 [+2.36, +2.94] → **passes**; numerator +1.58 [+1.34, +1.81], PREP -1.06 [-1.21, -0.93], O +1.59 [+1.33, +1.87].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 9 | 0.54 / 0.53 | +1.35 [+1.19, +1.53] RISE | +1.75 [+1.57, +1.93] RISE | +1.23 [+1.10, +1.37] | -0.52 [-0.60, -0.44] | +0.10 [-0.04, +0.23] | +1.10 [+0.99, +1.23] | 0.62 / 0.92 | **mixed** |
| 11 | 0.59 / 0.53 | +1.84 [+1.65, +2.03] RISE | +1.46 [+1.33, +1.59] RISE | +0.99 [+0.88, +1.10] | -0.48 [-0.54, -0.41] | +0.06 [-0.08, +0.19] | +0.63 [+0.55, +0.71] | 0.55 / 0.93 | **mixed** |

Tokens driving the effects (probability change):

- natural good - bad: ' was' +0.0913, ' in' -0.0768, ' to' -0.0680, ' is' +0.0448, ' into' -0.0391, ' with' -0.0357

## Tough constructions ("The house is easy to destroy")

Natural gate: good − bad L = +1.56 [+1.28, +1.85] → **passes**; numerator +0.62 [+0.36, +0.86], PREP -0.94 [-1.16, -0.75], O +0.04 [-0.22, +0.30].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 9 | 0.54 / 0.31 | +1.24 [+1.10, +1.39] RISE | +1.23 [+1.07, +1.41] RISE | +0.58 [+0.47, +0.70] | -0.65 [-0.74, -0.57] | +0.21 [+0.10, +0.33] | +0.58 [+0.49, +0.66] | 0.43 / 0.92 | **mixed** |
| 11 | 0.59 / 0.31 | +1.61 [+1.45, +1.76] RISE | +1.06 [+0.94, +1.19] RISE | +0.47 [+0.38, +0.58] | -0.59 [-0.66, -0.52] | +0.23 [+0.12, +0.35] | +0.38 [+0.32, +0.44] | 0.37 / 0.93 | **mixed** |

TC base-form gate ("John can read" vs "John can sleep", AUC over verb means along d_s): site 9 0.99, site 11 0.99

Tokens driving the effects (probability change):

- natural good - bad: ',' +0.0719, ' in' -0.0559, '.' +0.0490, ' around' -0.0326, ' and' +0.0313, ' on' -0.0277

