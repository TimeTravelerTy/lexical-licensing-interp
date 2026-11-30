# C9. Object relatives and tough constructions

Spec: `round3_plan.md`, C9. Run: `run_construction_test.py`; analysis: `analyze_constructions.py`. 64 primary pairs × 24 contexts per construction. D = change after a transitive minus an intransitive active donor on the bad item, nats; 95% CIs: three-way bootstrap (pairs within band, contexts, donor pairs). L_OR = log P(MAIN) − log P(PREP); L_TC = log P(END) − log P(PREP).

## Object relatives ("The house that John destroyed")

Natural gate: good − bad L = +2.64 [+2.36, +2.94] → **passes**; numerator +1.58 [+1.34, +1.81], PREP -1.06 [-1.21, -0.93], O +1.59 [+1.33, +1.87].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 9 | 0.54 / 0.53 | +1.31 [+1.16, +1.48] RISE | +1.50 [+1.37, +1.65] RISE | +1.09 [+0.98, +1.21] | -0.41 [-0.48, -0.35] | +0.00 [-0.11, +0.12] | +0.81 [+0.73, +0.90] | 0.54 / 0.83 | **mixed** |
| 11 | 0.59 / 0.53 | +1.64 [+1.48, +1.81] RISE | +1.29 [+1.16, +1.43] RISE | +0.90 [+0.79, +1.00] | -0.39 [-0.45, -0.34] | -0.03 [-0.15, +0.08] | +0.48 [+0.41, +0.53] | 0.49 / 0.86 | **mixed** |

Tokens driving the effects (probability change):

- natural good - bad: ' was' +0.0913, ' in' -0.0768, ' to' -0.0680, ' is' +0.0448, ' into' -0.0391, ' with' -0.0357

## Tough constructions ("The house is easy to destroy")

Natural gate: good − bad L = +1.56 [+1.28, +1.85] → **passes**; numerator +0.62 [+0.36, +0.86], PREP -0.94 [-1.16, -0.75], O +0.04 [-0.22, +0.30].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 9 | 0.54 / 0.31 | +1.20 [+1.07, +1.35] RISE | +1.03 [+0.90, +1.17] RISE | +0.48 [+0.39, +0.58] | -0.55 [-0.62, -0.48] | +0.10 [+0.00, +0.20] | +0.38 [+0.33, +0.44] | 0.38 / 0.83 | **mixed** |
| 11 | 0.59 / 0.31 | +1.48 [+1.34, +1.62] RISE | +0.91 [+0.80, +1.02] RISE | +0.38 [+0.29, +0.47] | -0.53 [-0.59, -0.47] | +0.07 [-0.03, +0.18] | +0.28 [+0.23, +0.32] | 0.34 / 0.86 | **mixed** |

TC base-form gate ("John can read" vs "John can sleep", AUC over verb means along d_s): site 9 0.99, site 11 1.00

Tokens driving the effects (probability change):

- natural good - bad: ',' +0.0719, ' in' -0.0559, '.' +0.0490, ' around' -0.0326, ' and' +0.0313, ' on' -0.0277

