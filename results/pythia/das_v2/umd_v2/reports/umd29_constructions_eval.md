# C9. Object relatives and tough constructions

Spec: `round3_plan.md`, C9. Run: `run_construction_test.py`; analysis: `analyze_constructions.py`. 64 primary pairs × 24 contexts per construction. D = change after a transitive minus an intransitive active donor on the bad item, nats; 95% CIs: three-way bootstrap (pairs within band, contexts, donor pairs). L_OR = log P(MAIN) − log P(PREP); L_TC = log P(END) − log P(PREP).

## Object relatives ("The house that John destroyed")

Natural gate: good − bad L = +2.55 [+2.27, +2.87] → **passes**; numerator +1.66 [+1.43, +1.92], PREP -0.89 [-1.01, -0.76], O +1.39 [+1.13, +1.64].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 8 | 0.50 / 0.51 | +0.94 [+0.81, +1.09] RISE | +1.85 [+1.68, +2.04] RISE | +1.40 [+1.25, +1.56] | -0.45 [-0.53, -0.38] | +0.39 [+0.26, +0.51] | +1.38 [+1.25, +1.52] | 0.68 / 0.84 | **mixed** |
| 12 | 0.54 / 0.51 | +1.35 [+1.20, +1.52] RISE | +1.30 [+1.16, +1.44] RISE | +0.97 [+0.86, +1.09] | -0.32 [-0.38, -0.27] | +0.51 [+0.41, +0.62] | +0.87 [+0.79, +0.96] | 0.67 / 0.89 | **mixed** |

Tokens driving the effects (probability change):

- natural good - bad: ' was' +0.0703, ' in' -0.0593, ' into' -0.0470, ' to' -0.0446, ' over' -0.0399, ',' +0.0312

## Tough constructions ("The house is easy to destroy")

Natural gate: good − bad L = +1.73 [+1.46, +2.00] → **passes**; numerator +0.71 [+0.46, +0.95], PREP -1.01 [-1.26, -0.81], O +0.42 [+0.16, +0.67].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 8 | 0.50 / 0.35 | +0.55 [+0.44, +0.67] RISE | +1.33 [+1.17, +1.50] RISE | +0.70 [+0.59, +0.83] | -0.63 [-0.72, -0.54] | +0.21 [+0.08, +0.32] | +0.73 [+0.64, +0.82] | 0.48 / 0.84 | **mixed** |
| 12 | 0.54 / 0.35 | +0.83 [+0.71, +0.96] RISE | +1.12 [+1.00, +1.25] RISE | +0.60 [+0.50, +0.70] | -0.52 [-0.60, -0.44] | +0.39 [+0.29, +0.49] | +0.56 [+0.49, +0.63] | 0.49 / 0.89 | **mixed** |

TC base-form gate ("John can read" vs "John can sleep", AUC over verb means along d_s): site 8 0.99, site 12 1.00

Tokens driving the effects (probability change):

- natural good - bad: ',' +0.0817, '.' +0.0704, ' in' -0.0439, ' around' -0.0382, ' with' -0.0335, ' and' +0.0272

