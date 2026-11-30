# C9. Object relatives and tough constructions

Spec: `round3_plan.md`, C9. Run: `run_construction_test.py`; analysis: `analyze_constructions.py`. 64 primary pairs × 24 contexts per construction. D = change after a transitive minus an intransitive active donor on the bad item, nats; 95% CIs: three-way bootstrap (pairs within band, contexts, donor pairs). L_OR = log P(MAIN) − log P(PREP); L_TC = log P(END) − log P(PREP).

## Object relatives ("The house that John destroyed")

Natural gate: good − bad L = +2.55 [+2.27, +2.87] → **passes**; numerator +1.66 [+1.43, +1.92], PREP -0.89 [-1.01, -0.76], O +1.39 [+1.13, +1.64].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 8 | 0.50 / 0.51 | +0.87 [+0.72, +1.04] RISE | +2.05 [+1.83, +2.29] RISE | +1.51 [+1.32, +1.71] | -0.54 [-0.63, -0.46] | +0.43 [+0.28, +0.58] | +1.77 [+1.61, +1.95] | 0.78 / 0.95 | **mixed** |
| 12 | 0.54 / 0.51 | +1.42 [+1.24, +1.62] RISE | +1.60 [+1.43, +1.78] RISE | +1.17 [+1.03, +1.32] | -0.43 [-0.51, -0.36] | +0.57 [+0.45, +0.71] | +1.24 [+1.13, +1.36] | 0.77 / 0.98 | **mixed** |

Tokens driving the effects (probability change):

- natural good - bad: ' was' +0.0703, ' in' -0.0593, ' into' -0.0470, ' to' -0.0446, ' over' -0.0399, ',' +0.0312

## Tough constructions ("The house is easy to destroy")

Natural gate: good − bad L = +1.73 [+1.46, +2.00] → **passes**; numerator +0.71 [+0.46, +0.95], PREP -1.01 [-1.26, -0.81], O +0.42 [+0.16, +0.67].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 8 | 0.50 / 0.35 | +0.49 [+0.37, +0.63] unresolved | +1.52 [+1.32, +1.73] RISE | +0.78 [+0.65, +0.93] | -0.74 [-0.85, -0.63] | +0.28 [+0.13, +0.41] | +1.07 [+0.92, +1.21] | 0.58 / 0.95 | **unresolved** |
| 12 | 0.54 / 0.35 | +0.86 [+0.72, +1.02] RISE | +1.38 [+1.21, +1.55] RISE | +0.71 [+0.59, +0.84] | -0.67 [-0.76, -0.57] | +0.43 [+0.31, +0.54] | +0.85 [+0.74, +0.95] | 0.57 / 0.98 | **mixed** |

TC base-form gate ("John can read" vs "John can sleep", AUC over verb means along d_s): site 8 0.99, site 12 1.00

Tokens driving the effects (probability change):

- natural good - bad: ',' +0.0817, '.' +0.0704, ' in' -0.0439, ' around' -0.0382, ' with' -0.0335, ' and' +0.0272

