# C9. Object relatives and tough constructions

Spec: `round3_plan.md`, C9. Run: `run_construction_test.py`; analysis: `analyze_constructions.py`. 64 primary pairs × 24 contexts per construction. D = change after a transitive minus an intransitive active donor on the bad item, nats; 95% CIs: three-way bootstrap (pairs within band, contexts, donor pairs). L_OR = log P(MAIN) − log P(PREP); L_TC = log P(END) − log P(PREP).

## Object relatives ("The house that John destroyed")

Natural gate: good − bad L = +2.76 [+2.26, +3.28] → **passes**; numerator +2.11 [+1.71, +2.53], PREP -0.65 [-0.84, -0.49], O +1.15 [+0.73, +1.59].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 5 | 0.57 / 0.55 | +0.86 [+0.52, +1.22] RISE | +1.11 [+0.74, +1.52] RISE | +0.84 [+0.54, +1.16] | -0.27 [-0.38, -0.18] | +0.24 [+0.06, +0.44] | +0.63 [+0.30, +0.96] | 0.44 / 0.90 | **mixed** |
| 8 | 0.55 / 0.55 | +0.85 [+0.61, +1.12] RISE | +1.02 [+0.75, +1.31] RISE | +0.78 [+0.55, +1.02] | -0.24 [-0.31, -0.18] | +0.16 [-0.00, +0.34] | +1.43 [+1.14, +1.72] | 1.01 / 0.70 | **mixed** |

Tokens driving the effects (probability change):

- natural good - bad: ' was' +0.0828, ' with' -0.0583, ' on' -0.0503, ' is' +0.0461, ' into' -0.0433, ' over' -0.0356

## Tough constructions ("The house is easy to destroy")

Natural gate: good − bad L = +1.32 [+0.89, +1.76] → **passes**; numerator +0.55 [+0.33, +0.77], PREP -0.77 [-1.00, -0.54], O +0.45 [+0.17, +0.75].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 5 | 0.57 / 0.26 | +0.58 [+0.36, +0.80] RISE | +0.48 [+0.29, +0.68] RISE | +0.18 [+0.09, +0.28] | -0.30 [-0.41, -0.19] | +0.10 [+0.03, +0.19] | +0.26 [+0.08, +0.44] | 0.41 / 0.90 | **unresolved (gate)** |
| 8 | 0.55 / 0.26 | +0.69 [+0.53, +0.87] RISE | +0.44 [+0.32, +0.57] RISE | +0.15 [+0.09, +0.23] | -0.29 [-0.37, -0.21] | +0.02 [-0.07, +0.10] | +0.46 [+0.33, +0.59] | 0.88 / 0.70 | **unresolved (gate)** |

TC base-form gate ("John can read" vs "John can sleep", AUC over verb means along d_s): site 5 0.66 (fails), site 8 0.79 (fails)

Tokens driving the effects (probability change):

- natural good - bad: '.' +0.0754, ',' +0.0670, ' around' -0.0500, ' in' -0.0443, ' on' -0.0301, ' and' +0.0291

