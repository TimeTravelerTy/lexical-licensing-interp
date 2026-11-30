# C9. Object relatives and tough constructions

Spec: `round3_plan.md`, C9. Run: `run_construction_test.py`; analysis: `analyze_constructions.py`. 64 primary pairs × 24 contexts per construction. D = change after a transitive minus an intransitive active donor on the bad item, nats; 95% CIs: three-way bootstrap (pairs within band, contexts, donor pairs). L_OR = log P(MAIN) − log P(PREP); L_TC = log P(END) − log P(PREP).

## Object relatives ("The house that John destroyed")

Natural gate: good − bad L = +2.76 [+2.26, +3.28] → **passes**; numerator +2.11 [+1.71, +2.53], PREP -0.65 [-0.84, -0.49], O +1.15 [+0.73, +1.59].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 5 | 0.57 / 0.55 | +0.80 [+0.44, +1.19] RISE | +1.16 [+0.73, +1.61] RISE | +0.86 [+0.53, +1.22] | -0.30 [-0.41, -0.19] | +0.31 [+0.10, +0.55] | +0.82 [+0.44, +1.23] | 0.46 / 0.86 | **mixed** |
| 8 | 0.55 / 0.55 | +1.22 [+0.97, +1.51] RISE | +1.65 [+1.40, +1.91] RISE | +1.24 [+1.04, +1.45] | -0.42 [-0.50, -0.33] | +0.38 [+0.08, +0.67] | +1.77 [+1.50, +2.03] | 0.80 / 0.82 | **mixed** |

Tokens driving the effects (probability change):

- natural good - bad: ' was' +0.0828, ' with' -0.0583, ' on' -0.0503, ' is' +0.0461, ' into' -0.0433, ' over' -0.0356

## Tough constructions ("The house is easy to destroy")

Natural gate: good − bad L = +1.32 [+0.89, +1.76] → **passes**; numerator +0.55 [+0.33, +0.77], PREP -0.77 [-1.00, -0.54], O +0.45 [+0.17, +0.75].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 5 | 0.57 / 0.26 | +0.66 [+0.42, +0.90] RISE | +0.48 [+0.29, +0.69] RISE | +0.16 [+0.08, +0.26] | -0.32 [-0.45, -0.21] | +0.15 [+0.06, +0.26] | +0.40 [+0.14, +0.69] | 0.41 / 0.86 | **unresolved (gate)** |
| 8 | 0.55 / 0.26 | +1.06 [+0.90, +1.23] RISE | +0.87 [+0.70, +1.06] RISE | +0.33 [+0.22, +0.47] | -0.53 [-0.62, -0.45] | +0.08 [-0.06, +0.21] | +0.68 [+0.52, +0.86] | 0.71 / 0.82 | **mixed** |

TC base-form gate ("John can read" vs "John can sleep", AUC over verb means along d_s): site 5 0.68 (fails), site 8 0.98

Tokens driving the effects (probability change):

- natural good - bad: '.' +0.0754, ',' +0.0670, ' around' -0.0500, ' in' -0.0443, ' on' -0.0301, ' and' +0.0291

