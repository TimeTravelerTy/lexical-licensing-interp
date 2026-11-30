# C9. Object relatives and tough constructions

Spec: `round3_plan.md`, C9. Run: `run_construction_test.py`; analysis: `analyze_constructions.py`. 64 primary pairs × 24 contexts per construction. D = change after a transitive minus an intransitive active donor on the bad item, nats; 95% CIs: three-way bootstrap (pairs within band, contexts, donor pairs). L_OR = log P(MAIN) − log P(PREP); L_TC = log P(END) − log P(PREP).

## Object relatives ("The house that John destroyed")

Natural gate: good − bad L = +2.09 [+1.79, +2.41] → **passes**; numerator +1.54 [+1.27, +1.84], PREP -0.55 [-0.66, -0.44], O +1.15 [+0.86, +1.45].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 5 | 0.57 / 0.42 | +0.69 [+0.36, +1.02] RISE | +1.02 [+0.62, +1.42] RISE | +0.77 [+0.46, +1.10] | -0.25 [-0.34, -0.16] | +0.41 [+0.24, +0.60] | +0.72 [+0.49, +0.95] | 0.48 / 0.75 | **mixed** |
| 8 | 0.55 / 0.42 | +1.13 [+0.92, +1.37] RISE | +1.46 [+1.24, +1.69] RISE | +1.11 [+0.93, +1.30] | -0.35 [-0.42, -0.28] | +0.54 [+0.37, +0.71] | +1.47 [+1.30, +1.65] | 0.74 / 0.76 | **mixed** |

Tokens driving the effects (probability change):

- natural good - bad: ' was' +0.0635, ' to' -0.0554, ' over' -0.0392, ' into' -0.0345, ' is' +0.0336, ' with' -0.0290

## Tough constructions ("The house is easy to destroy")

Natural gate: good − bad L = +0.86 [+0.65, +1.08] → **passes**; numerator +0.31 [+0.15, +0.47], PREP -0.55 [-0.72, -0.39], O +0.45 [+0.25, +0.66].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 5 | 0.57 / 0.17 | +0.63 [+0.40, +0.87] RISE | +0.45 [+0.27, +0.64] RISE | +0.17 [+0.09, +0.25] | -0.29 [-0.39, -0.18] | +0.19 [+0.10, +0.28] | +0.32 [+0.19, +0.46] | 0.38 / 0.75 | **unresolved (gate)** |
| 8 | 0.55 / 0.17 | +1.00 [+0.85, +1.14] RISE | +0.72 [+0.60, +0.85] RISE | +0.24 [+0.17, +0.32] | -0.48 [-0.56, -0.41] | +0.18 [+0.09, +0.27] | +0.64 [+0.55, +0.74] | 0.76 / 0.76 | **mixed** |

TC base-form gate ("John can read" vs "John can sleep", AUC over verb means along d_s): site 5 0.71 (fails), site 8 0.98

Tokens driving the effects (probability change):

- natural good - bad: '.' +0.0522, ' in' -0.0427, ',' +0.0335, ' around' -0.0304, ' through' -0.0144, ' because' +0.0141

