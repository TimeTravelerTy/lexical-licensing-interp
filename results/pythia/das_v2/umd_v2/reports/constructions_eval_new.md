# C9. Object relatives and tough constructions

Spec: `round3_plan.md`, C9. Run: `run_construction_test.py`; analysis: `analyze_constructions.py`. 64 primary pairs × 24 contexts per construction. D = change after a transitive minus an intransitive active donor on the bad item, nats; 95% CIs: three-way bootstrap (pairs within band, contexts, donor pairs). L_OR = log P(MAIN) − log P(PREP); L_TC = log P(END) − log P(PREP).

## Object relatives ("The house that John destroyed")

Natural gate: good − bad L = +3.16 [+2.68, +3.68] → **passes**; numerator +2.13 [+1.78, +2.49], PREP -1.03 [-1.26, -0.82], O +1.12 [+0.75, +1.50].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 8 | 0.50 / 0.63 | +1.00 [+0.77, +1.23] RISE | +2.23 [+1.96, +2.51] RISE | +1.67 [+1.45, +1.91] | -0.55 [-0.66, -0.45] | +0.36 [+0.09, +0.62] | +2.02 [+1.74, +2.29] | 0.84 / 1.01 | **mixed** |
| 12 | 0.54 / 0.63 | +1.55 [+1.32, +1.80] RISE | +1.68 [+1.45, +1.94] RISE | +1.25 [+1.05, +1.46] | -0.44 [-0.54, -0.34] | +0.54 [+0.33, +0.75] | +1.34 [+1.12, +1.56] | 0.79 / 1.01 | **mixed** |

Tokens driving the effects (probability change):

- natural good - bad: ' was' +0.0902, ' in' -0.0804, ' with' -0.0673, ' into' -0.0570, ',' +0.0444, ' over' -0.0413

## Tough constructions ("The house is easy to destroy")

Natural gate: good − bad L = +2.30 [+1.86, +2.77] → **passes**; numerator +1.06 [+0.78, +1.35], PREP -1.24 [-1.46, -1.03], O +0.14 [-0.22, +0.52].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 8 | 0.50 / 0.46 | +0.63 [+0.45, +0.82] RISE | +1.69 [+1.45, +1.96] RISE | +0.88 [+0.70, +1.07] | -0.82 [-0.96, -0.68] | +0.23 [+0.02, +0.44] | +1.25 [+1.03, +1.45] | 0.64 / 1.01 | **mixed** |
| 12 | 0.54 / 0.46 | +1.05 [+0.85, +1.27] RISE | +1.48 [+1.27, +1.69] RISE | +0.77 [+0.62, +0.93] | -0.71 [-0.83, -0.59] | +0.41 [+0.24, +0.58] | +0.93 [+0.78, +1.08] | 0.60 / 1.01 | **mixed** |

TC base-form gate ("John can read" vs "John can sleep", AUC over verb means along d_s): site 8 1.00, site 12 1.00

Tokens driving the effects (probability change):

- natural good - bad: ',' +0.1134, '.' +0.0961, ' around' -0.0637, ' with' -0.0471, ' in' -0.0458, ' on' -0.0408

