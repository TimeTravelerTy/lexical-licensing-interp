# C9. Object relatives and tough constructions

Spec: `round3_plan.md`, C9. Run: `run_construction_test.py`; analysis: `analyze_constructions.py`. 64 primary pairs × 24 contexts per construction. D = change after a transitive minus an intransitive active donor on the bad item, nats; 95% CIs: three-way bootstrap (pairs within band, contexts, donor pairs). L_OR = log P(MAIN) − log P(PREP); L_TC = log P(END) − log P(PREP).

## Object relatives ("The house that John destroyed")

Natural gate: good − bad L = +3.16 [+2.68, +3.68] → **passes**; numerator +2.13 [+1.78, +2.49], PREP -1.03 [-1.26, -0.82], O +1.12 [+0.75, +1.50].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 8 | 0.50 / 0.63 | +0.99 [+0.80, +1.20] RISE | +1.91 [+1.70, +2.14] RISE | +1.50 [+1.31, +1.70] | -0.41 [-0.50, -0.33] | +0.36 [+0.15, +0.57] | +1.45 [+1.25, +1.65] | 0.70 / 0.84 | **mixed** |
| 12 | 0.54 / 0.63 | +1.34 [+1.15, +1.55] RISE | +1.28 [+1.09, +1.47] RISE | +0.98 [+0.82, +1.15] | -0.30 [-0.39, -0.22] | +0.45 [+0.28, +0.63] | +0.84 [+0.70, +0.98] | 0.66 / 0.88 | **mixed** |

Tokens driving the effects (probability change):

- natural good - bad: ' was' +0.0902, ' in' -0.0804, ' with' -0.0673, ' into' -0.0570, ',' +0.0444, ' over' -0.0413

## Tough constructions ("The house is easy to destroy")

Natural gate: good − bad L = +2.30 [+1.86, +2.77] → **passes**; numerator +1.06 [+0.78, +1.35], PREP -1.24 [-1.46, -1.03], O +0.14 [-0.22, +0.52].

| Site | δ / δ_L | D(O) | D(L) | D(numerator) | D(PREP) | D(" by") | swap good→bad: L | z gap / active | Reading |
|---:|---|---|---|---|---|---|---|---|---|
| 8 | 0.50 / 0.46 | +0.64 [+0.48, +0.81] RISE | +1.46 [+1.26, +1.68] RISE | +0.79 [+0.64, +0.95] | -0.67 [-0.80, -0.55] | +0.19 [+0.00, +0.38] | +0.81 [+0.68, +0.94] | 0.52 / 0.84 | **mixed** |
| 12 | 0.54 / 0.46 | +0.95 [+0.77, +1.14] RISE | +1.17 [+1.01, +1.34] RISE | +0.64 [+0.51, +0.77] | -0.53 [-0.64, -0.43] | +0.38 [+0.22, +0.53] | +0.58 [+0.49, +0.68] | 0.49 / 0.88 | **mixed** |

TC base-form gate ("John can read" vs "John can sleep", AUC over verb means along d_s): site 8 1.00, site 12 1.00

Tokens driving the effects (probability change):

- natural good - bad: ',' +0.1134, '.' +0.0961, ' around' -0.0637, ' with' -0.0471, ' in' -0.0458, ' on' -0.0408

