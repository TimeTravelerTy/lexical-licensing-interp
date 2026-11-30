# Graded check, readers per construction, and the scale check: readings (Nov 30)

Rules: `reports/graded_gating_scale_rules.md` (declared Nov 30; FG and SC revised and amended before any full run;
three check fixes after the full runs, each before any affected number, listed there). Reports:
`reports/graded_check.md`, `reports/pythia/v2_mech/frame_gating.md`, `reports/scale/scale_umd.md`. Jobs 9625303–09 at
7916a9f (analyses at b4f5439 and later).

## GC. Within-class position tracks passive share in all three models and object bias in two

Partial Spearman of the verb's position along v2 with each corpus proxy, the other proxy and frequency partialled out
(425 held-out verbs; 206 T and 202 I with counts):

| model | T: object bias | T: passive share | I: object bias | I: passive share |
|---|---|---|---|---|
| Pythia 8 | **+0.20** [0.06, 0.34] | **+0.40** [0.27, 0.53] | **+0.26** [0.14, 0.39] | **+0.30** [0.16, 0.42] |
| Gemma 5 | +0.07 [−0.07, 0.21] | **+0.24** [0.10, 0.38] | +0.10 [−0.04, 0.24] | **+0.27** [0.14, 0.39] |
| OLMo 9 | **+0.19** [0.05, 0.33] | **+0.40** [0.26, 0.51] | **+0.24** [0.09, 0.39] | **+0.33** [0.20, 0.46] |

- **Declared:**
  - Pythia and OLMo "both";
  - Gemma "tracks passivizability";
  - paper: PS stated (3 of 3 models), OB stated (2 of 3).
- **Reading:** the coordinate is graded within each class, not a binary label. A verb sits further toward the
  transitive side the more often its participle occurs after *was / were / been* and, in Pythia and OLMo, the more
  often it takes a direct object in the corpus. Passive share is the more consistent of the two.
  - Wording: associations with corpus proxies. OB compares "he V-ed the" with "he V-ed." PS includes adjectival uses.
  - This is the "what information" answer: an axis closer to "how transitive and passivizable this verb is" than to a
    class bit.
- **Sensitivities (descriptive):**
  - Both associations hold in I-plain alone in every model (OB +0.25 to +0.36; PS +0.31 to +0.44).
  - In I-prep, PS holds in all three models and OB only in OLMo.
- **u_md (descriptive):** it tracks PS like v2, but not OB within T (Pythia −0.01, Gemma 0.00, OLMo +0.05). The DAS
  direction carries object-taking information within the transitives that the class-mean direction does not.
- **The model's own object expectation** correlates with position (raw ρ up to 0.63). It is circular (the coordinate
  drives it), so it is not used as evidence.

## FG. The same MLP layers read the coordinate in every construction

Pythia, v2, site 8. Each construction is read on its own continuation: passive *by*; active O; OR L_OR (main-clause
verb vs preposition); TC L_TC (end of sentence vs preposition). Half A selects, half B evaluates.

| frame (readout) | edit D | direct part | σ, own S_4 | σ, random 4-sets | σ, shared S_4 | natural gap g | natural share, own S_4 | restoring | mean ablation S (v2) |
|---|---|---|---|---|---|---|---|---|---|
| passive (*by*) | +0.77 | +0.45 (0.58 of D) | **0.49** [0.45, 0.53] | −0.03 | **0.42** | +0.83 | 0.05 [−0.28, 0.19] | 1.00 | **0.38** [0.27, 0.64] |
| active (O) | +2.20 | +0.74 (0.34) | **0.29** [0.27, 0.32] | 0.06 | **0.21** | +2.23 | **0.12** [0.10, 0.15] | 0.66 | **0.65** [0.60, 0.70] |
| OR (L_OR) | +2.15 | +0.61 (0.28) | **0.64** [0.61, 0.66] | 0.07 | **0.62** | +2.32 | **0.30** [0.23, 0.38] | 0.77 | **0.62** [0.55, 0.70] |
| TC (L_TC) | +1.69 | +0.30 (0.18) | **0.67** [0.65, 0.69] | 0.10 | **0.56** | +1.51 | **0.48** [0.37, 0.60] | 0.71 | **0.59** [0.51, 0.69] |

S_4 sets, selected on half A:
- passive: MLP14, attention 23, MLP15, MLP11;
- active: MLP11, MLP14, MLP18, MLP13;
- OR: MLP14, MLP11, MLP8, MLP19;
- TC: MLP11, MLP14, MLP13, MLP8;
- shared: MLP14, MLP11, MLP8, attention 23.

- **FG1 holds in every frame.** Four components carry 0.29–0.67 of the edit's effect on each construction's own
  readout, more than random sets of four (≈ 0). "Most" holds in OR and TC.
- **FG-shared holds: a shared set of readers.** MLP14 and MLP11 are in every frame's S_4. The shared set carries 0.21–0.62
  in every frame. The same two layers hold phase 1's conjunction neurons.
- **The direct part is large only for passive *by*.** On the other constructions' own readouts, most of the edit's
  effect goes through the components (direct share 0.18–0.34). The 0.58 residual-only share of B1 is specific to the
  *by* readout.
- **FG2: the components carry part of the model's own contrast in actives, OR and TC, not in passives.**
  - Swapping the S_4 outputs between the natural T and I sentences removes 0.12 / 0.30 / 0.48 of the model's own
    T − I contrast, beyond random sets. Since FG1 holds there too, these are edit readers that also carry natural
    behaviour.
  - In passives the swap removes 0.05 (ns), matching NM1. But the restoring direction is 1.00: giving the I sentence
    the T sentence's S_4 outputs restores the whole passive gap. This is the same asymmetry as the coordinate swap
    (0.46 vs 0.14) and the bad-side share of the mean ablation. Report it as an asymmetry, without a mechanism claim.
  - No class-specific claim: the swap also moves lexical and positional information.
- **FG-MA holds in every frame.** Mean-ablating the v2 coordinate removes 0.38 of the passive *by* gap (MA's 0.38
  again, on different contexts), 0.65 of the active object contrast, 0.62 of the OR contrast and 0.59 of the TC
  contrast. Random directions remove 0. The model's own behaviour depends on the coordinate more outside passives than
  in them.
- **Heads (descriptive).** Within attention 23, one head (h0) carries the layer's effect: passive +0.13, TC +0.09,
  active ≈ 0. It attends almost entirely to the participle itself (0.99). Heads that attend to the auxiliary (h5: 0.70
  in passives) carry nothing. So the context does not enter through attention 23 reading *was*; the frame-specific
  reading sits in the MLPs.

## What this does to the paper

1. **§3 gets its "what information" answer.** Within class, position tracks passive share (3 of 3 models) and object
   bias (2 of 3).
2. **§4 should report dependence per construction, not only passive *by*.** In Pythia, mean ablation removes 0.38 /
   0.65 / 0.62 / 0.59 of the natural contrast in passive, active, OR and TC. The three-model MA (0.38 / 0.80 / 0.21)
   is passive-only, so either extend it to the other constructions for Gemma and OLMo (cheap, the same code) or label
   it.
3. **§5 becomes a shared-reader story:**
   - the coordinate's effect on each construction's continuation is read by the same MLP layers (11, 14, plus 8);
   - those components carry part of the model's own contrast in three of the four constructions;
   - passives are the exception in one direction only;
   - attention 23's contribution is one head reading the participle's own position.
   This answers review objection 3 better than the neuron story did.

## SC. The transfer and the dependence replicate at 6.9B and 12B

The site is Pythia-1.4B's site 8 at the same relative depth. The v2 recipe and 1.4B site 8's settings are used. Eval
plain (89), passive *by*, the C1 / MA joint draws.

| model, site | DAS D / G | shuffled D / G | DAS − shuffled (nats) | u_md D / G | random D / G | mean ablation S: DAS / shuffled / u_md / random | held-out IIA: DAS / shuffled / u_md |
|---|---|---|---|---|---|---|---|
| 1.4B, 8 (C1, MA) | 1.05 | 0.71 | +0.26 [0.21, 0.31] | 0.86 | 0.00 | 0.38 / 0.25 / 0.25 / 0.00 | (0.80 pc_frac) |
| 6.9B, 11 | **0.85** [0.59, 1.54] | 0.57 | **+0.16** [0.13, 0.19] | 0.73 | 0.00 | **0.24** [0.16, 0.44] / 0.15 / 0.20 / 0.00 | 0.61 / 0.19 / 0.15 |
| 12B, 12 | **0.96** [0.65, 1.77] | 0.69 | **+0.14** [0.11, 0.18] | 0.79 | 0.00 | **0.34** [0.23, 0.63] / 0.21 / 0.26 / 0.00 | 0.51 / 0.18 / 0.09 |

- **Every declared check holds in both models:** SC0, SC1 and SC2 for DAS and u_md, and SC-A1 (DAS above its
  shuffled comparator).
  - Natural gaps: 0.58 (6.9B) and 0.53 (12B).
  - 71 of 73 training pairs pass the behaviour filter (28 of the 29 stored pairs).
- **The same pattern as 1.4B.**
  - Transfer: DAS about the size of the natural gap, the comparator below it (and the gap between them narrows a
    little with scale: +0.26 → +0.16 → +0.14 nats), u_md close to DAS, random 0.
  - Mean ablation: removes 0.24–0.34 of the natural gap against 0 for random directions.
  - |cos| of DAS with the comparator: 0.79 / 0.80; with u_md: 0.83 / 0.82.
- **Descriptive:** the 1.4B u_md D / G on the same population is 0.86 [0.63, 1.31]. Scale and fit inventory both
  differ, so nothing is read from the trend.
- **Not run at scale:** the other constructions, LEACE and the mechanism. Wording: "the passive transfer and its
  dependence replicate in Pythia-6.9B and 12B at the same relative depth".

## FG-MA in three models: the model's own behaviour depends on the coordinate in every construction

Share of each construction's natural T − I contrast removed by mean-ablating the v2 coordinate at the first rule site
(eval plain, 8 contexts per pair; `reports/construction_ablation.md`; random directions 0.00 ± 0.01 everywhere):

| model | passive (*by*) | active (O) | OR (L_OR) | TC (L_TC) |
|---|---|---|---|---|
| Pythia 8 | 0.38 [0.27, 0.64] | 0.65 [0.60, 0.70] | 0.62 [0.56, 0.70] | 0.59 [0.51, 0.68] |
| Gemma 5 | 0.80 [0.49, 1.72] | 0.66 [0.58, 0.75] | 0.35 [0.27, 0.44] | 0.23 [0.06, 0.40] |
| OLMo 9 | 0.20 [0.14, 0.39] | 0.66 [0.61, 0.71] | 0.38 [0.34, 0.42] | 0.33 [0.28, 0.41] |

- **Every declared cell holds (12 of 12).** Pythia's rerun reproduces FG's readouts exactly (max |Δ| 0).
- **The active object contrast is the most stable:** 0.65–0.66 in all three models. Passive *by* varies most (0.20–0.80;
  Gemma's natural gap is small).
- **For §4:** "Setting one coordinate at the verb to its mean removes 0.2–0.8 of the model's own T − I contrast in every
  construction tested, in all three models (random directions 0)." This replaces the passive-only headline. Passive
  *by* becomes one row.
