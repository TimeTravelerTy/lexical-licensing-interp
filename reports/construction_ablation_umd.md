# Per-construction mean ablation with u_md, and object push per unit closure push (Dec 1)

Rules: `reports/construction_ablation_umd_rules.md` (declared Dec 1, commit 58be6f2, before any run). Runs at commit
67788dd. Full tables: `results/construction_ablation_umd/ca_tables.md` (CA1–CA4, shuffled) and `ca5_tables.md`;
CSVs and decisions beside them.

**Checks: all pass.**
- Every run: keys equal DP's; finite; unit norms; u_md's and shuffled's fold files equal v2's; u_md's sha256 equals
  `fit_meta.json`'s.
- First site: 2,759 of 2,759 rows match the stored FG-MA run. The natural readouts and the v2 and random ablations
  are identical (max |Δ| 0.0). The v2 column re-derives FG-MA's 12 of 12.
- CA5: each `analyze_constructions.py` rerun reproduces its stored summary at the rule sites exactly (0.0). The
  natural-gap draws are identical across v2 and u_md, so the draws are shared.

## Results in brief

- **CA1: u_md holds in 11 of 12 cells.** The exception is Gemma passive *by* (S 0.23 [−0.07, 0.79]). Gemma's *by*
  gap is small (0.43 nats), and the passive-only MA gave the same interval.
- **CA2, first rule site: v2 removes more in 9 of 12 cells.**
  - These are all of Pythia and OLMo, plus Gemma passive and active.
  - Gemma OR (+0.03 [−0.08, 0.15]) and TC (−0.13 [−0.33, 0.05]) are not resolved.
  - On the construction readouts (*by*, closure), u_md removes 0.70–0.90 of what v2 removes. Gemma passive is the
    exception at 0.29.
  - The active object contrast shows the largest difference: 0.37 / 0.47 / 0.38 against 0.65 / 0.66 / 0.66.
- **CA4, second rule site (descriptive): u_md matches or exceeds v2 on every construction readout.**
  - "u_md removes more" holds for Pythia passive, OR and TC and for OLMo passive and OR.
  - "Comparable" holds for Gemma OR and OLMo TC. Gemma passive and TC are not resolved, with point estimates above
    v2's.
  - v2 still removes far more of the active object contrast: +0.30 to +0.39.
- **So the fit's extra is the object.** At both sites, the one readout where v2's coordinate clearly carries more
  than u_md's is the active object contrast. On the licensing readouts the two directions are close: v2 is a little
  ahead at the first site, and u_md is level or ahead at the second.

## The object in OR and TC (CA3, descriptive)

**OR, where the natural object gap is clear (1.1–1.5 nats):**
- Mean-ablating v2 removes much more of the model's own object contrast than ablating u_md does:

  | model | site | S_O v2 | S_O u_md |
  |---|---|---|---|
  | Pythia | 8 | 0.66 | 0.30 |
  | Pythia | 12 | 1.29 | 0.53 |
  | Gemma | 5 | 1.08 | 0.48 |
  | Gemma | 8 | 1.21 | 0.74 |
  | OLMo | 9 | 0.61 | 0.34 |
  | OLMo | 11 | 0.91 | 0.50 |

  The paired v2 − u_md CI is above 0 in every cell.
- Within OR, v2's coordinate carries more of the object contrast than of the closure contrast:
  - S_O − S_L for v2 is +0.73 at Gemma 5, +0.24 at OLMo 9, and +0.71 to +1.01 at the second sites;
  - it is +0.04 (ns) at Pythia 8.
- For u_md the balance is closer: −0.17 at Pythia 8, +0.16 at Gemma 5, +0.08 at OLMo 9, and +0.20 to +0.35 at the
  second sites.

**TC:**
- The natural object gap is small in Pythia and Gemma (0.44 nats).
- v2's ablation removes more than all of it: S_O 1.27–2.66, so the object contrast reverses. u_md's removes 0.55 / 0.49
  of it at the first sites (0.95 / 1.83 at the second).
- OLMo's TC object gap fails the gate (0.06 [−0.21, 0.29]). In nats, v2 removes 0.83 / 1.06 and u_md 0.51 / 0.62.

## Object push per unit closure push (CA5; a check of a pattern seen in the point estimates)

- **Definition.** ρ = (D_O / G_O) / (D_L / G_L) from the interchange runs (R1b). ρ = 1 is the construction's own
  object / closure balance.
- **ρ_v2 > ρ_u_md in all 16 readable cells:** all 12 OR cells (both views, both rule sites) and TC at Pythia 8 / 12
  (eval) and Gemma 8 (both views). ρ_v2 / ρ_u_md is 1.15–3.28 in OR and 1.14–2.71 in TC.
- **First rule sites, OR, eval:**

  | model | ρ v2 | ρ u_md |
  |---|---|---|
  | Pythia | 1.10 [0.93, 1.31] | 0.78 [0.65, 0.93] |
  | Gemma | 4.05 [3.03, 5.56] | 1.23 [0.94, 1.60] |
  | OLMo | 1.48 [1.26, 1.75] | 1.28 [1.09, 1.53] |

- **Not readable (8 TC cells):**
  - Pythia eval new and all of OLMo: the natural object gap's lo95 ≤ 0;
  - Gemma 5: the base-form gate fails along u_md.
- **Qualification.** u_md is closer to the construction's balance, but not at it. ρ_u_md is above 1 in most cells,
  and at the second sites it reaches 1.42–2.96. So the R1b sentence "u_md reproduces OR's natural profile" means
  "O does not exceed the natural gap", not "object and closure in the natural ratio".

## Expectations (written before the run)

All three held:
- u_md's S fell below v2's at the first site;
- the gap closed, and on construction readouts reversed, at the second site;
- ρ_v2 > ρ_u_md held in OR.

## Shuffled comparator (descriptive)

- **v2 beats the shuffled-label direction** everywhere except Gemma 5 OR / TC, where the CIs include 0.
- **u_md does not beat the shuffled direction on the active object contrast** at any site (−0.02 to +0.11).
- **On OR / TC, u_md's margin over shuffled is small at the first sites** (OR / TC: Pythia +0.10 / +0.08, OLMo +0.05 /
  +0.03, Gemma +0.04 / +0.18) and larger at the second (+0.06 to +0.32).
- The shuffled direction is DAS-trained, at |cos| 0.70–0.76 to v2, so it is not a null. Do not cite it as a floor for
  u_md.

## What changes in the paper

- **§4, per construction.** The sentence can cover both instruments, with the one failing cell named: "mean-ablating
  one coordinate at the verb, fit by DAS or taken as the class mean, removes part of the model's own T − I contrast in
  every construction (u_md: 11 of 12 cells; the exception is Gemma's small passive gap)". Give u_md's S beside v2's
  in the appendix table.
- **The v2 / u_md paragraph** gets its dependence half. On the licensing readouts the two coordinates carry
  comparable shares: v2 somewhat more at the first rule site, u_md as much or more at the second. The DAS coordinate's
  extra is the object contrast: actives 0.65 against 0.37 (Pythia), and the object in OR. In interchange, the DAS edit
  pushes the object 1.15–3.3 times harder per unit of closure than the class-mean edit does (all 16 readable cells).
- **R1b wording, tightened:** "under u_md the object stays within the construction's natural gap". Not "u_md
  reproduces the natural balance".
