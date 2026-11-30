# u_md refit on v2's training pool: results (Nov 30)

Rules: `reports/umd_v2pool_rules.md` (declared Nov 30, before any fit). Every cell is read under the rule already
declared for u_md in its source file; no threshold changed. "u_md" below is **u_md^v2** (class means over v2's training
pool). **u_md^29** is the stored direction (29 pairs), analysed on the same items and draws. Placement of u_md^29 in
the paper is open: the rules file says appendix, and the user's current view is that it may not appear at all.

## Fit and checks

All five hard checks hold in all three models:
- reproduction of the stored u_md: |cos| ≥ 0.9999999;
- pool equals v2's (stored-fold pairs plus `new_pairs_trained_*.csv`; 66–67 / 62–63 / 65–66 training pairs per basis);
- disjointness, layout;
- every downstream rerun's natural readouts equal the stored run's: max |Δ| 0.0 in passive, OR / TC, filler-gap, MA,
  GC and alternators. Filler-gap gates are unchanged. MA's v2 / shuffled / random rows, GC's z_v2 and M are identical
  to the stored runs.

Analysis-side checks:
- `analyze_umd_v2pool.py` reproduces v2's stored `transfer.csv` D (max |Δ| 6e-17).
- u_md bases sha256 match `fit_meta.json`.
- MA's u_md hash is now checked against the new passive run (`--umd-meta`).

| model, site | \|cos\| u_md vs v2 | \|cos\| u_md^29 vs v2 | \|cos\| u_md vs u_md^29 | δ_u (hi95) | v2's δ_O | held-out IIA, u_md |
|---|---|---|---|---|---|---|
| Pythia 8 | 0.84 | 0.73 | 0.86 | 0.37 (0.43) | 0.50 | 0.38 |
| Pythia 12 | 0.82 | 0.74 | 0.89 | 0.40 (0.46) | 0.54 | 0.46 |
| Gemma 5 | 0.58 | 0.48 | 0.92 | 0.34 (0.41) | 0.57 | 0.50 |
| Gemma 8 | 0.80 | 0.65 | 0.88 | 0.43 (0.48) | 0.55 | 0.62 |
| OLMo 9 | 0.86 | 0.75 | 0.87 | 0.41 (0.47) | 0.54 | 0.44 |
| OLMo 11 | 0.83 | 0.75 | 0.90 | 0.46 (0.53) | 0.59 | 0.60 |

Medians over the 15 bases (`results/{m}/das_v2/umd_v2/fit_meta.json`, `geometry.csv`).

**Expectation (declared, not a gate).** u_md lies closer to v2 than u_md^29 does at every site: it holds. Whether its
effects move toward v2's is mixed, as follows:
- passive *by*: toward v2;
- O: no (u_md pushes O less than v2 everywhere, about as little as u_md^29);
- mediated and restored shares on the frozen set: away from v2.

## R1a. Passive *by* transfer (claim 1; eval plain, 89 pairs)

Rule site, *by*: D / G with its joint-draw CI, the audited class (0.2 G margin), and the T arm / G. Paired ratios use
the same draws (`results/{m}/das_v2/umd_v2/passive_analysis/`, `reports/passive.md`).

| model, site | v2 D / G | u_md D / G | u_md / v2 | u_md T arm / G | u_md^29 D / G | u_md − u_md^29 (nats) |
|---|---|---|---|---|---|---|
| Pythia 8 | 1.05 [0.77, 1.65] | **0.94** [0.69, 1.46] RISE | 0.89 [0.83, 0.95] | 0.87 | 0.86 | +0.06 [+0.01, +0.12] |
| Pythia 12 | 1.11 | **1.26** [0.93, 1.96] RISE | 1.13 [1.07, 1.20] | 0.95 | 1.21 | +0.03 [−0.02, +0.09] |
| Gemma 5 | 1.27 [0.77, 3.08] | **1.38** [0.75, 3.60] RISE | 1.09 [0.70, 1.56] | 1.33 | 1.25 | +0.05 [+0.02, +0.09] |
| Gemma 8 | 1.77 | **1.39** [0.88, 3.33] RISE | 0.79 [0.70, 0.88] | 1.80 | 1.10 | +0.11 [+0.03, +0.20] |
| OLMo 9 | 0.89 [0.61, 1.70] | **0.82** [0.56, 1.53] RISE | 0.93 [0.87, 0.98] | 0.77 | 0.76 | +0.03 [+0.01, +0.06] |
| OLMo 11 | 0.46 | **0.95** [0.66, 1.81] RISE | 2.06 [1.78, 2.48] | 0.82 | 0.80 | +0.08 [+0.05, +0.11] |

- **u_md transfers to passive *by* at every rule site in all three models.** At the first rule site it is 0.89–1.09
  of v2's D. The refit raises D at 5 of 6 sites (Pythia 12's CI touches 0).
- **SC's 1.4B comparison:** Pythia 8 u_md^29 0.86 [0.63, 1.32] reproduces SC's stored number exactly. With the refit it is **0.94
  [0.69, 1.46]**, now the same instrument as the 6.9B / 12B u_md rows (0.73 / 0.79). Scale and fit inventory still
  differ, so nothing is read from the trend.
- **O in passives:** u_md moves the active-object readout far less than v2. D_O / D_O(v2) is 0.29, 0.47 and 0.64 at
  the first rule sites. Against v2's δ_O, D(O) is NO RISE in Pythia 8 / 12 and Gemma 5, and RISE in Gemma 8 and OLMo
  9 / 11. The own-effect class (δ_u at hi95) matches it, except Gemma 5 (positive, magnitude unresolved).

## R1b. OR / TC (claim 2; expanded eval items, v2's views)

Four-way reading at the rule sites, eval view. Readings and gates come from each run's `constructions_summary.csv`
(`scripts/umd_v2pool_constructions.py`, `results/umd_v2pool/constructions_readings.csv`). D_L / G_L and D_O / G_O are
point shares; the interval is D_O − G_O.

| model | cons, site | v2 | u_md | u_md^29 |
|---|---|---|---|---|
| Pythia | OR 8 | **licensing-like** (L 0.89, O 0.98; [−0.27, +0.21]) | **licensing-like** (L 0.81, O 0.63; [−0.75, −0.29]) | licensing-like |
| Pythia | OR 12 | plus overshoot (O 1.95) | **licensing-like** (L 0.63, O 1.02; [−0.23, +0.30]) | licensing-like |
| Pythia | TC 8 | plus overshoot (O 2.07) | **licensing-like** (L 0.88, O 1.17; [−0.15, +0.31]) | licensing-like |
| Pythia | TC 12 | plus overshoot (O 4.94) | plus overshoot (O 2.07) | plus overshoot |
| Gemma | OR 5 | plus overshoot (O 2.13) | **licensing-like** (L 0.49, O 0.60; [−0.89, −0.05]) | licensing-like |
| Gemma | OR 8 | plus overshoot (O 1.67) | **licensing-like** (L 0.70, O 0.99; [−0.27, +0.23]) | licensing-like |
| Gemma | TC 5 | plus overshoot (O 2.46) | unresolved: base-form gate fails along u_md (AUC 0.71) | same (AUC 0.70) |
| Gemma | TC 8 | plus overshoot (O 3.00) | plus overshoot (O 2.19) | licensing-like (O 1.50; [−0.02, +0.48]) |
| OLMo | OR 9 | **licensing-like** (L 0.78, O 1.15; [−0.02, +0.50]) | **licensing-like** (L 0.66, O 0.85; [−0.49, +0.01]) | licensing-like |
| OLMo | OR 11 | plus overshoot (O 1.78) | **licensing-like** (L 0.56, O 1.15; [−0.00, +0.49]) | licensing-like |
| OLMo | TC 9 / 11 | plus overshoot | plus overshoot | plus overshoot |

- **L rises under u_md in every cell where the gates pass:** D_L / G_L 0.49–0.88, a little below v2's at the first sites.
- **OR: u_md reads licensing-like at all six rule-site cells; v2 does at two** (Pythia 8, OLMo 9). Where v2 overshoots
  the construction's natural object gap (Gemma OR at both sites, Pythia 12, OLMo 11), the class-mean direction raises
  closure without exceeding it. So in OR, the object overshoot is a property of the DAS fit, not of the class contrast
  in the states. This is not equivalence: several upper bounds reach +0.2 to +0.5 nats.
- **TC:** only Pythia 8 is licensing-like under u_md. Elsewhere u_md overshoots too, by less than v2. OLMo's TC has no
  natural O gap, so any O rise there is beyond natural.
- **D(O) against v2's δ_O:** RISE in every u_md cell except Pythia TC 8 (unresolved). Against u_md's own δ_u
  (hi95), it is RISE except Pythia TC 8, Gemma OR 5 and Gemma TC 5 (positive, magnitude unresolved).
- **New verbs only (eval_new):** u_md is licensing-like at the first OR site in all three models (Pythia 8, Gemma 5,
  OLMo 9) and at Gemma OR 8. v2 reads "plus overshoot" in all four. Every other cell is plus overshoot, except Gemma TC
  5, where the gate fails.
- **Pool effect:** u_md^29 reads licensing-like at Gemma TC 8, where u_md overshoots. That is the one reading the refit
  changes on the eval view, and it moves toward v2.

## R1c. Filler-gap (claim 3; own frame items)

J_O = D_nofill(O) − D_fill(O). The joint reading also requires lo95(fill L) > 0, declared for u_md in the rules and
applied to v2 in the same table. D_in (in-range) is primary and D (donor swap) is given beside it. Rule sites only:
the table covers u_md's two sites, while v2's deeper sites are in the outline.
Source: `results/v2_summary/t3_interaction_umd_v2.csv` (`t3_interaction.py --umd-v2`).

| model, exp, site | v2: J_O (D_in) | v2 joint | u_md: J_O (D_in) | u_md fill L | u_md joint | under D: v2 / u_md |
|---|---|---|---|---|---|---|
| Pythia emb 8 | −0.35 [−0.61, −0.11] opposite | no | −0.35 [−0.59, −0.12] opposite | +1.18 | no | opposite / opposite |
| Pythia emb 12 | −0.48 opposite | no | −0.06 [−0.27, +0.15] | +1.00 | no | opposite / opposite |
| Pythia mat 8 | +0.19 [−0.02, +0.40] | no | +0.14 [−0.05, +0.32] | +1.36 | no | — / — |
| Pythia mat 12 | −0.15 [−0.34, +0.04] | no | **+0.29 [+0.12, +0.46]** | +1.13 [1.00, 1.25] | **yes** | opposite / — |
| Gemma emb 5 | −0.52 opposite | no | **+0.21 [+0.02, +0.40]** | +0.60 [0.39, 0.81] | **yes** | opposite / — |
| Gemma emb 8 | −0.17 | no | −0.23 | +1.42 | no | — / — |
| Gemma mat 5 | +0.03 [−0.22, +0.28] | no | **+0.58 [+0.36, +0.78]** | +1.04 [0.80, 1.30] | **yes** | — / — |
| Gemma mat 8 | **+0.61 [+0.37, +0.85]** | **yes** | **+0.40 [+0.19, +0.61]** | +1.62 | **yes** | yes / yes |
| OLMo emb 9 | +0.01 | no | +0.05 | +1.11 | no | opposite / opposite |
| OLMo emb 11 | **+0.37 [+0.06, +0.69]** | **yes** (fill L lo95 +0.02) | **+0.69 [+0.37, +1.04]** | +0.31 [0.01, 0.58] | **yes** (marginal) | opposite / — |
| OLMo mat 9 | **+0.50 [+0.24, +0.77]** | **yes** | **+0.42 [+0.17, +0.67]** | +1.16 | **yes** | — / — |
| OLMo mat 11 | **+0.77 [+0.50, +1.05]** | **yes** | **+1.06 [+0.79, +1.37]** | +0.46 [0.23, 0.68] | **yes** | opposite / — |

("—" = unresolved, "yes" = joint holds.)
- **u_md is joint licensing-like in 7 of 12 rule-site cells under D_in; v2 in 4.** u_md's cells:
  - Gemma matrix 5 / 8 and embedded 5;
  - OLMo matrix 9 / 11 and embedded 11 (marginal, fill L lo95 +0.01);
  - Pythia matrix 12.

  Every v2 cell is also a u_md cell.
- **Opposite under both instruments:** Pythia embedded 8. Under the donor swap D, both instruments are licensing-like only
  at Gemma matrix 8, and u_md has fewer opposite cells than v2 (3 vs 7).
- **u_md raises the filled-frame object far less.** Its filled O level sits at or below T's natural level (D_in −0.81
  to +0.68 nats vs T), where v2 sits above it (+0.10 to +1.70). Fill PREP is −0.19 to −0.56 (v2 −0.32 to −1.08).
  This is the same pattern as OR: the class-mean direction pushes the object less and leaves room for the frame to
  cancel it.
- **Wording consequence:** v2's sentence stands for v2. For u_md, "in Pythia too (matrix 12), and in Gemma embedded 5".
  u_md was refit and these sites are its declared ones, so this is not a site search. Still, it is one more cell per
  model, so say "u_md gives the same cells and a few more".

## R2. Mean ablation (MA, descriptive; eval plain)

S = share of the natural passive *by* gap removed by setting the coordinate to its mean.

| model | first site: v2 / shuffled / **u_md** / u_md^29 | second site: v2 / **u_md** / u_md^29 | v2 − u_md, first site |
|---|---|---|---|
| Pythia (8 / 12) | 0.38 / 0.25 / **0.31** [0.23, 0.48] / 0.25 | 0.35 / **0.39** / 0.34 | +0.06 [+0.03, +0.11] |
| Gemma (5 / 8) | 0.80 / 0.31 / **0.26** [−0.06, 0.83] / 0.22 | 0.89 / **0.92** / 1.14 | +0.54 [+0.20, +1.36] |
| OLMo (9 / 11) | 0.21 / 0.14 / **0.16** [0.11, 0.29] / 0.14 | 0.14 / **0.17** / 0.16 | +0.05 [+0.03, +0.11] |

- At the first rule site, u_md removes less of the gap than v2 in all three models, and it is no longer at or below
  the shuffled comparator in Pythia (0.31 vs 0.25).
- At the second site u_md removes as much as v2 or slightly more: Pythia −0.04 [−0.07, −0.01], OLMo −0.03 [−0.06,
  −0.02], Gemma −0.03 [−0.19, +0.08].
- Gemma 5's u_md CI still includes 0. Its mean ablation moves the good passive rather than the bad one: "bad gains"
  −0.02, "good loses" 0.28.
- Outline numbers: **u_md 0.25 / 0.22 / 0.14 → 0.31 / 0.26 / 0.16** (Pythia / Gemma / OLMo, first rule site).

## R3. Graded check (GC, descriptive; first rule site)

Within T, partial ρ of the verb's position with object bias (OB | PS, F) and with passive share (PS | OB, F):

| model | v2 OB / PS (T) | **u_md OB / PS (T)** | u_md^29 OB / PS (T) | u_md OB / PS (I) |
|---|---|---|---|---|
| Pythia | 0.20 / 0.40 | **0.07 [−0.08, 0.22] / 0.48** | −0.01 / 0.45 | 0.18 / 0.33 |
| Gemma | 0.07 / 0.24 | **0.01 [−0.14, 0.15] / 0.12 [−0.02, 0.26]** | 0.00 / 0.13 | −0.04 / 0.15 |
| OLMo | 0.19 / 0.40 | **0.11 [−0.05, 0.26] / 0.49** | 0.05 / 0.48 | 0.18 / 0.33 |

- **The sentence stands, now like-for-like:** "u_md tracks PS but not OB within T" in Pythia and OLMo. OB rises a
  little with the pool (−0.01 → 0.07, 0.05 → 0.11), but every CI still includes 0, where v2's excludes it (0.20, 0.19).
  The pool did not carry the OB difference. The DAS fit does: "the DAS direction carries object-taking information u_md
  does not".
- In Gemma, u_md tracks neither within T. Its within-class order follows frequency (raw ρ with F 0.62), as u_md^29's
  did.
- Within I, u_md tracks OB in Pythia and OLMo (0.18, both CIs above 0), as u_md^29 did.

Run: `results/umd_v2pool/graded_check.{csv,md}` (`analyze_graded_check.py` on `umd_v2/graded_check`).

## R4. Alternating verbs (AM, descriptive; first rule site)

| model | u_md: alt − I / T − alt | u_md AM2: OB / PS | u_md^29 AM2 OB |
|---|---|---|---|
| Pythia | +0.48 / +0.20 | **+0.52 [0.40, 0.62]** / +0.20 | +0.48 |
| Gemma | +0.76 / **−0.29 [−0.49, −0.08]** | **+0.09 [−0.06, 0.25]** / +0.06 | +0.09 |
| OLMo | +0.52 / +0.22 | **+0.59 [0.48, 0.69]** / +0.20 | +0.55 |

- **The sentence stands:** "u_md does not order them in Gemma". Along u_md in Gemma, the alternators sit past the
  held-out T verbs (T − alt < 0), as before.
- In Pythia and OLMo, u_md orders them by object bias about as v2 does (v2 0.58 / 0.65).

Run: `results/umd_v2pool/alternators.{csv,md}` (`analyze_alternators.py --alt-dir / --gc-dir`).

## R5. Pythia frozen set (declared U1, U2, M1, M2; site 8, half B)

| | switch share (U2) | sign agreement (U1) | D (nats) | mediated m(P) (M1) | restored r(P) (M2) |
|---|---|---|---|---|---|
| v2 | 0.62 [0.58, 0.66] | | 0.78 | 0.19 [0.15, 0.23] | 0.28 [0.23, 0.33] |
| **u_md** | **0.64 [0.59, 0.68]** | 0.94 | 0.71 | **0.15 [0.11, 0.18]** | **0.22 [0.18, 0.26]** |
| u_md^29 | 0.70 [0.65, 0.75] | 0.92 | 0.63 | 0.19 [0.14, 0.23] | 0.26 [0.21, 0.30] |

- **U1, U2, M1 and M2 all hold under u_md.** None flips, and each beats its matched comparators (mag, de, rand).
- The switch share moves to v2's (0.64 vs 0.62). The mediated and restored shares drop: u_md's edit is larger
  (D 0.71), while P mediates less of it in nats (0.10, vs 0.12 under u_md^29 and 0.15 under v2). The frozen set was selected with v2, so a v2-selected
  set mediating a smaller share of u_md's edit is expected. It is reported, not explained.
- **Outline sentence:** "the training-free u_md gives the same numbers on the frozen set" no longer holds as written.
  New version: "u_md (class means on the same pool) passes the same four tests on the frozen set: switch share 0.64,
  mediated 0.15, restored 0.22".

Reports: `results/pythia/das_v2/umd_v2/reports/{d11_umd_v2_frozen,mediation}.md`;
`results/pythia/das_v2/mech/mediation_decisions_umd_v2.json` (TSUBAME).

## What changes in the paper

- **Passive transfer:** u_md 0.94 / 1.38 / 0.82 D / G at the first rule sites. It is 0.89–1.09 of v2's D, paired
  (Figure 1 u_md bars; SC's 1.4B row 0.94).
- **OR / TC (new, main text):** "the class-mean direction raises closure in OR without exceeding the natural object gap
  at every rule site in all three models; the object overshoot seen with v2 at deeper sites and in Gemma comes with
  the DAS fit". In TC both overshoot except Pythia 8.
- **Filler-gap:** one sentence: u_md gives the same licensing-like cells as v2 and a few more (Pythia matrix 12,
  Gemma embedded / matrix 5), and raises the filled-frame object less.
- **MA:** u_md 0.31 / 0.26 / 0.16.
- **GC and AM sentences:** unchanged in direction; numbers updated.
- **Frozen set:** 0.64 / 0.15 / 0.22, all four tests hold.
- **u_md^29:** not quoted in the main text. Whether it appears in the appendix is open.

## Files

- **Fit:** `scripts/fit_umd_v2.py`; `results/{m}/das_v2/umd_v2/{fit_meta.json,geometry.csv}`. Bases and runs are on
  TSUBAME (`results/{m}/das_v2/umd_v2/`).
- **Analyses:**
  - `scripts/analyze_umd_v2pool.py` (R1a);
  - `scripts/umd_v2pool_constructions.py` (R1b);
  - `scripts/t3_interaction.py --umd-v2` (R1c);
  - `analyze_v2_mean_ablation.py --umd-meta` (R2);
  - `analyze_graded_check.py`, `analyze_alternators.py --alt-dir / --gc-dir` (R3, R4).
- **Jobs (TSUBAME):** `jobs/umd_v2_fit.sh`, `jobs/umd_v2_rerun.sh` and `jobs/umd_v2_an.sh`.
