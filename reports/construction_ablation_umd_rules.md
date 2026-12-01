# Per-construction mean ablation with u_md, and the paired object-per-closure check: rules (declared Dec 1, before any run)

## Why

- **The dependence test has no u_md column.** FG-MA (`reports/construction_ablation.md`) mean-ablates only v2's
  coordinate in each construction. The paper now shows u_md beside v2 (Settled 30), so the matched question is
  whether the model's own construction contrasts depend on u_md as much as on v2.
  - The passive-only MA has u_md at both rule sites (`reports/umd_v2pool.md`, R2). At the first site u_md removes
    less than v2 (0.31 / 0.26 / 0.16 against 0.38 / 0.80 / 0.21). At the second it removes as much or more (0.39 /
    0.92 / 0.17 against 0.35 / 0.89 / 0.14).
- **OR and TC were ablated on closure (L) only.** The interchange result that separates the two instruments is the
  object readout (O) in OR and TC: v2 pushes O past the construction's natural gap, and u_md does not. The O readout
  under ablation is the matching dependence quantity.
- **The overshoot contrast is read from two separate numbers per instrument** (D_O / G_O and D_L / G_L). Part of
  u_md's licensing-like reading could be a smaller push overall. A paired ratio of object push to closure push, on
  shared bootstrap draws, tests the balance directly.

## Forking path

**Seen:**
- every FG-MA v2 cell on each frame's own readout (12 of 12 hold);
- u_md's passive MA at both rule sites;
- every OR / TC interchange number for v2 and u_md (R1b), and the four-way readings.

**Not seen:**
- any u_md or shuffled ablation in the active, OR or TC frames;
- the O readout of any ablation in OR or TC. The stored FG-MA runs record it (`natural.parquet`, every frame has
  by / O / L_OR / L_TC), but no script or report has summarized it;
- FG-MA at the second rule site, for any instrument;
- the CIs of the paired ratio in CA5.

CA5's point estimates follow from reported numbers. It is therefore a check of a pattern already seen, not a test,
and is worded that way (below).

## Run

- **Runner:** `run_construction_ablation.py`, extended with `--site` and the instruments below. Everything else is
  as in FG-MA:
  - keys and natural rows from the direct-path keys (all eval plain pairs);
  - the split-0 basis of each row's fold;
  - μ = the mean of h·u over that frame's T and I prompts, per basis;
  - fp32.
- **Instruments:**
  - v2: `final_strict_site{s}`;
  - u_md: u_md^v2, `results/{m}/das_v2/umd_v2/umd_site{s}/bases.pt`, split-0 keys;
  - shuffled: `results/{m}/das_v2/c1_controls/bases/shuffled_site{s}`;
  - random_0–2: FG-MA's seed-41 directions, so the v2 and random columns reproduce the stored run.
- **Sites:** the first rule site, declared (Pythia 8, Gemma 5, OLMo 9). The second rule site, descriptive (12, 8,
  11).
- **Readouts:** *by*, O, L_OR (MAIN − PREP) and L_TC (END − PREP), in every frame.
- **Draws for CA5:** `analyze_constructions.py` reruns on the stored R1b patch files with `--draws`, and also saves
  the natural-gap draws of O and L (a new key; summary rows unchanged). It uses the same seed and plan for both
  instruments, so the draws are shared.
- **Outputs:**
  - `results/{m}/das_v2/construction_ablation_umd/site{s}/{natural.parquet, meta.json}`;
  - `results/construction_ablation_umd/`;
  - report `reports/construction_ablation_umd.md`.
- **Cost:** forward passes only, under an hour per model.

## Checks (fail closed)

1. The keys equal DP's. Every readout is finite. No smoke run.
2. First site: the v2 and random columns equal the stored `construction_ablation/natural.parquet` (1e-4). The natural
   T / I readouts equal the stored ones (1e-6).
3. The sha256 of u_md's `bases.pt` equals `fit_meta.json`'s for that site. The fold files of u_md and shuffled equal
   v2's (`load_bases`).
4. CA5: each rerun of `analyze_constructions.py` reproduces its stored `constructions_summary.csv` (est / lo95 /
   hi95, 1e-9). Row 0 of every saved draw equals the summary's est.

## Declared: first rule site, 3 models × 4 frames, each frame's own readout

Own readouts are as in FG-MA: passive *by*, active O, OR L_OR, TC L_TC. S = 1 − g_abl / g.

**CA1 (u_md):**
- **Holds if** lo95(g) > 0, lo95(S_umd) > 0, and lo95(S_umd − S_random_j) > 0 for each j. This is FG-MA's rule with
  u_md in v2's place.
- Wording: "setting the class-mean coordinate to its mean removes S of the model's own T − I contrast in this
  construction".

**CA2 (v2 against u_md, paired on the same pair draws):** S_v2 − S_umd per frame.
- "v2 removes more" iff lo95 > 0.
- "u_md removes more" iff hi95 < 0.
- "Comparable" iff the 90% CI lies inside ±0.10.
- Otherwise "not resolved".

**Shuffled:** v2 − shuffled and u_md − shuffled, worded both ways as in MA3. Descriptive.

## Descriptive

**CA3, O in OR and TC (both instruments, plus shuffled and random):**
- S_O where lo95(g_O) > 0. Otherwise, g_O and the ablated change g_O − g_abl,O in nats.
- Paired v2 − u_md.
- Per instrument, S_O − S_L in the same frame: does the coordinate carry more of the object contrast than of the
  closure contrast?

**CA4, second rule site:** every CA1–CA3 quantity, no verdicts.

**CA5, object push per unit closure push (interchange, R1b's runs):**
- ρ = (D_O / G_O) / (D_L / G_L) per instrument. ρ = 1 matches the construction's own balance between object and
  closure.
- Scope: OR and TC, both rule sites, eval and eval new views.
- Read only where:
  - lo95(G_L) > 0, lo95(G_O) > 0, and lo95(D_L) > 0 for both instruments;
  - for TC, the base-form gate also passes for both instruments.
- Paired on shared draws: ρ_v2 − ρ_umd, and ρ_v2 / ρ_umd.
- Wording: "the fit adds object push beyond the class difference's own balance" iff lo95(ρ_v2 − ρ_umd) > 0. The
  cells where it does not hold are named.
- In the paper, CA5 is a confirmation of a pattern already seen in the point estimates.

## Readings in the paper

- **CA1 holds in all 12 cells:** §4's sentence covers both instruments, with u_md's S beside v2's: "one coordinate
  at the verb, fit by DAS or taken as the class mean, ...".
- **CA1 fails in some cell:** name the cell. The dependence claim there is v2's only.
- **CA2:** only its stated words.
- **CA3 and CA5:** feed the v2 / u_md paragraph (object push), with the cells as stated.
- **Expectation (written before any run; not a gate):**
  - at the first site, u_md's S falls below v2's, as in the passive MA;
  - the gap is smaller at the second site;
  - ρ_v2 > ρ_umd in OR.

## Not in scope

- **Filler-gap frames.** The filler-gap reading is a filled vs unfilled interaction, so an ablation readout needs its
  own declaration.
- **u_md fit on the 29 stored pairs.** It is not reported in the paper (decided Nov 30).
