# u_md refit on v2's training pool: rules (declared Nov 30, before any fit)

## Why

- **u_md is the paper's "fit without DAS optimization" instrument** (the Kumon & Yanaka answer). Every u_md number in
  the three 1.4B-class models comes from the stored u_md: `results/{m}/expanded_eval/umd_bases/umd_site{s}`. That is
  the T − I class-mean difference over the training items of each **original v** basis: the 29 stored pairs, 4/5 of
  them per (split, fold).
- **v2 is trained on more pairs.** Each v2 basis uses the same stored-fold pairs plus the new plain pairs that pass the
  model's behavior filter, always in training (`reports/v2_retrain_rules.md`). The pool is Pythia 72 (29 + 43), Gemma 68
  (28 + 40) and OLMo 71 (29 + 42), from `final_meta.json` and `new_pairs_trained_*.csv`. The "73" in the plan is the
  size of the pairs file (29 + 44) before each model's filter.
- So **v2 vs u_md changes two things at once:** the fit (DAS vs class means) and the pool (about 65 vs about 23 training
  pairs per basis). Sentences that contrast them can reflect pool size, not the fit. Examples: "u_md tracks PS but not
  OB within T" (GC) and "u_md does not order the alternators in Gemma" (AM).
- **The scale check already uses v2's pool** (`run_scale_umd.py`, SC). So the 6.9B / 12B u_md rows and the 1.4B rows
  are not the same instrument.
- **Inspection, Nov 30 (TSUBAME, `lli_paper`).** v2's site dirs list only the 29 stored pairs in `items.csv` /
  `pairs_folds.csv` (406 items; Gemma 392). The new pairs are loaded inside `run_das_v2.py` and are not saved there.
  The `u` in v2's split edit (`results/{m}/das_v2/{,expanded_eval/}split_edit/directions_site{s}.npz`) equals the
  stored u_md: |cos| 1.000 for all 15 keys at both rule sites in all three models. So no v2-pool u_md exists for these
  models, and v2's split-edit on-axis piece is also the 29-pair direction (see "Not rerun").

**Forking path.** Every u_md^29 number has been seen, and so have the 6.9B / 12B u_md^v2 numbers, which are different
models. No u_md^v2 number exists for Pythia-1.4B, Gemma-3-1B or OLMo-2-1B. The switch is declared here for every u_md
cell listed below at once, motivated by the pool mismatch. It is not chosen cell by cell after the results.

## Definition

**u_md^v2** for model m, rule site s and basis (split k, fold f):
- the unit vector along mean_T − mean_I of the natural states at the participle's last token at site s;
- over **the training items of v2's basis (k, f)**: the items of the stored pairs whose stored fold for split k is not
  f, plus every item of the model's kept new pairs (`results/{m}/das_v2/new_pairs_trained_*.csv` for that site);
- with item-level means (unweighted, as in the stored u_md), and the prompts, dtype, BOS and unembedding settings of
  `run_das_v2.py` for that site.

**Sites:** each model's two declared rule sites: Pythia 8, 12; Gemma 5, 8; OLMo 9, 11.

**Layout:** `results/{m}/das_v2/umd_v2/umd_site{s}/bases.pt` (keys `r1_s{k}_f{f}`, d × 1). `items.csv` and
`pairs_folds.csv` are copied from v2's site dir, so held-out folds, plans and the GC scaling items are v2's. The same
vectors are also written as `results/{m}/das_v2/umd_v2/bases_umd_v2.npz` (keys `das_site{s}_s{k}_f{f}`, the
`bases_rank1.npz` format) for the construction and filler-gap runners. The sign
follows the stored u_md (T − I). Interchange and ablation do not depend on the sign; GC's z is scaled per basis, so
it does not either.

**Naming in the paper:** "u_md" means u_md^v2 from here on. The stored direction is "u_md fit on the 29 stored pairs"
and appears in the appendix only.

## Checks (hard; a failure stops the run)

1. **Reproduction.** The same code restricted to the stored items reproduces the stored u_md: per key |cos| ≥ 0.9999.
   This checks prompts, positions, site indexing and dtype.
2. **Pool.** Per (k, f), the training pair ids equal v2's: the stored training pairs of that fold plus the ids in
   `new_pairs_trained_*.csv`. The number of new pairs equals `final_meta.json` `n_new_pairs`.
3. **Disjointness.** No lemma or participle of a new pair is a cell value of any evaluation file. This check is
   inherited from `run_das_v2.py` and rerun here.
4. **Layout.** 15 keys, unit norm (1e-4). `items.csv` and `pairs_folds.csv` are byte-equal to v2's site dir.
5. **Downstream.** Each rerun's natural (unpatched) readouts equal its stored run's by prompt (max |Δ| ≤ 1e-6), as in
   `jobs/umd_tr.sh`. Only the bases change.

**Geometry (descriptive):** per key, |cos(u_md^v2, v2)|, |cos(u_md^v2, u_md^29)| and |cos(v2, u_md^29)|. For
reference, v2 vs u_md^29 medians are Pythia 0.73 / 0.74, Gemma 0.48 / 0.65 and OLMo 0.75 / 0.75 at the two rule
sites (Nov 30).

## Run list

Every run reuses the stored plans, populations, folds, draws and analysis scripts; only the u_md bases change.

| | cell | runner (stored) | sites | rule as already declared | paper sentence it feeds |
|---|---|---|---|---|---|
| R1a | passive *by* transfer, eval plain: D, D / G, T-arm recovery, paired u_md / v2 | `run_passive_test.py` + v2 expanded analysis | both rule sites | claim 1 of `criteria_audit.md` (cells stated, no verdict) | "u_md transfers too"; SC's 1.4B comparison (now 0.86) |
| R1b | OR / TC, expanded items: D_L / G_L, D_O / G_O, D(O) against δ_O, and the four-way reading (licensing-like / plus overshoot / surface / unresolved) | `run_construction_test.py` with v2's plans (`constructions_v2_eval`, `_new`) | both rule sites | claim 2 of `criteria_audit.md`: L RISE only where the natural L gate and, for TC, the base-form gate pass | the Kumon & Yanaka answer for OR / TC against v2 (Settled 11 paired u_md with v) |
| R1c | filler-gap, embedded and matrix, both quantities (D: T − I donor swap; D_in: coordinate set to the T / I targets), labelled: J_O = D_nofill(O) − D_fill(O) with its paired CI; fill L (closure − PREP), PREP and closure beside it; filled-frame O level against T's | `run_fillergap.py` natural / gates / patch (fp32, `_nondas` and `_all`), then `t3_interaction.py` | both rule sites | claim 3 of `criteria_audit.md`: "licensing-like" needs lo95(J_O) > 0; every cell shown. Descriptive, declared here for u_md and applied to v2 in the same table: the joint reading lo95(J_O) > 0 **and** lo95(fill L) > 0 (the gap is filled, so the clause should close rather than strand a preposition) | the filler-gap paragraph's u_md line |
| R2 | mean ablation S | `run_v2_mean_ablation.py` (MA) | both rule sites | descriptive (MA) | u_md 0.25 / 0.22 / 0.14 |
| R3 | graded check z_umd, within-class partial ρ with OB and PS | `run_graded_check.py`, `analyze_graded_check.py` (GC) | first rule site | descriptive (GC) | "u_md tracks PS but not OB within T" |
| R4 | alternators z_umd, AM1 / AM2 along u_md | `run_graded_check.py --verbs`, `analyze_alternators.py` | first rule site | descriptive (AM) | "u_md does not order them in Gemma" |
| R5 | Pythia frozen set: U1, U2 (conjunction), M1 / M2 (mediation) | `run_conjunction.py`, `run_conjunction_mediation.py` + analyses | Pythia 8 | **declared**, `reports/pythia/mechanism_v2_rules.md` stages 5–6 | frozen-set u_md: switch 0.70, mediated 0.19, restored 0.26 |

R1a–R1c reuse every v2 plan, gate, donor draw and natural readout. Only the patched direction changes.

**Margins**, as in `reports/umd_transfer_rules.md` with v2 in v's place:
- **Primary:** O against v2's δ_O (0.2 × v2's held-out active O effect at the site), the bar v2 met; L against
  0.2 × the natural gap.
- **Secondary:** the own-effect margin δ_u = 0.2 × u_md^v2's held-out active D(O). It comes from a forward-only
  interchange along u_md^v2 on v2's held-out active swaps. An own-effect RISE counts only with δ_u taken from the upper
  95% bound.

Outputs: `results/{m}/das_v2/umd_v2/{passive,constructions,fillergap,mean_ablation,graded_check,alternators}` and
`results/pythia/das_v2/mech/{conj,med}_umd_v2`. Report: `reports/umd_v2pool.md`. Fit script: `scripts/fit_umd_v2.py`
(written after this file is committed). All runs are forward passes, mostly constructions and filler-gap; the
estimate is about 1–2 GPU-hours per model.

## Readings and reporting

- **Same rules, new instrument.** Each cell is read under the rule already declared for u_md in its source file. No
  thresholds change.
- **Main text quotes u_md^v2.** The appendix gives u_md^29 beside it for every cell, as a pool-size row.
- **Declared cells (R5).** The recorded u_md^29 readings stand as recorded. If U1, U2, M1 or M2 flips under u_md^v2, both
  results are reported, the flip is stated, and the paper sentence follows u_md^v2.
- **Sentences rewritten from the numbers, whichever way they fall:**
  - (GC) whether the DAS direction carries object-taking information that u_md does not;
  - (AM) whether u_md orders the alternators in Gemma.
  - If u_md^v2 now tracks OB, the GC sentence becomes "the pool, not DAS optimization, carried the OB difference", with
    both numbers.
- **Expectation (written before any fit; not a gate):** u_md^v2 lies closer to v2 than u_md^29 does, and its effects
  move toward v2's. A result in the other direction is reported as it is.

## Not rerun

- **v-phase u_md results** (Settled 10, 11, 12, 16: transfer to OR / TC / filler-gap, split edit and staging with the
  stored v). They pair with v, which is trained on the same 29 pairs, so u_md^29 is the matched comparator there. They
  stay as recorded.
- **v2's split-edit on-axis piece** (`results/{m}/das_v2/split_edit`, `reports/v2_expanded_readings.md`). Its u is the
  29-pair direction, but v = a u + w is an exact decomposition for any u. The outline does not cite it. If the paper
  cites v2's on-axis numbers, they need the same refit first (a `--umd` source pointing at u_md^v2), declared as an
  addendum here.
- **Scale (SC):** already fit on v2's pool.
- **Per-construction ablation (`reports/construction_ablation.md`):** it has no u_md column. Added Dec 1 under its own declaration
  (`reports/construction_ablation_umd_rules.md`).
