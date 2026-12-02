# Scale check beyond passive *by*: OR / TC transfer and per-construction mean ablation in Pythia-6.9B / 12B (declared Dec 2, before any run)

The stored scale check (SC, `reports/graded_gating_scale_rules.md` Part SC; results `reports/scale/scale_umd.md`)
covers passive *by* only. This adds the two other §3 / §4 measurements at the same scale, with the same fits, so the
paper's scale sentence can cover the licensing readouts in object relatives (OR) and tough constructions (TC) and
the per-construction dependence. Nothing here refits anything.

## Fixed inputs

- **Models and sites:** Pythia-6.9B site 11, Pythia-12B site 12 (SC's relative-depth rule; no other site).
- **Instruments:** the stored SC fits, unchanged: `results/pythia_{6.9b,12b}/scale_umd/bases/{das,umd,shuffled,random_0..2}.pt`
  (15 keys each; sha256 recorded in each run's meta). DAS is primary; the class-mean direction (u_md) and the
  shuffled-label comparator beside it.
- **Data:** Pythia-1.4B's expanded construction data (`data/verb_expansion/eval/constructions`, the same tokenizer
  across the Pythia suite) and its eval view (`results/pythia/das_v2/expanded_eval/cons_view_eval`, 89 plain pairs).
  Per-construction ablation: the direct-path keys built exactly as for Pythia-1.4B (same data, seed 17, 8 contexts).
- **Precision:** transfer bf16 (as the 1.4B constructions run); mean ablation fp32 (as `run_construction_ablation.py`).

## Part ST. OR / TC transfer

**Run:** `run_construction_test.py` with each instrument's bases at the scale site; every plan row; readouts as at
1.4B. Analysis: `analyze_constructions.py` on the eval view with `--draws`; seeded bootstrap (2,000, seed 17), so the
instruments' draws are paired.

**Quantities** (bad-base D, eval plain): D_L / G_L with L = log P(closure) − log P(PREP) (OR closure = MAIN, TC
closure = END), D_O − G_O, and the random draws' D.

**Readings** (as `scripts/umd_v2pool_constructions.py`, R1b):
- natural L gate: lo95(G_L) > 0, and for TC the base-form gate as computed by `analyze_constructions.py`;
- L RISE: lo95(D_L − 0.2 G_L) > 0;
- O beyond: lo95(D_O − G_O) > 0;
- licensing-like (L RISE, not O beyond) / licensing plus overshoot / surface / unresolved.

**Declared, per model:**
- **ST1 (DAS):** L RISE in OR and in TC (gates passing), and each random draw's |D_L| ≤ 0.1 G_L.
- **ST-A1:** lo95(D_L,das − D_L,shuffled) > 0 in OR and TC.
- Descriptive: u_md's reading; the O readout against the natural gap; the 1.4B comparison (scale and fit
  inventory both differ).

## Part SA. Per-construction mean ablation

**Run:** `run_construction_ablation.py` procedure (occurrence-weighted μ per frame and fold, split-0 basis of the
row's fold, seed-41 random directions), instruments DAS, u_md, shuffled, random.

**Quantities:** S = 1 − g_abl / g on each frame's own readout (passive *by*, active O, OR L_OR, TC L_TC); bootstrap
over pairs (2,000, seed 17), as `analyze_construction_ablation.py`.

**Declared, per model and frame:**
- **SA1 (DAS):** lo95(g) > 0, lo95(S_das) > 0 and lo95(S_das − S_random_j) > 0 for each j.
- **SA1-umd:** the same for u_md (reported beside; the paper's §4 sentence names both if both hold).
- Descriptive: S_das − S_umd; the 1.4B shares.

## Checks (fail closed)
- bases: 15 keys, unit norm, sha256 equal to the stored SC files;
- self-patch ≤ 0.1 (transfer); every plan row finite;
- ablation keys equal Pythia-1.4B's direct-path keys; every ablation row finite;
- the ablation's natural passive *by* gap is reported beside SC's G (different item sets: direct-path keys vs the
  passive plan, so agreement is descriptive);
- smoke runs rejected.

## Wording if ST1 and SA1 hold
"At 6.9B and 12B, the same DAS recipe at the same relative depth raises the closure readout in object relatives and
tough constructions, and mean-ablating it removes S of each construction's natural contrast." Otherwise the scale
sentence stays passive *by* only and says so.

## Forking paths
- Added Dec 2 during drafting, after the 1.4B OR / TC and per-construction results were known (they motivate it);
  the scale sites, fits, data and criteria were all fixed before this note, so nothing here is chosen on scale
  outputs.

## Amendment (Dec 2, after the outputs were produced and read)

**The self-patch check failed as declared and was not enforced by the run.** `run_construction_test.py` records the
self-patch value but does not stop on it, and `scale_constructions.py analyze` did not test it, so the outputs were
produced and read before the failure was noticed. Values: 6.9B 0.32–0.62, 12B 0.23–0.35 nats (max |ΔM| over 256
prompts, per instrument) against the declared ≤ 0.1. Pythia-1.4B's run gives exactly 0.

**Diagnostic** (`scripts/diagnose_selfpatch.py`, `results/pythia_scale/selfpatch_diag_{6.9b,12b,1.4b}.json`; the
check's own 256-prompt sample, DAS basis s0_f0):
- unpatched vs self-patched forward of the same batch: max 0.0 at both scales, so the patch is an exact identity;
- stored natural M (consecutive natural-pass batches) vs an unpatched forward of the sample batch: max 0.58 / 0.23,
  mean 0.007 / 0.005 nats (6.9B / 12B); Pythia-1.4B 0.0.

So the failure is bf16 batch-composition noise in the larger models' forward pass (different padding and kernel
shapes), not the intervention. The check as written compares across batch compositions; at 1.4B that noise is 0,
which is why it never fired. It enters D only through the natural rows, which cancel in the T − I contrast on the
same base, and the random directions' D is 0.00 in every cell.

**Decision:** the self-patch check is read as the same-batch identity (passes, 0.0), and the outputs stand. Disclosed
as a post-output amendment. The paper's scale sentence does not depend on it beyond this note.

## Result (Dec 2; `reports/scale/scale_constructions.md`, `results/pythia_scale/scale_constructions*.{csv,json}`)

Every declared test holds at both scales: ST1 and ST-A1 in OR and TC, SA1 and SA1-umd in all four frames.
- OR / TC transfer, DAS (D_L / G_L): OR 0.78 (6.9B) / 0.66 (12B), licensing-like (object within the natural gap);
  TC 0.99 / 0.89, licensing plus overshoot (D_O − G_O lo95 +0.22 / +0.18). u_md licensing-like in all four cells;
  the shuffled comparator lower (DAS − shuffled D_L lo95 > 0 everywhere). Random 0.00.
- Per-construction mean ablation, S (DAS; passive / active / OR / TC): 6.9B 0.23 / 0.49 / 0.38 / 0.41,
  12B 0.31 / 0.46 / 0.35 / 0.39; u_md 0.20 / 0.24 / 0.25 / 0.27 and 0.24 / 0.19 / 0.17 / 0.23; random 0.00.
  DAS removes more than u_md in every frame, most on the active object (+0.25 / +0.27), as at 1.4B.
- Passive S agrees with SC's own mean ablation (0.24 / 0.34; different item sets, descriptive).
