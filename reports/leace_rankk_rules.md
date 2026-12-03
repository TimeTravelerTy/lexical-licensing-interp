# Rank-k cross-fitted erasure (Pythia-1.4B): rules (declared Dec 3, before any run)

**Question** (`docs/paper_plan.md` item 4; outline run-status row 4, appendix only). The cross-fitted rank-1 eraser
removes 0.53 of a new verb's passive *by* gap: Pythia, 268 pairs, scrub 0–12, leaving 0.47 [0.33, 0.56], per
`reports/pythia/expanded_eval_leace.md`. A held-out linear probe still reads class at 0.66 (single site 8) and 0.74
(scrub, site 8) after erasure, so the class information that is left is real.

The objection is that this residue may not be verb-specific. It may instead be class information shared across verbs
that sits in a few more directions, which a rank-1 eraser cannot remove by construction. This run asks whether
erasing more class directions, learned from other verbs, removes more of a new verb's gap.

## Why not iterated LEACE or INLP on the class label

After a rank-1 LEACE fit on a binary label, the training data's class-conditional means are equal. A second LEACE
fit on the same label then finds no direction: its cross-covariance is zero up to numerics. A linear INLP probe also
finds nothing above chance in-sample. So iterating on the class label cannot produce rank k > 1. The extra directions
must come from finer structure of the class contrast in the training verbs. That structure is the per-pair contrasts.

## Design

**Items, folds, model, precision.** Exactly the stored cross-fitted run (`run_leace_necessity.py --extra-pairs`,
`results/pythia/expanded_eval/leace_cf`):
- 268 pairs × curated `was` contexts, T and I prompt each (67,284 prompts);
- the same 5 verb-level folds (seed 0), cross-fitted: erasers for fold f are fit on the other folds' prompts and
  applied to fold f's prompts;
- fp32 (TF32 off), float64 statistics, LeaceFitter defaults (shrinkage, affine, svd_tol 0.01);
- the same batching.

**Rank-k eraser (per fold, per site).** It is fit from one set of training statistics:
- the mean, and the shrunk covariance Σ (as LeaceFitter);
- the class cross-covariance σ_z;
- a contrast cross-covariance C, with one column per contrast. A contrast's column is the cross-covariance with a
  ±1 / 0 indicator: +1 on the first verb's prompts, −1 on the second's, 0 elsewhere.

With W = Σ^{-1/2}:
- q1 = W σ_z / ‖W σ_z‖. This is the rank-1 LEACE direction, so k = 1 is the stored eraser.
- q2..qk are the top k − 1 left singular vectors of (I − q1 q1ᵀ) W C.
- The eraser is x ← x − W⁺ Q Qᵀ W (x − mean), with Q = [q1..qk]. This is LEACE's form with the whitened subspace
  widened to k dimensions.
- LeaceFitter's covariance-trace constraint is applied as in the library, and how often it fires is recorded.

**Variants** (they differ only in C):
- **class (k = 1..8):** C = the training pairs' T–I contrasts (+1 on the pair's T verb, −1 on its I verb; about 214
  per fold). The extra directions are where the training verbs' class contrasts vary beyond the shared mean direction.
- **within-class reference (k = 2, 4, 8):** C = contrasts between two verbs of the same class. Per fold, the training
  T verbs are shuffled (seed 2000 + f) and paired consecutively, and likewise the I verbs, giving about as many
  contrasts as class. The directions are verb-identity variation of the same size and kind, with no class contrast.
  Erasing q1 plus these is the matched way to remove k − 1 more lexical directions.
- **random reference (k = 8):** q1 plus 7 random whitened directions orthogonal to q1 (one draw; torch seed
  3000 + 100 f + site).

**Conditions:**
- **scrub_0_12 (primary):** the declared scrub range. Sequential fitting per fold: eraser L is fit on site-L states
  with that chain's erasers 0..L−1 applied, as stored. Each variant and k is its own chain.
- **single_8 (secondary):** erasure at site 8 alone, fit on natural states.

Erasure and readout are at the participle's last token. Natural log P(by) is recomputed in the same batch.

## Measures

- **Share of the natural *by* gap remaining**, s(v, k): mean item gap (T − I log P(by)) after erasure / natural mean
  item gap. It is item-weighted and pooled over all 268 pairs, as `analyze_expanded_leace.py`.
  - CIs: the stored two-way cluster bootstrap (`analyze_das_prep.Boot`; pairs within verb band × contexts within
    context band; 1,000 draws, seed 17). The same draws are used for every variant and k, so differences are
    paired.
  - The plain-only subset (133 pairs) is reported beside it.
- **KL(P_natural ‖ P_erased)** at the readout. Mean, descriptive: how much the wider eraser disrupts the next-token
  distribution.
- **Held-out linear probe** for class at site 8 after erasure: the stored nested inner split (5 inner pair groups per
  outer fold, seed 1). For single_8, the erased natural states; for scrub_0_12, the states after erasure at site 8.
  Descriptive.

## Quantities and readings (scrub_0_12, pooled all; single_8 reported beside)

- Δ_k = s(class, 1) − s(class, k): the extra removal from k − 1 more class directions.
- C_k = s(within, k) − s(class, k), for k = 2, 4, 8: the extra removal beyond erasing as many verb-identity
  directions. R_8 = s(random, 8) − s(class, 8).

**Reading, fixed now:**
- **Shared low-rank** if lo95(Δ_8) > 0.10 and lo95(C_8) > 0. Further class directions learned from other verbs
  remove a real part of a new verb's residue. Report the plateau k* (the smallest k with s(class, k) − s(class, 8) <
  0.05, point) and the residue at k = 8. Wording per the plan's fallback: the information is "shared and low-rank (k*
  directions), plus a verb-specific part" of size s(class, 8).
- **Residue not in further shared directions** if hi95(Δ_8) < 0.10, or hi95(C_8) < 0.10. Either eight class
  directions from other verbs remove under 0.10 more, or what they remove is no more than erasing as many
  verb-identity directions removes. The rank-1 wording stands, and the appendix states the bound: "erasing up to 8
  class directions fit on other verbs leaves s(class, 8)".
- **Otherwise unresolved:** report Δ_8, C_8 and the curve. The main text keeps "shared plus a residue that
  rank-1 erasure does not reach", with no claim about its rank.

The probe and KL are descriptive. A falling share with a sharp rise in KL is read beside C_k, not on its own.

## Checks (fail closed; any failure makes the result invalid until explained)

- **Reproduction.** class k = 1 reproduces the stored run per prompt: scrub_0_12 and single_8 log P(by) within
  1e-3 (max |Δ| reported), and the pooled share within 0.005. Natural log P(by) equals the stored run's within 1e-3.
- **Rank.** Every eraser has rank k (singular values of proj_left · proj_right above 1e-8 × the top one). The class
  cross-covariance residual after erasure is ≤ 1e-6 relative to before for every k, since q1 is always in the
  subspace. The trace-constraint firing count is reported.
- **Contrasts.** Each fold's contrast count is reported. Class and within-class counts are within 10% of each other,
  and every contrast verb belongs to that fold's training verbs.
- **Parts.** All parts share fitting settings, folds and natural readouts (within 1e-3). Every variant and k appears
  in exactly one part. Smoke runs are rejected.

## Scope

- **Pythia-1.4B only.** Gemma and OLMo are run with the same design only if Pythia reads "shared low-rank", before
  any wording changes. Otherwise the appendix states Pythia's bound.
- **Paper consequence, fixed now:** appendix only (one paragraph plus a curve). The main text's §4 LEACE sentence
  changes only under "shared low-rank", as stated above.

## Forking paths

- Declared Dec 3, after the rank-1 cross-fitted results, the permutation control and the held-out probes were known.
  Those results motivate this run.
- Choices made here without seeing any rank-k output:
  - k range 1..8 (the plan's);
  - the construction of the extra directions (pair contrasts, forced by the iterated-LEACE degeneracy above);
  - the references, the 0.10 thresholds and the primary condition (the stored headline's).

## Result (Dec 3; jobs at 1075dff, `reports/pythia/leace_rankk.md`, `results/leace_rankk/`)

**All checks pass.**
- class k = 1 reproduces the stored run: pooled share 0.4669 vs 0.4669 (scrub) and 0.5093 vs 0.5093 (single 8);
  per-prompt max |Δ| 2e-4 / 3e-5.
- Natural readouts equal the stored ones; every eraser has rank k; class cross-covariance residual ≤ 6e-14; the
  trace constraint never fires.
- Contrast counts: class 214–215, within-class 214 per fold.

**Reading (scrub 0–12, pooled all): residue not in further shared directions**, through the second clause.

| eraser | share remaining, scrub 0–12 | plain | mean KL | held-out probe (site 8) |
|---|---|---|---:|---:|
| class 1 (stored) | 0.47 [0.33, 0.56] | 0.48 | 0.043 | 0.744 |
| class 4 | 0.41 [0.26, 0.50] | 0.43 | 0.077 | 0.755 |
| class 8 | 0.39 [0.26, 0.48] | 0.48 | 0.121 | 0.750 |
| within-class 8 | 0.34 [0.19, 0.44] | 0.36 | 0.135 | 0.742 |
| random 8 | 0.37 [0.22, 0.52] | 0.35 | 0.614 | 0.615 |

- **Seven more class directions from other verbs remove a little more** (Δ_8 +0.08 [+0.02, +0.15]; plain +0.00).
  Erasing as many same-class verb-identity directions removes as much or more (C_8 −0.05 [−0.13, +0.03]; C_2 / C_4
  +0.02, CIs over 0). So the small extra removal is lexical disruption, not further shared class information.
- **A held-out probe reads class as well after rank 8 as after rank 1** (0.75 vs 0.74 at site 8). The extra
  directions do not reach the class information left in new verbs.
- **Random 8 matches the share only by damaging the distribution:** KL 0.61 vs 0.12, and the probe drops to 0.62.
- **Single site 8 gives the same picture,** with smaller steps: 0.51 → 0.47 at k = 8; C_8 +0.01 [−0.03, +0.04].
- **Wording (appendix):** "Erasing up to eight class directions fit on other verbs leaves 0.39 [0.26, 0.48] of a
  new verb's *by* gap, against 0.47 at rank 1. Erasing the rank-1 direction plus as many same-class verb contrasts
  removes as much (0.34), and a held-out probe still reads class at 0.75. The information rank-1 erasure leaves is
  not class information shared across verbs in a few more directions." The main text's §4 LEACE sentence is
  unchanged.
