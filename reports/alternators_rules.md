# Alternating verbs along the v2 coordinate: rules (declared Nov 30, before any count or position)

Side note for §3, idea from `docs/paper_plan.md` ("Alternating verbs as a graded test") and the outline's verb-position
item. The T and I sets excluded alternating verbs by design. If the coordinate is graded, verbs that occur both with
and without an object should sit between the classes, ordered by how often they take an object.

## Verbs (`scripts/build_alternators.py` → `data/alternators/verbs.csv`)

FreqBLiMP's two curated lists (`freq-blimp/generation_projects/blimp/overlay_guards.py`), kept apart:
- **CI, causative / inchoative** (`_CAUSATIVE_ALTERNATING_VERBS`): the intransitive use has the object as subject
  (*melt*, *shatter*, *open*).
- **UO, unspecified object** (`_DROP_ARGUMENT_GOOD_VERBS`): the object can be left implicit (*eat*, *read*, *sew*).

Exclusions (the only pruning; reasons are recorded per verb):
- multi-word entries (5);
- *bake* (in both lists);
- verbs in v2's training inventory or the expansion's DAS training pairs (5);
- verbs in the expanded eval pairs (15). These already have a T or I position in the graded check.

That leaves **75 CI and 98 UO** verbs. Forms are lemminflect past and participle, with six hand corrections listed
in the script.

## Position

`run_graded_check.py --verbs data/alternators/verbs.csv`, the graded check's exact procedure:
- "SUBJ AUX PART" for the 7 DAS subjects, the participle's last token, at the model's first rule site (Pythia 8,
  Gemma 5, OLMo 9);
- per basis, z scaled by that basis's stored training items (training I mean 0, T mean 1), averaged over the 15
  bases and the subjects;
- z_v2 primary, z_umd descriptive.

The reference classes are the graded check's own held-out T (216) and I (209) verbs in the same model
(`results/{m}/das_v2/graded_check/verbs.csv`).

## Corpus measures (Pile, infini-gram `v4_piletrain_llama`; `data/alternators/counts`)

As in the graded check (GC):
- **OB:** Σ "P PAST the" / (Σ "P PAST the" + Σ "P PAST."), P ∈ {he, she, they, He, She, They}. Needs the two sums
  together ≥ 10.
- **PS:** ("was PART" + "were PART" + "been PART") / "PART". Needs "PART" ≥ 100.
- **F:** log10 "PART".

PAST is the past form, PART the participle (they differ for 12 irregular verbs).

## Declared, per model (along v2)

- **AM1, between the classes:** the alternating verbs' median z (CI and UO pooled) lies between the I and T medians.
  Both lo95(median_alt − median_I) > 0 and lo95(median_T − median_alt) > 0 are required. The bootstrap resamples verbs
  within each of the three groups (2,000 draws, seed 17).
  - Per type (CI, UO), the same test is declared as secondary. The two types need not land in the same place.
- **AM2, ordered by object-taking:** among the alternating verbs with OB, PS and F defined, the partial Spearman of z
  with OB given (PS, F, type indicator) has lo95 > 0. The graded-check method is used (rank-residualize, bootstrap
  over verbs, 2,000 draws, seed 17).
- **AM2-PS:** the partial Spearman of z with PS given (OB, F, type) has lo95 > 0. It is declared beside AM2 because
  the graded check found passive share the more consistent predictor.
- **Stated as:** holds in k of 3 models, per prediction. A failure is reported as such. For example, if UO verbs sit
  with the transitives, the note says so.

## Descriptive (no rule)

- CI − UO median difference, with CI.
- AM1 and AM2 along u_md; AM2 within each type.
- OB for CI verbs is measured with pronoun subjects, which favour the causative (transitive) use. The measure is
  kept as in GC for comparability, and this is stated.

## Checks

- Every test verb has a position. Positions of the GC verbs are unchanged when they are rerun through the `--verbs`
  path (10 T and 10 I GC verbs in the same run, max |Δz| ≤ 0.02: bf16 as in GC, batch composition differs; same
  bases and scale).
- The scale entries in meta.json equal the graded check's.
- Counts: every query fetched, none approximate.
- Not a smoke run.

## Paper consequence

One short paragraph in §3, after the graded check. The alternating verbs are drawn on the verb-position figure (grey,
by type) if AM1 holds in at least two models; otherwise the paragraph only.
