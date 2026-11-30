# v2 mean ablation and the direct-path check: readings (Nov 30)

Rules: `reports/v2_mean_ablation_direct_path_rules.md` (declared Nov 30; amended before any full run after Codex's
pre-run review and two 3-pair smokes, listed there). Tables: `reports/v2_controls/mean_ablation_{m}.md` and
`direct_path_{m}.md`. Decisions: `results/{m}/das_v2/{mean_ablation,direct_path}/*_decisions.json`. Jobs 9624883–85 at
46dbed3. Every check passed; no part was INVALID. The real clamp matches the computed residual-only path to ≈ 1e-7 of
|x| and ≤ 8e-6 nats, over every length and fold. Zero-basis readouts equal the stored natural run exactly.

## MA. Mean-ablating the coordinate removes part of the model's own passive gap

First rule site, *by*, eval plain (89 pairs), share of the natural gap removed:

| model, site | G (nats) | v2 | shuffled comparator | u_md | random (3) | v2 − shuffled | bad passive gains / good passive loses (v2) |
|---|---|---|---|---|---|---|---|
| Pythia 8 | 0.76 | **0.38** [0.27, 0.58] | 0.25 | 0.25 | 0.00 | +0.13 [0.09, 0.20] | 0.32 / 0.05 |
| Gemma 5 | 0.39 | **0.80** [0.51, 1.82] | 0.31 | 0.22 | 0.00 | +0.49 [0.26, 1.16] | 0.48 / 0.32 |
| OLMo 9 | 0.53 | **0.21** [0.14, 0.39] | 0.14 | 0.14 | 0.00 | +0.07 [0.05, 0.13] | 0.15 / 0.06 |

- **MA1, MA2 and MA3 hold in all three models.** Setting the v2 coordinate at the verb to its mean removes 0.38 /
  0.80 / 0.21 of the natural passive *by* gap; random directions remove 0. The gap depends more on v2's coordinate than
  on the shuffled-label comparator's.
- **Pythia replicates the 64-pair number:** 0.38 here vs 0.40 [0.27, 0.76] there.
- **Most of the removal is the bad passive gaining *by*** (Pythia 0.32 of 0.38, OLMo 0.15 of 0.21). This is the same
  asymmetry as the coordinate swap (C_b 0.46 vs C_g 0.14) and LEACE's suppression reading. Gemma's is split more
  evenly. Its G is small (0.39), so its share CIs are wide; the upper ends above 1 are an artefact of the small
  denominator.
- **Second site (descriptive):** Pythia 12: 0.35; u_md is equal to v2 there (0.34). Gemma 8: 0.89; u_md 1.14.
  OLMo 11: 0.14. The comparator stays below v2 at every second site.
- **Lemma-fresh (descriptive):** Pythia 0.31, OLMo 0.17, Gemma uninformative (G's CI includes 0).
- **Wording (declared):** "Setting the v2 coordinate at the verb to its mean removes S of the model's natural passive
  *by* gap (random directions 0)." Never "the gap is carried by v2". S is not an upper bound, and redundant coding is
  possible.

## DP. The direct write is common to frames; the frame difference comes from the components

Bad bases. Per (pair, slot), the same fold, held-out donors and donor subjects in every frame (Δc identical across
frames: Pythia 10.0, Gemma 82.0, OLMo −3.0). Nats of log P(*by*).

| model | frame | natural T − I *by* gap | D (full edit) | Dr (direct) | Dc (components) | ΔP(*by*) (abs.) |
|---|---|---|---|---|---|---|
| Pythia 8 | passive | +0.73 | **+0.78** | +0.47 | +0.30 | **+0.059** |
| | OR | +0.15 (ns) | +0.38 | +0.59 | −0.21 | −0.001 |
| | TC | −0.08 (ns) | +0.16 | +0.60 | −0.44 | −0.002 |
| | active | −1.08 | **−0.54** | +0.43 | −0.96 | −0.002 |
| Gemma 5 | passive | +0.43 | **+0.49** | +0.05 | +0.44 | **+0.052** |
| | OR | +0.15 (ns) | +0.42 | +0.05 | +0.37 | −0.001 |
| | TC | +0.24 | +0.35 | +0.06 | +0.29 | +0.002 |
| | active | −1.23 | **−1.65** | +0.05 | −1.70 | −0.003 |
| OLMo 9 | passive | +0.55 | **+0.47** | +0.11 | +0.36 | **+0.046** |
| | OR | −0.18 (ns) | +0.03 (ns) | +0.13 | −0.10 | −0.005 |
| | TC | +0.11 (ns) | +0.17 | +0.11 | +0.06 | −0.001 |
| | active | −1.26 | **−0.58** | +0.07 | −0.64 | −0.003 |

- **DP1: "direct contribution common to frames" in all three models.** Dr(F) − 0.5 · Dr(passive) is above 0 in every
  frame, and no frame reverses.
  - Size: in Pythia the direct write is large (0.43–0.60 nats; 0.61 of the passive D, as in B1). In OLMo it is small
    (0.07–0.13; 0.23) and in Gemma very small (0.05; 0.10).
  - What it writes: the direct part raises the object readout more than *by* in every frame (Pythia +0.74–0.99 on O;
    OLMo +0.57–0.70; Gemma +0.09–0.11) and lowers log Z everywhere (Δlogit(*by*) is +0.13–0.16 in Pythia and
    negative in Gemma and OLMo).
  - So it is not a write to the *by* token. It is the coordinate's generic push away from the intransitive
    continuation, which is what v2 was trained to move; *by* gains partly because its competitors lose. Gemini's
    worry ("a voice-blind write to W_U[by]") does not hold in that form.
- **The frame dependence is in the components (Dc).** In Pythia they add to the direct write in passives (+0.30) and
  cancel it elsewhere (−0.21 OR, −0.44 TC, −0.96 active). In Gemma and OLMo, almost the whole effect and its frame
  dependence are in the components.
- **DP2, per frame:**
  - **Actives:** the edit lowers *by* in every model (−0.54 / −1.65 / −0.58), the same sign as the natural T − I gap
    (−1.08 / −1.23 / −1.26). It raises O by about the natural object gap (Pythia 2.19 vs 2.23; Gemma 2.52 vs 2.16;
    OLMo 2.37 vs 2.29). Not positive, not within the margin; larger in passives.
  - **OR / TC:** "a push outside passives" in log units in Pythia (+0.38 / +0.16) and Gemma (+0.42 / +0.35), and in
    OLMo TC (+0.17; OR +0.03 ns). Here the natural *by* gap is not detectable, except Gemma TC +0.24. None is within
    ±0.2 G.
  - **Larger in passives:** yes in every frame and model except Gemma OR (E +0.07 [−0.13, 0.27]).
- **In probability units, the *by* effect is passive-specific.** ΔP(*by*) is +0.046–0.059 in passives and between
  −0.005 and +0.002 in every other frame and model. Outside passives P(*by*) is below 1% (0.003–0.011 vs 0.07–0.12 in
  passives). The log-unit push there is mostly a relative change on a tiny probability, positive on 53–72% of keys,
  with the mean probability change near 0.

## What this does to the paper

1. **§4 gets its coordinate-level number in all three models.**
   - Mean ablation removes 0.38 / 0.80 / 0.21 of the natural passive *by* gap, against 0 for random directions. The
     gap depends more on v2 than on the comparator.
   - Beside LEACE (all linear class information removed, 0.53 / 0.83 / 0.57), the single coordinate already accounts
     for a large part in Pythia and Gemma.
2. **C2 wording, decided by DP2.**
   - The edit's *by* effect is "larger in passives than in OR / TC" (except Gemma OR). It also moves log P(*by*) a
     little in OR / TC, where the natural gap is not detectable. §3 gives D(OR), D(TC) beside the passive number, plus
     one sentence that in probability terms the change outside passives is ≈ 0.
   - Actives are the clean contrast: the same edit lowers *by* and raises the object, matching the natural T − I signs.
     "Construction-appropriate" can be said of passives vs actives. For OR / TC, the wording is "larger in passives".
3. **C4 gets its frame link back, at the component level.**
   - In Pythia, the coordinate's direct write is the same in every frame. The components at the participle add to it
     in passives and cancel it in OR / TC / actives.
   - So the context dependence of §3 is produced by the components reading the edited state in context. It is not
     produced by the neurons alone: they mediate part of the passive edit, and NM1 / NM2 still fail.
   - Gemma and OLMo say the same with an even smaller direct share.
   - This replaces the Nov 30 outline sentence "most of the edit's *by* effect skips the components" as the reason C4
     does not explain the frame differences. The residual-only 0.58 is a frame-general push; the frame differences
     are in Dc.
