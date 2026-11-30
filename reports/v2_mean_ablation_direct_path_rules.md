# v2 mean ablation on the expanded set, and the direct-path check (declared Nov 30, before any run)

**Why.** These come from independent Codex and Gemini reads of the C1 controls and phase 1b (Nov 30).
- **Mean ablation (MA).** The paper's best "how much of the model's own passive *by* preference depends on the
  coordinate" number is the Pythia v2 mean ablation. It removes 0.40 [0.27, 0.76] of the natural gap at site 8, but
  that is on the earlier 64-pair set (`reports/pythia/v2/das_direction_check.md` §3; u_md 0.27, random 0.00). The paper
  reports only the expanded held-out set, so MA reruns the ablation there in all three models. It adds the
  shuffled-label comparator, which asks whether the natural gap depends on v2's coordinate more than on a nearby trained
  one (Codex's specificity question).
- **Direct path (DP).** B1 found that 0.58 of the Pythia edit's *by* effect survives with every attention and MLP output
  at the participle clamped. The surviving part is the edited coordinate carried by the residual stream to the
  unembedding. If that write raises *by* whatever the frame, part of C1's passive transfer is a push that is not
  specific to passives. Stored runs already show the edit raising *by* on bad object-relative and tough-construction
  bases, where the natural T − I *by* gap is not detectable: Pythia 8 +0.38 / +0.18, Gemma 5 +0.40 / +0.32, OLMo 9
  +0.07 / +0.17 nats, against passive D of 0.78 / 0.49 / 0.46. DP measures, in four frames with the same donors, how
  much of the edit's *by* effect is the direct write and how much the components at the participle add or remove.

Nothing below has been run on these keys. Instruments, plans, folds and populations are reused unchanged.

## Part MA. Mean ablation of the coordinate (Pythia, Gemma, OLMo)

**Population.** The eval plain pairs of the expanded set (89), with every context of each pair (≈ 125 items per
pair). Each item has a good passive (T verb) and a bad passive (I verb). Eval new plain and lemma-fresh are
descriptive.

**Instruments**, at the first two rule sites (Pythia 8, 12; Gemma 5, 8; OLMo 9, 11):
- v2: `results/{m}/das_v2/final_strict_site{s}` (sha256 equal to the passive run's `run_meta.json`);
- the shuffled-label comparator: `results/{m}/das_v2/c1_controls/bases/shuffled_site{s}` (sha256 equal to its
  `control_meta.json`);
- u_md: `results/{m}/expanded_eval/umd_bases/umd_site{s}` (fit without DAS optimization);
- random directions: `random_{0,1,2}_site{s}` of the C1 controls, at the first rule site only.

**Ablation.**
- Each basis u is keyed by (split, fold). μ(u) is the mean of h·u over all good and bad prompts of the eval plain items
  at that site.
- Every item's good and bad prompts are ablated under the basis of each split, using the item's fold from the plan:
  h ← h + (μ − h·u) u at the verb's last token. Readouts at the last token: *by*, O, M and ".".
- Per item, each readout is averaged over the 3 splits. The reference is the zero-basis forward in the same batches
  ("none"), as in the 64-pair check.
- Model dtypes and BOS settings are those of the passive run (bf16, `model_arch` defaults).

**Quantities** (eval plain; one set of joint draws per site, as in C1: contexts, pairs within band, seed 17, 2,000
draws):
- the natural gap G = good − bad *by*;
- the share removed, S(u) = 1 − G_abl(u) / G;
- its two sides: the bad passive's *by* change, Δbad / G, and the good passive's, −Δgood / G (S = Δbad / G − Δgood / G);
- paired differences S(v2) − S(control).

**Declared** (each model, first rule site, *by*, eval plain):
- **Gate:** lo95(G) > 0. If it fails, no decision for that model.
- **MA1:** lo95(S(v2)) > 0.
- **MA2:** for each random draw j, lo95(S(v2) − S(random_j)) > 0.
- **MA3** (v2 vs the comparator; a comparison, with wording both ways):
  - lo95(S(v2) − S(shuf)) > 0: "the natural gap depends more on v2's coordinate than on the comparator's";
  - hi95 < 0: "less";
  - otherwise: "not distinguished from the comparator's".

**Descriptive:** u_md; the second rule site; the O and "." readouts; the side split; eval new plain and lemma-fresh;
Pythia's expanded number beside the 64-pair 0.40 (different items, different μ population).

**Wording.**
- MA1 + MA2 hold: "Setting the v2 coordinate at the verb to its mean removes S [CI] of the model's natural passive
  *by* gap (random directions ≤ R)."
- If MA1 fails: "Mean-ablating the coordinate does not detectably reduce the natural gap" in that model, and §4 says
  so.
- Never "the model uses v2" or "the gap is carried by v2". Mean ablation removes the coordinate's variation, not
  information the model may hold elsewhere (LEACE is the instrument for that). A small S is compatible with redundant
  coding, and S is not an upper bound.

**Checks** (fail closed: any failure writes INVALID and no decision):
- identity ablation, with μ replaced by each prompt's own projection: max |Δ| of every readout against the zero-basis
  forward of the same batch ≤ 0.1 nats (the C1 tolerance; bf16 batching);
- the zero-basis readouts against the stored `passive_rule/natural.parquet`: median |Δ *by*| ≤ 0.05 (bf16 batch
  composition differs; B2's fp32-vs-bf16 median was 0.043), and the population G difference ≤ 0.01 nats;
- the sha256 of every basis file as above; the fold check of `run_passive_test.site_bases`; unit norms within 1e-4;
- every expected instrument × site present; every row finite.

## Part DP. Direct path vs components, four frames (Pythia 8, Gemma 5, OLMo 9; v2)

**Frames** (bad bases, i.e. the intransitive verb, eval plain pairs):
- passive "The N was V-ed" (the passive plan's items);
- object relative "The N that NAME V-ed" (OR) and tough construction "The N is easy to V" (TC), from the
  construction plan's items;
- active "SUBJ has V-ed", from the construction prompts' actives of the pair's intransitive lemma.

**Keys.**
- Per pair and frame: 8 contexts, sampled without replacement (seed 17). Actives use all 7 subjects.
- All 29 DAS donor pairs. For each (base, donor pair), one subject is drawn (seed 17, the same rule in every frame).
  The T donor and the I donor are that donor pair's active prompts with that subject.
- Basis: v2's split-0 basis with the base item's fold from its frame's plan. For actives, the fold is the pair's
  modal split-0 fold in the passive plan.
- Every eval pair is held out from every fold.

**Conditions per key:**
- TT and II: the full interchange edit with the T and the I donor;
- R_I: the residual-only version. The final-norm input at the anchor is II's plus δ, where δ = s8_T − s8_I is the
  difference of the edited site states, a multiple of the basis vector. This equals TT with every attention and MLP
  output at the anchor, from the site's layer on, set to II's values (B1's T<-I:all). With every such output clamped,
  only the residual stream carries the edit.
- R_T (T-referenced): TT's final-norm input minus δ.
- Unedited bases, and the natural T − I *by* gap of each frame (good − bad for passive, OR and TC; the transitive
  minus the intransitive lemma's active, same subject, for actives).
- fp32 throughout. Logits are computed from the final norm and the model's own output embedding.

**Quantities** (eval plain; pair and donor-pair cluster bootstrap, contexts averaged within pair, seed 17, 2,000 draws,
shared by all frames):
- D(F) = TT − II on log P(" by");
- the direct part, Dr(F) = R_I − II;
- the component part, Dc(F) = D(F) − Dr(F);
- the split of the direct part into Δlogit(by) − Δlog Z;
- the natural gap g(F);
- ratios to passive: r(F) = Dr(F) / Dr(passive) and q(F) = D(F) / D(passive);
- the passive excess E(F) = D(passive) − D(F).
- Readouts: *by*, and O for actives (where the natural T − I contrast is the object).

**Declared** (each model, *by*, the three non-passive frames F):
- **DP1** (is the direct write common to frames?):
  - lo95(r(F)) > 0.5 for every F: "the coordinate's direct contribution raises *by* in every frame tested, at r(F) of
    its passive size";
  - hi95(r(F)) < 0.5 for every F: "the direct contribution is largely specific to passive contexts";
  - otherwise: report r(F) per frame, with no summary sentence.
- **DP2** (is the full edit's *by* push passive-specific?), per frame:
  - "no detectable push outside passives" in F if the 95% CI of D(F) lies within ±0.2 · G(passive) (the audited *by*
    margin);
  - "a push outside passives" if lo95(D(F)) > 0;
  - E(F) with its CI in either case.
- **C1 / C2 wording that follows:**
  - DP2 finds a push in any frame: the passive *by* transfer is "larger in passives than in F by E(F)" but not "passive
    specific", and §3 gives D(F) beside the passive number;
  - DP2 finds no push in every frame: §3 may say the *by* effect is specific to passives among the frames tested.

**Descriptive:** the Δlogit / Δlog Z split; R_T; Dc(F) by frame (whether the components gate the direct write); D(O)
in actives; the final-norm scale per frame.

**Checks** (fail closed):
- R_I equals a real clamped forward (every attention and MLP output added to the residual at the anchor, from the
  site's layer on, set to II's) on the first 256 keys of each frame: max |Δ log P(by)| ≤ 1e-3. The clamp points are
  Pythia `attention.dense` and `mlp` (parallel residual), and Gemma / OLMo `post_attention_layernorm` and
  `post_feedforward_layernorm`.
- The computed head reproduces the model's own logits for II: max |Δ log P(by)| ≤ 1e-4.
- Self-patch (each base's own site state as donor) leaves log P(by) unchanged: max |Δ| ≤ 1e-4.
- Unedited passive prompts against the stored natural run (bf16 there): the mean good − bad *by* gap over the sampled
  passive items differs by ≤ 0.01 nats (B2: 5e-5). The per-prompt median |Δ| is reported (dtype differs; B2 0.043).
- Every key finite.

## Forking paths, disclosed
- MA's μ population (eval plain good + bad prompts) differs from the 64-pair check's (that set's primary prompts). Both
  are "the frame's items".
- DP's 0.5 threshold for r(F) and the ±0.2 G margin are set here; 0.2 G is the audited *by* margin of C1.
- DP uses its own donors (the same rule in every frame), not the passive plan's. So its D(passive) is close to, but not
  identical to, C1's D.
- The OR / TC *by* numbers that motivated DP were read before these rules (stored runs). DP's frames and keys are new
  forward passes.

## Amendments (Nov 30, after Codex's pre-run review; before any full run)
A 3-pair smoke per model had run to test the code. Its tables (3 pairs, CIs undefined or wide) were seen and are not
evidence. Changes:
- **DP donors are held out from the basis, as in the passive plan.** The declared keys used all 29 DAS donor pairs
  under an arbitrary fold, so some donors were training pairs of the basis. Now, per (pair, slot j):
  - one fold f: the das_pair's split-0 fold for the 8 fold-protected pairs, otherwise drawn;
  - the donor pairs are the DAS pairs held out in fold f, minus the pair's own das_pair;
  - one donor subject per donor pair.
  Slot j of every frame gets the same fold, donors and subjects, so the injected edits match across frames; only the
  base context differs. Gemma has 28 DAS pairs, not 29.
- **The DP bootstrap is presence-weighted** over each pair's held-out donor pairs.
- **The DP real-clamp check** runs on 256 random keys per frame, covering every length and fold, not the shortest
  ones. It also checks the final-norm input directly: max |x_clamp − (x_II + δ)| / max |δ| ≤ 1e-3.
- **DP1** is gated on lo95(Dr(passive)) > 0 and tests Dr(F) − 0.5 · Dr(passive) on joint draws, in place of the ratio
  CI. Frames whose direct part reverses sign (hi95(Dr(F)) < 0) are listed.
- **DP2** reports three things separately per frame:
  - positive: lo95(D(F)) > 0;
  - within ±0.2 G(passive);
  - larger in passives: lo95(E(F)) > 0.
  §3 says "larger in passives" only on the third. The C1 / C2 wording rules above apply with these.
- **DP reports** P(by) baselines (unedited and under II) and absolute probability changes beside the nats. The
  stored-gap check uses one row per pair and context, and the v2 bases' sha256 must equal the passive run's.
- **MA's μ** weights each item's good and bad prompt once (occurrences), not each unique string.
- **MA's fail-closed checks** now also cover:
  - exact coverage of every row under every instrument × site;
  - finite stored joins;
  - u_md's sha256 against its stored passive run;
  - the achieved coordinate after ablation, read at the next layer's input: mean bias within 0.05 sd of h·u.
- **Second smoke (same day, after the amendments above):** the final-norm input check measured against max |δ|
  failed in Gemma: 1.7e-3, while log P(by) agreed to 5e-6 nats. Gemma's residual stream has very large coordinates,
  so fp32 rounding is large relative to δ. The check is now max |x_clamp − (x_II + δ)| / max |x_II| ≤ 1e-5. The
  δ-relative number is still reported, and the log P(by) check stays at 1e-3. Pythia's stored-gap checks missed by
  ≈ 0.04 nats on 12–24 smoke items. The per-prompt differences are bf16 noise, about 1σ of the smoke mean, and the
  tolerances are unchanged: the full run decides them.
