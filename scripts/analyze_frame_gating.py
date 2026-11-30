#!/usr/bin/env python3
"""Readers of the coordinate in each construction, analysis (reports/graded_gating_scale_rules.md, FG, revised).

Own readout per frame: passive by, active O, OR L_OR, TC L_TC. Pair means, bootstrap over pairs (2,000, seed 17).
FG1 per frame (half B): sigma_F = 1 - D_S / D with S = S_4(F), vs the mean of 50 random 4-sets.
FG-shared: S_4(shared) in every frame. FG2 per frame (half B): natural swap c_F = (g - g_S) / g, own S_4(F) vs random.
FG-MA per frame (both halves): mean ablation of the v2 coordinate, S_F = 1 - g_abl / g, vs 3 random directions.
Descriptive: the cross-frame matrix of sigma (set selected on F', evaluated on F), the direct part (all 32 clamped)
on each frame's own readout, singles, heads and attention. Checks fail closed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FRAMES = ("passive", "active", "OR", "TC")
OWN = {"passive": "by", "active": "O", "OR": "LOR", "TC": "LTC"}
AUX = {" was", " has", " have", " is"}


def ci(x):
    d = x[1:]
    return {"est": float(x[0]), "lo95": float(np.nanpercentile(d, 2.5)), "hi95": float(np.nanpercentile(d, 97.5))}


def main(a):
    run = Path(a.run_dir)
    meta = json.loads((run / "meta.json").read_text())
    sel = json.loads((run / "selection.json").read_text())
    sets = sel["sets"]
    S1, J, N = (pd.read_parquet(run / f"{n}.parquet") for n in ("singles", "joint", "natural"))
    dp = pd.read_parquet(a.dp_keys)
    checks, bad = dict(meta["checks"]), []
    if not checks.get("keys_equal_dp"):
        bad.append("keys differ from DP's")
    em = max(float(np.nanmax(np.abs(J[f"empty|{r}"] - J[f"TT|{r}"]))) for r in OWN.values())
    checks["empty_vs_TT_max"] = em
    if not em <= 1e-3:  # amended from 1e-4 (fp32 batch composition; see the rules' amendments)
        bad.append("empty set != TT")
    key = ["frame", "pair_id", "slot", "context_id", "donor_pair"]
    m = J.merge(dp[key + ["RI_by", "II_by"]], on=key)
    assert len(m) == len(J)
    checks["all_vs_dp_Dr_max"] = float(np.nanmax(np.abs((m["all|by"] - m["II|by"]) - (m.RI_by - m.II_by))))
    if not checks["all_vs_dp_Dr_max"] <= 1e-3:
        bad.append("all-32 clamp != DP residual-only")
    nm = N.merge(dp.drop_duplicates(["frame", "pair_id", "context_id"])[["frame", "pair_id", "context_id", "good_by", "nat_by"]],
                 on=["frame", "pair_id", "context_id"])
    checks["natural_vs_dp_max"] = float(max(np.abs(nm["T|by"] - nm.good_by).max(), np.abs(nm["I|by"] - nm.nat_by).max()))
    if not checks["natural_vs_dp_max"] <= 1e-4:
        bad.append("natural readouts != DP's")
    if not checks.get("finite_singles"):
        bad.append("non-finite singles")
    if meta["args"].get("max_pairs"):
        bad.append("smoke run: no decision")
    for nm_, df in (("joint", J), ("natural", N)):
        cols = [c for c in df.columns if "|" in c]
        sub = df[df.half == 1][cols] if nm_ == "natural" else df[cols]
        if not np.isfinite(sub.to_numpy(float)).all():
            bad.append(f"non-finite {nm_} rows")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if bad:
        (out / "frame_gating_decisions.json").write_text(json.dumps({"INVALID": bad, "checks": checks}, indent=1) + "\n")
        Path(a.report).write_text(f"# Readers per construction\n\nINVALID: {bad}\n\nChecks: {json.dumps(checks)}\n")
        raise SystemExit(f"INVALID: {bad}")

    rng = np.random.default_rng(a.seed)
    pairsB = sorted(J.pair_id.unique())
    pairsAll = sorted(N.pair_id.unique())
    WB = np.vstack([np.ones(len(pairsB)), rng.multinomial(len(pairsB), np.full(len(pairsB), 1 / len(pairsB)), size=a.n_boot)])
    WA = np.vstack([np.ones(len(pairsAll)), rng.multinomial(len(pairsAll), np.full(len(pairsAll), 1 / len(pairsAll)), size=a.n_boot)])

    def stat(df, frame, values, pairs, W):
        g = values[df.frame == frame].groupby(df.pair_id[df.frame == frame]).mean().reindex(pairs).to_numpy()
        ok = ~np.isnan(g)
        return (W[:, ok] @ g[ok]) / W[:, ok].sum(1)

    rand = [s for s in sets if s.startswith("rand")]
    res = {"FG1": {}, "FG2": {}, "FGMA": {}, "cross": {}, "direct": {}}
    dec = {"checks": checks, "S4": {f: sets[f"top4_{f}"] for f in FRAMES}, "S4_shared": sets["top4_shared"]}
    for f in FRAMES:
        rd = OWN[f]
        D = stat(J, f, J[f"TT|{rd}"] - J[f"II|{rd}"], pairsB, WB)
        sig = lambda s: 1 - stat(J, f, J[f"{s}|{rd}"] - J[f"II|{rd}"], pairsB, WB) / D
        sr = np.nanmean(np.stack([sig(s) for s in rand]), 0)
        own, sh = sig(f"top4_{f}"), sig("top4_shared")
        res["FG1"][f] = {"readout": rd, "D": ci(D), "sigma_own": ci(own), "sigma_rand": ci(sr), "own_minus_rand": ci(own - sr),
                         "sigma_shared": ci(sh), "shared_minus_rand": ci(sh - sr),
                         **{f"sigma_top{k}": ci(sig(f"top{k}_{f}")) for k in (1, 2, 8)}, "sigma_all": ci(sig("all"))}
        res["cross"][f] = {f2: ci(sig(f"top4_{f2}"))["est"] for f2 in FRAMES}
        res["direct"][f] = ci(stat(J, f, J[f"all|{rd}"] - J[f"II|{rd}"], pairsB, WB))
        # FG2: natural swap, half B
        NB = N[N.half == 1]
        g = stat(NB, f, NB[f"T|{rd}"] - NB[f"I|{rd}"], pairsB, WB)
        cc = lambda s: (g - stat(NB, f, NB[f"T<-I:{s}|{rd}"] - NB[f"I|{rd}"], pairsB, WB)) / g
        cr = np.nanmean(np.stack([cc(s) for s in rand]), 0)
        co, cs = cc(f"top4_{f}"), cc("top4_shared")
        res["FG2"][f] = {"g": ci(g), "c_own": ci(co), "c_rand": ci(cr), "own_minus_rand": ci(co - cr), "c_shared": ci(cs),
                         "shared_minus_rand": ci(cs - cr), "c_all": ci(cc("all")),
                         "restore_own": ci(stat(NB, f, NB[f"I<-T:own|{rd}"] - NB[f"I|{rd}"], pairsB, WB) / g)}
        # FG-MA: both halves
        gA = stat(N, f, N[f"T|{rd}"] - N[f"I|{rd}"], pairsAll, WA)
        Sm = {inst: 1 - stat(N, f, N[f"abl_{inst}_T|{rd}"] - N[f"abl_{inst}_I|{rd}"], pairsAll, WA) / gA
              for inst in ["v2"] + [f"random_{j}" for j in range(3)]}
        res["FGMA"][f] = {"g": ci(gA), "S_v2": ci(Sm["v2"]), **{f"S_random_{j}": ci(Sm[f"random_{j}"]) for j in range(3)},
                          **{f"v2_minus_random_{j}": ci(Sm["v2"] - Sm[f"random_{j}"]) for j in range(3)}}
    dec["gate_selection_D_halfA_positive"] = {f: bool(sel["D_halfA"][f] > 0) for f in FRAMES}
    dec["gate_D_halfB"] = {f: bool(res["FG1"][f]["D"]["lo95"] > 0) for f in FRAMES}
    dec["gate_g_halfB"] = {f: bool(res["FG2"][f]["g"]["lo95"] > 0) for f in FRAMES}
    gA = all(dec["gate_selection_D_halfA_positive"].values())
    dec["FG1_carries_beyond_random"] = {f: bool(gA and dec["gate_D_halfB"][f] and res["FG1"][f]["sigma_own"]["lo95"] > 0
                                                and res["FG1"][f]["own_minus_rand"]["lo95"] > 0) for f in FRAMES}
    dec["FG1_most"] = {f: bool(dec["FG1_carries_beyond_random"][f] and res["FG1"][f]["sigma_own"]["lo95"] > 0.5) for f in FRAMES}
    dec["FG_shared_reader"] = ("shared set of readers" if gA and all(dec["gate_D_halfB"][f] and res["FG1"][f]["sigma_shared"]["lo95"] > 0
                                                                     and res["FG1"][f]["shared_minus_rand"]["lo95"] > 0 for f in FRAMES)
                               else "sharing unresolved")
    dec["FG2"] = {f: bool(dec["gate_g_halfB"][f] and res["FG2"][f]["c_own"]["lo95"] > 0 and res["FG2"][f]["own_minus_rand"]["lo95"] > 0)
                  for f in FRAMES}
    dec["FG2_edit_reader"] = {f: bool(dec["FG2"][f] and dec["FG1_carries_beyond_random"][f]) for f in FRAMES}
    dec["FGMA"] = {f: bool(res["FGMA"][f]["g"]["lo95"] > 0 and res["FGMA"][f]["S_v2"]["lo95"] > 0 and
                           all(res["FGMA"][f][f"v2_minus_random_{j}"]["lo95"] > 0 for j in range(3))) for f in FRAMES}
    (out / "frame_gating_decisions.json").write_text(json.dumps({**dec, "results": res}, indent=1) + "\n")
    # singles, half B (descriptive)
    Bs = S1[S1.half == 1]
    comps = sorted(sel["mean_share"], key=lambda c: -sel["mean_share"][c])
    srow = []
    for c in comps:
        r = {"component": c, "mean_share_halfA": sel["mean_share"][c]}
        for f in FRAMES:
            rd = OWN[f]
            v = (Bs[f"TT|{rd}"] - Bs[f"II|{rd}"]) - (Bs[f"{c}|{rd}"] - Bs[f"II|{rd}"])
            r[f] = float(v[Bs.frame == f].groupby(Bs.pair_id[Bs.frame == f]).mean().mean())
        srow.append(r)
    ST = pd.DataFrame(srow)
    ST.to_csv(out / "singles_halfB.csv", index=False)
    # heads (descriptive): rank on half A per frame by m_h on the own readout, report half B
    H = pd.read_parquet(run / "heads.parquet")
    hcols = sorted({c.split("|")[0] for c in H.columns if c.startswith("attn") and ".h" in c})
    hrow = []
    for c in hcols:
        r = {"head": c}
        for f in FRAMES:
            rd = OWN[f]
            v = (H[f"TT|{rd}"] - H[f"II|{rd}"]) - (H[f"{c}|{rd}"] - H[f"II|{rd}"])
            for hv, tag in ((0, "A"), (1, "B")):
                mk = (H.frame == f) & (H.half == hv)
                r[f"{f}_{tag}"] = float(v[mk].groupby(H.pair_id[mk]).mean().mean())
        hrow.append(r)
    HT = pd.DataFrame(hrow)
    if len(HT):
        HT.to_csv(out / "heads.csv", index=False)
    att = []
    AT = pd.read_parquet(run / "attention.parquet") if (run / "attention.parquet").exists() else pd.DataFrame()
    tops = set()
    for f in FRAMES:
        if len(HT):
            tops |= set(HT.sort_values(f"{f}_A", ascending=False).head(3)["head"].tolist())
    for r in AT.itertuples():
        nm_ = f"attn{r.layer}.h{r.head}"
        if nm_ not in tops:
            continue
        toks, w = json.loads(r.tokens), np.array(json.loads(r.weights))
        role = {"first": float(w[0]), "aux": 0.0, "that": 0.0, "to/easy": 0.0, "verb (incl. self)": 0.0, "other": 0.0}
        iaux = next((i for i, t in enumerate(toks) if t in AUX), None)
        ithat = next((i for i, t in enumerate(toks) if t == " that"), None)
        vstart = (iaux + 1) if iaux is not None else len(toks) - 1
        if r.frame == "OR" and ithat is not None:
            vstart = ithat + 2
        if r.frame == "TC":
            vstart = next((i + 1 for i, t in enumerate(toks) if t == " to"), len(toks) - 1)
        for i, t in enumerate(toks[1:], start=1):
            k = ("aux" if t in AUX else "that" if t == " that" else "to/easy" if t in (" to", " easy")
                 else "verb (incl. self)" if i >= vstart else "other")
            role[k] += w[i]
        att.append({"head": nm_, "frame": r.frame, **role})
    AT2 = pd.DataFrame(att).groupby(["head", "frame"]).mean().round(3).reset_index() if att else pd.DataFrame()
    fm = lambda q: f"{q['est']:+.2f} [{q['lo95']:+.2f}, {q['hi95']:+.2f}]"
    L = ["# Readers of the coordinate in each construction (Pythia, v2, site 8)", "",
         "Rules: `reports/graded_gating_scale_rules.md` (FG, revised). Own readout per frame: passive *by*, active O, OR "
         "L_OR (MAIN − PREP), TC L_TC (END − PREP). Half A selects, half B evaluates (FG-MA: both halves).", "",
         f"Checks: {json.dumps(checks)}", "",
         "**S_4 per frame (half A):** " + "; ".join(f"{f} {sets[f'top4_{f}']}" for f in FRAMES) +
         f"; shared {sets['top4_shared']}", "",
         "| frame | D (own readout) | direct part (all 32 clamped) | σ own S_4 | σ random 4-sets | own − random | σ shared S_4 | "
         "natural g | natural share, own S_4 | own − random | restoring | mean ablation S (v2) | random S (3) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in FRAMES:
        a1, a2, a3 = res["FG1"][f], res["FG2"][f], res["FGMA"][f]
        L.append(f"| {f} ({a1['readout']}) | {fm(a1['D'])} | {fm(res['direct'][f])} | {fm(a1['sigma_own'])} | "
                 f"{fm(a1['sigma_rand'])} | {fm(a1['own_minus_rand'])} | {fm(a1['sigma_shared'])} | {fm(a2['g'])} | "
                 f"{fm(a2['c_own'])} | {fm(a2['own_minus_rand'])} | {fm(a2['restore_own'])} | {fm(a3['S_v2'])} | "
                 + ", ".join(f"{a3[f'S_random_{j}']['est']:+.2f}" for j in range(3)) + " |")
    L += ["", "Cross-frame σ (rows: evaluated frame; columns: frame the S_4 was selected on):", "",
          "| | " + " | ".join(FRAMES) + " |", "|---" * (len(FRAMES) + 1) + "|"]
    for f in FRAMES:
        L.append(f"| {f} | " + " | ".join(f"{res['cross'][f][f2]:+.2f}" for f2 in FRAMES) + " |")
    L += ["", f"**Declared:** {json.dumps({k: v for k, v in dec.items() if k != 'checks'})}", "",
          "## Single components, half B (m_c on each frame's own readout; ranked by mean share on half A)", "",
          "| component | mean share (A) | " + " | ".join(FRAMES) + " |", "|---" * (len(FRAMES) + 2) + "|"]
    for r in ST.head(14).to_dict("records"):
        L.append(f"| {r['component']} | {r['mean_share_halfA']:+.3f} | " + " | ".join(f"{r[f]:+.3f}" for f in FRAMES) + " |")
    if len(HT):
        L += ["", "## Heads (descriptive; m_h on the own readout, half A / half B)", "",
              "| head | " + " | ".join(FRAMES) + " |", "|---" * (len(FRAMES) + 1) + "|"]
        HT["mx"] = HT[[f"{f}_A" for f in FRAMES]].abs().max(1)
        for r in HT.sort_values("mx", ascending=False).head(10).to_dict("records"):
            L.append(f"| {r['head']} | " + " | ".join(f"{r[f + '_A']:+.3f} / {r[f + '_B']:+.3f}" for f in FRAMES) + " |")
    if len(AT2):
        L += ["", "Attention from the participle (natural half-B bases), mean weight by token role:", "",
              "| head | frame | first | aux | that | to / easy | verb (incl. self) | other |", "|---|---|---|---|---|---|---|---|"]
        for r in AT2.to_dict("records"):
            L.append(f"| {r['head']} | {r['frame']} | {r['first']} | {r['aux']} | {r['that']} | {r['to/easy']} | "
                     f"{r['verb (incl. self)']} | {r['other']} |")
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--dp-keys", default="results/pythia/das_v2/direct_path/keys.parquet")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    main(ap.parse_args())
