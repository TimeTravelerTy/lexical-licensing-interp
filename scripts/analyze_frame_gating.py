#!/usr/bin/env python3
"""Frame gating, analysis (reports/graded_gating_scale_rules.md, FG).

Half-B pairs; key values averaged within pair, then over pairs; bootstrap over pairs (2,000 draws, seed 17).
FG1: sigma = 1 - E_S / E, E = D(passive) - D(active), for S_4 and 50 random 4-sets (OR / TC descriptive).
FG2: c(F) = (g - g_S) / g in passives and actives, S_4 vs random 4-sets. FG3 (descriptive): heads and attention.
Checks fail closed: keys equal DP's, empty set equals TT, all-32 joint clamp equals DP's residual-only Dr (1e-3),
natural readouts equal DP's (1e-4), finite.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

AUX = {" was", " has", " have", " is"}


def ci(x):
    d = x[1:]
    return {"est": float(x[0]), "lo95": float(np.nanpercentile(d, 2.5)), "hi95": float(np.nanpercentile(d, 97.5))}


def main(a):
    run = Path(a.run_dir)
    meta = json.loads((run / "meta.json").read_text())
    sel = json.loads((run / "selection.json").read_text())
    S1, J, N = (pd.read_parquet(run / f"{n}.parquet") for n in ("singles", "joint", "natural"))
    H = pd.read_parquet(run / "heads.parquet")
    dp = pd.read_parquet(a.dp_keys)
    checks, bad = dict(meta["checks"]), []
    if not checks.get("keys_equal_dp"):
        bad.append("keys differ from DP's")
    checks["empty_vs_TT_max"] = float(np.nanmax(np.abs(J.empty - J.TT)))
    if not checks["empty_vs_TT_max"] <= 1e-4:
        bad.append("empty set != TT")
    key = ["frame", "pair_id", "slot", "context_id", "donor_pair"]
    m = J.merge(dp[key + ["RI_by", "II_by", "good_by", "nat_by"]], on=key, suffixes=("", "_dp"))
    assert len(m) == len(J)
    checks["all_vs_dp_Dr_max"] = float(np.nanmax(np.abs((m["all"] - m.II) - (m.RI_by - m.II_by))))
    if not checks["all_vs_dp_Dr_max"] <= 1e-3:
        bad.append("all-32 clamp != DP residual-only")
    nm = N.merge(dp.drop_duplicates(["frame", "pair_id", "context_id"])[["frame", "pair_id", "context_id", "good_by", "nat_by"]],
                 on=["frame", "pair_id", "context_id"])
    checks["natural_vs_dp_max"] = float(max(np.abs(nm["T"] - nm.good_by).max(), np.abs(nm["I"] - nm.nat_by).max()))
    if not checks["natural_vs_dp_max"] <= 1e-4:
        bad.append("natural readouts != DP's")
    if not checks.get("finite_singles"):
        bad.append("non-finite singles")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if bad:
        (out / "frame_gating_decisions.json").write_text(json.dumps({"INVALID": bad, "checks": checks}, indent=1) + "\n")
        Path(a.report).write_text(f"# Frame gating\n\nINVALID: {bad}\n\nChecks: {json.dumps(checks)}\n")
        raise SystemExit(f"INVALID: {bad}")

    pairs = sorted(J.pair_id.unique())
    pix = {p: i for i, p in enumerate(pairs)}
    rng = np.random.default_rng(a.seed)
    W = np.vstack([np.ones(len(pairs)), rng.multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)), size=a.n_boot)])

    def stat(df, frame, col):
        """Population mean per draw of df[col] for one frame: pair means, pair-weighted."""
        g = df[df.frame == frame].groupby("pair_id")[col].mean().reindex(pairs).to_numpy()
        ok = ~np.isnan(g)
        return (W[:, ok] @ g[ok]) / W[:, ok].sum(1)

    sets = sel["sets"]
    rand = [s for s in sets if s.startswith("rand")]
    J = J.assign(D=J.TT - J.II, **{f"D_{s}": J[s] - J.II for s in sets if s in J})
    D = {f: stat(J, f, "D") for f in ("passive", "active", "OR", "TC")}
    E = D["passive"] - D["active"]
    res = {}

    def sigma(sname, other="active"):
        Es = stat(J, "passive", f"D_{sname}") - stat(J, other, f"D_{sname}")
        return 1 - Es / (D["passive"] - D[other])

    sg = {s: sigma(s) for s in ["top1", "top2", "top4", "top8", "all"] + rand}
    srand = np.nanmean(np.stack([sg[s] for s in rand]), 0)
    res["FG1"] = {"E": ci(E), "sigma_top4": ci(sg["top4"]), "sigma_rand_mean": ci(srand),
                  "sigma_top4_minus_rand": ci(sg["top4"] - srand),
                  **{f"sigma_{s}": ci(sg[s]) for s in ("top1", "top2", "top8", "all")},
                  "sigma_top4_OR": ci(sigma("top4", "OR")), "sigma_top4_TC": ci(sigma("top4", "TC"))}
    fg1 = res["FG1"]
    res["FG1_holds"] = bool(fg1["sigma_top4"]["lo95"] > 0.5 and fg1["sigma_top4_minus_rand"]["lo95"] > 0)
    res["FG1_beyond_random"] = bool(fg1["sigma_top4_minus_rand"]["lo95"] > 0)
    # FG2: natural swaps
    N = N.assign(g=N["T"] - N["I"], **{f"gS_{s}": N[f"T<-I:{s}"] - N["I"] for s in ["top4", "all"] + rand},
                 r_top4=N["I<-T:top4"] - N["I"])
    res["FG2"] = {}
    ok2 = True
    for f in ("passive", "active"):
        g = stat(N, f, "g")
        c = {s: (g - stat(N, f, f"gS_{s}")) / g for s in ["top4", "all"] + rand}
        cr = np.nanmean(np.stack([c[s] for s in rand]), 0)
        res["FG2"][f] = {"g": ci(g), "c_top4": ci(c["top4"]), "c_rand_mean": ci(cr), "c_top4_minus_rand": ci(c["top4"] - cr),
                         "c_all": ci(c["all"]), "restore_top4": ci(stat(N, f, "r_top4") / g)}
        ok2 &= res["FG2"][f]["c_top4"]["lo95"] > 0 and res["FG2"][f]["c_top4_minus_rand"]["lo95"] > 0
    res["FG2_holds"] = bool(ok2)
    # singles, half B (descriptive)
    Bs = S1[S1.half == 1]
    Bs = Bs.assign(D=Bs.TT - Bs.II)
    comp = [c for c in sel["rank"]]
    srow = []
    for c in comp:
        Bs[f"m_{c}"] = Bs.D - (Bs[c] - Bs.II)
        r = {"component": c, "gamma_halfA": sel["gamma"][c]}
        for f in ("passive", "active", "OR", "TC"):
            r[f] = ci(stat(Bs, f, f"m_{c}"))["est"]
        srow.append(r)
    ST = pd.DataFrame(srow)
    # heads (FG3): rank on half A by |m_h(passive) - m_h(active)|, report half B
    hcols = [c for c in H.columns if c.startswith("attn") and ".h" in c]
    hrow = []
    H = H.assign(D=H.TT - H.II)
    for c in hcols:
        H[f"m_{c}"] = H.D - (H[c] - H.II)
        mA = {f: H[(H.half == 0) & (H.frame == f)].groupby("pair_id")[f"m_{c}"].mean().mean() for f in ("passive", "active")}
        mB = {f: H[(H.half == 1) & (H.frame == f)].groupby("pair_id")[f"m_{c}"].mean().mean() for f in ("passive", "active")}
        hrow.append({"head": c, "gamma_halfA": abs(mA["passive"] - mA["active"]), "passive_B": mB["passive"], "active_B": mB["active"]})
    HT = pd.DataFrame(hrow).sort_values("gamma_halfA", ascending=False) if hrow else pd.DataFrame()
    # attention of the top heads: weight on token roles
    att = []
    if len(HT):
        AT = pd.read_parquet(run / "attention.parquet")
        top = HT.head(5).head.tolist()
        for r in AT.itertuples():
            nm_ = f"attn{r.layer}.h{r.head}"
            if nm_ not in top:
                continue
            toks, w = json.loads(r.tokens), np.array(json.loads(r.weights))
            role = {"aux": 0.0, "that": 0.0, "to/easy": 0.0, "first": float(w[0]), "verb (incl. self)": 0.0, "other": 0.0}
            iaux = next((i for i, t in enumerate(toks) if t in AUX), None)
            ithat = next((i for i, t in enumerate(toks) if t == " that"), None)
            vstart = (iaux + 1) if iaux is not None else (len(toks) - 1)
            if r.frame == "OR" and ithat is not None:
                vstart = ithat + 2
            if r.frame == "TC":
                vstart = next((i + 1 for i, t in enumerate(toks) if t == " to"), len(toks) - 1)
            for i, t in enumerate(toks):
                if i == 0:
                    continue
                if t in AUX:
                    role["aux"] += w[i]
                elif t == " that":
                    role["that"] += w[i]
                elif t in (" to", " easy"):
                    role["to/easy"] += w[i]
                elif i >= vstart:
                    role["verb (incl. self)"] += w[i]
                else:
                    role["other"] += w[i]
            att.append({"head": nm_, "frame": r.frame, **role})
    AT2 = pd.DataFrame(att).groupby(["head", "frame"]).mean().round(3).reset_index() if att else pd.DataFrame()
    dec = {"checks": checks, "top4": sets["top4"], **{k: v for k, v in res.items() if k.endswith("holds") or k == "FG1_beyond_random"}}
    (out / "frame_gating_decisions.json").write_text(json.dumps({**dec, "results": res}, indent=1) + "\n")
    ST.to_csv(out / "singles_halfB.csv", index=False)
    if len(HT):
        HT.to_csv(out / "heads.csv", index=False)
    f = lambda q: f"{q['est']:+.2f} [{q['lo95']:+.2f}, {q['hi95']:+.2f}]"
    L = ["# Frame gating in Pythia (v2, site 8)", "",
         "Rules: `reports/graded_gating_scale_rules.md` (FG). Half A selects, half B evaluates. Nats of log P(\" by\").", "",
         f"Checks: {json.dumps(checks)}", "", f"**Top 4 (half A, by |m_c(passive) − m_c(active)|):** {sets['top4']}", "",
         "## FG1. Share of the edit's passive − active difference carried by the set", "",
         f"- E = D(passive) − D(active) = {f(fg1['E'])}",
         f"- σ top4 {f(fg1['sigma_top4'])}; random 4-sets (mean) {f(fg1['sigma_rand_mean'])}; top4 − random {f(fg1['sigma_top4_minus_rand'])}",
         f"- σ top1 {f(fg1['sigma_top1'])}, top2 {f(fg1['sigma_top2'])}, top8 {f(fg1['sigma_top8'])}, all 32 {f(fg1['sigma_all'])}",
         f"- with OR / TC in place of active (descriptive): {f(fg1['sigma_top4_OR'])} / {f(fg1['sigma_top4_TC'])}",
         f"- **FG1 holds: {res['FG1_holds']}** (beyond random: {res['FG1_beyond_random']})", "",
         "## FG2. Natural swap: share of the model's own T − I *by* gap carried", ""]
    for fr, q in res["FG2"].items():
        L.append(f"- {fr}: g {f(q['g'])}; top4 {f(q['c_top4'])}; random (mean) {f(q['c_rand_mean'])}; top4 − random "
                 f"{f(q['c_top4_minus_rand'])}; all 32 {f(q['c_all'])}; restoring (I ← T, top4) {f(q['restore_top4'])}")
    L += [f"- **FG2 holds: {res['FG2_holds']}**", "", "## Single components, half B (m_c, nats; ranked on half A)", "",
          "| component | γ (half A) | passive | active | OR | TC |", "|---|---|---|---|---|---|"]
    for r in ST.head(12).to_dict("records"):
        L.append(f"| {r['component']} | {r['gamma_halfA']:.3f} | {r['passive']:+.3f} | {r['active']:+.3f} | {r['OR']:+.3f} | {r['TC']:+.3f} |")
    if len(HT):
        L += ["", "## FG3. Heads (descriptive)", "", "| head | γ (half A) | m passive (B) | m active (B) |", "|---|---|---|---|"]
        for r in HT.head(8).to_dict("records"):
            L.append(f"| {r['head']} | {r['gamma_halfA']:.3f} | {r['passive_B']:+.3f} | {r['active_B']:+.3f} |")
        if len(AT2):
            L += ["", "Attention from the participle (natural half-B bases), mean weight by token role:", "",
                  "| head | frame | aux | that | to / easy | first token | verb (incl. self) | other |", "|---|---|---|---|---|---|---|---|"]
            for r in AT2.to_dict("records"):
                L.append(f"| {r['head']} | {r['frame']} | {r['aux']} | {r['that']} | {r['to/easy']} | {r['first']} | "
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
