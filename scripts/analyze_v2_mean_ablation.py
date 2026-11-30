#!/usr/bin/env python3
"""Analysis of run_v2_mean_ablation.py (reports/v2_mean_ablation_direct_path_rules.md, MA).

Per site and instrument, on one set of joint draws per site (contexts, pairs within band; seed 17, 2,000 draws, as C1):
the natural gap G (good - bad by, zero-basis rows), the share removed S = 1 - G_abl / G, its sides (dbad / G and
-dgood / G) and paired differences S(v2) - S(control). Declared (first rule site, by, eval plain): gate lo95(G) > 0;
MA1 lo95(S_v2) > 0; MA2 lo95(S_v2 - S_random_j) > 0 for each j; MA3 v2 vs shuffled, wording both ways.
Checks fail closed (INVALID, no decision).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_passive_test as apt
from analyze_v2_expanded import CFG as XCFG, populations
from run_v2_mean_ablation import CFG

POPS = ("eval plain", "eval new plain", "eval new plain, lemma-fresh")
VALS = ("Gn", "Ga", "dgood", "dbad")


def main(a):
    run = Path(a.run_dir)
    meta = json.loads((run / "meta.json").read_text())
    R = pd.read_parquet(run / "rows.parquet")
    A = pd.read_parquet(run / "ablation.parquet")
    cfg = CFG[a.model]
    data = Path(XCFG[a.model]["data"])
    items = pd.read_csv(data / "items.csv", low_memory=False)
    P = pd.read_csv(data / "prompts.csv")
    s0, s1 = cfg["sites"]
    bad, checks = [], dict(meta["checks"])
    # ---- checks
    for k, v in checks["identity_max_abs"].items():
        if not v <= 0.1:
            bad.append(f"identity ablation {k} {v:.4f}")
    for k, v in checks["unit_norm_max_dev"].items():
        if not v <= 1e-4:
            bad.append(f"unit norm {k}")
    if not checks["finite"]:
        bad.append("non-finite readouts")
    v2meta = json.loads(Path(f"results/{a.model}/das_v2/expanded_eval/passive_rule/run_meta.json").read_text())
    expected = {f"{n}_site{s}" for s in (s0, s1) for n in ("v2", "shuffled", "umd")} | {f"random_{j}_site{s0}" for j in range(3)}
    for k in sorted(expected):
        if k not in checks["sha256"]:
            bad.append(f"missing {k}")
            continue
        n, s = k.rsplit("_site", 1)
        if n == "v2":
            ok = checks["sha256"][k] == v2meta["bases_sha256"][s]
        elif n == "umd":
            um = json.loads(Path(a.umd_meta or f"results/{a.model}/expanded_eval/passive_umd/run_meta.json").read_text())
            ok = checks["sha256"][k] == um["bases_sha256"][s]
        else:
            cm = json.loads(Path(f"results/{a.model}/das_v2/c1_controls/bases/{n}_site{s}/control_meta.json").read_text())
            ok = checks["sha256"][k] == cm["sha256"]
        if not ok:
            bad.append(f"sha256 {k}")
    for k, v in checks.get("achieved_mu", {}).items():
        if not abs(v["mean_bias_sd"]) <= 0.05:
            bad.append(f"achieved mu {k}")
    # exact coverage: every row under none and every expected instrument x site, all finite
    for k in ["none_site0"] + sorted(expected):
        n, s_ = k.rsplit("_site", 1)
        sub = A[(A.instrument == n) & (A.site == int(s_))]
        if len(sub) != len(R) or not sub.row.sort_values().reset_index(drop=True).equals(R.row.sort_values().reset_index(drop=True)):
            bad.append(f"coverage {k}")
    nat = pd.read_parquet(Path(f"results/{a.model}/das_v2/expanded_eval/passive_rule/natural.parquet")).set_index("pid").by
    if nat.reindex(R.pid).isna().any():
        bad.append("stored natural join")
    none = A[A.instrument == "none"].set_index("row").by
    dif = np.abs(none.reindex(R.row).to_numpy() - nat.reindex(R.pid).to_numpy())
    checks["none_vs_stored_median_abs_by"] = float(np.nanmedian(dif))
    if not checks["none_vs_stored_median_abs_by"] <= 0.05:
        bad.append("zero-basis vs stored natural (median)")

    # ---- per item: mean over splits, good and bad
    pr, pops = populations(items, pd.read_csv(a.frozen), set(pd.read_csv(a.old_eval).trans_lemma)
                           | set(pd.read_csv(a.old_eval).intrans_lemma))
    it = items.set_index("item_id")
    R = R.join(it[["pair_id", "context_id"]], on="item_id")
    nat_side = R.assign(by=none.reindex(R.row).to_numpy()).groupby(["item_id", "side"]).by.mean().unstack()
    # stored natural G on the same items, for the population check
    st_side = R.assign(by=nat.reindex(R.pid).to_numpy()).groupby(["item_id", "side"]).by.mean().unstack()
    pair_ix = {p: i for i, p in enumerate(pr.index)}
    ctx_ix = {c: i for i, c in enumerate(sorted(items.context_id.unique()))}
    rows = []
    dec = {"checks": checks, "site": s0}
    for s in (s0, s1):
        bt = apt.Boot(items.context_id.nunique(), a.n_boot, a.seed)
        names = [n for n in ("v2", "shuffled", "umd", "random_0", "random_1", "random_2")
                 if ((A.site == s) & (A.instrument == n)).any()]
        Sv = {}
        for n in names:
            ab = A[(A.site == s) & (A.instrument == n)].set_index("row").by
            side = R.assign(by=ab.reindex(R.row).to_numpy()).groupby(["item_id", "side"]).by.mean().unstack()
            df = pd.DataFrame({"Gn": nat_side.good - nat_side.bad, "Ga": side.good - side.bad,
                               "dgood": side.good - nat_side.good, "dbad": side.bad - nat_side.bad,
                               "Gst": st_side.good - st_side.bad})
            df = df.join(it[["pair_id", "context_id"]]).reset_index().assign(dq=0)
            v, m = apt.cells(df, pair_ix, ctx_ix, {0: 0}, 1, list(VALS) + ["Gst"])
            Sv[n] = apt.pair_values(v, m, bt.wc, np.ones((bt.B + 1, 1), np.float32))
        for pop in POPS:
            pix = np.flatnonzero(pops[pop].to_numpy())
            pix = pix[~np.isnan(Sv[names[0]][0, pix, 0])]
            if not len(pix):
                continue
            wp = bt.pair_weights(pr.band.to_numpy()[pix])
            T = {n: apt.summarize(Sv[n], wp, pix) for n in names}
            G = T[names[0]][:, 0]
            if pop == "eval plain" and s == s0:
                gst = T[names[0]][:, 4]
                checks["G_vs_stored_abs"] = float(abs(G[0] - gst[0]))
                if not checks["G_vs_stored_abs"] <= 0.01:
                    bad.append("population G vs stored natural")
            share = {n: 1 - T[n][:, 1] / G for n in names}
            for n in names:
                r = {"model": a.model, "site": s, "population": pop, "n_pairs": len(pix), "instrument": n,
                     **{f"G_{k}": q for k, q in apt.ci(G).items()},
                     **{f"S_{k}": q for k, q in apt.ci(share[n]).items()},
                     **{f"bad_{k}": q for k, q in apt.ci(T[n][:, 3] / G).items()},
                     **{f"good_{k}": q for k, q in apt.ci(-T[n][:, 2] / G).items()}}
                if n != "v2":
                    r.update({f"v2minus_{k}": q for k, q in apt.ci(share["v2"] - share[n]).items()})
                rows.append(r)
    T = pd.DataFrame(rows)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if bad:
        (out / "mean_ablation_decisions.json").write_text(json.dumps({"INVALID": bad, "checks": checks}, indent=1) + "\n")
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(f"# v2 mean ablation: {a.model}\n\nINVALID: {bad}\n\nChecks: {json.dumps(checks)}\n")
        raise SystemExit(f"INVALID: {bad}")
    T.to_csv(out / "mean_ablation.csv", index=False)
    b = T[(T.site == s0) & (T.population == "eval plain")].set_index("instrument")
    dec["gate_G"] = bool(b.loc["v2", "G_lo95"] > 0)
    if dec["gate_G"]:
        dec["MA1"] = bool(b.loc["v2", "S_lo95"] > 0)
        dec["MA2"] = {f"random_{j}": bool(b.loc[f"random_{j}", "v2minus_lo95"] > 0) for j in range(3)}
        lo, hi = b.loc["shuffled", "v2minus_lo95"], b.loc["shuffled", "v2minus_hi95"]
        dec["MA3"] = "more than the comparator" if lo > 0 else ("less than the comparator" if hi < 0 else "not distinguished")
    (out / "mean_ablation_decisions.json").write_text(json.dumps(dec, indent=1) + "\n")
    f = lambda r, p: f"{r[p + '_est']:+.2f} [{r[p + '_lo95']:+.2f}, {r[p + '_hi95']:+.2f}]"
    L = [f"# v2 mean ablation on the expanded set: {a.model}", "",
         "Rules: `reports/v2_mean_ablation_direct_path_rules.md` (MA). Share removed S = 1 − G_ablated / G; sides: the bad "
         "passive's *by* change and the good passive's loss, each / G. Joint draws per site.", "",
         f"Checks: {json.dumps(checks)}", "",
         "| site | population | instrument | G (nats) | S | bad gains / G | good loses / G | S(v2) − S(this) |",
         "|---|---|---|---|---|---|---|---|"]
    for r in T.to_dict("records"):
        L.append(f"| {r['site']} | {r['population']} ({r['n_pairs']}) | {r['instrument']} | {f(r, 'G')} | {f(r, 'S')} | "
                 f"{f(r, 'bad')} | {f(r, 'good')} | {f(r, 'v2minus') if r['instrument'] != 'v2' else ''} |")
    L += ["", f"**Declared (site {s0}, by, eval plain):** {json.dumps({k: v for k, v in dec.items() if k != 'checks'})}", ""]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(CFG))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--frozen", default="data/das_v2/expanded_eval_pairs.csv")
    ap.add_argument("--old-eval", default="data/verb_expansion/eval_pairs.csv")
    ap.add_argument("--umd-meta", default="", help="run_meta.json whose bases_sha256 the umd rows must match "
                    "(default: the stored u_md passive run; u_md^v2: results/{m}/das_v2/umd_v2/passive/run_meta.json)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    main(ap.parse_args())
