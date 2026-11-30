#!/usr/bin/env python3
"""Scale check (v2-recipe DAS, shuffled comparator, u_md), analysis (reports/graded_gating_scale_rules.md, SC).

Per model run dir (run_scale_umd.py): on one set of joint draws (contexts, pairs within band; seed 17, 2,000 draws, as
C1), eval plain: G, D and D / G for u_md and the random directions, and MA's share removed S. Declared: SC0 lo95 G > 0;
SC1 lo95 D_umd > 0 and each random D within +-0.1 G; SC2 lo95 S_umd > 0 and beyond each random. The 1.4B u_md D / G on
the same population (stored expanded u_md run) is descriptive. Checks fail closed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analyze_passive_test as apt
from analyze_c1_controls import nat_gap
from analyze_v2_expanded import d_bad_all, populations

DATA = Path("data/verb_expansion/eval/passive_test")
INST = ("das", "shuffled", "umd", "random_0", "random_1", "random_2")


def main(a):
    items = pd.read_csv(DATA / "items.csv", low_memory=False)
    P = pd.read_csv(DATA / "prompts.csv")
    old = pd.read_csv(a.old_eval)
    pr, pops = populations(items, pd.read_csv(a.frozen), set(old.trans_lemma) | set(old.intrans_lemma))
    pair_ix = {p: i for i, p in enumerate(pr.index)}
    ctx_ix = {c: i for i, c in enumerate(sorted(items.context_id.unique()))}
    pix0 = np.flatnonzero(pops["eval plain"].to_numpy())
    rows, dec = [], {}
    for spec in a.runs.split(","):
        name, d = spec.split("=")
        run = Path(d)
        meta = json.loads((run / "meta.json").read_text())
        ch, bad = meta["checks"], []
        site = ch["site"]
        if not all(v <= 0.1 for v in ch["self_patch_max_abs_dM"].values()):
            bad.append("self-patch")
        if not all(v <= 0.1 for v in ch["identity_max_abs"].values()):
            bad.append("identity ablation")
        if not all(abs(v["mean_bias_sd"]) <= 0.05 for v in ch["achieved_mu"].values()):
            bad.append("achieved mu")
        if not ch["finite"] or ch["stored_kept"] < 20:
            bad.append("finite / stored pairs kept")
        if meta["args"].get("max_pairs"):
            bad.append("smoke run: no decision")
        import torch
        for n in INST:
            B = torch.load(run / "bases" / f"{n}.pt")
            if len(B) != 15 or max(abs(float(v[:, 0].norm()) - 1) for v in B.values()) > 1e-4:
                bad.append(f"bases {n}: keys / unit norm")
        tp = pd.read_parquet(run / "plan_rows.parquet")
        nat = pd.read_parquet(run / "natural.parquet")
        for n in INST:
            pt = pd.read_parquet(run / n / f"patches_site{site}.parquet", columns=["row", "by", "O"])
            if len(pt) != len(tp) or not (pt.row.to_numpy() == tp.row.to_numpy()).all() or \
                    not np.isfinite(pt[["by", "O"]].to_numpy(float)).all():
                bad.append(f"patches {n}")
        Ab = pd.read_parquet(run / "ablation.parquet")
        MRc = pd.read_parquet(run / "ma_rows.parquet")
        for n in ("none",) + INST:
            sub = Ab[Ab.instrument == n]
            if len(sub) != len(MRc) or not np.isfinite(sub[["by"]].to_numpy(float)).all():
                bad.append(f"ablation rows {n}")
        if bad:
            dec[name] = {"INVALID": bad, "checks": ch}
            continue
        ev_items = items[items.item_id.isin(set(tp.item_id))]
        pix = pix0[np.isin(pr.index[pix0], ev_items.pair_id.unique())]
        bt = apt.Boot(items.context_id.nunique(), a.n_boot, a.seed)
        das_q = sorted(tp[tp.cond == "T"].donor_pair.dropna().astype(str).unique())
        Dm = {n: d_bad_all(run / n, site, tp, items, nat, bt, pair_ix, ctx_ix, das_q) for n in INST}
        Gp = nat_gap(ev_items, nat, P, bt, pair_ix, ctx_ix)
        wp = bt.pair_weights(pr.band.to_numpy()[pix])
        G = apt.summarize(Gp, wp, pix)[:, 0]
        Dv = {n: apt.summarize(x, wp, pix)[:, 0] for n, x in Dm.items()}
        # MA
        MR = pd.read_parquet(run / "ma_rows.parquet").join(items.set_index("item_id")[["pair_id", "context_id"]], on="item_id")
        A = pd.read_parquet(run / "ablation.parquet")
        side = lambda inst: MR.assign(by=A[A.instrument == inst].set_index("row").by.reindex(MR.row).to_numpy()) \
            .groupby(["item_id", "side"]).by.mean().unstack()
        ns = side("none")
        Sv = {}
        for n in INST:
            s_ = side(n)
            df = pd.DataFrame({"Gn": ns.good - ns.bad, "Ga": s_.good - s_.bad}).join(
                items.set_index("item_id")[["pair_id", "context_id"]]).reset_index().assign(dq=0)
            v, m = apt.cells(df, pair_ix, ctx_ix, {0: 0}, 1, ["Gn", "Ga"])
            T = apt.summarize(apt.pair_values(v, m, bt.wc, np.ones((bt.B + 1, 1), np.float32)), wp, pix)
            Sv[n] = 1 - T[:, 1] / T[:, 0]
            gnone = T[0, 0]
        dd_check = abs(float(gnone) - float(G[0]))
        if dd_check > 0.01:
            dec[name] = {"INVALID": [f"zero-basis MA gap vs natural G differ by {dd_check:.4f}"], "checks": ch}
            rows = [r for r in rows if r["model"] != name]
            continue
        for n in INST:
            r = {"model": name, "site": site, "instrument": n, "n_pairs": len(pix),
                 **{f"G_{k}": q for k, q in apt.ci(G).items()}, **{f"D_{k}": q for k, q in apt.ci(Dv[n]).items()},
                 **{f"DG_{k}": q for k, q in apt.ci(Dv[n] / G).items()}, **{f"S_{k}": q for k, q in apt.ci(Sv[n]).items()},
                 **{f"pm10_{k}": q for k, q in apt.ci(Dv[n] + 0.1 * G).items()},
                 **{f"mm10_{k}": q for k, q in apt.ci(Dv[n] - 0.1 * G).items()}}
            if n.startswith("random"):
                r.update({f"Sdiff_das_{k}": q for k, q in apt.ci(Sv["das"] - Sv[n]).items()})
                r.update({f"Sdiff_umd_{k}": q for k, q in apt.ci(Sv["umd"] - Sv[n]).items()})
            if n == "shuffled":
                r.update({f"Ddiff_{k}": q for k, q in apt.ci(Dv["das"] - Dv[n]).items()})
                r.update({f"Sdiff_das_{k}": q for k, q in apt.ci(Sv["das"] - Sv[n]).items()})
            rows.append(r)
        t = pd.DataFrame([r for r in rows if r["model"] == name]).set_index("instrument")
        dd = {"checks": ch, "SC0": bool(t.loc["umd", "G_lo95"] > 0)}
        if dd["SC0"]:
            rnd_ok = all(t.loc[f"random_{j}", "pm10_lo95"] > 0 and t.loc[f"random_{j}", "mm10_hi95"] < 0 for j in range(3))
            for n in ("das", "umd"):
                dd[f"SC1_{n}"] = bool(t.loc[n, "D_lo95"] > 0 and rnd_ok)
                dd[f"SC2_{n}"] = bool(t.loc[n, "S_lo95"] > 0 and all(t.loc[f"random_{j}", f"Sdiff_{n}_lo95"] > 0 for j in range(3)))
            dd["SC_A1"] = bool(t.loc["shuffled", "Ddiff_lo95"] > 0)
            if (run / "fit.csv").exists():
                dd["fit"] = pd.read_csv(run / "fit.csv").mean(numeric_only=True).round(3).drop(["split", "fold"]).to_dict()
        dec[name] = dd
    # 1.4B u_md, same population (descriptive)
    ref = Path(a.ref_umd)
    if (ref / "patches_site8.parquet").exists():
        plan = pd.read_csv(DATA / "plan.csv.gz", dtype={c: "category" for c in ("item_id", "side", "cond", "donor_pair")})
        natr = pd.read_parquet(ref / "natural.parquet")
        bt = apt.Boot(items.context_id.nunique(), a.n_boot, a.seed)
        das_q = sorted(plan[plan.cond == "T"].donor_pair.dropna().astype(str).unique())
        Dr = d_bad_all(ref, 8, plan, items, natr, bt, pair_ix, ctx_ix, das_q)
        Gr = nat_gap(items[items.pair_id.isin(pr.index[pix0])], natr, P, bt, pair_ix, ctx_ix)
        wp = bt.pair_weights(pr.band.to_numpy()[pix0])
        g_, d_ = apt.summarize(Gr, wp, pix0)[:, 0], apt.summarize(Dr, wp, pix0)[:, 0]
        dec["pythia-1.4b_umd_site8"] = {"G": apt.ci(g_), "D": apt.ci(d_), "DG": apt.ci(d_ / g_)}
    T = pd.DataFrame(rows)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "scale_umd.csv", index=False)
    (out / "scale_umd_decisions.json").write_text(json.dumps(dec, indent=1) + "\n")
    f = lambda r, p: f"{r[p + '_est']:+.2f} [{r[p + '_lo95']:+.2f}, {r[p + '_hi95']:+.2f}]"
    L = ["# Scale check: u_md in Pythia-6.9B / 12B", "",
         "Rules: `reports/graded_gating_scale_rules.md` (SC). Eval plain, *by*, joint draws as C1. S = share of the natural "
         "gap removed by mean ablation.", "",
         "| model | site | instrument | G | D | D / G | S | D(das) − D(shuffled) | S(das) − S(this) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['model']} | {r['site']} | {r['instrument']} | {f(r, 'G')} | {f(r, 'D')} | {f(r, 'DG')} | {f(r, 'S')} | "
                 f"{f(r, 'Ddiff') if r['instrument'] == 'shuffled' else ''} | "
                 f"{f(r, 'Sdiff_das') if r['instrument'] in ('shuffled', 'random_0', 'random_1', 'random_2') else ''} |")
    L += ["", f"**Declared:** {json.dumps({k: {kk: vv for kk, vv in v.items() if kk != 'checks'} for k, v in dec.items()})}", ""]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True, help="name=run_dir,...")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--ref-umd", default="results/pythia/expanded_eval/passive_umd")
    ap.add_argument("--frozen", default="data/das_v2/expanded_eval_pairs.csv")
    ap.add_argument("--old-eval", default="data/verb_expansion/eval_pairs.csv")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    main(ap.parse_args())
