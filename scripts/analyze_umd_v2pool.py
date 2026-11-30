#!/usr/bin/env python3
"""u_md refit on v2's pool, passive *by* transfer (reports/umd_v2pool_rules.md R1a; criteria_audit.md claim 1).

Per model and rule site, eval plain (and the other v2 populations, descriptive), on one set of joint draws (seed and
n_boot as analyze_v2_expanded.py): D_bad and the T arm for v2 (stored expanded passive run), u_md^v2
(results/{m}/das_v2/umd_v2/passive) and u_md^29 (results/{m}/expanded_eval/passive_umd), each as nats and as a share of
the natural gap G. Classes:
  by   audited class (0.2 G margin; classify_by);
  O    audited class against v2's delta_O (primary) and against u_md^v2's own delta_u at its upper 95% bound (secondary;
       u_md^v2 only).
Paired contrasts on the same draws: v2 - u_md^v2, u_md^v2 - u_md^29, and the ratio u_md^v2 / v2, for by and O.
Checks fail closed: natural readouts equal across the three runs; bases sha256 of the u_md^v2 run equal fit_meta's;
v2's D_bad here equals its stored transfer.csv estimate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import analyze_passive_test as apt
from analyze_v2_expanded import CFG, classify_by, classify_o, d_bad_all, populations, site_runs

RULE_SITES = {"pythia": (8, 12), "gemma": (5, 8), "olmo": (9, 11)}
POPS = ("eval plain", "eval new plain", "eval new plain, lemma-fresh")


def main(a):
    m = a.model
    cfg = CFG[m]
    data = Path(cfg["data"])
    items = pd.read_csv(data / "items.csv", low_memory=False)
    P = pd.read_csv(data / "prompts.csv")
    plan = pd.read_csv(data / "plan.csv.gz", dtype={c: "category" for c in ("item_id", "side", "cond", "donor_pair")})
    old = pd.read_csv(a.old_eval)
    pr, pops = populations(items, pd.read_csv(a.frozen), set(old.trans_lemma) | set(old.intrans_lemma))
    pops = {k: v for k, v in pops.items() if k in POPS}
    v2root = Path(f"results/{m}/das_v2")
    U = v2root / "umd_v2"
    fit = json.loads((U / "fit_meta.json").read_text())
    v2runs = site_runs(v2root / "expanded_eval")
    runs = {s: {"v2": v2runs[s], "umd_v2": U / "passive", "umd_29": Path(f"results/{m}/expanded_eval/passive_umd")}
            for s in RULE_SITES[m]}
    checks, bad = {}, []
    nat0 = pd.read_parquet(runs[RULE_SITES[m][0]]["v2"] / "natural.parquet").set_index("pid").sort_index()
    num = ["by", "O"]
    for s, rr in runs.items():
        for k, d in rr.items():
            n = pd.read_parquet(d / "natural.parquet").set_index("pid").sort_index()
            dd = float(np.nanmax(np.abs(n[num].to_numpy(float) - nat0[num].to_numpy(float)))) if n.index.equals(nat0.index) else np.inf
            checks[f"natural_{k}_site{s}"] = dd
            if not dd <= 1e-6:
                bad.append(f"natural {k} site {s}")
        rm = json.loads((U / "passive" / "run_meta.json").read_text())
        ok = rm["bases_sha256"][str(s)] == fit[f"site{s}"]["bases_sha256"]
        checks[f"umd_v2_sha_site{s}"] = ok
        if not ok:
            bad.append(f"sha256 umd_v2 site {s}")
    nat = nat0.reset_index()
    stored = pd.read_csv(v2root / "expanded_eval" / "transfer.csv")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if bad:
        (out / "passive_decisions.json").write_text(json.dumps({"INVALID": bad, "checks": checks}, indent=1) + "\n")
        raise SystemExit(f"INVALID: {bad}")
    rows, prow = [], []
    pair_ix = {p: i for i, p in enumerate(pr.index)}
    ctx_ix = {c: i for i, c in enumerate(sorted(items.context_id.unique()))}
    das_q = sorted(plan[plan.cond == "T"].donor_pair.dropna().astype(str).unique())
    for s, rr in runs.items():
        dv2 = apt.site_delta(v2root, s)
        du = fit[f"site{s}"]["delta_umd_v2"]
        for k, d in rr.items():
            bt = apt.Boot(items.context_id.nunique(), a.n_boot, a.seed)
            for r in apt.transfer(SimpleNamespace(out_dir=d, _P=P), s, items, plan, nat, bt, pr, pops, dv2):
                if r.get("band") != "all" or r["condition"] not in ("D_bad", "T_bad", "nat_gap") or r["readout"] not in num:
                    continue
                r = dict(r, instrument=k, delta_v2=dv2)
                r.pop("class", None)
                if r["condition"] == "D_bad":
                    if r["readout"] == "by":
                        r["class_audit"] = classify_by(r)
                    else:
                        r["class_audit"] = classify_o(r, dv2)
                        if k == "umd_v2":
                            r["delta_u"], r["delta_u_hi95"] = du["delta"], du["delta_hi95"]
                            r["class_audit_own_hi95"] = classify_o(r, du["delta_hi95"])
                    if k == "v2":
                        t = stored[(stored.instrument == "v2") & (stored.population == r["population"]) & (stored.site == s)
                                   & (stored.condition == "D_bad") & (stored.readout == r["readout"])]
                        if len(t):
                            dev = abs(float(t.est.iloc[0]) - r["est"])
                            checks["v2_matches_stored_transfer_max_abs"] = max(checks.get("v2_matches_stored_transfer_max_abs", 0.0), dev)
                rows.append(r)
        bt = apt.Boot(items.context_id.nunique(), a.n_boot, a.seed)
        A = {k: d_bad_all(d, s, plan, items, nat, bt, pair_ix, ctx_ix, das_q) for k, d in rr.items()}
        for pop, mask in pops.items():
            pix = np.flatnonzero(mask.to_numpy())
            wp = bt.pair_weights(pr.band.to_numpy()[pix])
            S = {k: apt.summarize(x, wp, pix) for k, x in A.items()}
            for ri, rd in enumerate(num):
                x2, xu, x29 = S["v2"][:, ri], S["umd_v2"][:, ri], S["umd_29"][:, ri]
                prow.append({"site": s, "population": pop, "n_pairs": len(pix), "readout": rd,
                             **{f"v2_minus_umd_{q}": v for q, v in apt.ci(x2 - xu).items()},
                             **{f"umd_minus_umd29_{q}": v for q, v in apt.ci(xu - x29).items()},
                             **{f"umd_over_v2_{q}": v for q, v in apt.ci(xu / x2).items()},
                             **{f"umd29_over_v2_{q}": v for q, v in apt.ci(x29 / x2).items()}})
    if not checks.get("v2_matches_stored_transfer_max_abs", 1.0) <= 1e-6:
        bad.append(f"v2 D_bad vs stored transfer.csv {checks.get('v2_matches_stored_transfer_max_abs')}")
    T, Q = pd.DataFrame(rows), pd.DataFrame(prow)
    T.to_csv(out / "passive_transfer.csv", index=False)
    Q.to_csv(out / "passive_paired.csv", index=False)
    (out / "passive_decisions.json").write_text(json.dumps({"INVALID": bad, "checks": checks}, indent=1) + "\n")
    if bad:
        raise SystemExit(f"INVALID: {bad}")
    f = lambda r, p: f"{r[p + 'est']:+.2f} [{r[p + 'lo95']:+.2f}, {r[p + 'hi95']:+.2f}]"
    L = [f"# u_md^v2 passive transfer: {m}", "", "Rules: `reports/umd_v2pool_rules.md` R1a. Nats; share = / natural gap G.",
         f"Checks: {json.dumps(checks)}", "",
         "| site | population | readout | instrument | D | D / G | class | T arm / G |", "|---|---|---|---|---|---|---|---|"]
    for (s, pop, rd, k), g in T.groupby(["site", "population", "readout", "instrument"], sort=False):
        d = g[g.condition == "D_bad"].iloc[0]
        t = g[g.condition == "T_bad"].iloc[0]
        cl = d["class_audit"] + (f" (own δ_u hi95 {d['delta_u_hi95']:.2f}: {d['class_audit_own_hi95']})" if k == "umd_v2" and rd == "O" else "")
        L.append(f"| {s} | {pop} ({d['n_pairs']}) | {rd} | {k} | {f(d, '')} | {f(d, 'frac_natgap_')} | {cl} | {f(t, 'frac_natgap_')} |")
    L += ["", "| site | population | readout | v2 − u_md^v2 | u_md^v2 − u_md^29 | u_md^v2 / v2 | u_md^29 / v2 |", "|---|---|---|---|---|---|---|"]
    for r in Q.to_dict("records"):
        L.append(f"| {r['site']} | {r['population']} | {r['readout']} | {f(r, 'v2_minus_umd_')} | {f(r, 'umd_minus_umd29_')} | "
                 f"{f(r, 'umd_over_v2_')} | {f(r, 'umd29_over_v2_')} |")
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(RULE_SITES))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--frozen", default="data/das_v2/expanded_eval_pairs.csv")
    ap.add_argument("--old-eval", default="data/verb_expansion/eval_pairs.csv")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    main(ap.parse_args())
