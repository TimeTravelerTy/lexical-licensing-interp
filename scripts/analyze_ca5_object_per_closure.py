#!/usr/bin/env python3
"""CA5: object push per unit closure push, v2 against u_md^v2 (reports/construction_ablation_umd_rules.md).

Inputs: analyze_constructions.py reruns with --draws (D_bad and nat_gap draws of O and L, row 0 = point estimate) on
R1b's stored patch files, per model, instrument (v2, umd) and view (eval, eval_new), at the two rule sites. The seed
and plan are shared, so the draws are paired across instruments.
  rho = (D_O / G_O) / (D_L / G_L) per instrument; rho = 1 is the construction's own object / closure balance.
  Read only where lo95 G_L > 0, lo95 G_O > 0, lo95 D_L > 0 for both instruments and, for TC, the base-form gate passes
  for both. Paired: rho_v2 - rho_umd, rho_v2 / rho_umd. Wording "the fit adds object push beyond the class
  difference's own balance" iff lo95(rho_v2 - rho_umd) > 0.
Checks fail closed: each rerun's constructions_summary.csv equals the stored one at the rule sites (numeric columns,
1e-9); row 0 of every draw equals the summary est; the natural-gap draws are equal across instruments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RULE = {"pythia": (8, 12), "gemma": (5, 8), "olmo": (9, 11)}
STORED = {"v2": "results/{m}/das_v2/expanded_eval/constructions_v2_{v}", "umd": "results/{m}/das_v2/umd_v2/constructions_{v}"}


def ci(x):
    d = x[1:]
    return {"est": float(x[0]), "lo95": float(np.nanpercentile(d, 2.5)), "hi95": float(np.nanpercentile(d, 97.5))}


def main(a):
    rows, checks, bad = [], {}, []
    for m in a.models.split(","):
        for v in ("eval", "eval_new"):
            D, gate = {}, {}
            for i in ("v2", "umd"):
                rd = Path(a.root.format(m=m)) / f"{i}_{v}"
                new = pd.read_csv(rd / "constructions_summary.csv")
                old = pd.read_csv(STORED[i].format(m=m, v=v) + "/constructions_summary.csv")
                old = old[old.site.isin(RULE[m])]
                key = ["construction", "site", "quantity", "readout"]
                mg = old.merge(new, on=key, suffixes=("", "_n"))
                num = [c for c in old.columns if c not in key and pd.api.types.is_numeric_dtype(old[c])]
                dev = max(float(np.nanmax(np.abs(mg[c].to_numpy(float) - mg[c + "_n"].to_numpy(float)))) for c in num)
                nan_mismatch = sum(int((mg[c].isna() != mg[c + "_n"].isna()).sum()) for c in num)
                checks[f"{m}_{v}_{i}_summary_vs_stored_max"] = dev
                if not (len(mg) == len(old) and dev <= 1e-9 and nan_mismatch == 0):
                    bad.append(f"{m} {v} {i}: summary differs from stored ({len(mg)}/{len(old)} rows, {dev:.2e})")
                z = np.load(rd / "draws.npz")
                assert list(z["readouts"]) == ["O", "L"]
                D[i] = {k: z[k] for k in z.files if k != "readouts"}
                for k, x in D[i].items():
                    cons, site, q = k.split("_", 2)
                    s = int(site[4:])
                    for j, r_ in enumerate(("O", "L")):
                        e = new[(new.construction == cons) & (new.site == s) & (new.quantity == q) & (new.readout == r_)].est
                        if len(e) != 1 or abs(float(e.iloc[0]) - float(x[0, j])) > 1e-5:
                            bad.append(f"{m} {v} {i} {k} {r_}: draw row 0 != summary est")
                g = pd.read_csv(rd / "tc_baseform_gate.csv")
                gate[i] = dict(zip(g.site, g["pass"]))
            for cons in ("OR", "TC"):
                for s in RULE[m]:
                    G = D["v2"][f"{cons}_site{s}_nat_gap"]
                    gd = float(np.max(np.abs(G - D["umd"][f"{cons}_site{s}_nat_gap"])))
                    checks[f"{m}_{v}_{cons}{s}_natgap_v2_vs_umd_max"] = gd
                    if gd > 1e-6:
                        bad.append(f"{m} {v} {cons} {s}: natural-gap draws differ across instruments ({gd:.2e})")
                    GO, GL = G[:, 0].astype(float), G[:, 1].astype(float)
                    r = {"model": m, "view": v, "construction": cons, "site": s,
                         "G_O": ci(GO), "G_L": ci(GL)}
                    rho = {}
                    for i in ("v2", "umd"):
                        X = D[i][f"{cons}_site{s}_D_bad"].astype(float)
                        r[f"D_O_{i}"], r[f"D_L_{i}"] = ci(X[:, 0]), ci(X[:, 1])
                        with np.errstate(divide="ignore", invalid="ignore"):
                            rho[i] = (X[:, 0] / GO) / (X[:, 1] / GL)
                        r[f"rho_{i}"] = ci(rho[i])
                    with np.errstate(divide="ignore", invalid="ignore"):
                        r["rho_v2_minus_umd"] = ci(rho["v2"] - rho["umd"])
                        r["rho_v2_over_umd"] = ci(rho["v2"] / rho["umd"])
                    tc_ok = cons == "OR" or (bool(gate["v2"].get(s)) and bool(gate["umd"].get(s)))
                    r["read"] = bool(r["G_L"]["lo95"] > 0 and r["G_O"]["lo95"] > 0 and r["D_L_v2"]["lo95"] > 0
                                     and r["D_L_umd"]["lo95"] > 0 and tc_ok)
                    r["tc_gate_both"] = tc_ok if cons == "TC" else None
                    r["fit_adds_object_push"] = bool(r["read"] and r["rho_v2_minus_umd"]["lo95"] > 0) if r["read"] else None
                    rows.append(r)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    flat = []
    for r in rows:
        f = {k: x for k, x in r.items() if not isinstance(x, dict)}
        for k, x in r.items():
            if isinstance(x, dict):
                f.update({f"{k}_{q}": y for q, y in x.items()})
        flat.append(f)
    pd.DataFrame(flat).to_csv(out / "ca5_object_per_closure.csv", index=False)
    (out / "ca5_decisions.json").write_text(json.dumps({"INVALID": bad, "checks": checks}, indent=1) + "\n")
    if bad:
        raise SystemExit(f"INVALID: {bad}")
    f = lambda q: f"{q['est']:+.2f} [{q['lo95']:+.2f}, {q['hi95']:+.2f}]"
    L = ["# CA5: object push per unit closure push, v2 against u_md", "",
         "Rules: `reports/construction_ablation_umd_rules.md` (CA5; a check of a pattern already seen in the point "
         "estimates). ρ = (D_O / G_O) / (D_L / G_L); 1 = the construction's own balance. Shared draws.", "",
         f"Checks: {json.dumps(checks)}", "",
         "| model | view | cons | site | read | ρ v2 | ρ u_md | ρ v2 − ρ u_md | ρ v2 / ρ u_md | fit adds object push |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['model']} | {r['view']} | {r['construction']} | {r['site']} | {r['read']} | {f(r['rho_v2'])} | "
                 f"{f(r['rho_umd'])} | {f(r['rho_v2_minus_umd'])} | {f(r['rho_v2_over_umd'])} | {r['fit_adds_object_push']} |")
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="pythia,gemma,olmo")
    ap.add_argument("--root", default="results/{m}/das_v2/construction_ablation_umd/ca5")
    ap.add_argument("--out-dir", default="results/construction_ablation_umd")
    ap.add_argument("--report", default="results/construction_ablation_umd/ca5_tables.md")
    main(ap.parse_args())
