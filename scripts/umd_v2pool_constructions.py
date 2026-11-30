#!/usr/bin/env python3
"""u_md refit on v2's pool, OR / TC readings (reports/umd_v2pool_rules.md R1b; criteria_audit.md claim 2).

From each run's constructions_summary.csv and tc_baseform_gate.csv (v2's expanded views; same analysis, root and
therefore v2's delta for every instrument), per model, view, instrument, construction and rule site:
  L RISE      lo95(D_L - 0.2 G_L) > 0, read only where the natural L gate (lo95 G_L > 0) and, for TC, the base-form
              gate pass;
  O beyond    lo95(D_O - G_O) > 0;
  reading     licensing-like / licensing plus overshoot / surface / unresolved;
  D(O) class  against v2's delta_O (the summary's class) and, for u_md^v2, against its own delta_u at the upper 95%
              bound (fit_meta.json).
Instruments: v2 (results/{m}/das_v2/expanded_eval/constructions_v2_{view}), u_md^v2 (umd_v2/constructions_{view}),
u_md^29 (umd_v2/umd29_constructions_{view}: the stored u_md run analysed on v2's views). Writes
results/umd_v2pool/constructions_readings.csv.
"""

import json
from pathlib import Path

import pandas as pd

RULE = {"pythia": (8, 12), "gemma": (5, 8), "olmo": (9, 11)}
NUM = {"OR": "MAIN", "TC": "END"}


def cls_o(r, d):
    if r.lo95 > d:
        return "RISE"
    if r.hi95 < -d:
        return "FALL"
    if r.lo90 > -d and r.hi90 < d:
        return "NO RISE"
    return "positive, magnitude unresolved" if r.lo95 > 0 else "unresolved"


rows = []
for m, sites in RULE.items():
    fit = json.loads(Path(f"results/{m}/das_v2/umd_v2/fit_meta.json").read_text())
    for view in ("eval", "eval_new"):
        dirs = {"v2": f"results/{m}/das_v2/expanded_eval/constructions_v2_{view}",
                "umd_v2": f"results/{m}/das_v2/umd_v2/constructions_{view}",
                "umd_29": f"results/{m}/das_v2/umd_v2/umd29_constructions_{view}"}
        for inst, d in dirs.items():
            S = pd.read_csv(f"{d}/constructions_summary.csv")
            g = pd.read_csv(f"{d}/tc_baseform_gate.csv")
            gate, auc = dict(zip(g.site, g["pass"])), dict(zip(g.site, g.auc_verbs))
            for (c, s), x in S[S.site.isin(sites)].groupby(["construction", "site"]):
                q = x.set_index(["quantity", "readout"])
                L, O, GL, nu = q.loc[("D_bad", "L")], q.loc[("D_bad", "O")], q.loc[("nat_gap", "L")], q.loc[("D_bad", NUM[c])]
                gate_ok = bool(GL.lo95 > 0 and (c == "OR" or gate.get(s, False)))
                l_rise = gate_ok and L.minus20gap_lo95 > 0
                o_beyond = bool(O.minusgap_lo95 > 0)
                rd = ("licensing-like" if l_rise and not o_beyond else "licensing plus overshoot" if l_rise
                      else "surface" if o_beyond else "unresolved")
                if not gate_ok:
                    rd = "unresolved (gate)"
                du = fit[f"site{s}"]["delta_umd_v2"]["delta_hi95"] if inst == "umd_v2" else None
                rows.append({"model": m, "view": view, "instrument": inst, "construction": c, "site": s, "reading": rd,
                             "gate_ok": gate_ok, "tc_auc": auc.get(s) if c == "TC" else None,
                             "DL_GL": L.frac_natgap_est, "DL_GL_lo95": L.frac_natgap_lo95, "DL_GL_hi95": L.frac_natgap_hi95,
                             "L_minus20_lo95": L.minus20gap_lo95,
                             "DO": O.est, "DO_lo95": O.lo95, "DO_hi95": O.hi95, "DO_GO": O.frac_natgap_est,
                             "DO_minus_GO": O.minusgap_est, "DO_minus_GO_lo95": O.minusgap_lo95, "DO_minus_GO_hi95": O.minusgap_hi95,
                             "numerator": nu.est, "O_class_delta_v2": O["class"], "delta_v2": O.delta,
                             "O_class_own_hi95": cls_o(O, du) if du else None, "delta_u_hi95": du})
T = pd.DataFrame(rows)
Path("results/umd_v2pool").mkdir(parents=True, exist_ok=True)
T.to_csv("results/umd_v2pool/constructions_readings.csv", index=False)
pd.set_option("display.width", 250)
print(T[["model", "view", "construction", "site", "instrument", "reading", "DL_GL", "DO_GO", "DO_minus_GO_lo95",
         "O_class_delta_v2", "O_class_own_hi95"]].round(2).to_string(index=False))
