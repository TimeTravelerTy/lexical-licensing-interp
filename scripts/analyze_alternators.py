#!/usr/bin/env python3
"""Alternating verbs along v2 (reports/alternators_rules.md): AM1 (between the classes), AM2 / AM2-PS (ordered by
object bias / passive share), descriptive CI vs UO and u_md. Three models.

Inputs: results/{m}/das_v2/alternators/verbs.csv (run_graded_check.py --verbs; ALT rows and gc_check rows),
results/{m}/das_v2/graded_check/verbs.csv (reference T / I), data/alternators/counts/pile_counts.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_graded_check import PRON, boot

MODELS = ("pythia", "gemma", "olmo")
NAME = {"pythia": "Pythia-1.4B, site 8", "gemma": "Gemma-3-1B, site 5", "olmo": "OLMo-2-1B, site 9"}


def counts(path):
    C = pd.read_csv(path).drop_duplicates(["verb", "slot"]).pivot(index="verb", columns="slot", values="count")
    obj = C[[f"obj_{p}" for p in PRON]].sum(1, min_count=6)
    end = C[[f"end_{p}" for p in PRON]].sum(1, min_count=6)
    tot = obj + end
    return pd.DataFrame({"OB": np.where(tot >= 10, obj / tot, np.nan),
                         "PS": np.where(C.overall >= 100, (C.be_was + C.be_were + C.be_been) / C.overall, np.nan),
                         "F": np.log10(C.overall.where(C.overall > 0))}, index=C.index)


def med_boot(groups, B, seed):
    """Bootstrap medians, verbs resampled within each group; returns {name: array [B+1]} (index 0 = estimate)."""
    rng = np.random.default_rng(seed)
    out = {}
    for k, x in groups.items():
        x = np.asarray(x, float)
        out[k] = np.concatenate([[np.median(x)], np.median(x[rng.integers(0, len(x), (B, len(x)))], axis=1)])
    return out


def ci(d):
    return {"est": float(d[0]), "lo95": float(np.percentile(d[1:], 2.5)), "hi95": float(np.percentile(d[1:], 97.5))}


def main(a):
    C = counts(a.counts)
    cm = json.loads((Path(a.counts).parent / "counts_meta.json").read_text())
    Q = pd.read_csv(Path(a.counts).parent / "queries.csv")
    R = pd.read_csv(a.counts)
    count_checks = {"queries": len(Q), "fetched": int(R["count"].notna().sum()), "approx": int(R.approx.fillna(False).astype(bool).sum())}
    dec, rows = {}, []
    for m in MODELS:
        d = Path(a.alt_dir.format(m=m))
        if not (d / "verbs.csv").exists():
            dec[m] = {"INVALID": ["no run"]}
            continue
        V = pd.read_csv(d / "verbs.csv")
        gd = Path(a.gc_dir.format(m=m))
        G = pd.read_csv(gd / "verbs.csv")
        mt, mg = json.loads((d / "meta.json").read_text()), json.loads((gd / "meta.json").read_text())
        bad, chk = [], {}
        gc = V[V.subtype.str.startswith("gc_check")].merge(G[["part", "z_v2", "z_umd"]], on="part", suffixes=("", "_gc"))
        chk["gc_rerun_max_abs_dz"] = float(max((gc.z_v2 - gc.z_v2_gc).abs().max(), (gc.z_umd - gc.z_umd_gc).abs().max()))
        chk["gc_rerun_n"] = len(gc)
        if len(gc) != 20 or chk["gc_rerun_max_abs_dz"] > 0.02:
            bad.append(f"GC rerun ({len(gc)} verbs, max |dz| {chk['gc_rerun_max_abs_dz']:.3g})")
        chk["scale_equal_gc"] = mt["scale"] == mg["scale"] and mt["sha256"] == mg["sha256"]
        if not chk["scale_equal_gc"]:
            bad.append("scale or bases differ from GC")
        if mt["args"].get("max_verbs"):
            bad.append("smoke run")
        A = V[V.cls == "ALT"].join(C, on="part")
        if A[["z_v2", "z_umd"]].isna().any().any() or len(A) != 173:
            bad.append(f"positions missing ({len(A)} ALT rows)")
        if count_checks["fetched"] != count_checks["queries"] or count_checks["approx"]:
            bad.append(f"counts {count_checks}")
        T, I = G[G.cls == "T"], G[G.cls == "I"]
        res = {"checks": chk, "n": {"CI": int((A.subtype == "CI").sum()), "UO": int((A.subtype == "UO").sum()),
                                    "T": len(T), "I": len(I)}}
        for z in ("z_v2", "z_umd"):
            mb = med_boot({"T": T[z], "I": I[z], "ALT": A[z], "CI": A[A.subtype == "CI"][z], "UO": A[A.subtype == "UO"][z]},
                          a.n_boot, a.seed)
            r = {f"median_{k}": float(v[0]) for k, v in mb.items()}
            for g in ("ALT", "CI", "UO"):
                r[f"{g}_minus_I"], r[f"T_minus_{g}"] = ci(mb[g] - mb["I"]), ci(mb["T"] - mb[g])
                r[f"AM1_{g}"] = bool(r[f"{g}_minus_I"]["lo95"] > 0 and r[f"T_minus_{g}"]["lo95"] > 0)
            r["CI_minus_UO"] = ci(mb["CI"] - mb["UO"])
            X = A.dropna(subset=["OB", "PS", "F"]).assign(typ=lambda x: (x.subtype == "CI").astype(float))
            r["n_AM2"] = len(X)
            r["AM2_OB"] = boot(X, z, "OB", ["PS", "F", "typ"], a.n_boot, a.seed)
            r["AM2_PS"] = boot(X, z, "PS", ["OB", "F", "typ"], a.n_boot, a.seed)
            r["AM2"], r["AM2-PS"] = bool(r["AM2_OB"]["lo95"] > 0), bool(r["AM2_PS"]["lo95"] > 0)
            for t in ("CI", "UO"):
                Xt = X[X.subtype == t]
                r[f"within_{t}_OB"] = boot(Xt, z, "OB", ["PS", "F"], a.n_boot, a.seed)
                r[f"within_{t}_PS"] = boot(Xt, z, "PS", ["OB", "F"], a.n_boot, a.seed)
            res[z] = r
        res["declared"] = {k: res["z_v2"][k] for k in ("AM1_ALT", "AM1_CI", "AM1_UO", "AM2", "AM2-PS")}
        if bad:
            res = {"INVALID": bad, **res}
        dec[m] = res
        rows.append(A.assign(model=m)[["model", "part", "lemma", "subtype", "z_v2", "z_umd", "OB", "PS", "F"]])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if rows:
        pd.concat(rows).to_csv(out / "alternators_positions.csv", index=False)
    (out / "alternators_decisions.json").write_text(json.dumps({"counts": count_checks, "decisions": dec}, indent=1) + "\n")
    f = lambda q: f"{q['est']:+.2f} [{q['lo95']:+.2f}, {q['hi95']:+.2f}]"
    L = ["# Alternating verbs along the v2 coordinate (three models)", "",
         "Rules: `reports/alternators_rules.md`. Positions: `run_graded_check.py --verbs` (training I = 0, T = 1); "
         "reference T / I = the graded check's held-out verbs. CI = causative / inchoative, UO = unspecified object.", "",
         "## AM1: medians (v2)", "",
         "| model | I | CI | UO | alternators | T | alt − I | T − alt | AM1 (pooled / CI / UO) |", "|---|---|---|---|---|---|---|---|---|"]
    for m, r in dec.items():
        if "z_v2" not in r:
            L.append(f"| {NAME[m]} | INVALID {r.get('INVALID')} |||||||| ")
            continue
        q = r["z_v2"]
        L.append(f"| {NAME[m]} | {q['median_I']:.2f} | {q['median_CI']:.2f} | {q['median_UO']:.2f} | {q['median_ALT']:.2f} | "
                 f"{q['median_T']:.2f} | {f(q['ALT_minus_I'])} | {f(q['T_minus_ALT'])} | "
                 f"{q['AM1_ALT']} / {q['AM1_CI']} / {q['AM1_UO']} |" + (f" INVALID {r['INVALID']}" if "INVALID" in r else ""))
    L += ["", "## AM2: order within the alternating verbs (v2; partial Spearman, type as covariate)", "",
          "| model | n | z ~ OB given (PS, F, type) | z ~ PS given (OB, F, type) | CI − UO median | AM2 / AM2-PS |",
          "|---|---|---|---|---|---|"]
    for m, r in dec.items():
        if "z_v2" in r:
            q = r["z_v2"]
            L.append(f"| {NAME[m]} | {q['n_AM2']} | {f(q['AM2_OB'])} | {f(q['AM2_PS'])} | {f(q['CI_minus_UO'])} | "
                     f"{q['AM2']} / {q['AM2-PS']} |")
    L += ["", "## Descriptive", "",
          "| model | within CI: OB / PS | within UO: OB / PS | u_md: AM1 pooled, alt − I / T − alt | u_md: AM2 OB / PS |",
          "|---|---|---|---|---|"]
    for m, r in dec.items():
        if "z_v2" in r:
            q, u = r["z_v2"], r["z_umd"]
            L.append(f"| {NAME[m]} | {f(q['within_CI_OB'])} / {f(q['within_CI_PS'])} | {f(q['within_UO_OB'])} / "
                     f"{f(q['within_UO_PS'])} | {f(u['ALT_minus_I'])} / {f(u['T_minus_ALT'])} | {f(u['AM2_OB'])} / {f(u['AM2_PS'])} |")
    L += ["", f"**Declared (v2):** {json.dumps({m: r.get('declared', r.get('INVALID')) for m, r in dec.items()})}", "",
          f"Checks: counts {count_checks}; " + json.dumps({m: r.get("checks") for m, r in dec.items()}), ""]
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--counts", default="data/alternators/counts/pile_counts.csv")
    ap.add_argument("--alt-dir", default="results/{m}/das_v2/alternators", help="run dir template ({m} = model)")
    ap.add_argument("--gc-dir", default="results/{m}/das_v2/graded_check", help="graded-check run dir template")
    ap.add_argument("--out-dir", default="results/alternators")
    ap.add_argument("--report", default="reports/alternators.md")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    main(ap.parse_args())
