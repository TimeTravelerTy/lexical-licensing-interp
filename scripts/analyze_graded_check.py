#!/usr/bin/env python3
"""Graded check, analysis (reports/graded_gating_scale_rules.md, GC).

Per model (run dirs of run_graded_check.py), along v2 (declared) and u_md (descriptive), within T and within I
(prep_object indicator as a covariate): partial Spearman of z with OB given (PS, F) and with PS given (OB, F); 95% CI by
bootstrap over verbs (2,000 draws, seed 17). Pile counts: round-6, verb-position and graded-check count files.
OB = sum obj / (sum obj + sum end) over 6 pronoun variants (needs >= 10); PS = (was + were + been) / overall (needs
overall >= 100); F = log10 overall.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

def rankdata(v):
    return pd.Series(v).rank(method="average").to_numpy()


PRON = ("he", "she", "they", "He", "She", "They")
COUNTS = ("data/round6/counts/pile_counts.csv", "data/verb_positions/counts/pile_counts.csv",
          "data/graded_check/counts/pile_counts.csv")


def counts():
    C = pd.concat([pd.read_csv(f, usecols=["verb", "slot", "count"]) for f in COUNTS if Path(f).exists()])
    C = C.drop_duplicates(["verb", "slot"]).pivot(index="verb", columns="slot", values="count")
    obj = C[[f"obj_{p}" for p in PRON]].sum(1, min_count=6)
    end = C[[f"end_{p}" for p in PRON]].sum(1, min_count=6)
    tot = obj + end
    out = pd.DataFrame({"OB": np.where(tot >= 10, obj / tot, np.nan),
                        "PS": np.where(C.overall >= 100, (C.be_was + C.be_were + C.be_been) / C.overall, np.nan),
                        "F": np.log10(C.overall.where(C.overall > 0)), "n_objend": tot, "overall": C.overall},
                       index=C.index)
    return out


def partial_spearman(y, x, Z):
    r = lambda v: rankdata(v)
    Zr = np.column_stack([np.ones(len(y))] + [r(z) for z in Z.T]) if Z.size else np.ones((len(y), 1))
    res = lambda v: v - Zr @ np.linalg.lstsq(Zr, v, rcond=None)[0]
    a, b = res(r(y)), res(r(x))
    return float(np.corrcoef(a, b)[0, 1])


def boot(df, y, x, cov, B, seed):
    rng = np.random.default_rng(seed)
    n = len(df)
    Y, X, Z = df[y].to_numpy(), df[x].to_numpy(), df[cov].to_numpy(float)
    est = partial_spearman(Y, X, Z)
    bs = []
    for _ in range(B):
        ix = rng.integers(0, n, n)
        bs.append(partial_spearman(Y[ix], X[ix], Z[ix]))
    bs = np.array(bs)
    return {"est": est, "lo95": float(np.nanpercentile(bs, 2.5)), "hi95": float(np.nanpercentile(bs, 97.5))}


def main(a):
    C = counts()
    rows, dec = [], {}
    Q = pd.read_csv("data/graded_check/counts/queries.csv")
    got = set(zip(*[pd.read_csv(f, usecols=["verb", "slot"]).pipe(lambda d: (d.verb, d.slot)) for f in COUNTS[2:3]][0])) \
        if Path(COUNTS[2]).exists() else set()
    missing = [k for k in zip(Q.verb, Q.slot) if k not in got]
    if missing:
        raise SystemExit(f"INVALID: {len(missing)} graded-check count queries not fetched")
    for spec in a.runs.split(","):
        m, d = spec.split("=")
        mt = json.loads((Path(d) / "meta.json").read_text())
        if mt["args"].get("max_verbs"):
            raise SystemExit(f"INVALID: {m} run is a smoke run")
        bad_sep = {k: v["separation_sd"] for k, v in mt["scale"].items() if not abs(v["separation_sd"]) >= 0.5}  # magnitude (basis sign is arbitrary; z absorbs it)
        if bad_sep:
            raise SystemExit(f"INVALID: {m} bases with class separation < 0.5 sd: {bad_sep}")
        V = pd.read_csv(Path(d) / "verbs.csv").join(C, on="part")
        V["prep"] = (V.subtype == "prep_object").astype(float)
        dec[m] = {}
        for inst in ("v2", "umd"):
            for cls in ("T", "I", "I plain", "I prep"):
                sub = {"T": V.cls == "T", "I": V.cls == "I", "I plain": V.subtype == "plain", "I prep": V.subtype == "prep_object"}[cls]
                g = V[sub].dropna(subset=["OB", "PS", "F", f"z_{inst}"])
                extra = ["prep"] if cls == "I" else []
                r = {"model": m, "instrument": inst, "class": cls, "n": len(g),
                     "n_excluded": int(sub.sum() - len(g))}
                for x, cov in (("OB", ["PS", "F"] + extra), ("PS", ["OB", "F"] + extra)):
                    q = boot(g, f"z_{inst}", x, cov, a.n_boot, a.seed)
                    r.update({f"{x}_{k}": v for k, v in q.items()})
                    r[f"{x}_raw"] = float(g[f"z_{inst}"].rank().corr(g[x].rank()))
                r["F_raw"] = float(g[f"z_{inst}"].rank().corr(g.F.rank()))
                r["M_raw"] = float(g[f"z_{inst}"].rank().corr(g.M.rank()))
                rows.append(r)
        t = pd.DataFrame([r for r in rows if r["model"] == m and r["instrument"] == "v2"]).set_index("class")
        ob = {c: bool(t.loc[c, "OB_lo95"] > 0) for c in ("T", "I")}
        ps = {c: bool(t.loc[c, "PS_lo95"] > 0) for c in ("T", "I")}
        if all(ob.values()) and all(ps.values()):
            rd = "both"
        elif all(ob.values()):
            rd = "tracks object-taking"
        elif all(ps.values()):
            rd = "tracks passivizability"
        elif not any(ob.values()) and not any(ps.values()):
            rd = "unresolved"
        else:
            rd = "class-specific: " + ", ".join(f"{c} {'OB' if ob[c] else ''}{'+' if ob[c] and ps[c] else ''}{'PS' if ps[c] else ''}" for c in ("T", "I"))
        dec[m] = {"GC_OB": ob, "GC_PS": ps, "reading": rd,
                  "excluded_by_subtype": V[V[["OB", "PS", "F"]].isna().any(axis=1)].subtype.value_counts().to_dict()}
    ms = [k for k in dec]
    dec["paper"] = {x: {"models_both_classes": [k for k in ms if all(dec[k][f"GC_{x}"].values())],
                        "stated": sum(all(dec[k][f"GC_{x}"].values()) for k in ms) >= 2} for x in ("OB", "PS")}
    T = pd.DataFrame(rows)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "graded_check.csv", index=False)
    (out / "graded_check_decisions.json").write_text(json.dumps(dec, indent=1) + "\n")
    f = lambda r, k: f"{r[k + '_est']:+.2f} [{r[k + '_lo95']:+.2f}, {r[k + '_hi95']:+.2f}]"
    L = ["# Graded check: what the coordinate's within-class order tracks", "",
         "Rules: `reports/graded_gating_scale_rules.md` (GC). Partial Spearman of the verb's position with corpus object "
         "bias (OB) given passive share and frequency, and with passive share (PS) given OB and frequency; within class "
         "(I: prep_object indicator as covariate). Raw Spearman beside; M is the model's own object expectation in the "
         "same prompts (circular, descriptive).", "",
         "| model | instrument | class | n (excluded) | OB partial | PS partial | OB raw | PS raw | F raw | M raw |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['model']} | {r['instrument']} | {r['class']} | {r['n']} ({r['n_excluded']}) | {f(r, 'OB')} | "
                 f"{f(r, 'PS')} | {r['OB_raw']:+.2f} | {r['PS_raw']:+.2f} | {r['F_raw']:+.2f} | {r['M_raw']:+.2f} |")
    L += ["", f"**Declared (v2):** {json.dumps(dec)}", ""]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True, help="model=run_dir,...")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    main(ap.parse_args())
