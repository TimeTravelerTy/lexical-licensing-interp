#!/usr/bin/env python3
"""Per-construction mean ablation, analysis (FG-MA, three models). Own readout per frame (passive by, active O,
OR L_OR, TC L_TC); pair means, bootstrap over pairs (2,000, seed 17). Declared per model and frame: lo95 g > 0,
lo95 S_v2 > 0 and lo95(S_v2 - S_random_j) > 0 for each j. Checks: keys equal DP's, finite, not a smoke run; Pythia
reproduces the FG run's mean-ablation readouts (1e-4).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FRAMES = ("passive", "active", "OR", "TC")
OWN = {"passive": "by", "active": "O", "OR": "LOR", "TC": "LTC"}


def ci(x):
    d = x[1:]
    return {"est": float(x[0]), "lo95": float(np.nanpercentile(d, 2.5)), "hi95": float(np.nanpercentile(d, 97.5))}


def main(a):
    rows, dec = [], {}
    for spec in a.runs.split(","):
        m, d = spec.split("=")
        meta = json.loads((Path(d) / "meta.json").read_text())
        N = pd.read_parquet(Path(d) / "natural.parquet")
        bad = [k for k in ("keys_equal_dp", "finite") if not meta["checks"].get(k)]
        if meta["args"].get("max_pairs"):
            bad.append("smoke run")
        if m == "pythia" and Path(a.fg_natural).exists():
            F = pd.read_parquet(a.fg_natural)
            mg = N.merge(F, on=["frame", "pair_id", "context_id"], suffixes=("", "_fg"))
            dif = max(float(np.nanmax(np.abs(mg[f"abl_v2_{s}|{r}"] - mg[f"abl_v2_{s}|{r}_fg"]))) for s in "TI" for r in OWN.values())
            meta["checks"]["reproduces_fg_max"] = dif
            if not (len(mg) == len(N) and dif <= 1e-4):
                bad.append(f"Pythia does not reproduce FG ({dif:.2e})")
        if bad:
            dec[m] = {"INVALID": bad}
            continue
        pairs = sorted(N.pair_id.unique())
        rng = np.random.default_rng(a.seed)
        W = np.vstack([np.ones(len(pairs)), rng.multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)), size=a.n_boot)])

        def stat(fr, v):
            g = v[N.frame == fr].groupby(N.pair_id[N.frame == fr]).mean().reindex(pairs).to_numpy()
            ok = ~np.isnan(g)
            return (W[:, ok] @ g[ok]) / W[:, ok].sum(1)

        dec[m] = {"site": meta["site"], "checks": meta["checks"], "FGMA": {}}
        for fr in FRAMES:
            rd = OWN[fr]
            g = stat(fr, N[f"T|{rd}"] - N[f"I|{rd}"])
            S = {i: 1 - stat(fr, N[f"abl_{i}_T|{rd}"] - N[f"abl_{i}_I|{rd}"]) / g for i in ["v2"] + [f"random_{j}" for j in range(3)]}
            r = {"model": m, "frame": fr, "readout": rd, "g": ci(g), "S_v2": ci(S["v2"]),
                 **{f"S_random_{j}": ci(S[f"random_{j}"]) for j in range(3)},
                 **{f"diff_{j}": ci(S["v2"] - S[f"random_{j}"]) for j in range(3)}}
            rows.append(r)
            dec[m]["FGMA"][fr] = bool(r["g"]["lo95"] > 0 and r["S_v2"]["lo95"] > 0 and all(r[f"diff_{j}"]["lo95"] > 0 for j in range(3)))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "construction_ablation_decisions.json").write_text(json.dumps({"decisions": dec, "rows": rows}, indent=1) + "\n")
    f = lambda q: f"{q['est']:+.2f} [{q['lo95']:+.2f}, {q['hi95']:+.2f}]"
    L = ["# Per-construction mean ablation of the v2 coordinate (three models)", "",
         "Rules: `reports/graded_gating_scale_rules.md` (FG-MA, extended). Own readout per frame; share of the model's own "
         "T − I contrast removed by setting the coordinate to its mean at the verb; random directions beside.", "",
         "| model | frame (readout) | natural gap g | S (v2) | S random (3) | holds |", "|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['model']} | {r['frame']} ({r['readout']}) | {f(r['g'])} | {f(r['S_v2'])} | "
                 + ", ".join(f"{r[f'S_random_{j}']['est']:+.2f}" for j in range(3)) + f" | {dec[r['model']]['FGMA'][r['frame']]} |")
    L += ["", f"**Declared:** {json.dumps({k: (v.get('FGMA') or v) for k, v in dec.items()})}",
          f"Checks: {json.dumps({k: v.get('checks') for k, v in dec.items()})}", ""]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--fg-natural", default="results/pythia/das_v2/frame_gating/natural.parquet")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    main(ap.parse_args())
