#!/usr/bin/env python3
"""Size-matched random edits on the object-relative / tough readouts (Dec 2, added during drafting, not declared).

Companion of `run_matched_random_passive.py` for OR / TC. The same three random directions per fold
(`c1_controls/bases/random_{draw}_site{site}`, `make_control_bases.py`) patch every OR / TC plan row through
`run_construction_test.py --match-bases`, which rescales each row's edit to the displacement norm the DAS edit
(v2, `bases_rank1.npz`) would have on that row. `analyze_constructions.py --draws` on the eval view then gives
seeded bootstrap draws of D_bad (O, L) that are paired with the DAS run's.

  bases   --model m --draw d   write the random bases as an npz with run_construction_test's keys (rule sites);
                               check v2's bases_rank1.npz equals each site's stored final bases
  compare --model m            DAS vs size-matched random per construction, rule site and readout (O, L):
                               random D, share of DAS, DAS - random, random / natural gap -> comparison.json / .csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RULE = {"pythia": (8, 12), "gemma": (5, 8), "olmo": (9, 11)}
KEYS = [(k, f) for k in range(3) for f in range(5)]


def root(m):
    return Path(f"results/{m}/das_v2")


def out_dir(m):
    return root(m) / "matched_random_constructions"


def bases(a):
    import torch

    T = root(a.model)
    das = np.load(T / "bases_rank1.npz")
    site_dirs = json.loads((T / "expanded_eval/passive_rule/run_meta.json").read_text())["args"]["site_dirs"]
    arrays = {}
    for s in RULE[a.model]:
        stored = torch.load(Path(site_dirs[str(s)]) / "bases.pt")
        rnd = torch.load(T / f"c1_controls/bases/random_{a.draw}_site{s}/bases.pt")
        for k, f in KEYS:
            name = f"das_site{s}_s{k}_f{f}"
            ref = stored[f"r1_s{k}_f{f}"].float().numpy().reshape(-1)
            assert np.allclose(das[name].reshape(-1), ref, atol=1e-6), f"bases_rank1.npz differs from {site_dirs[str(s)]}"
            r = rnd[f"r1_s{k}_f{f}"].float().numpy().reshape(-1)
            assert r.shape == ref.shape and abs(np.linalg.norm(r) - 1) < 1e-4
            arrays[name] = r.astype(np.float32)
    o = out_dir(a.model)
    o.mkdir(parents=True, exist_ok=True)
    np.savez(o / f"random_{a.draw}_bases.npz", **arrays)
    print(f"{a.model} draw {a.draw}: {len(arrays)} random bases at sites {RULE[a.model]}")


def ci(x):
    b = x[1:][np.isfinite(x[1:])]
    return {"est": float(x[0]), "lo95": float(np.quantile(b, 0.025)), "hi95": float(np.quantile(b, 0.975))}


def compare(a):
    o = out_dir(a.model)
    das = np.load(o / "v2_eval_draws.npz")
    rnd = [np.load(o / f"random_{d}" / "eval_draws.npz") for d in range(3)]
    readouts = list(das["readouts"])
    rows, report = [], {"model": a.model, "view": "eval", "sites": list(RULE[a.model]), "cells": {}}
    for cons in ("OR", "TC"):
        for s in RULE[a.model]:
            key = f"{cons}_site{s}_D_bad"
            gap = das[f"{cons}_site{s}_nat_gap"]
            for r in rnd:  # same plan, seed and natural pass -> identical natural-gap draws
                assert np.allclose(r[f"{cons}_site{s}_nat_gap"], gap, equal_nan=True)
            d = das[key]
            draws = {str(i): r[key] for i, r in enumerate(rnd)}
            draws["mean_of_three"] = np.mean([r[key] for r in rnd], axis=0)
            cell = {}
            for j, rd in enumerate(readouts):
                g, dd = gap[:, j], d[:, j]
                with np.errstate(divide="ignore", invalid="ignore"):
                    entry = {"natural_gap": ci(g), "das": ci(dd), "das_over_gap": ci(dd / g), "random": {}}
                    for name, x in draws.items():
                        x = x[:, j]
                        entry["random"][name] = {"nats": ci(x), "share_of_das": ci(x / dd),
                                                 "das_minus_random": ci(dd - x), "over_gap": ci(x / g),
                                                 "net_over_gap": ci((dd - x) / g)}
                cell[rd] = entry
                m3 = entry["random"]["mean_of_three"]
                rows.append({"model": a.model, "construction": cons, "site": s, "readout": rd,
                             "G": entry["natural_gap"]["est"], "D_das": entry["das"]["est"],
                             "D_das_over_G": entry["das_over_gap"]["est"],
                             "D_random": m3["nats"]["est"], "D_random_lo95": m3["nats"]["lo95"],
                             "D_random_hi95": m3["nats"]["hi95"], "share_of_das": m3["share_of_das"]["est"],
                             "das_minus_random_lo95": m3["das_minus_random"]["lo95"],
                             "net_over_G": m3["net_over_gap"]["est"],
                             "draw_shares": [round(draws_share, 4) for draws_share in
                                             (entry["random"][str(i)]["share_of_das"]["est"] for i in range(3))]})
            report["cells"][f"{cons}_site{s}"] = cell
    (o / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    T = pd.DataFrame(rows)
    T.to_csv(o / "comparison.csv", index=False)
    pd.set_option("display.width", 220)
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("bases", "compare"))
    ap.add_argument("--model", choices=RULE, required=True)
    ap.add_argument("--draw", type=int, choices=range(3))
    a = ap.parse_args()
    bases(a) if a.cmd == "bases" else compare(a)
