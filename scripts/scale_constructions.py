#!/usr/bin/env python3
"""Scale check beyond passive *by* (reports/scale_constructions_rules.md): OR / TC transfer (ST) and per-construction
mean ablation (SA) in Pythia-6.9B / 12B with the stored SC fits.

  bases   --scale s     one npz per instrument with run_construction_test's keys (das_site{site}_s{k}_f{f}), from
                        results/pythia_{s}/scale_umd/bases/{inst}.pt; checks 15 keys and unit norms; sha256 -> bases_meta.json
  analyze               ST readings from each instrument's eval-view summary and paired draws, SA shares from the
                        ablation runs; results/pythia_scale/scale_constructions*.{csv,json}, reports/scale/scale_constructions.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SITE = {"6.9b": 11, "12b": 12}
INSTS = ("das", "umd", "shuffled", "random_0", "random_1", "random_2")
NUM = {"OR": "MAIN", "TC": "END"}
FRAMES = ("passive", "active", "OR", "TC")
OWN = {"passive": "by", "active": "O", "OR": "LOR", "TC": "LTC"}


def root(s):
    return Path(f"results/pythia_{s}/scale_constructions")


def bases(a):
    import torch

    o = root(a.scale)
    o.mkdir(parents=True, exist_ok=True)
    site, meta = SITE[a.scale], {}
    for n in INSTS:
        f = Path(f"results/pythia_{a.scale}/scale_umd/bases/{n}.pt")
        raw = torch.load(f)
        keys = [f"r1_s{k}_f{fo}" for k in range(3) for fo in range(5)]
        assert sorted(k for k in raw if k.startswith("r1_")) == sorted(keys), (n, sorted(raw))
        arr = {}
        for k in range(3):
            for fo in range(5):
                v = raw[f"r1_s{k}_f{fo}"].float().numpy().reshape(-1)
                assert abs(np.linalg.norm(v) - 1) < 1e-4, (n, k, fo)
                arr[f"das_site{site}_s{k}_f{fo}"] = v.astype(np.float32)
        np.savez(o / f"bases_{n}.npz", **arr)
        meta[n] = {"source": str(f), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
    (o / "bases_meta.json").write_text(json.dumps({"site": site, "instruments": meta}, indent=1) + "\n")
    print(json.dumps(meta, indent=1))


def ci(x):
    d = x[1:][np.isfinite(x[1:])]
    return {"est": float(x[0]), "lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5))}


def transfer(s, rows, dec):
    o, site = root(s), SITE[s]
    draws = {n: np.load(o / n / "eval_draws.npz") for n in INSTS}
    for n in INSTS:  # identical natural-gap draws across instruments (same plan, seed, natural pass)
        for c in ("OR", "TC"):
            assert np.allclose(draws[n][f"{c}_site{site}_nat_gap"], draws["das"][f"{c}_site{site}_nat_gap"], equal_nan=True), (s, n, c)
    dec[s]["ST"] = {}
    for c in ("OR", "TC"):
        G = draws["das"][f"{c}_site{site}_nat_gap"]
        cell = {}
        for n in INSTS:
            S = pd.read_csv(o / n / "eval" / "constructions_summary.csv")
            g = pd.read_csv(o / n / "eval" / "tc_baseform_gate.csv")
            q = S[(S.construction == c) & (S.site == site)].set_index(["quantity", "readout"])
            L, O, GL = q.loc[("D_bad", "L")], q.loc[("D_bad", "O")], q.loc[("nat_gap", "L")]
            gate_tc = bool(g.set_index("site")["pass"].get(site, False))
            gate = bool(GL.lo95 > 0 and (c == "OR" or gate_tc))
            l_rise, o_beyond = bool(gate and L.minus20gap_lo95 > 0), bool(O.minusgap_lo95 > 0)
            rd = ("licensing-like" if l_rise and not o_beyond else "licensing plus overshoot" if l_rise
                  else "surface" if o_beyond else "unresolved") if gate else "unresolved (gate)"
            D = draws[n][f"{c}_site{site}_D_bad"]
            cell[n] = {"L_rise": l_rise, "O_beyond": o_beyond, "gate": gate, "reading": rd,
                       "DL_over_GL": ci(D[:, 1] / G[:, 1]), "DO_over_GO": ci(D[:, 0] / G[:, 0]),
                       "DO_minus_GO": ci(D[:, 0] - G[:, 0]), "DL": ci(D[:, 1]), "DO": ci(D[:, 0])}
            rows.append({"part": "ST", "model": s, "site": site, "construction": c, "instrument": n, "reading": rd,
                         "gate_ok": gate, "tc_gate": gate_tc if c == "TC" else None, "GL": float(G[0, 1]),
                         "DL_GL": cell[n]["DL_over_GL"]["est"], "DL_GL_lo95": cell[n]["DL_over_GL"]["lo95"],
                         "DL_GL_hi95": cell[n]["DL_over_GL"]["hi95"], "DO_GO": cell[n]["DO_over_GO"]["est"],
                         "DO_minus_GO_lo95": cell[n]["DO_minus_GO"]["lo95"]})
        dl = lambda n: draws[n][f"{c}_site{site}_D_bad"][:, 1]
        a1 = ci(dl("das") - dl("shuffled"))
        rnd_ok = all(abs(cell[f"random_{j}"]["DL"]["est"]) <= 0.1 * float(G[0, 1]) for j in range(3))
        dec[s]["ST"][c] = {"ST1": bool(cell["das"]["L_rise"] and rnd_ok), "random_within_0.1G": rnd_ok,
                           "ST_A1": bool(a1["lo95"] > 0), "das_minus_shuffled_DL": a1,
                           "readings": {n: cell[n]["reading"] for n in INSTS}}


def ablation(s, rows, dec, n_boot, seed):
    d = root(s) / "ablation"
    meta = json.loads((d / "meta.json").read_text())
    N = pd.read_parquet(d / "natural.parquet")
    sc = json.loads(Path(f"results/pythia_{s}/scale_constructions/bases_meta.json").read_text())["instruments"]
    bad = [k for k, v in meta["checks"].items() if v is False]
    bad += [f"sha {n}" for n in ("das", "umd", "shuffled") if meta["bases_sha256"][n] != sc[n]["sha256"]]
    if not meta["checks"].get("keys_equal_dp"):
        bad.append("keys differ from Pythia-1.4B's direct-path keys")
    if bad:
        dec[s]["SA"] = {"INVALID": bad}
        return
    pairs = sorted(N.pair_id.unique())
    rng = np.random.default_rng(seed)
    W = np.vstack([np.ones(len(pairs)), rng.multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)), size=n_boot)])

    def stat(fr, v):
        g = v[N.frame == fr].groupby(N.pair_id[N.frame == fr]).mean().reindex(pairs).to_numpy()
        ok = ~np.isnan(g)
        return (W[:, ok] @ g[ok]) / W[:, ok].sum(1)

    dec[s]["SA"] = {}
    for fr in FRAMES:
        rd = OWN[fr]
        g = stat(fr, N[f"T|{rd}"] - N[f"I|{rd}"])
        S = {i: 1 - stat(fr, N[f"abl_{i}_T|{rd}"] - N[f"abl_{i}_I|{rd}"]) / g for i in meta["instruments"]}
        holds = {i: bool(ci(g)["lo95"] > 0 and ci(S[i])["lo95"] > 0
                         and all(ci(S[i] - S[f"random_{j}"])["lo95"] > 0 for j in range(3))) for i in ("das", "umd")}
        dec[s]["SA"][fr] = {"SA1": holds["das"], "SA1_umd": holds["umd"], "das_minus_umd": ci(S["das"] - S["umd"])}
        rows.append({"part": "SA", "model": s, "site": meta["site"], "construction": fr, "readout": rd, "g": ci(g)["est"],
                     "g_lo95": ci(g)["lo95"], **{f"S_{i}": ci(S[i])["est"] for i in meta["instruments"]},
                     **{f"S_{i}_lo95": ci(S[i])["lo95"] for i in ("das", "umd")},
                     **{f"S_{i}_hi95": ci(S[i])["hi95"] for i in ("das", "umd")}})


def analyze(a):
    rows, dec = [], {}
    for s in SITE:
        if not (root(s) / "das" / "eval_draws.npz").exists():
            continue
        dec[s] = {}
        transfer(s, rows, dec)
        if (root(s) / "ablation" / "meta.json").exists():
            ablation(s, rows, dec, a.n_boot, a.seed)
    T = pd.DataFrame(rows)
    out = Path("results/pythia_scale")
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "scale_constructions.csv", index=False)
    (out / "scale_constructions_decisions.json").write_text(json.dumps(dec, indent=1) + "\n")
    L = ["# Scale check beyond passive *by*: OR / TC transfer and per-construction mean ablation (Pythia-6.9B / 12B)", "",
         "Rules: `reports/scale_constructions_rules.md`. Stored SC fits; Pythia-1.4B's eval view (89 plain pairs).", "",
         "## OR / TC transfer (bad-base D, eval plain)", "",
         "| model | cons | instrument | reading | D_L / G_L | D_O / G_O | lo95(D_O − G_O) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["part"] == "ST":
            L.append(f"| {r['model']} | {r['construction']} | {r['instrument']} | {r['reading']} | {r['DL_GL']:+.2f} "
                     f"[{r['DL_GL_lo95']:+.2f}, {r['DL_GL_hi95']:+.2f}] | {r['DO_GO']:+.2f} | {r['DO_minus_GO_lo95']:+.2f} |")
    L += ["", "## Per-construction mean ablation (S = share of the natural T − I contrast removed)", "",
          "| model | frame | g | S das | S umd | S shuffled | S random (3) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["part"] == "SA":
            L.append(f"| {r['model']} | {r['construction']} | {r['g']:+.2f} | {r['S_das']:+.2f} [{r['S_das_lo95']:+.2f}, "
                     f"{r['S_das_hi95']:+.2f}] | {r['S_umd']:+.2f} [{r['S_umd_lo95']:+.2f}, {r['S_umd_hi95']:+.2f}] | "
                     f"{r['S_shuffled']:+.2f} | " + ", ".join(f"{r[f'S_random_{j}']:+.2f}" for j in range(3)) + " |")
    L += ["", f"**Declared:** {json.dumps(dec, default=str)}", ""]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("bases", "analyze"))
    ap.add_argument("--scale", choices=list(SITE))
    ap.add_argument("--report", default="reports/scale/scale_constructions.md")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    bases(a) if a.cmd == "bases" else analyze(a)
