#!/usr/bin/env python3
"""Per-construction mean ablation with u_md (reports/construction_ablation_umd_rules.md, CA1-CA4).

Per model, from run_construction_ablation.py runs at the first rule site (declared) and the second (descriptive), with
instruments v2, umd (u_md^v2), shuffled and random_0-2. Pair means, bootstrap over pairs (2,000, seed 17; one set of
weights per model and site, so every contrast is paired). S = 1 - g_abl / g.
  CA1  (first site, own readout) holds iff lo95 g > 0, lo95 S_umd > 0 and lo95(S_umd - S_random_j) > 0 for each j.
  CA2  S_v2 - S_umd: "v2 removes more" iff lo95 > 0; "u_md removes more" iff hi95 < 0; "comparable" iff the 90% CI
       lies inside +-0.10; else "not resolved".
  shuffled: v2 - shuffled and umd - shuffled (descriptive).
  CA3  O in OR and TC: S_O where lo95 g_O > 0, else g_O and g_O - g_abl,O in nats; paired v2 - umd; S_O - S_L.
  CA4  the second site: every quantity, no verdicts.
Checks fail closed: run checks (keys equal DP's, finite, unit norms, folds equal v2's, umd sha256 = fit_meta's), not
a smoke run; first site: natural T / I readouts equal the stored FG-MA run (1e-6), v2 and random ablations equal it
(1e-4).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FRAMES = ("passive", "active", "OR", "TC")
OWN = {"passive": "by", "active": "O", "OR": "LOR", "TC": "LTC"}
RDS = ("by", "O", "LOR", "LTC")
RULE = {"pythia": (8, 12), "gemma": (5, 8), "olmo": (9, 11)}
KEY = ["frame", "pair_id", "context_id"]


def ci(x):
    d = x[1:]
    q = lambda p: float(np.nanpercentile(d, p))
    return {"est": float(x[0]), "lo95": q(2.5), "hi95": q(97.5), "lo90": q(5), "hi90": q(95)}


def ca2_word(c):
    if c["lo95"] > 0:
        return "v2 removes more"
    if c["hi95"] < 0:
        return "u_md removes more"
    if c["lo90"] > -0.10 and c["hi90"] < 0.10:
        return "comparable"
    return "not resolved"


def check_run(m, s, d, stored, bad):
    meta = json.loads((Path(d) / "meta.json").read_text())
    N = pd.read_parquet(Path(d) / "natural.parquet")
    ck = dict(meta["checks"])
    for k in ("keys_equal_dp", "finite", "unit_norm_v2", "unit_norm_umd", "unit_norm_shuffled",
              "folds_equal_v2_umd", "folds_equal_v2_shuffled", "umd_sha_equals_fit_meta"):
        if not ck.get(k):
            bad.append(f"{m} site {s}: {k} = {ck.get(k)}")
    if meta["args"].get("max_pairs"):
        bad.append(f"{m} site {s}: smoke run")
    if meta["site"] != s:
        bad.append(f"{m}: run site {meta['site']} != {s}")
    if s == RULE[m][0]:
        F = pd.read_parquet(Path(stored) / "natural.parquet")
        mg = N.merge(F, on=KEY, suffixes=("", "_st"))
        nat = max(float(np.nanmax(np.abs(mg[f"{c}|{r}"] - mg[f"{c}|{r}_st"]))) for c in "TI" for r in RDS)
        abl = max(float(np.nanmax(np.abs(mg[f"abl_{i}_{c}|{r}"] - mg[f"abl_{i}_{c}|{r}_st"])))
                  for i in ["v2"] + [f"random_{j}" for j in range(3)] for c in "TI" for r in RDS)
        ck.update(stored_rows_matched=int(len(mg)), stored_rows=int(len(F)), natural_vs_stored_max=nat,
                  ablated_vs_stored_max=abl)
        if not (len(mg) == len(N) == len(F) and nat <= 1e-6 and abl <= 1e-4):
            bad.append(f"{m} site {s}: does not reproduce the stored FG-MA run (rows {len(mg)}/{len(N)}/{len(F)}, "
                       f"natural {nat:.2e}, ablated {abl:.2e})")
    return N, meta, ck


def main(a):
    rows, dec, allchecks, bad = [], {}, {}, []
    for m in a.models.split(","):
        for s in RULE[m]:
            d = Path(a.root.format(m=m)) / f"site{s}"
            N, meta, ck = check_run(m, s, d, a.stored.format(m=m), bad)
            allchecks[f"{m}_site{s}"] = ck
            insts = meta["instruments"]
            pairs = sorted(N.pair_id.unique())
            rng = np.random.default_rng(a.seed)
            W = np.vstack([np.ones(len(pairs)), rng.multinomial(len(pairs), np.full(len(pairs), 1 / len(pairs)), size=a.n_boot)])

            def stat(fr, v):
                sel = N.frame == fr
                g = v[sel].groupby(N.pair_id[sel]).mean().reindex(pairs).to_numpy()
                ok = ~np.isnan(g)
                return (W[:, ok] @ g[ok]) / W[:, ok].sum(1)

            first = s == RULE[m][0]
            for fr in FRAMES:
                for rd in [OWN[fr]] + (["O"] if fr in ("OR", "TC") else []):
                    g = stat(fr, N[f"T|{rd}"] - N[f"I|{rd}"])
                    ga = {i: stat(fr, N[f"abl_{i}_T|{rd}"] - N[f"abl_{i}_I|{rd}"]) for i in insts}
                    S = {i: 1 - ga[i] / g for i in insts}
                    gc = ci(g)
                    r = {"model": m, "site": s, "site_role": "first (declared)" if first else "second (descriptive)",
                         "frame": fr, "readout": rd, "own": rd == OWN[fr], "n_pairs": len(pairs),
                         "g": gc, "g_gate": bool(gc["lo95"] > 0)}
                    for i in insts:
                        r[f"S_{i}"] = ci(S[i])
                        r[f"removed_nats_{i}"] = ci(g - ga[i])
                    rand = [i for i in insts if i.startswith("random_")]
                    for i in ("v2", "umd"):
                        for j in rand:
                            r[f"{i}_minus_{j}"] = ci(S[i] - S[j])
                        r[f"{i}_minus_shuffled"] = ci(S[i] - S["shuffled"])
                    r["v2_minus_umd"] = ci(S["v2"] - S["umd"])
                    r["v2_minus_umd_nats"] = ci((g - ga["v2"]) - (g - ga["umd"]))
                    r["CA2"] = ca2_word(r["v2_minus_umd"])
                    if rd == OWN[fr]:
                        r["CA1"] = bool(r["g_gate"] and r["S_umd"]["lo95"] > 0 and all(r[f"umd_minus_{j}"]["lo95"] > 0 for j in rand))
                        r["FGMA_v2"] = bool(r["g_gate"] and r["S_v2"]["lo95"] > 0 and all(r[f"v2_minus_{j}"]["lo95"] > 0 for j in rand))
                    if rd == "O" and fr in ("OR", "TC"):  # CA3: S_O - S_L, same draws
                        gl = stat(fr, N[f"T|{OWN[fr]}"] - N[f"I|{OWN[fr]}"])
                        for i in ("v2", "umd", "shuffled"):
                            sl = 1 - stat(fr, N[f"abl_{i}_T|{OWN[fr]}"] - N[f"abl_{i}_I|{OWN[fr]}"]) / gl
                            r[f"SO_minus_SL_{i}"] = ci(S[i] - sl)
                    rows.append(r)
                    if first and rd == OWN[fr]:
                        dec.setdefault(m, {})[fr] = {"CA1": r["CA1"], "CA2": r["CA2"], "FGMA_v2_recheck": r["FGMA_v2"]}
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    flat = []
    for r in rows:
        f = {k: v for k, v in r.items() if not isinstance(v, dict)}
        for k, v in r.items():
            if isinstance(v, dict):
                f.update({f"{k}_{q}": x for q, x in v.items()})
        flat.append(f)
    pd.DataFrame(flat).to_csv(out / "construction_ablation_umd.csv", index=False)
    (out / "decisions.json").write_text(json.dumps({"INVALID": bad, "decisions": dec, "checks": allchecks}, indent=1, default=str) + "\n")
    if bad:
        raise SystemExit(f"INVALID: {bad}")
    f = lambda q: f"{q['est']:+.2f} [{q['lo95']:+.2f}, {q['hi95']:+.2f}]"
    L = ["# Per-construction mean ablation with u_md (three models)", "",
         "Rules: `reports/construction_ablation_umd_rules.md`. S = share of the model's own T − I contrast removed by "
         "setting the coordinate to its mean at the verb. Paired bootstrap over pairs (2,000, seed 17).", "",
         f"Checks: {json.dumps(allchecks, default=str)}", ""]
    for role, own in (("first (declared)", True), ("second (descriptive)", True)):
        L += [f"## {'CA1 / CA2' if role.startswith('first') else 'CA4'}: {role} rule site, own readout", "",
              "| model | site | frame (readout) | g (nats) | S v2 | S u_md | S shuffled | S random (3) | v2 − u_md | CA2 words |"
              + (" CA1 |" if role.startswith("first") else ""),
              "|---|---|---|---|---|---|---|---|---|---|" + ("---|" if role.startswith("first") else "")]
        for r in rows:
            if r["site_role"] != role or not r["own"]:
                continue
            rnd = ", ".join(f"{r[k]['est']:+.2f}" for k in sorted(r) if k.startswith("S_random_"))
            L.append(f"| {r['model']} | {r['site']} | {r['frame']} ({r['readout']}) | {f(r['g'])} | {f(r['S_v2'])} | "
                     f"{f(r['S_umd'])} | {f(r['S_shuffled'])} | {rnd} | {f(r['v2_minus_umd'])} | {r['CA2']} |"
                     + (f" {r['CA1']} |" if role.startswith("first") else ""))
        L.append("")
    L += ["## Shuffled comparator (descriptive)", "", "| model | site | frame | v2 − shuffled | u_md − shuffled |", "|---|---|---|---|---|"]
    for r in rows:
        if r["own"]:
            L.append(f"| {r['model']} | {r['site']} | {r['frame']} | {f(r['v2_minus_shuffled'])} | {f(r['umd_minus_shuffled'])} |")
    L += ["", "## CA3: the object readout in OR and TC (descriptive)", "",
          "S_O is read only where lo95 g_O > 0; otherwise the removed contrast in nats is the quantity.", "",
          "| model | site | frame | g_O (nats) | gate | S_O v2 | S_O u_md | S_O shuffled | v2 − u_md (S_O) | removed nats v2 | removed nats u_md | S_O − S_L v2 | S_O − S_L u_md |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["readout"] == "O" and r["frame"] in ("OR", "TC"):
            L.append(f"| {r['model']} | {r['site']} | {r['frame']} | {f(r['g'])} | {r['g_gate']} | {f(r['S_v2'])} | {f(r['S_umd'])} | "
                     f"{f(r['S_shuffled'])} | {f(r['v2_minus_umd'])} | {f(r['removed_nats_v2'])} | {f(r['removed_nats_umd'])} | "
                     f"{f(r['SO_minus_SL_v2'])} | {f(r['SO_minus_SL_umd'])} |")
    L += ["", f"**Declared (first rule site):** {json.dumps(dec)}", ""]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="pythia,gemma,olmo")
    ap.add_argument("--root", default="results/{m}/das_v2/construction_ablation_umd")
    ap.add_argument("--stored", default="results/{m}/das_v2/construction_ablation")
    ap.add_argument("--out-dir", default="results/construction_ablation_umd")
    ap.add_argument("--report", default="results/construction_ablation_umd/ca_tables.md")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    main(ap.parse_args())
