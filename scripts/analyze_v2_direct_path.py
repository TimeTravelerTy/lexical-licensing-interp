#!/usr/bin/env python3
"""Analysis of run_v2_direct_path.py (reports/v2_mean_ablation_direct_path_rules.md, DP).

Per frame (passive, OR, TC, active), eval plain pairs: D = TT - II (log P by), the direct part Dr = R_I - II, the
component part Dc = D - Dr, Dr split into dlogit(by) - dlogZ, the T-referenced direct part (TT - R_T), the natural
T - I by gap g, and for actives D on log P(O). Bootstrap: pairs (within band) x donor pairs, contexts averaged within
pair, seed 17, 2,000 draws, the same draws for every frame. Ratios r = Dr(F) / Dr(passive), q = D(F) / D(passive),
excess E = D(passive) - D(F). Declared: DP1 (r vs 0.5 in every non-passive frame), DP2 (D(F) within +-0.2 G(passive),
or lo95 D(F) > 0). Checks fail closed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_v2_direct_path import CFG, FRAMES


def ci(x):
    d = x[1:]
    return {"est": float(x[0]), "lo95": float(np.percentile(d, 2.5)), "hi95": float(np.percentile(d, 97.5))}


def main(a):
    run = Path(a.run_dir)
    meta = json.loads((run / "meta.json").read_text())
    K = pd.read_parquet(run / "keys.parquet")
    checks, bad = dict(meta["checks"]), []
    if not checks["head_max_abs_by"] <= 1e-4:
        bad.append(f"head {checks['head_max_abs_by']:.2e}")
    for f in FRAMES:
        if not checks["self_patch_max_abs_by"].get(f, np.inf) <= 1e-4:
            bad.append(f"self-patch {f}")
        if not checks["clamp_max_abs_by"].get(f, np.inf) <= 1e-3:
            bad.append(f"real clamp {f} {checks['clamp_max_abs_by'].get(f)}")
    if not checks["finite"]:
        bad.append("non-finite")
    # stored natural passive gap on the sampled items (bf16 there)
    cfg = CFG[a.model]
    P = pd.read_csv(Path(cfg["passive"]) / "prompts.csv")
    pid = dict(zip(P.prompt, P.pid))
    nat = pd.read_parquet(f"results/{a.model}/das_v2/expanded_eval/passive_rule/natural.parquet").set_index("pid").by
    kp = K[K.frame == "passive"].drop_duplicates("base")
    mine = (kp.good_by - kp.nat_by).mean()
    st = (nat.reindex(kp.good.map(pid)).to_numpy() - nat.reindex(kp.base.map(pid)).to_numpy()).mean()
    checks["passive_gap_vs_stored_abs"] = float(abs(mine - st))
    if not checks["passive_gap_vs_stored_abs"] <= 0.01:
        bad.append("passive natural gap vs stored")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if bad:
        (out / "direct_path_decisions.json").write_text(json.dumps({"INVALID": bad, "checks": checks}, indent=1) + "\n")
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(f"# Direct path: {a.model}\n\nINVALID: {bad}\n\nChecks: {json.dumps(checks)}\n")
        raise SystemExit(f"INVALID: {bad}")

    K = K.assign(D=K.TT_by - K.II_by, Dr=K.RI_by - K.II_by, DrT=K.TT_by - K.RT_by,
                 dlogit=K.RI_logit - K.II_logit, dlogZ=K.RI_logZ - K.II_logZ, DO=K.TT_O - K.II_O,
                 g=K.good_by - K.nat_by, gO=K.good_O - K.nat_O)
    K["Dc"] = K.D - K.Dr
    vals = ["D", "Dr", "Dc", "DrT", "dlogit", "dlogZ", "DO", "dc"]
    pairs = sorted(K.pair_id.unique())
    qs = sorted(K.donor_pair.unique())
    pix = {p: i for i, p in enumerate(pairs)}
    qix = {q: i for i, q in enumerate(qs)}
    band = K.drop_duplicates("pair_id").set_index("pair_id").band.reindex(pairs).to_numpy()
    rng = np.random.default_rng(a.seed)
    B = a.n_boot
    wp = np.ones((B + 1, len(pairs)))
    for b in np.unique(band):
        ix = np.flatnonzero(band == b)
        wp[1:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1 / len(ix)), size=B)
    wq = np.vstack([np.ones(len(qs)), rng.multinomial(len(qs), np.full(len(qs), 1 / len(qs)), size=B)])
    stat = {}
    for f in FRAMES:
        g = K[K.frame == f]
        cell = g.groupby(["pair_id", "donor_pair"])[vals].mean()  # contexts averaged within pair x donor pair
        V = np.full((len(pairs), len(qs), len(vals)), np.nan)
        V[cell.index.get_level_values(0).map(pix), cell.index.get_level_values(1).map(qix)] = cell.to_numpy()
        assert not np.isnan(V).any(), f"{f}: missing pair x donor cells"
        num = np.einsum("bp,bq,pqr->br", wp, wq, V)
        stat[f] = {v: num[:, j] / (wp.sum(1) * wq.sum(1)) for j, v in enumerate(vals)}
        gn = g.drop_duplicates(["pair_id", "context_id"]).groupby("pair_id")[["g", "gO"]].mean().reindex(pairs).to_numpy()
        stat[f]["g"] = wp @ gn[:, 0] / wp.sum(1)
        stat[f]["gO"] = wp @ gn[:, 1] / wp.sum(1)
    rows = []
    for f in FRAMES:
        s = stat[f]
        r = {"model": a.model, "site": meta["site"], "frame": f, "n_pairs": len(pairs), "keys": int((K.frame == f).sum())}
        for v in vals + ["g", "gO"]:
            r.update({f"{v}_{k}": q for k, q in ci(s[v]).items()})
        r.update({f"share_direct_{k}": q for k, q in ci(s["Dr"] / s["D"]).items()})
        if f != "passive":
            p = stat["passive"]
            r.update({f"r_{k}": q for k, q in ci(s["Dr"] / p["Dr"]).items()})
            r.update({f"q_{k}": q for k, q in ci(s["D"] / p["D"]).items()})
            r.update({f"E_{k}": q for k, q in ci(p["D"] - s["D"]).items()})
            r.update({f"Dplus20G_{k}": q for k, q in ci(s["D"] + 0.2 * p["g"]).items()})
            r.update({f"Dminus20G_{k}": q for k, q in ci(s["D"] - 0.2 * p["g"]).items()})
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(out / "direct_path.csv", index=False)
    t = T.set_index("frame")
    others = [f for f in FRAMES if f != "passive"]
    dec = {"checks": checks, "site": meta["site"]}
    if all(t.loc[f, "r_lo95"] > 0.5 for f in others):
        dec["DP1"] = "direct contribution common to frames"
    elif all(t.loc[f, "r_hi95"] < 0.5 for f in others):
        dec["DP1"] = "direct contribution largely specific to passives"
    else:
        dec["DP1"] = "mixed (per frame)"
    dec["DP2"] = {}
    for f in others:
        if t.loc[f, "Dplus20G_lo95"] > 0 and t.loc[f, "Dminus20G_hi95"] < 0:
            dec["DP2"][f] = "no detectable push"
        elif t.loc[f, "D_lo95"] > 0:
            dec["DP2"][f] = "push outside passives"
        else:
            dec["DP2"][f] = "unresolved"
    (out / "direct_path_decisions.json").write_text(json.dumps(dec, indent=1) + "\n")
    fm = lambda r, p: f"{r[p + '_est']:+.2f} [{r[p + '_lo95']:+.2f}, {r[p + '_hi95']:+.2f}]"
    L = [f"# Direct path vs components of the v2 edit: {a.model}, site {meta['site']}", "",
         "Rules: `reports/v2_mean_ablation_direct_path_rules.md` (DP). Bad bases, eval plain pairs, same donors in every "
         "frame; nats of log P(\" by\").", "", f"Checks: {json.dumps(checks)}", "",
         "| frame | natural T − I gap g | D (full edit) | Dr (direct) | Dc (components) | Dr / D | Δlogit(by) | Δlog Z | "
         "r = Dr / Dr(passive) | q = D / D(passive) | E = D(passive) − D |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T.to_dict("records"):
        ex = [fm(r, k) if r["frame"] != "passive" else "" for k in ("r", "q", "E")]
        L.append(f"| {r['frame']} | {fm(r, 'g')} | {fm(r, 'D')} | {fm(r, 'Dr')} | {fm(r, 'Dc')} | {fm(r, 'share_direct')} | "
                 f"{fm(r, 'dlogit')} | {fm(r, 'dlogZ')} | " + " | ".join(ex) + " |")
    ra = t.loc["active"]
    L += ["", f"T-referenced direct part (TT − R_T): " + ", ".join(f"{f} {fm(t.loc[f], 'DrT')}" for f in FRAMES) + ".",
          f"Actives, object readout: D(O) {fm(ra, 'DO')}, natural T − I O gap {fm(ra, 'gO')}.",
          "Coordinate difference (T − I donor, along the basis): " + ", ".join(f"{f} {t.loc[f, 'dc_est']:.2f}" for f in FRAMES) + ".",
          "", f"**Declared:** {json.dumps({k: v for k, v in dec.items() if k != 'checks'})}", ""]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(CFG))
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=17)
    main(ap.parse_args())
