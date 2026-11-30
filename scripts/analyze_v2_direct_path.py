#!/usr/bin/env python3
"""Analysis of run_v2_direct_path.py (reports/v2_mean_ablation_direct_path_rules.md, DP; amended Nov 30 before any
full run).

Per frame (passive, OR, TC, active), eval plain pairs: D = TT - II (log P by), the direct part Dr = R_I - II, the
component part Dc = D - Dr, Dr split into dlogit(by) - dlogZ, the T-referenced direct part (TT - R_T), the natural
T - I by gap g, absolute probability changes and baselines, and for actives D on log P(O).
Bootstrap: pairs (within band) x donor pairs (presence-weighted: each pair's held-out donor pairs), contexts averaged
within pair x donor pair, seed 17, 2,000 draws, the same draws for every frame.
Declared: DP1 gated on lo95 Dr(passive) > 0, then Dr(F) - 0.5 Dr(passive) in every non-passive frame (reversals
listed); DP2 per frame: positive (lo95 D(F) > 0), within +-0.2 G(passive), larger in passives (lo95 E > 0), reported
separately. Checks fail closed.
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
    return {"est": float(x[0]), "lo95": float(np.nanpercentile(d, 2.5)), "hi95": float(np.nanpercentile(d, 97.5))}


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
        if not checks.get("clamp_x_rel_max", {}).get(f, np.inf) <= 1e-5:  # relative to max |x_II| (amended)
            bad.append(f"real clamp final-norm input {f}")
    if not checks["finite"]:
        bad.append("non-finite")
    v2meta = json.loads(Path(f"results/{a.model}/das_v2/expanded_eval/passive_rule/run_meta.json").read_text())
    if checks.get("bases_sha256") != v2meta["bases_sha256"][str(meta["site"])]:
        bad.append("v2 bases sha256")
    # stored natural passive gap on the sampled items (bf16 there), one row per pair x context
    cfg = CFG[a.model]
    P = pd.read_csv(Path(cfg["passive"]) / "prompts.csv")
    pid = dict(zip(P.prompt, P.pid))
    nat = pd.read_parquet(f"results/{a.model}/das_v2/expanded_eval/passive_rule/natural.parquet").set_index("pid").by
    kp = K[K.frame == "passive"].drop_duplicates(["pair_id", "context_id"])
    sg, sb = nat.reindex(kp.good.map(pid)).to_numpy(), nat.reindex(kp.base.map(pid)).to_numpy()
    if np.isnan(sg).any() or np.isnan(sb).any():
        bad.append("stored natural join")
    checks["passive_gap_vs_stored_abs"] = float(abs((kp.good_by - kp.nat_by).mean() - np.nanmean(sg - sb)))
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
                 dp=np.exp(K.TT_by) - np.exp(K.II_by), pII=np.exp(K.II_by), pnat=np.exp(K.nat_by),
                 g=K.good_by - K.nat_by, gO=K.good_O - K.nat_O)
    K["Dc"] = K.D - K.Dr
    vals = ["D", "Dr", "Dc", "DrT", "dlogit", "dlogZ", "DO", "dc", "dp", "pII", "pnat"]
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
        V = np.zeros((len(pairs), len(qs), len(vals)))
        M = np.zeros((len(pairs), len(qs)))
        pi = cell.index.get_level_values(0).map(pix).to_numpy()
        qi = cell.index.get_level_values(1).map(qix).to_numpy()
        V[pi, qi], M[pi, qi] = cell.to_numpy(), 1
        assert (M.sum(1) > 0).all(), f"{f}: a pair without donors"
        num = np.einsum("bq,pqr->bpr", wq, V * M[..., None])
        den = wq @ M.T  # [B+1, P]
        with np.errstate(invalid="ignore", divide="ignore"):
            pv = num / den[..., None]  # NaN where a draw gives all of a pair's donors weight 0
        ok = ~np.isnan(pv[..., 0])
        w = wp * ok
        stat[f] = {v: np.nansum(pv[..., j] * wp, 1) / w.sum(1) for j, v in enumerate(vals)}
        gn = g.drop_duplicates(["pair_id", "context_id"]).groupby("pair_id")[["g", "gO"]].mean().reindex(pairs).to_numpy()
        stat[f]["g"] = wp @ gn[:, 0] / wp.sum(1)
        stat[f]["gO"] = wp @ gn[:, 1] / wp.sum(1)
    others = [f for f in FRAMES if f != "passive"]
    p = stat["passive"]
    rows = []
    for f in FRAMES:
        s = stat[f]
        r = {"model": a.model, "site": meta["site"], "frame": f, "n_pairs": len(pairs), "keys": int((K.frame == f).sum())}
        for v in vals + ["g", "gO"]:
            r.update({f"{v}_{k}": q for k, q in ci(s[v]).items()})
        r.update({f"share_direct_{k}": q for k, q in ci(s["Dr"] / s["D"]).items()})
        if f != "passive":
            r.update({f"r_{k}": q for k, q in ci(s["Dr"] / p["Dr"]).items()})
            r.update({f"half_{k}": q for k, q in ci(s["Dr"] - 0.5 * p["Dr"]).items()})
            r.update({f"q_{k}": q for k, q in ci(s["D"] / p["D"]).items()})
            r.update({f"E_{k}": q for k, q in ci(p["D"] - s["D"]).items()})
            r.update({f"Dplus20G_{k}": q for k, q in ci(s["D"] + 0.2 * p["g"]).items()})
            r.update({f"Dminus20G_{k}": q for k, q in ci(s["D"] - 0.2 * p["g"]).items()})
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(out / "direct_path.csv", index=False)
    t = T.set_index("frame")
    dec = {"checks": checks, "site": meta["site"], "gate_Dr_passive": bool(t.loc["passive", "Dr_lo95"] > 0)}
    if not dec["gate_Dr_passive"]:
        dec["DP1"] = "no decision (passive direct part not clearly positive)"
    elif all(t.loc[f, "half_lo95"] > 0 for f in others):
        dec["DP1"] = "direct contribution common to frames"
    elif all(t.loc[f, "half_hi95"] < 0 for f in others):
        dec["DP1"] = "direct contribution largely specific to passives"
    else:
        dec["DP1"] = "mixed (per frame)"
    dec["DP1_reversals"] = [f for f in others if t.loc[f, "Dr_hi95"] < 0]
    dec["DP2"] = {f: {"positive": bool(t.loc[f, "D_lo95"] > 0),
                      "within_0.2G": bool(t.loc[f, "Dplus20G_lo95"] > 0 and t.loc[f, "Dminus20G_hi95"] < 0),
                      "larger_in_passives": bool(t.loc[f, "E_lo95"] > 0)} for f in others}
    (out / "direct_path_decisions.json").write_text(json.dumps(dec, indent=1) + "\n")
    fm = lambda r, k: f"{r[k + '_est']:+.2f} [{r[k + '_lo95']:+.2f}, {r[k + '_hi95']:+.2f}]"
    f3 = lambda r, k: f"{r[k + '_est']:+.3f} [{r[k + '_lo95']:+.3f}, {r[k + '_hi95']:+.3f}]"
    L = [f"# Direct path vs components of the v2 edit: {a.model}, site {meta['site']}", "",
         "Rules: `reports/v2_mean_ablation_direct_path_rules.md` (DP, amended before any full run). Bad bases, eval "
         "plain pairs; per (pair, slot) the same fold, held-out donor pairs and donor subjects in every frame; nats of "
         "log P(\" by\").", "", f"Checks: {json.dumps(checks)}", "",
         "| frame | natural T − I gap g | D (full edit) | Dr (direct) | Dc (components) | Dr / D | Δlogit(by) | Δlog Z | "
         "r = Dr / Dr(passive) | q = D / D(passive) | E = D(passive) − D |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in T.to_dict("records"):
        ex = [fm(r, k) if r["frame"] != "passive" else "" for k in ("r", "q", "E")]
        L.append(f"| {r['frame']} | {fm(r, 'g')} | {fm(r, 'D')} | {fm(r, 'Dr')} | {fm(r, 'Dc')} | {fm(r, 'share_direct')} | "
                 f"{fm(r, 'dlogit')} | {fm(r, 'dlogZ')} | " + " | ".join(ex) + " |")
    ra = t.loc["active"]
    L += ["", "T-referenced direct part (TT − R_T): " + ", ".join(f"{f} {fm(t.loc[f], 'DrT')}" for f in FRAMES) + ".",
          "Dr(F) − 0.5 Dr(passive): " + ", ".join(f"{f} {f3(t.loc[f], 'half')}" for f in others) + ".",
          f"Actives, object readout: D(O) {fm(ra, 'DO')}, natural T − I O gap {fm(ra, 'gO')}.",
          "P(by), unedited / under II: " + ", ".join(f"{f} {t.loc[f, 'pnat_est']:.4f} / {t.loc[f, 'pII_est']:.4f}" for f in FRAMES) + ".",
          "Absolute probability change TT − II: " + ", ".join(f"{f} {f3(t.loc[f], 'dp')}" for f in FRAMES) + ".",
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
