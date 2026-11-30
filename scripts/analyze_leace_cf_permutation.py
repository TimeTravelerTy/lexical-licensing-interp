#!/usr/bin/env python3
"""Analysis for run_leace_cf_permutation.py (reports/leace_cf_permutation_rules.md), three models.

Per model: merges the part* directories, computes per permutation the share of the natural *by* gap remaining
(pooled all and plain, item-weighted) and mean KL, and applies P1: the stored true-label CI upper bound (pooled all,
scrub 0..K, expanded_summary.csv) lies below the permutations' 5th percentile. Checks as declared.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TOP = {"pythia": 12, "gemma": 13, "olmo": 8}
NAME = {"pythia": "Pythia-1.4B", "gemma": "Gemma-3-1B", "olmo": "OLMo-2-1B"}


def share(G, B, c, mask=None):
    g = G[c].to_numpy() - B[c].to_numpy()
    n = G.lp_by__natural.to_numpy() - B.lp_by__natural.to_numpy()
    m = np.ones(len(g), bool) if mask is None else mask
    return float(g[m].mean() / n[m].mean())


def one(m, d, stored_dir, classes, pairs_meta):
    K = TOP[m]
    parts = sorted(Path(d).glob("part*"))
    bad, chk = [], {}
    if not parts:
        return {"INVALID": ["no parts"]}, None
    frames, metas, cks, diags = [], [], {}, []
    for p in parts:
        frames.append(pd.read_csv(p / "items.csv.gz"))
        metas.append(json.loads((p / "meta.json").read_text()))
        cks[p.name] = json.loads((p / "checks.json").read_text())
        diags.append(pd.read_csv(p / "fit_diagnostics.csv"))
    P = frames[0]
    nat_diff = 0.0
    keys = ("model", "n_folds", "split_seed", "batch_size", "seed_base", "extra_pairs", "scores", "v2_pairs")
    cfg = {k: metas[0]["args"].get(k) for k in keys}
    if any({k: mt["args"].get(k) for k in keys} != cfg for mt in metas):
        bad.append("parts differ in fitting settings")
    names = [n for mt in metas for n in mt["labelsets"]]
    if len(names) != len(set(names)):
        bad.append("a labelset appears in more than one part")
    for F_ in frames[1:]:
        assert (F_.prompt.to_numpy() == P.prompt.to_numpy()).all()
        if not (F_.fold.to_numpy() == P.fold.to_numpy()).all():
            bad.append("fold assignment differs across parts")
        nat_diff = max(nat_diff, float(np.abs(F_.lp_by__natural.to_numpy() - P.lp_by__natural.to_numpy()).max()))
        P = pd.concat([P, F_[[c for c in F_.columns if c.startswith(("lp_by__p", "kl__p"))]]], axis=1)
    chk["natural_across_parts_max_abs"] = nat_diff
    if nat_diff > 1e-3:
        bad.append(f"natural differs across parts ({nat_diff:.2e})")
    perms = sorted({c[len("lp_by__"):] for c in P.columns if c.startswith("lp_by__p")}, key=lambda x: int(x[1:]))
    if len(perms) != 20:
        bad.append(f"{len(perms)} permutations")
    if any(mt["args"].get("max_pairs") or mt["args"].get("max_contexts") for mt in metas):
        bad.append("smoke run")
    if any(mt["scrub_top"] != K for mt in metas):
        bad.append("scrub top differs from the declared K")
    lab = pd.concat([pd.read_csv(p / "labels.csv") for p in parts if (p / "labels.csv").stat().st_size > 20])
    vecs = {k: tuple(g.sort_values("verb").label) for k, g in lab.groupby("perm")}
    chk["distinct_labelings"] = len(set(vecs.values()))
    if len(set(vecs.values())) != len(perms) or set(vecs) != set(perms):
        bad.append(f"{len(set(vecs.values()))} distinct labelings for {len(perms)} permutations")
    diag = pd.concat(diags, ignore_index=True)
    ranks = sorted(diag.erased_rank.unique().tolist())
    chk["eraser_ranks"] = ranks
    if ranks != [1]:
        bad.append(f"eraser ranks {ranks}")
    corr = {k: v for c in cks.values() for k, v in c["label_corr"].items() if k != "true"}
    mean = {k: v for c in cks.values() for k, v in c["label_mean"].items() if k != "true"}
    chk["label_corr_max_abs"] = max(abs(v) for v in corr.values())
    chk["label_mean_range"] = [min(mean.values()), max(mean.values())]
    tr = [abs(x) for c in cks.values() for k, v in c["train_corr_by_fold"].items() if k != "true" for x in v]
    chk["train_corr_by_fold_max_abs"] = max(tr)
    if chk["label_corr_max_abs"] >= 0.05 or max(abs(x - 0.5) for x in mean.values()) > 0.05:
        bad.append("label balance / correlation")
    nv = [c["natural_vs_reference_max_abs"] for c in cks.values() if "natural_vs_reference_max_abs" in c]
    chk["natural_vs_stored_max_abs"] = max(nv) if nv else None
    if not nv or max(nv) > 1e-3:
        bad.append(f"natural vs stored ({chk['natural_vs_stored_max_abs']})")
    tc = [c for c in cks.values() if "true_share" in c]
    if not tc:
        bad.append("no true-label rerun")
    else:
        chk["true_rerun_share"], chk["stored_share_recomputed"] = tc[0]["true_share"], tc[0]["reference_share"]
        chk["true_vs_stored_prompt_max_abs"] = tc[0]["true_vs_reference_max_abs"]
        if abs(tc[0]["true_share"] - tc[0]["reference_share"]) > 0.005:
            bad.append(f"true rerun share {tc[0]['true_share']:.4f} vs stored {tc[0]['reference_share']:.4f}")
    S = pd.read_csv(Path(stored_dir) / "expanded_summary.csv")
    t = S[(S.subset == "pooled all") & (S.condition == f"scrub_0_{K}")].iloc[0]
    tp = S[(S.subset == "pooled plain") & (S.condition == f"scrub_0_{K}")].iloc[0]
    G = P[P.side == "good"].sort_values("item").reset_index(drop=True)
    B = P[P.side == "bad"].sort_values("item").reset_index(drop=True)
    assert (G.item.to_numpy() == B.item.to_numpy()).all()
    meta = pd.read_csv(pairs_meta).set_index("pair_id")
    cl = pd.read_csv(classes)
    cl = cl[cl.source == "original"].set_index("lemma")["class"]
    bc = G.verb_pair.map(lambda vp: meta.bad_class.get(vp) if vp.startswith("new/") else cl.get(vp.split("/")[-1]))
    plain = (bc == "plain").to_numpy()
    rows = [{"model": m, "labels": p, "share_all": share(G, B, f"lp_by__{p}"), "share_plain": share(G, B, f"lp_by__{p}", plain),
             "kl_mean": float(P[f"kl__{p}"].mean())} for p in perms]
    if "lp_by__true" in P.columns:
        rows.append({"model": m, "labels": "true (rerun)", "share_all": share(G, B, "lp_by__true"),
                     "share_plain": share(G, B, "lp_by__true", plain), "kl_mean": float(P.kl__true.mean())})
    per = pd.DataFrame(rows)
    q = per[per.labels.str.startswith("p")]
    p5 = float(np.percentile(q.share_all, 5))
    res = {"K": K, "n_perms": len(q), "true": [t.share_remaining, t.share_lo, t.share_hi],
           "true_plain": [tp.share_remaining, tp.share_lo, tp.share_hi],
           "perm_mean": float(q.share_all.mean()), "perm_p5": p5, "perm_min": float(q.share_all.min()),
           "perm_max": float(q.share_all.max()), "perm_plain_mean": float(q.share_plain.mean()),
           "perm_plain_range": [float(q.share_plain.min()), float(q.share_plain.max())],
           "n_perms_le_true": int((q.share_all <= t.share_remaining).sum()),
           "kl_true": float(P.kl__true.mean()) if "kl__true" in P.columns else None,
           "kl_perm_mean": float(q.kl_mean.mean()), "kl_perm_range": [float(q.kl_mean.min()), float(q.kl_mean.max())],
           "beyond_perm": float(q.share_all.mean() - t.share_remaining),
           "sv_top_perm": [float(diag[diag.labels != "true"].sv_top.min()), float(diag[diag.labels != "true"].sv_top.max())],
           "sv_top_true": [float(diag[diag.labels == "true"].sv_top.min()), float(diag[diag.labels == "true"].sv_top.max())]
           if (diag.labels == "true").any() else None,
           "gpu_minutes": round(sum(mt["minutes"] for mt in metas))}
    res["P1"] = bool(t.share_hi < p5)
    out = {"checks": chk, **res}
    if bad:
        out = {"INVALID": bad, **out}
    return out, per


def main(a):
    dec, pers = {}, []
    for spec in a.runs.split(","):
        m, d = spec.split("=")
        r, per = one(m, d, f"results/{m}/expanded_eval/leace_cf" if not a.stored_root else f"{a.stored_root}/{m}",
                     a.classes, a.pairs_meta)
        dec[m] = r
        if per is not None:
            pers.append(per)
    outd = Path(a.out_dir)
    outd.mkdir(parents=True, exist_ok=True)
    if pers:
        pd.concat(pers).to_csv(outd / "leace_cf_permutation_per_perm.csv", index=False)
    (outd / "leace_cf_permutation_decisions.json").write_text(json.dumps(dec, indent=1, default=float) + "\n")
    f = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
    L = ["# Permutation control for cross-fitted LEACE (expanded set, 268 pairs, three models)", "",
         "Rules: `reports/leace_cf_permutation_rules.md`. Scripts: `scripts/run_leace_cf_permutation.py`, "
         "`scripts/analyze_leace_cf_permutation.py`. Share of the natural *by* gap remaining after sequential scrubbing "
         "at sites 0..K, erasers cross-fitted over 5 verb folds; true labels (stored run, 95% CI) vs 20 permuted verb "
         "labelings. P1: true CI upper bound below the permutations' 5th percentile.", "",
         "| model | K | true share remaining | perm mean | perm 5th pct | perm range | perms ≤ true | removed beyond perms "
         "| KL true / perm mean | P1 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for m, r in dec.items():
        if "true" not in r:
            L.append(f"| {NAME.get(m, m)} | | INVALID: {r.get('INVALID')} | | | | | | | |")
            continue
        L.append(f"| {NAME.get(m, m)} | {r['K']} | {f(r['true'])} | {r['perm_mean']:.2f} | {r['perm_p5']:.2f} | "
                 f"{r['perm_min']:.2f}–{r['perm_max']:.2f} | {r['n_perms_le_true']}/{r['n_perms']} | {r['beyond_perm']:+.2f} | "
                 f"{r['kl_true'] if r['kl_true'] is None else round(r['kl_true'], 3)} / {r['kl_perm_mean']:.3f} | "
                 + ("INVALID " + str(r["INVALID"]) if "INVALID" in r else ("holds" if r["P1"] else "**fails**")) + " |")
    L += ["", "Plain only (descriptive): " + "; ".join(
        f"{NAME.get(m, m)} true {f(r['true_plain'])}, perm mean {r['perm_plain_mean']:.2f} "
        f"({r['perm_plain_range'][0]:.2f}–{r['perm_plain_range'][1]:.2f})" for m, r in dec.items() if "true" in r) + ".",
          "", "## Checks", "", "```", json.dumps({m: r.get("checks", r) for m, r in dec.items()}, indent=1, default=float),
          "```", ""]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", required=True, help="m=dir,... (dir holds part*)")
    ap.add_argument("--stored-root", default="", help="default results/{m}/expanded_eval/leace_cf")
    ap.add_argument("--classes", default="data/das_round2/intrans_classes_final.csv")
    ap.add_argument("--pairs-meta", default="data/verb_expansion/eval/pairs_meta.csv")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--report", required=True)
    main(ap.parse_args())
