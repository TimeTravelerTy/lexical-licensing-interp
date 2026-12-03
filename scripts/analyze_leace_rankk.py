#!/usr/bin/env python3
"""Analysis for run_leace_rankk.py (reports/leace_rankk_rules.md).

Merges the part directories. Per chain and condition: share of the natural *by* gap remaining (pooled all, plain),
with the stored two-way cluster bootstrap (analyze_das_prep.Boot, one set of draws for everything), mean KL, and the
held-out probe. Delta_k = s(class1) - s(classk), C_k = s(withink) - s(classk), R_8 = s(random8) - s(class8); the
declared reading on scrub_0_12, pooled all. Checks as declared.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_das_prep import Boot


def ci(d):
    d0, rest = d[0], d[1:][np.isfinite(d[1:])]
    return float(d0), float(np.percentile(rest, 2.5)), float(np.percentile(rest, 97.5))


def run(a):
    parts = sorted(p for p in Path(a.runs).glob("part*") if (p / "meta.json").exists())
    bad, chk = [], {}
    assert parts, "no parts"
    frames, metas, cks, diags, probes = [], [], {}, [], []
    for p in parts:
        frames.append(pd.read_csv(p / "items.csv.gz"))
        metas.append(json.loads((p / "meta.json").read_text()))
        cks[p.name] = json.loads((p / "checks.json").read_text())
        diags.append(pd.read_csv(p / "fit_diagnostics.csv"))
        probes.append(pd.read_csv(p / "probes.csv"))
    keys = ("model", "n_folds", "split_seed", "batch_size", "extra_pairs", "scores", "v2_pairs")
    cfg = {k: metas[0]["args"].get(k) for k in keys}
    if any({k: m["args"].get(k) for k in keys} != cfg for m in metas):
        bad.append("parts differ in fitting settings")
    if any(m["smoke"] for m in metas) and not a.allow_smoke:
        bad.append("smoke run")
    names = [n for m in metas for n in m["chains"]]
    if len(names) != len(set(names)):
        bad.append("a chain appears in more than one part")
    P = frames[0]
    nat_diff = 0.0
    for F_ in frames[1:]:
        assert (F_.prompt.to_numpy() == P.prompt.to_numpy()).all()
        if not (F_.fold.to_numpy() == P.fold.to_numpy()).all():
            bad.append("fold assignment differs across parts")
        nat_diff = max(nat_diff, float(np.abs(F_.lp_by__natural.to_numpy() - P.lp_by__natural.to_numpy()).max()))
        P = pd.concat([P, F_[[c for c in F_.columns if c.startswith(("lp_by__", "kl__")) and c != "lp_by__natural"]]],
                      axis=1)
    chk["natural_across_parts_max_abs"] = nat_diff
    if nat_diff > 1e-3:
        bad.append(f"natural differs across parts ({nat_diff:.2e})")
    D = pd.concat(diags, ignore_index=True)
    PR = pd.concat(probes, ignore_index=True)

    # run checks
    for name, c in cks.items():
        if "natural_vs_reference_max_abs" not in c and not a.allow_smoke:
            bad.append(f"{name}: no reference comparison")
        if c.get("natural_vs_reference_max_abs", 0) > 1e-3:
            bad.append(f"{name}: natural differs from stored ({c['natural_vs_reference_max_abs']:.2e})")
        if not c["rank_ok"]:
            bad.append(f"{name}: an eraser's rank != k")
        if c["class_xcov_resid_max"] > 1e-6:
            bad.append(f"{name}: class cross-covariance residual {c['class_xcov_resid_max']:.2e}")
        for cond in ("scrub", "single8"):
            if f"class1_{cond}_vs_reference_max_abs" in c:
                chk[f"class1_{cond}_vs_reference_max_abs"] = c[f"class1_{cond}_vs_reference_max_abs"]
                chk[f"class1_{cond}_share_vs_reference"] = (c[f"class1_{cond}_share"], c[f"reference_{cond}_share"])
                if c[f"class1_{cond}_vs_reference_max_abs"] > 1e-3:
                    bad.append(f"class1 {cond} differs from stored per prompt")
                if abs(c[f"class1_{cond}_share"] - c[f"reference_{cond}_share"]) > 0.005:
                    bad.append(f"class1 {cond} share differs from stored")
        cn = c["contrasts"]
        for f in range(5):
            if f"class_f{f}" in cn and f"within_f{f}" in cn:
                r = cn[f"within_f{f}"] / cn[f"class_f{f}"]
                if not 0.9 <= r <= 1.1:
                    bad.append(f"{name}: contrast counts differ in fold {f} ({cn[f'class_f{f}']} vs {cn[f'within_f{f}']})")
    chk["trace_branch_count"] = int(D.trace_branch.sum())
    chk["contrasts"] = {k: v for c in cks.values() for k, v in c["contrasts"].items()}
    if "class1" not in names and not a.allow_smoke:
        bad.append("class1 (the reproduction) missing")

    # shares
    G, B = P[P.side == "good"].set_index("item"), P[P.side == "bad"].set_index("item")
    assert (G.index == B.index).all()
    it = G[["verb_pair", "verb_band", "context_id", "context_band"]].reset_index()
    meta = pd.read_csv(a.pairs_meta).set_index("pair_id")
    cl = pd.read_csv(a.classes)
    cl = cl[cl.source == "original"].set_index("lemma")["class"]
    it["bad_class"] = it.verb_pair.map(lambda vp: meta.bad_class.get(vp) if vp.startswith("new/") else cl.get(vp.split("/")[-1]))
    boot = Boot(it, a.n_boot, np.random.default_rng(a.seed))
    masks = {"all": np.ones(len(it), bool), "plain": (it.bad_class == "plain").to_numpy()}
    nat = {m: boot.means((G.lp_by__natural - B.lp_by__natural).to_numpy(), mk) for m, mk in masks.items()}
    S, rows = {}, []
    for ch in names:
        for cond in ("scrub", "single8"):
            col = f"lp_by__{ch}__{cond}"
            for m, mk in masks.items():
                S[(ch, cond, m)] = boot.means((G[col] - B[col]).to_numpy(), mk) / nat[m]
                e, lo, hi = ci(S[(ch, cond, m)])
                pr = PR[(PR.chain == ch) & (PR.cond == cond)].acc
                rows.append({"chain": ch, "variant": ch.rstrip("0123456789"), "k": int(ch[len(ch.rstrip("0123456789")):]),
                             "cond": cond, "subset": m, "share": e, "share_lo": lo, "share_hi": hi,
                             "kl_mean": float(P[f"kl__{ch}__{cond}"].mean()),
                             "probe_acc": float(pr.iloc[0]) if len(pr) else np.nan})
    T = pd.DataFrame(rows).sort_values(["cond", "subset", "variant", "k"])
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T.to_csv(out / "leace_rankk_summary.csv", index=False)

    q = {}
    for cond in ("scrub", "single8"):
        for m in masks:
            g = lambda ch: S.get((ch, cond, m))
            if g("class1") is not None and g("class8") is not None:
                q[f"{cond} {m} Delta_8"] = ci(g("class1") - g("class8"))
            for k in (2, 4, 8):
                if g(f"within{k}") is not None and g(f"class{k}") is not None:
                    q[f"{cond} {m} C_{k}"] = ci(g(f"within{k}") - g(f"class{k}"))
            if g("random8") is not None and g("class8") is not None:
                q[f"{cond} {m} R_8"] = ci(g("random8") - g("class8"))
    dec = {"checks": chk, "invalid": bad, "quantities": q}
    if not bad and "scrub all Delta_8" in q and "scrub all C_8" in q:
        d8, c8 = q["scrub all Delta_8"], q["scrub all C_8"]
        if d8[1] > 0.10 and c8[1] > 0:
            ks = sorted(int(c[5:]) for c in names if c.startswith("class"))
            s8 = S[("class8", "scrub", "all")][0]
            kstar = next(k for k in ks if S[(f"class{k}", "scrub", "all")][0] - s8 < 0.05)
            dec["reading"], dec["k_star"] = "shared low-rank", kstar
        elif d8[2] < 0.10 or c8[2] < 0.10:
            dec["reading"] = "residue not in further shared directions"
        else:
            dec["reading"] = "unresolved"
    else:
        dec["reading"] = "INVALID" if bad else "incomplete"
    (out / "leace_rankk_decisions.json").write_text(json.dumps(dec, indent=1, default=float) + "\n")

    f3 = lambda r: f"{r.share:.2f} [{r.share_lo:.2f}, {r.share_hi:.2f}]"
    g3 = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
    L = ["# Rank-k cross-fitted erasure (Pythia-1.4B)", "",
         "Rules: `reports/leace_rankk_rules.md`. Scripts: `scripts/run_leace_rankk.py`, `scripts/analyze_leace_rankk.py`. "
         "Share of a held-out verb's natural *by* gap remaining after erasure (268 pairs, 5 verb folds, cross-fitted); "
         "95% two-way cluster bootstrap CIs (pairs × contexts, the same draws throughout). class k: the rank-1 LEACE "
         "direction plus k − 1 further directions from the training pairs' T–I contrasts; within k: plus k − 1 "
         "directions from same-class verb contrasts; random 8: plus 7 random whitened directions.", ""]
    for cond, title in (("scrub", "Scrub 0–12 (primary)"), ("single8", "Single site 8")):
        L += [f"## {title}", "", "| eraser | share remaining (all) | plain | mean KL | held-out probe (site 8) |",
              "|---|---|---|---:|---:|"]
        Ta = T[(T.cond == cond) & (T.subset == "all")].set_index("chain")
        Tp = T[(T.cond == cond) & (T.subset == "plain")].set_index("chain")
        for ch in sorted(Ta.index, key=lambda c: (c.rstrip("0123456789"), int(c[len(c.rstrip("0123456789")):]))):
            r = Ta.loc[ch]
            L.append(f"| {ch} | {f3(r)} | {f3(Tp.loc[ch])} | {r.kl_mean:.3f} | {r.probe_acc:.3f} |")
        L += [""] + [f"- {k.split(' ', 2)[2]} ({k.split(' ')[1]}): {g3(v)}" for k, v in q.items() if k.startswith(cond)] + [""]
    L += [f"**Reading (scrub 0–12, pooled all): {dec['reading']}**" + (f" (k* = {dec['k_star']})" if "k_star" in dec else ""),
          "", "## Checks", "", "```", json.dumps({"invalid": bad, **chk}, indent=1, default=float), "```", ""]
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="results/leace_rankk/pythia")
    ap.add_argument("--pairs-meta", default="data/verb_expansion/eval/pairs_meta.csv")
    ap.add_argument("--classes", default="data/das_round2/intrans_classes_final.csv")
    ap.add_argument("--out-dir", default="results/leace_rankk")
    ap.add_argument("--report", default="reports/pythia/leace_rankk.md")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--allow-smoke", action="store_true")
    run(ap.parse_args())
