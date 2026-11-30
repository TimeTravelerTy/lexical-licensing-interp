#!/usr/bin/env python3
"""Permutation control for cross-fitted LEACE on the expanded set (reports/leace_cf_permutation_rules.md). fp32.

Same items, folds, fitting and batching as run_leace_necessity.py --extra-pairs (cross-fitted, 5 verb-level folds),
condition scrub_0_K only (K = LEACE_NEC_TOP: Pythia 12, Gemma 13, OLMo 8), with the concept replaced by a permuted verb
label (run_leace_permutation.permuted_labels: half of the T and half of the I verbs flipped, seed seed_base + j).
--with-true also runs the true class labels (reproduction check against --reference-items, the stored run).

Outputs (--out-dir): items.csv.gz (per prompt: lp_by__natural, lp_by__<labels>, kl__<labels>), labels.csv,
fit_diagnostics.csv, checks.json, meta.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_leace_necessity import N_SITES, NEC_TOP, Model, Stop, apply_erasers, fit_stats, load_items, sha
from run_leace_permutation import permuted_labels


def run(args):
    import torch
    from concept_erasure import LeaceFitter

    args.dtype = "float32"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    log = lambda msg: print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    M = Model(args)
    dev, d = M.dev, M.d
    assert M.R.model.config.num_hidden_layers == N_SITES, "set LEACE_N_SITES to the model's layer count"
    K = NEC_TOP
    pas, P, pairs = load_items(args, M.R.tok)
    N, F = len(P), args.n_folds
    fold_np = P.fold.to_numpy()
    fold_t = torch.as_tensor(fold_np.copy(), device=dev)
    order = np.argsort(P.n_tokens.to_numpy(), kind="stable")
    batches = [order[i:i + args.batch_size] for i in range(0, N, args.batch_size)]
    prompts = P.prompt.tolist()
    cls = P.cls.to_numpy()
    ntok = P.n_tokens.to_numpy()
    train_idx = {f: np.flatnonzero(fold_np != f) for f in range(F)}
    a, b = (int(x) for x in args.perms.split("-"))
    labelsets = ([("true", cls)] if args.with_true else []) + [(f"p{j}", None) for j in range(a, b + 1)]
    log(f"{N} prompts, {P.verb_pair.nunique()} pairs, folds {pairs.fold.value_counts().sort_index().tolist()}, "
        f"scrub 0..{K}, labelsets {[n for n, _ in labelsets]}")

    diag, lab_rows, checks = [], [], {"label_corr": {}, "label_mean": {}, "train_corr_by_fold": {}}
    erasers = {}
    for name, z in labelsets:
        if z is None:
            verbs, z = permuted_labels(P, args.seed_base + int(name[1:]))
            lab_rows += [{"perm": name, "verb": v, "cls": c, "label": l} for v, c, l in verbs.itertuples(index=False)]
        corr = float(np.corrcoef(z, cls)[0, 1])
        checks["label_corr"][name], checks["label_mean"][name] = corr, float(z.mean())
        checks["train_corr_by_fold"][name] = [float(np.corrcoef(z[train_idx[f]], cls[train_idx[f]])[0, 1]) for f in range(F)]
        assert abs(z.mean() - 0.5) < 0.05, (name, z.mean())
        assert name == "true" or abs(corr) < 0.05, (name, corr)
        z_t = torch.as_tensor(z, device=dev, dtype=torch.float64)
        scrub = {s: {} for s in range(K + 1)}
        for f in range(F):  # as run_leace_necessity.py step 3, sites 0..K only (a prefix of its sequential fit)
            idx = train_idx[f]
            bidx = [idx[np.argsort(ntok[idx], kind="stable")][i:i + args.batch_size]
                    for i in range(0, len(idx), args.batch_size)]
            for L in range(K + 1):
                fitter = LeaceFitter(d, 1, device=dev, dtype=torch.float64)
                for bt in bidx:
                    cap = {}
                    ef = torch.full((len(bt),), f, device=dev)
                    hooks = {s: (lambda v, s=s: apply_erasers(scrub[s], ef, v)) for s in range(L)}

                    def capture(v):
                        cap["x"] = v.clone()  # site L, before any erasure at L
                        raise Stop
                    hooks[L] = capture
                    M.forward([prompts[i] for i in bt], hooks)
                    fitter.update(cap["x"].double(), z_t[bt])
                E, st = fit_stats(fitter, torch)
                scrub[L][f] = E
                diag.append({"labels": name, "site": L, "fold": f, "n_verbs": int(P.verb.iloc[idx].nunique()), **st})
        erasers[name] = scrub
        log(f"{name}: erasers fit (label corr {corr:+.3f})")

    ranks = sorted({r["erased_rank"] for r in diag})
    checks["eraser_ranks"] = ranks  # must be [1]; checked by the analysis (not asserted, so the run is kept)
    cols = {"lp_by__natural": np.zeros(N)}
    for name, _ in labelsets:
        cols[f"lp_by__{name}"], cols[f"kl__{name}"] = np.zeros(N), np.zeros(N)
    for bi, bt in enumerate(batches):
        bp = [prompts[i] for i in bt]
        ef = fold_t[torch.as_tensor(bt, device=dev)]
        lp0, _ = M.forward(bp, {})
        p0 = lp0.exp()
        cols["lp_by__natural"][bt] = lp0[:, M.by].cpu().numpy()
        for name, _ in labelsets:
            scrub = erasers[name]
            lp, _ = M.forward(bp, {s: (lambda v, s=s: apply_erasers(scrub[s], ef, v)) for s in range(K + 1)})
            cols[f"lp_by__{name}"][bt] = lp[:, M.by].cpu().numpy()
            cols[f"kl__{name}"][bt] = (p0 * (lp0 - lp)).sum(-1).cpu().numpy()
        if bi % 40 == 0:
            log(f"eval batch {bi + 1}/{len(batches)}")

    res = P[["item", "side", "cls", "verb", "verb_pair", "verb_band", "context_id", "context_band", "fold", "prompt"]].copy()
    for k, v in cols.items():
        res[k] = v
    if args.reference_items and Path(args.reference_items).exists():
        R = pd.read_csv(args.reference_items, usecols=["prompt", "lp_by__natural", f"lp_by__scrub_0_{K}"])
        assert (R.prompt.to_numpy() == res.prompt.to_numpy()).all(), "prompt order differs from the stored run"
        checks["natural_vs_reference_max_abs"] = float((R.lp_by__natural - res.lp_by__natural).abs().max())
        if args.with_true:
            checks["true_vs_reference_max_abs"] = float((R[f"lp_by__scrub_0_{K}"] - res.lp_by__true).abs().max())
            G, B = res.side == "good", res.side == "bad"
            sh = lambda c, D: float((D.loc[G, c].to_numpy() - D.loc[B, c].to_numpy()).mean()
                                    / (D.loc[G, "lp_by__natural"].to_numpy() - D.loc[B, "lp_by__natural"].to_numpy()).mean())
            checks["true_share"] = sh("lp_by__true", res)
            checks["reference_share"] = sh(f"lp_by__scrub_0_{K}", R)
        checks["reference_items_sha256"] = sha(args.reference_items)
    res.to_csv(out / "items.csv.gz", index=False)
    pd.DataFrame(lab_rows, columns=["perm", "verb", "cls", "label"]).to_csv(out / "labels.csv", index=False)
    pd.DataFrame(diag).to_csv(out / "fit_diagnostics.csv", index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    meta = {"args": vars(args), "runner_settings": M.R.settings, "n_prompts": N, "n_pairs": int(P.verb_pair.nunique()),
            "scrub_top": K, "n_sites": N_SITES, "labelsets": [n for n, _ in labelsets], "scores_sha256": sha(args.scores),
            "minutes": (time.time() - t0) / 60}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    log(f"checks {json.dumps({k: v for k, v in checks.items() if k not in ('train_corr_by_fold',)})}")
    log(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", default="results/passive_band_cross/pythia14b_scores.csv")
    ap.add_argument("--v2-pairs", default="data/matched_passives_v2/pairs.jsonl")
    ap.add_argument("--extra-pairs", default="data/verb_expansion/eval/leace_extra_pairs.csv")
    ap.add_argument("--model", default="EleutherAI/pythia-1.4b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--perms", default="0-19", help="permutation indices a-b (inclusive)")
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--with-true", action="store_true")
    ap.add_argument("--reference-items", default="", help="items.csv.gz of the stored cross-fitted run")
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--max-contexts", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    run(ap.parse_args())
