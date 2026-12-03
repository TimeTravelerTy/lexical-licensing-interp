#!/usr/bin/env python3
"""Rank-k cross-fitted erasure (reports/leace_rankk_rules.md). Pythia-1.4B, fp32 (TF32 off).

Same items, folds, fitting and batching as run_leace_necessity.py --extra-pairs. The rank-k eraser widens LEACE's
whitened subspace: q1 = W sigma_z / |.| (the rank-1 LEACE direction), q2..qk = top k-1 left singular vectors of
(I - q1 q1^T) W C, where C is the cross-covariance with a set of +-1/0 contrast indicators:
  class  - the training pairs' T-I contrasts;
  within - contrasts between two training verbs of the same class (random pairing, seed 2000 + fold);
  random - no C: q2..qk are random whitened directions orthogonal to q1 (seed 3000 + 100 fold + site).
Eraser: x <- x - W+ Q Q^T W (x - mean), with LeaceFitter's covariance-trace constraint.

Chains (--chains, e.g. "class:1,class:2,within:4,random:8"): each is a variant and k, fit as its own sequential scrub
over sites 0..K (K = LEACE_NEC_TOP) and as a single-site eraser at site 8 on natural states.

Outputs (--out-dir): items.csv.gz (per prompt: lp_by__natural, lp_by__<chain>__scrub, lp_by__<chain>__single8, and kl__
for each), probes.csv, fit_diagnostics.csv, checks.json, meta.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_leace_necessity import (DAS_SITE, N_SITES, NEC_TOP, Model, Stop, apply_erasers, inner_splits, load_items,
                                 probe_cv, sha)


def contrasts(P, train_idx, variant, fold):
    """List of (verb_a, verb_b) contrasts among the fold's training verbs (+1 on a's prompts, -1 on b's)."""
    tr = P.iloc[train_idx]
    if variant == "class":
        g = tr.drop_duplicates("verb_pair")
        T = tr[tr.cls == 1].groupby("verb_pair").verb.first()
        I = tr[tr.cls == 0].groupby("verb_pair").verb.first()
        return [(T[vp], I[vp]) for vp in sorted(g.verb_pair) if vp in T.index and vp in I.index]
    out = []
    rng = np.random.default_rng(2000 + fold)
    for c in (1, 0):
        vs = rng.permutation(sorted(tr[tr.cls == c].verb.unique()))
        out += [(vs[i], vs[i + 1]) for i in range(0, len(vs) - 1, 2)]
    return out


def zmatrix(P, pairs_ab):
    """Prompt x (1 + n_contrasts) concept matrix: class, then one +-1/0 column per contrast."""
    verb = P.verb.to_numpy()
    Z = np.zeros((len(P), 1 + len(pairs_ab)))
    Z[:, 0] = P.cls.to_numpy()
    for j, (a, b) in enumerate(pairs_ab):
        Z[verb == a, 1 + j] = 1.0
        Z[verb == b, 1 + j] = -1.0
    return Z


def make_eraser(fitter, variant, k, seed, torch):
    """Rank-k eraser from a LeaceFitter's statistics (column 0 of z = class). Returns eraser and diagnostics."""
    from concept_erasure import LeaceEraser

    d = fitter.x_dim
    dev, dt = fitter.mean_x.device, fitter.mean_x.dtype
    eye = torch.eye(d, device=dev, dtype=dt)
    sigma = fitter.sigma_xx
    L, V = torch.linalg.eigh(sigma)
    mask = L > (L[-1] * sigma.shape[-1] * torch.finfo(L.dtype).eps)
    L = L.clamp_min(0.0)
    W = V * torch.where(mask, L.rsqrt(), 0.0) @ V.mH
    W_inv = V * torch.where(mask, L.sqrt(), 0.0) @ V.mH
    sxz = fitter.sigma_xz
    wz = W @ sxz[:, :1]
    sv1 = float(wz.norm())
    assert sv1 > fitter.svd_tol, f"class singular value {sv1} below svd_tol"
    q1 = wz / sv1
    st = {"sv_class": sv1, "n_contrasts": int(sxz.shape[1] - 1)}
    if k == 1:
        u = q1
    elif variant == "random":
        g = torch.Generator(device="cpu").manual_seed(seed)
        G = torch.randn(d, k - 1, generator=g, dtype=dt).to(dev)
        G = G - q1 @ (q1.mH @ G)
        Q, _ = torch.linalg.qr(G)
        u = torch.cat([q1, Q], 1)
    else:
        R = W @ sxz[:, 1:]
        R = R - q1 @ (q1.mH @ R)
        U, s, _ = torch.linalg.svd(R, full_matrices=False)
        u = torch.cat([q1, U[:, : k - 1]], 1)
        st["contrast_sv"] = [float(x) for x in s[: k - 1]]
        st["contrast_energy_frac"] = float((s[: k - 1] ** 2).sum() / (s ** 2).sum())
    proj_left, proj_right = W_inv @ u, u.mH @ W
    P_ = eye - proj_left @ proj_right
    old_tr, new_tr = torch.trace(sigma), torch.trace(P_ @ sigma @ P_.mH)
    st["trace_branch"] = bool(new_tr.real > old_tr.real)
    if st["trace_branch"]:  # as LeaceFitter.eraser
        Qo = eye - u @ u.mH
        x, y, z, w = new_tr, 2 * torch.trace(P_ @ sigma @ Qo.mH), torch.trace(Qo @ sigma @ Qo.mH), old_tr
        discr = torch.sqrt(4 * w * x - 4 * w * y + 4 * w * z - 4 * x * z + y ** 2)
        a1 = (-y / 2 + z - discr / 2) / (x - y + z)
        a2 = (-y / 2 + z + discr / 2) / (x - y + z)
        alpha = torch.where(a1.real > 0, a1, a2).clamp(0, 1)
        P_ = alpha * P_ + (1 - alpha) * Qo
        uu, ss, vh = torch.linalg.svd(eye - P_)
        r = int((ss > ss[0] * 1e-10).sum())
        proj_left, proj_right = uu[:, :r] * ss[:r].sqrt(), vh[:r] * ss[:r, None].sqrt()
    M = proj_left @ proj_right
    s = torch.linalg.svdvals(M)
    st["erased_rank"] = int((s > s[0] * 1e-8).sum())
    resid = sxz[:, :1] - M @ sxz[:, :1]
    st["class_xcov_resid"] = float(resid.norm() / sxz[:, :1].norm())
    return LeaceEraser(proj_left, proj_right, fitter.mean_x), st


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
    K, S8 = NEC_TOP, DAS_SITE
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
    chains = [(c.split(":")[0], int(c.split(":")[1])) for c in args.chains.split(",")]
    assert all(v in ("class", "within", "random") for v, _ in chains)
    cname = lambda v, k: f"{v}{k}"
    log(f"{N} prompts, {P.verb_pair.nunique()} pairs, scrub 0..{K}, single {S8}, chains {[cname(*c) for c in chains]}")

    # concept matrices per fold and variant (class column + contrasts among that fold's training verbs)
    Z, checks = {}, {"contrasts": {}}
    train_verbs = {f: set(P.verb.iloc[train_idx[f]]) for f in range(F)}
    for f in range(F):
        for v in sorted({v for v, _ in chains} | {"class"}):
            ab = [] if v == "random" else contrasts(P, train_idx[f], v, f)
            assert all(a in train_verbs[f] and b in train_verbs[f] for a, b in ab)
            Z[(v, f)] = torch.as_tensor(zmatrix(P, ab), device=dev, dtype=torch.float64)
            checks["contrasts"][f"{v}_f{f}"] = len(ab)

    diag = []
    # single site 8, natural states: one fitter per fold and variant, erasers for every k from it
    nat8 = np.zeros((N, d), dtype=np.float32)
    for b in batches:
        cap = {}

        def c8(v):
            cap["x"] = v.clone()
            raise Stop
        M.forward([prompts[i] for i in b], {S8: c8})
        nat8[b] = cap["x"].cpu().numpy()
    single = {c: {} for c in chains}
    for f in range(F):
        idx = train_idx[f]
        for v in sorted({v for v, _ in chains}):
            fitter = LeaceFitter(d, Z[(v, f)].shape[1], device=dev, dtype=torch.float64)
            for i in range(0, len(idx), 4096):
                j = idx[i:i + 4096]
                fitter.update(torch.as_tensor(nat8[j], device=dev).double(), Z[(v, f)][j])
            for (vv, k) in chains:
                if vv == v:
                    E, st = make_eraser(fitter, v, k, 3000 + 100 * f + S8, torch)
                    single[(vv, k)][f] = E
                    diag.append({"chain": cname(vv, k), "cond": "single8", "site": S8, "fold": f, **st})
    log("single-site erasers fit")

    # sequential scrub chains
    scrub = {}
    for (v, k) in chains:
        er = {s: {} for s in range(K + 1)}
        for f in range(F):
            idx = train_idx[f]
            bidx = [idx[np.argsort(ntok[idx], kind="stable")][i:i + args.batch_size]
                    for i in range(0, len(idx), args.batch_size)]
            for L in range(K + 1):
                fitter = LeaceFitter(d, Z[(v, f)].shape[1], device=dev, dtype=torch.float64)
                for bt in bidx:
                    cap = {}
                    ef = torch.full((len(bt),), f, device=dev)
                    hooks = {s: (lambda x, s=s: apply_erasers(er[s], ef, x)) for s in range(L)}

                    def capture(x):
                        cap["x"] = x.clone()
                        raise Stop
                    hooks[L] = capture
                    M.forward([prompts[i] for i in bt], hooks)
                    fitter.update(cap["x"].double(), Z[(v, f)][bt])
                E, st = make_eraser(fitter, v, k, 3000 + 100 * f + L, torch)
                er[L][f] = E
                diag.append({"chain": cname(v, k), "cond": "scrub", "site": L, "fold": f, **st})
        scrub[(v, k)] = er
        log(f"{cname(v, k)}: scrub erasers fit")

    # evaluation
    cols = {"lp_by__natural": np.zeros(N)}
    for c in chains:
        for cond in ("scrub", "single8"):
            cols[f"lp_by__{cname(*c)}__{cond}"], cols[f"kl__{cname(*c)}__{cond}"] = np.zeros(N), np.zeros(N)
    st8 = {c: np.zeros((N, d), dtype=np.float32) for c in chains}  # scrub states at site 8 after erasure there
    for bi, bt in enumerate(batches):
        bp = [prompts[i] for i in bt]
        ef = fold_t[torch.as_tensor(bt, device=dev)]
        lp0, _ = M.forward(bp, {})
        p0 = lp0.exp()
        cols["lp_by__natural"][bt] = lp0[:, M.by].cpu().numpy()
        for c in chains:
            er = scrub[c]
            cap = {}

            def hs(x, s):
                new = apply_erasers(er[s], ef, x)
                if s == S8:
                    cap["x"] = new.clone()
                return new
            for cond, hooks in (("scrub", {s: (lambda x, s=s: hs(x, s)) for s in range(K + 1)}),
                                ("single8", {S8: (lambda x: apply_erasers(single[c], ef, x))})):
                lp, _ = M.forward(bp, hooks)
                cols[f"lp_by__{cname(*c)}__{cond}"][bt] = lp[:, M.by].cpu().numpy()
                cols[f"kl__{cname(*c)}__{cond}"][bt] = (p0 * (lp0 - lp)).sum(-1).cpu().numpy()
            st8[c][bt] = cap["x"].cpu().numpy()
        if bi % 40 == 0:
            log(f"eval batch {bi + 1}/{len(batches)}")

    # probes: held-out linear probe for class at site 8 (stored nested split)
    splits = inner_splits(fold_np, P.verb_pair.to_numpy(), args.n_inner, seed=1)
    prow = []
    for c in chains:
        er8 = np.zeros((N, d), dtype=np.float32)
        for f in range(F):
            h = np.flatnonzero(fold_np == f)
            er8[h] = single[c][f](torch.as_tensor(nat8[h], device=dev).double()).float().cpu().numpy()
        for cond, X in (("single8", er8), ("scrub", st8[c])):
            prow.append({"chain": cname(*c), "cond": cond, "site": S8, "probe": "linear",
                         "acc": probe_cv(X, cls, splits, "linear", torch, dev)})
        log(f"probe {cname(*c)}: " + ", ".join(f"{r['cond']} {r['acc']:.3f}" for r in prow[-2:]))

    res = P[["item", "side", "cls", "verb", "verb_pair", "verb_band", "context_id", "context_band", "fold", "prompt"]].copy()
    for kk, vv in cols.items():
        res[kk] = vv
    if args.reference_items and Path(args.reference_items).exists():
        R = pd.read_csv(args.reference_items, usecols=["prompt", "lp_by__natural", f"lp_by__scrub_0_{K}", f"lp_by__single_{S8}"])
        assert (R.prompt.to_numpy() == res.prompt.to_numpy()).all(), "prompt order differs from the stored run"
        checks["natural_vs_reference_max_abs"] = float((R.lp_by__natural - res.lp_by__natural).abs().max())
        if ("class", 1) in chains:
            G, B = (res.side == "good").to_numpy(), (res.side == "bad").to_numpy()
            sh = lambda a, nat: float((a[G] - a[B]).mean() / (nat[G] - nat[B]).mean())
            for cond, rc in (("scrub", f"lp_by__scrub_0_{K}"), ("single8", f"lp_by__single_{S8}")):
                mine = res[f"lp_by__class1__{cond}"].to_numpy()
                checks[f"class1_{cond}_vs_reference_max_abs"] = float(np.abs(R[rc].to_numpy() - mine).max())
                checks[f"class1_{cond}_share"] = sh(mine, res.lp_by__natural.to_numpy())
                checks[f"reference_{cond}_share"] = sh(R[rc].to_numpy(), R.lp_by__natural.to_numpy())
        checks["reference_items_sha256"] = sha(args.reference_items)
    D = pd.DataFrame(diag)
    checks["rank_ok"] = bool((D.erased_rank == D.chain.str.extract(r"(\d+)$")[0].astype(int)).all())
    checks["class_xcov_resid_max"] = float(D.class_xcov_resid.max())
    checks["trace_branch_count"] = int(D.trace_branch.sum())
    res.to_csv(out / "items.csv.gz", index=False)
    pd.DataFrame(prow).to_csv(out / "probes.csv", index=False)
    D.to_csv(out / "fit_diagnostics.csv", index=False)
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")
    meta = {"args": vars(args), "runner_settings": M.R.settings, "n_prompts": N, "n_pairs": int(P.verb_pair.nunique()),
            "scrub_top": K, "single_site": S8, "chains": [cname(*c) for c in chains], "scores_sha256": sha(args.scores),
            "smoke": bool(args.max_pairs or args.max_contexts), "minutes": (time.time() - t0) / 60}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    log(f"checks {json.dumps({k: v for k, v in checks.items() if k != 'contrasts'})}")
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
    ap.add_argument("--n-inner", type=int, default=5)
    ap.add_argument("--chains", required=True, help="variant:k list, variant in class / within / random")
    ap.add_argument("--reference-items", default="", help="items.csv.gz of the stored cross-fitted run")
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--max-contexts", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    run(ap.parse_args())
