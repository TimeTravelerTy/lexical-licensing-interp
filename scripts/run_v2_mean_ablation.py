#!/usr/bin/env python3
"""Mean ablation of the v2 coordinate on the expanded eval set (reports/v2_mean_ablation_direct_path_rules.md, MA).

For one model: the eval plain items' good and bad passives, at the first two rule sites. Instruments: v2, the
shuffled-label comparator, u_md, and (first site) the three C1 random directions. Each item's prompts are ablated
under the basis of each split (fold from the passive plan): h <- h + (mu - h.u) u at the verb's last token, with
mu = the mean of h.u over all good and bad prompts of the population (per basis). Reference: the zero-basis forward
in the same batches ("none"). Readouts: by, O, M, dot.

Outputs (--out-dir): rows.parquet (item_id, split, fold, side, pid), ablation.parquet (row, site, instrument, readouts),
mu.csv, meta.json (checks, sha256s).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from run_passive_test import PassiveRunner

CFG = {
    "pythia": dict(hf="EleutherAI/pythia-1.4b", data="data/verb_expansion/eval/passive_test",
                   folds="results/das_round2/final_strict/pairs_folds.csv", sites=(8, 12)),
    "gemma": dict(hf="google/gemma-3-1b-pt", data="results/gemma/expanded_eval/passive_test",
                  folds="results/gemma/das/transfer/final_strict/pairs_folds.csv", sites=(5, 8)),
    "olmo": dict(hf="allenai/OLMo-2-0425-1B", data="results/olmo/expanded_eval/passive_test",
                 folds="results/olmo/das/transfer/final_strict/pairs_folds.csv", sites=(9, 11)),
}
READS = ("by", "O", "dot")
FCOLS = ["pair_id", "fold_split0", "fold_split1", "fold_split2"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_bases(d, folds_csv, torch, dev):
    """bases.pt in d (keys r1_s{k}_f{f}); d's pairs_folds.csv must equal the plan's fold file."""
    d = Path(d)
    a = pd.read_csv(d / "pairs_folds.csv")[FCOLS].sort_values("pair_id").reset_index(drop=True)
    b = pd.read_csv(folds_csv)[FCOLS].sort_values("pair_id").reset_index(drop=True)
    if not a.equals(b):
        raise SystemExit(f"{d}: fold assignment differs from {folds_csv}")
    raw = torch.load(d / "bases.pt")
    out = {(int(k.split("_s")[1].split("_")[0]), int(k.split("_f")[1])): v.float().to(dev)
           for k, v in raw.items() if k.startswith("r1_")}
    assert sorted(out) == [(k, f) for k in range(3) for f in range(5)], (d, sorted(out))
    dev_norm = max(abs(float(v[:, 0].norm()) - 1) for v in out.values())
    return out, sha(d / "bases.pt"), dev_norm


def instruments(model, site, first, umd_root=""):
    r = {"v2": f"results/{model}/das_v2/final_strict_site{site}",
         "shuffled": f"results/{model}/das_v2/c1_controls/bases/shuffled_site{site}",
         "umd": f"{umd_root or f'results/{model}/expanded_eval/umd_bases'}/umd_site{site}"}
    if first:
        r.update({f"random_{j}": f"results/{model}/das_v2/c1_controls/bases/random_{j}_site{site}" for j in range(3)})
    return r


def run(a):
    import torch

    cfg = CFG[a.model]
    a.model_name = a.model
    a.model = cfg["hf"]
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = Path(cfg["data"])
    runner = PassiveRunner(a)
    dev = runner.device
    items = pd.read_csv(data / "items.csv", low_memory=False)
    P = pd.read_csv(data / "prompts.csv")
    assert (P.pid.to_numpy() == np.arange(len(P))).all()
    prompts = P.prompt.tolist()
    pid = dict(zip(P.prompt, P.pid))
    fz = pd.read_csv(a.frozen)
    ev = set(fz[fz.eval_v2.astype(bool)].pair_id)
    it = items[(items.bad_class == "plain") & items.pair_id.isin(ev)].reset_index(drop=True)
    if a.max_pairs:
        keep = sorted(it.pair_id.unique())[:a.max_pairs]
        it = it[it.pair_id.isin(keep)].groupby("pair_id").head(a.max_ctx).reset_index(drop=True)
    plan = pd.read_csv(data / "plan.csv.gz", usecols=["item_id", "split", "fold"]).drop_duplicates()
    plan = plan[plan.item_id.isin(set(it.item_id))]
    assert not plan.duplicated(["item_id", "split"]).any(), "one fold per item and split"
    assert len(plan) == 3 * len(it), "every item in all 3 splits"
    R = plan.sort_values(["split", "fold", "item_id"])[["item_id", "split", "fold"]].reset_index(drop=True)
    ii = it.set_index("item_id")
    R = pd.concat([R.assign(side="good", pid=ii.good_prompt.reindex(R.item_id).map(pid).to_numpy()),
                   R.assign(side="bad", pid=ii.bad_prompt.reindex(R.item_id).map(pid).to_numpy())], ignore_index=True)
    assert R.pid.notna().all(), "prompt missing from prompts.csv"
    R["pid"] = R.pid.astype(int)
    R = R.sort_values(["split", "fold", "side", "item_id"]).reset_index(drop=True)
    R["row"] = np.arange(len(R))
    U = np.unique(R.pid.to_numpy())
    # mu weights: each item's good and bad prompt once (occurrences, not unique strings)
    occ = pd.Series(np.r_[ii.good_prompt.map(pid).to_numpy(), ii.bad_prompt.map(pid).to_numpy()]).value_counts()
    wU = occ.reindex(U).to_numpy(float)
    assert np.isfinite(wU).all() and wU.sum() == 2 * len(it)
    sites = list(cfg["sites"])
    log(f"{it.pair_id.nunique()} pairs, {len(it)} items, {len(R)} rows, {len(U)} prompts")

    # natural pass: states at the sites (for mu), batch-independent of the ablation batches
    d = runner.model.config.hidden_size
    S = torch.zeros(len(P), len(sites), d, device=dev)
    with torch.no_grad():
        for i in range(0, len(U), a.batch):
            ids = U[i:i + a.batch]
            enc, anc = runner.encode([prompts[j] for j in ids])
            o = runner.model(**enc, output_hidden_states=True, use_cache=False)
            rr = torch.arange(len(anc), device=dev)
            S[torch.as_tensor(ids, device=dev)] = torch.stack([o.hidden_states[s][rr, anc].float() for s in sites], 1)
    Uix = torch.as_tensor(U, device=dev)
    wUt = torch.as_tensor(wU / wU.sum(), dtype=torch.float32, device=dev)
    log("natural states done")

    ZERO = torch.zeros(d, 1, device=dev)
    groups = {k: g for k, g in R.groupby(["split", "fold"])}

    def forward_rows(site, basis_of, src_of):
        res = {k: np.full(len(R), np.nan, np.float32) for k in ("M",) + READS}
        for key, g in groups.items():
            basis = basis_of(key)
            ix, pp = g.row.to_numpy(), g.pid.to_numpy()
            for i in range(0, len(g), a.batch):
                sl = slice(i, i + a.batch)
                m, parts = runner.patched([prompts[j] for j in pp[sl]], src_of(key, len(pp[sl])), site, basis, full=True)
                res["M"][ix[sl]] = m.cpu().numpy()
                for k in READS:
                    res[k][ix[sl]] = parts[k].cpu().numpy()
        return res

    checks = {"identity_max_abs": {}, "unit_norm_max_dev": {}, "sha256": {}}
    out_rows, mus = [], []
    with torch.no_grad():
        none = forward_rows(sites[0], lambda k: ZERO, lambda k, n: torch.zeros(n, d, device=dev))
        out_rows.append(pd.DataFrame({"row": R.row, "site": 0, "instrument": "none", **none}))
        log("zero-basis reference done")
        for si, site in enumerate(sites):
            Su = S[Uix, si]
            for name, dpath in instruments(a.model_name, site, si == 0, a.umd_root).items():
                B, h, dn = load_bases(dpath, cfg["folds"], torch, dev)
                checks["sha256"][f"{name}_site{site}"] = h
                checks["unit_norm_max_dev"][f"{name}_site{site}"] = dn
                mu = {k: float(wUt @ (Su @ B[k][:, 0])) for k in B}
                sd = {k: float((Su @ B[k][:, 0]).std()) for k in B}
                mus += [{"site": site, "instrument": name, "split": k[0], "fold": k[1], "mu": v} for k, v in mu.items()]
                res = forward_rows(site, lambda k: B[k], lambda k, n: (mu[k] * B[k][:, 0])[None].expand(n, d))
                out_rows.append(pd.DataFrame({"row": R.row, "site": site, "instrument": name, **res}))
                # identity ablation on the first group's first batch: own in-batch projection vs zero basis
                key, g = next(iter(groups.items()))
                pp = [prompts[j] for j in g.pid.to_numpy()[:a.batch]]
                enc, anc = runner.encode(pp)
                o = runner.model(**enc, output_hidden_states=True, use_cache=False)
                hb = o.hidden_states[site][torch.arange(len(anc), device=dev), anc].float()
                m1, p1 = runner.patched(pp, hb, site, B[key], full=True)
                m0, p0 = runner.patched(pp, hb, site, ZERO, full=True)
                checks["identity_max_abs"][f"{name}_site{site}"] = max(
                    [float((m1 - m0).abs().max())] + [float((p1[k] - p0[k]).abs().max()) for k in READS])
                # achieved mu: the written state's projection, read at the next layer's input
                got = {}

                def grab(m, args, kwargs):
                    h = args[0] if args else kwargs["hidden_states"]
                    got["h"] = h[torch.arange(len(anc), device=dev), anc].float()

                hk = runner.layers[site].register_forward_pre_hook(grab, with_kwargs=True)
                try:
                    runner.patched(pp, (mu[key] * B[key][:, 0])[None].expand(len(pp), d), site, B[key])
                finally:
                    hk.remove()
                pj = got["h"] @ B[key][:, 0]
                checks.setdefault("achieved_mu", {})[f"{name}_site{site}"] = {
                    "mean_bias_sd": float((pj.mean() - mu[key]) / sd[key]),
                    "max_abs_dev_sd": float((pj - mu[key]).abs().max() / sd[key])}
                log(f"site {site} {name}: done (identity {checks['identity_max_abs'][f'{name}_site{site}']:.4f})")
    A = pd.concat(out_rows, ignore_index=True)
    checks["finite"] = bool(np.isfinite(A[["M"] + list(READS)].to_numpy(float)).all())
    R.to_parquet(out / "rows.parquet", index=False)
    A.to_parquet(out / "ablation.parquet", index=False)
    pd.DataFrame(mus).to_csv(out / "mu.csv", index=False)
    meta = {"args": vars(a), "runner_settings": runner.settings, "pairs": int(it.pair_id.nunique()),
            "items": len(it), "rows": len(R), "checks": checks, "minutes": round((time.time() - t0) / 60, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    log(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(CFG))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--frozen", default="data/das_v2/expanded_eval_pairs.csv")
    ap.add_argument("--umd-root", default="", help="dir holding umd_site{s}/ (default: the stored 29-pair u_md; "
                    "results/{m}/das_v2/umd_v2 for the refit, reports/umd_v2pool_rules.md)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--max-pairs", type=int, default=0, help="smoke: first n eval plain pairs")
    ap.add_argument("--max-ctx", type=int, default=8, help="smoke: contexts per pair")
    ap.add_argument("--bos", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--fp32-unembed", action=argparse.BooleanOptionalAction, default=None)
    run(ap.parse_args())
