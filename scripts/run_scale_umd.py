#!/usr/bin/env python3
"""Scale check: v2-recipe DAS, its shuffled-label comparator and u_md in Pythia-6.9B / 12B (reports/graded_gating_scale_rules.md, SC).

Site round(8 L / 24) (Pythia-1.4B's site 8 at the same relative depth). u_md per (split, fold): the class-mean
difference of the training items' natural site states (v2's training pool, the v2 behavior filter recomputed on this
model; stored pairs keep their folds, new pairs always in training). Random directions: 3 per (split, fold).
Runs (bf16): natural readouts of the eval plain passive prompts and the donors; transfer along the passive plan's
bad-side T / I rows of eval plain items (all splits); mean ablation of each instrument (MA's procedure).

Outputs (--out-dir): bases/{umd,random_j}.pt, natural.parquet, plan_rows.parquet (the plan subset),
{inst}/patches_site{s}.parquet, ma_rows.parquet, ablation.parquet, meta.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import run_das_round2 as r2
from run_passive_test import PassiveRunner

CFG = {"6.9b": "EleutherAI/pythia-6.9b", "12b": "EleutherAI/pythia-12b"}
DATA = Path("data/verb_expansion/eval/passive_test")
READS = ("by", "O", "dot")


def run(a):
    import torch

    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    a.model_name, a.model = a.model, CFG[a.model]
    out = Path(a.out_dir)
    (out / "bases").mkdir(parents=True, exist_ok=True)
    runner = PassiveRunner(a)
    model, dev = runner.model, runner.device
    NL = model.config.num_hidden_layers
    site = int(round(8 * NL / 24))
    d = model.config.hidden_size
    checks = {"site": site, "layers": NL}
    # ---- v2-recipe DAS, its shuffled-label comparator and u_md, from v2's training pool
    pairs, items = r2.load_items(a.pairs)
    m, parts, reps = runner.natural(items.prompt.tolist(), batch=a.batch)
    items["M_nat"] = m.cpu().numpy()
    items["correct"] = np.where(items.cls == 1, items.M_nat > 0, items.M_nat < 0)
    vp = items.groupby("verb").correct.sum() >= 4
    keep = set(pairs[pairs.trans.map(vp) & pairs.intrans.map(vp)].pair_id)
    folds = pd.read_csv(a.folds).set_index("pair_id")
    stored = set(folds.index)
    checks.update({"pairs": len(pairs), "kept": len(keep), "stored_kept": len(keep & stored), "stored": len(stored)})
    selm = items.pair_id.isin(keep).to_numpy()
    itemsP = items[selm].reset_index(drop=True)
    repsP = reps[torch.as_tensor(selm, device=reps.device)]
    natP = {"M": items.M_nat.to_numpy()[selm], **{k: v.cpu().numpy()[selm] for k, v in parts.items()}}
    natA = {"M": items.M_nat.to_numpy(), **{k: v.cpu().numpy() for k, v in parts.items()}}  # IIA: all 29 stored pairs
    fm = json.loads(Path(a.ref_final).read_text())
    sa = fm["args"]
    targs = SimpleNamespace(pairs="", model=a.model, device=a.device, dtype=a.dtype, lr=sa["lr"], batch_size=sa["batch_size"],
                            n_cross=sa["n_cross"], n_same=sa["n_same"], bos=None, fp32_unembed=None)
    labels = itemsP.cls.to_numpy()
    X = repsP[:, site]
    U, DAS, SH, R = {}, {}, {}, {j: {} for j in range(3)}
    fit = []
    for k in range(3):
        assign = {p: int(f) for p, f in folds[f"fold_split{k}"].items()}
        for f in range(5):
            if a.max_pairs and (k, f) != (0, 0):  # smoke: one fold, reused
                U[(k, f)], DAS[(k, f)], SH[(k, f)] = U[(0, 0)], DAS[(0, 0)], SH[(0, 0)]
                for j in range(3):
                    R[j][(k, f)] = R[j][(0, 0)]
                continue
            tr, _ = r2.fold_indices(itemsP, assign, f)
            _, te = r2.fold_indices(items, assign, f)  # held-out stored pairs on the original folds, unfiltered
            cl = labels[tr]
            md = X[torch.as_tensor(tr[cl == 1], device=dev)].mean(0) - X[torch.as_tensor(tr[cl == 0], device=dev)].mean(0)
            U[(k, f)] = (md / md.norm())[:, None]
            b, _ = r2.train(runner, itemsP, repsP, tr, labels, site, 1, fm["epochs"], targs, 10000 + 100 * k + f)
            DAS[(k, f)] = b.float().to(dev)
            vcls = itemsP.groupby("verb").cls.first()
            tv = sorted(set(itemsP.verb.values[tr]))
            shuf = dict(zip(tv, np.random.default_rng(100 * k + f).permutation(vcls[tv].to_numpy())))
            perm = np.array([shuf.get(v, c) for v, c in zip(itemsP.verb, labels)])
            sb, _ = r2.train(runner, itemsP, repsP, tr, perm, site, 1, fm["epochs"], targs, 777 + 100 * k + f)
            SH[(k, f)] = sb.float().to(dev)
            for j in range(3):
                g = torch.Generator(device="cpu").manual_seed(930001 + 100 * j + 10 * k + f)
                v = torch.randn(d, generator=g)
                R[j][(k, f)] = (v / v.norm()).to(dev)[:, None]
            row = {"split": k, "fold": f, "n_train": len(tr), "n_test": len(te)}
            for nm, bb in (("das", DAS[(k, f)]), ("shuffled", SH[(k, f)]), ("umd", U[(k, f)]), ("random_0", R[0][(k, f)])):
                row[f"iia_cross_{nm}"] = r2.summarize(r2.evaluate(runner, items, reps, natA, te, site, bb), items)["iia_cross"]
            row["cos_das_umd"] = float(abs(DAS[(k, f)][:, 0] @ U[(k, f)][:, 0]))
            row["cos_das_shuf"] = float(abs(DAS[(k, f)][:, 0] @ SH[(k, f)][:, 0]))
            fit.append(row)
            log(f"fit s{k} f{f}: " + ", ".join(f"{kk} {vv:.3f}" for kk, vv in row.items() if kk.startswith(("iia", "cos"))))
    pd.DataFrame(fit).to_csv(out / "fit.csv", index=False)
    del reps
    for nm, Bd in (("das", DAS), ("shuffled", SH), ("umd", U), *((f"random_{j}", R[j]) for j in range(3))):
        torch.save({f"r1_s{k}_f{f}": v.cpu() for (k, f), v in Bd.items()}, out / "bases" / f"{nm}.pt")
    log(f"site {site}; kept {len(keep)} pairs ({len(keep & stored)} stored)")
    inst = {"das": DAS, "shuffled": SH, "umd": U, **{f"random_{j}": R[j] for j in range(3)}}
    log(f"site {site}; kept {len(keep)} pairs ({len(keep & stored)} stored)")
    # ---- eval plain items, plan subset, prompts
    it = pd.read_csv(DATA / "items.csv", low_memory=False)
    fz = pd.read_csv(a.frozen)
    ev = set(fz[fz.eval_v2.astype(bool)].pair_id)
    it = it[(it.bad_class == "plain") & it.pair_id.isin(ev)]
    if a.max_pairs:
        it = it[it.pair_id.isin(sorted(it.pair_id.unique())[:a.max_pairs])].groupby("pair_id").head(a.max_ctx)
    P = pd.read_csv(DATA / "prompts.csv")
    prompts = P.prompt.tolist()
    pid = dict(zip(P.prompt, P.pid))
    plan = pd.read_csv(DATA / "plan.csv.gz")
    plan = plan[plan.item_id.isin(set(it.item_id))]
    tp = plan[(plan.side == "bad") & plan.cond.isin(["T", "I"])].reset_index(drop=True)
    tp.to_parquet(out / "plan_rows.parquet", index=False)
    need = np.unique(np.r_[tp.base, tp.donor, it.good_prompt.map(pid), it.bad_prompt.map(pid)].astype(int))
    S = torch.zeros(len(P), d, device=dev)
    nat = {k: np.full(len(P), np.nan, np.float32) for k in ("M",) + READS}
    with torch.no_grad():
        for i in range(0, len(need), a.batch):
            ids = need[i:i + a.batch]
            enc, anc = runner.encode([prompts[j] for j in ids])
            o = model(**enc, output_hidden_states=True, use_cache=False)
            mm, parts = runner.readout(o.logits, anc, full=True)
            S[torch.as_tensor(ids, device=dev)] = o.hidden_states[site][torch.arange(len(anc), device=dev), anc].float()
            nat["M"][ids] = mm.cpu().numpy()
            for k in READS:
                nat[k][ids] = parts[k].cpu().numpy()
    pd.DataFrame({"pid": need, **{k: v[need] for k, v in nat.items()}}).to_parquet(out / "natural.parquet", index=False)
    log(f"natural pass: {len(need)} prompts; plan rows {len(tp)}")
    ZERO = torch.zeros(d, 1, device=dev)
    # ---- transfer patches
    checks["self_patch_max_abs_dM"] = {}
    with torch.no_grad():
        for name, B in inst.items():
            res = {k: np.full(len(tp), np.nan, np.float32) for k in READS}
            for key, g in tp.groupby(["split", "fold"]):
                ix, base, donor = g.index.to_numpy(), g.base.to_numpy(), g.donor.to_numpy()
                for i in range(0, len(g), a.batch):
                    sl = slice(i, i + a.batch)
                    _, parts = runner.patched([prompts[j] for j in base[sl]], S[torch.as_tensor(donor[sl], device=dev)],
                                              site, B[key], full=True)
                    for k in READS:
                        res[k][ix[sl]] = parts[k].cpu().numpy()
            (out / name).mkdir(exist_ok=True)
            pd.DataFrame({"row": tp.row, **res}).to_parquet(out / name / f"patches_site{site}.parquet", index=False)
            pick = need[:256]
            mm, _ = runner.patched([prompts[j] for j in pick], S[torch.as_tensor(pick, device=dev)], site, B[(0, 0)])
            checks["self_patch_max_abs_dM"][name] = float(np.abs(mm.cpu().numpy() - nat["M"][pick]).max())
            log(f"transfer {name} done")
    # ---- mean ablation (MA's procedure)
    pl = pd.read_csv(DATA / "plan.csv.gz", usecols=["item_id", "split", "fold"]).drop_duplicates()
    pl = pl[pl.item_id.isin(set(it.item_id))].sort_values(["split", "fold", "item_id"]).reset_index(drop=True)
    assert len(pl) == 3 * len(it) and not pl.duplicated(["item_id", "split"]).any()
    ii = it.set_index("item_id")
    MR = pd.concat([pl.assign(side="good", pid=ii.good_prompt.reindex(pl.item_id).map(pid).to_numpy()),
                    pl.assign(side="bad", pid=ii.bad_prompt.reindex(pl.item_id).map(pid).to_numpy())], ignore_index=True)
    MR = MR.sort_values(["split", "fold", "side", "item_id"]).reset_index(drop=True)
    MR["row"] = np.arange(len(MR))
    occ = pd.Series(np.r_[ii.good_prompt.map(pid).to_numpy(), ii.bad_prompt.map(pid).to_numpy()]).value_counts()
    Up = np.array(sorted(occ.index))
    wU = torch.as_tensor(occ.reindex(Up).to_numpy(float) / occ.sum(), dtype=torch.float32, device=dev)
    Su = S[torch.as_tensor(Up, device=dev)]
    groups = {k: g for k, g in MR.groupby(["split", "fold"])}
    rows, checks["identity_max_abs"], checks["achieved_mu"] = [], {}, {}

    def ablate(basis_of, src_of):
        res = {k: np.full(len(MR), np.nan, np.float32) for k in READS}
        for key, g in groups.items():
            ix, pp = g.row.to_numpy(), g.pid.to_numpy()
            for i in range(0, len(g), a.batch):
                sl = slice(i, i + a.batch)
                _, parts = runner.patched([prompts[j] for j in pp[sl]], src_of(key, len(pp[sl])), site, basis_of(key), full=True)
                for k in READS:
                    res[k][ix[sl]] = parts[k].cpu().numpy()
        return res

    with torch.no_grad():
        rows.append(pd.DataFrame({"row": MR.row, "instrument": "none",
                                  **ablate(lambda k: ZERO, lambda k, n: torch.zeros(n, d, device=dev))}))
        for name, B in inst.items():
            mu = {k: float(wU @ (Su @ B[k][:, 0])) for k in B}
            sd = {k: float((Su @ B[k][:, 0]).std()) for k in B}
            rows.append(pd.DataFrame({"row": MR.row, "instrument": name,
                                      **ablate(lambda k: B[k], lambda k, n: (mu[k] * B[k][:, 0])[None].expand(n, d))}))
            key, g = next(iter(groups.items()))
            pp = [prompts[j] for j in g.pid.to_numpy()[:a.batch]]
            enc, anc = runner.encode(pp)
            o = model(**enc, output_hidden_states=True, use_cache=False)
            hb = o.hidden_states[site][torch.arange(len(anc), device=dev), anc].float()
            m1, p1 = runner.patched(pp, hb, site, B[key], full=True)
            m0, p0 = runner.patched(pp, hb, site, ZERO, full=True)
            checks["identity_max_abs"][name] = max([float((m1 - m0).abs().max())] + [float((p1[k] - p0[k]).abs().max()) for k in READS])
            got = {}

            def grab(mod, args, kwargs):
                h = args[0] if args else kwargs["hidden_states"]
                got["h"] = h[torch.arange(len(anc), device=dev), anc].float()

            hk = runner.layers[site].register_forward_pre_hook(grab, with_kwargs=True)
            try:
                runner.patched(pp, (mu[key] * B[key][:, 0])[None].expand(len(pp), d), site, B[key])
            finally:
                hk.remove()
            pj = got["h"] @ B[key][:, 0]
            checks["achieved_mu"][name] = {"mean_bias_sd": float((pj.mean() - mu[key]) / sd[key]),
                                           "max_abs_dev_sd": float((pj - mu[key]).abs().max() / sd[key])}
            log(f"mean ablation {name} done")
    A = pd.concat(rows, ignore_index=True)
    checks["finite"] = bool(np.isfinite(A[list(READS)].to_numpy(float)).all())
    MR.to_parquet(out / "ma_rows.parquet", index=False)
    A.to_parquet(out / "ablation.parquet", index=False)
    meta = {"args": vars(a), "runner_settings": runner.settings, "checks": checks, "items": len(it),
            "pairs_eval": int(it.pair_id.nunique()), "minutes": round((time.time() - t0) / 60, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    log(json.dumps(checks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(CFG))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pairs", default="data/das_v2/train_pairs_v2.csv")
    ap.add_argument("--folds", default="results/das_round2/final_strict/pairs_folds.csv")
    ap.add_argument("--frozen", default="data/das_v2/expanded_eval_pairs.csv")
    ap.add_argument("--ref-final", default="results/pythia/das_v2/final_strict_site8/final_meta.json",
                    help="training settings: Pythia-1.4B site 8's v2 final (epochs, lr, batch, swaps)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--max-ctx", type=int, default=8)
    ap.add_argument("--bos", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--fp32-unembed", action=argparse.BooleanOptionalAction, default=None)
    run(ap.parse_args())
