#!/usr/bin/env python3
"""Fit u_md on v2's training pool (rules: reports/umd_v2pool_rules.md, declared before any fit).

u_md^v2 for basis (split k, fold f) at site s: the unit T - I class-mean difference of the natural states (participle's
last token, site s) over the training items of v2's basis (k, f) = the items of the stored pairs whose stored fold for
split k is not f, plus every item of the model's kept new pairs; training subjects only (d2.fold_indices), item-level
means. The pool is rebuilt with run_das_v2.py's own loading (d2.setup on the stored pairs, run_das_stability_ext.filtered
on data/das_v2/train_pairs_v2.csv), with the runner settings of v2's final at that site.

Hard checks (a failure stops the run):
  1. reproduction: the same code on the stored training items reproduces the stored u_md
     (results/{m}/expanded_eval/umd_bases/umd_site{s}), per key |cos| >= 0.9999;
  2. pool: per (k, f) the training pair ids equal the stored training pairs of that fold plus the ids of
     results/{m}/das_v2/new_pairs_trained_*.csv for the site; the number of new pairs equals v2's final_meta n_new_pairs;
     the stored drops equal v2's;
  3. disjointness: no lemma or participle of a new pair is a cell value of any --eval-files file (run_das_v2's check);
  4. layout: 15 keys, unit norm (1e-4), items.csv / pairs_folds.csv byte-equal to v2's site dir;
  plus: the delta recomputed from v2's stored held-out swaps by analyze_passive_test's rule equals v2's
  frozen_config_site{s}.json tost delta (1e-3), so delta_u below is on the same footing.
(Check 5, downstream natural readouts, is in each rerun.)

Also: u_md^v2's held-out active swaps on v2's held-out items (stored order, stored natural readouts; written as
heldout_swaps.csv.gz in v2's format, so run_passive_test.py recomputes them as a fidelity check), held-out IIA,
delta_u = 0.2 x the intransitive-base active d_O (point and upper 95%), and |cos| with v2 and with the stored u_md.

Outputs (--out-root, default results/{m}/das_v2/umd_v2): umd_site{s}/{bases.pt, items.csv, pairs_folds.csv,
heldout_swaps.csv.gz}, bases_umd_v2.npz (keys das_site{s}_s{k}_f{f}), fit_meta.json, geometry.csv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import run_das_round2 as d2
from analyze_das_round2_results import boot, per_pair
from run_das_stability_ext import filtered
from run_das_v2 import disjoint_check

CFG = {
    "pythia": dict(model="EleutherAI/pythia-1.4b", sites=(8, 12), primary=17),
    "gemma": dict(model="google/gemma-3-1b-pt", sites=(5, 8), primary=15),
    "olmo": dict(model="allenai/OLMo-2-0425-1B", sites=(9, 11), primary=13),
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def unit(x):
    return x / np.linalg.norm(x)


def class_md(X, labels, idx):
    lab = labels[idx]
    return unit(X[idx][lab == 1].mean(0) - X[idx][lab == 0].mean(0))


def delta_from(det):
    pp, _ = per_pair(det, 1)
    est, lo, hi, n = boot(pp[pp.base_cls == 0].d_O)
    return {"active_d_O": float(est), "ci95": [float(lo), float(hi)], "n_pairs": int(n),
            "delta": 0.2 * float(est), "delta_hi95": 0.2 * float(hi)}


def new_pairs_file(root, site):
    hits = [p for p in sorted(root.glob("new_pairs_trained_*.csv"))
            if "smoke" not in p.name and site in [int(t) for t in p.stem.split("_")[3:]]]
    assert len(hits) >= 1, f"no new_pairs_trained file covers site {site}"
    ids = [set(pd.read_csv(p).pair_id) for p in hits]
    assert all(x == ids[0] for x in ids), f"new_pairs_trained files disagree at site {site}"
    return hits[0], ids[0]


def run(a):
    import torch

    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    cfg = CFG[a.m]
    sites = [int(s) for s in a.sites.split(",")] if a.sites else list(cfg["sites"])
    v2root = Path(a.v2_root or f"results/{a.m}/das_v2")
    old_root = Path(a.old_umd or f"results/{a.m}/expanded_eval/umd_bases")
    out = Path(a.out_root or f"results/{a.m}/das_v2/umd_v2" + ("_smoke" if a.smoke else ""))
    if a.smoke:
        assert out.name.endswith("_smoke"), "smoke runs write to their own root"
    assert not out.exists() or a.overwrite, f"{out} exists (pass --overwrite)"
    out.mkdir(parents=True, exist_ok=True)
    sdir = {s: v2root / ("final_strict" if s == cfg["primary"] else f"final_strict_site{s}") for s in sites}
    fm = {s: json.loads((sdir[s] / "final_meta.json").read_text()) for s in sites}
    sa = fm[sites[0]]["args"]
    for s in sites:
        assert fm[s]["site"] == s and fm[s]["args"]["mode"] == "v2", s
        for k in ("dtype", "model", "n_folds", "n_splits"):
            assert fm[s]["args"][k] == sa[k], (s, k)
        assert fm[s]["v2"]["pairs_sha256"] == sha(a.pairs), "pairs file differs from v2's"
    # run_das_v2 ran its runner on the CLI model and asserted only that the stored final's model name matches
    assert Path(sa["model"]).name == Path(cfg["model"]).name or sa["model"] == cfg["model"], (sa["model"], cfg["model"])
    eval_files = [x for x in a.eval_files.split(",") if x]
    assert eval_files, "--eval-files is required"
    checks = {"sites": sites, "pairs_sha256": sha(a.pairs)}

    args_for = lambda pairs: SimpleNamespace(pairs=str(pairs), model=cfg["model"], device=a.device, dtype=sa["dtype"],
                                             lr=sa["lr"], batch_size=sa["batch_size"], n_cross=sa["n_cross"],
                                             n_same=sa["n_same"], bos=sa.get("bos"), fp32_unembed=sa.get("fp32_unembed"))
    runner, pairsS, itemsS, repsS, natS, droppedS = d2.setup(args_for(a.stored_pairs))
    itemsP, repsP, natP, droppedP, n_keep = filtered(runner, a.pairs, pairsS.pair_id)
    stored_ids = set(pairsS.pair_id)
    new_ids = set(itemsP.pair_id) - stored_ids
    allP = pd.read_csv(a.pairs).assign(pair_id=lambda d: d.trans + "/" + d.intrans)
    checks["runner_settings"] = runner.settings
    for s in sites:
        for k in ("model_type", "bos", "fp32_unembed"):
            assert runner.settings[k] == fm[s]["v2"]["runner_settings"][k], (s, k, runner.settings[k])
    checks["n_stored_pairs"], checks["n_new_pairs"] = len(stored_ids), len(new_ids)
    checks["dropped_stored"] = droppedS
    checks["disjoint"] = disjoint_check(allP[allP.source == "expanded"], eval_files)
    assert not any(checks["disjoint"].values()), checks["disjoint"]
    labelsP, labelsS = itemsP.cls.to_numpy(), itemsS.cls.to_numpy()
    log(f"pool: {len(stored_ids)} stored + {len(new_ids)} new pairs, {len(itemsP)} items")

    npz, geo, keys_all = {}, [], []
    for s in sites:
        R = sdir[s]
        # ---- check 2: pool and drops equal v2's at this site
        assert sorted(droppedS) == sorted(fm[s]["dropped_pairs"]), (s, droppedS, fm[s]["dropped_pairs"])
        assert n_keep == len(new_ids) == fm[s]["v2"]["n_new_pairs"], (s, n_keep, fm[s]["v2"]["n_new_pairs"])
        npf, file_ids = new_pairs_file(v2root, s)
        assert file_ids == new_ids, f"site {s}: kept new pairs differ from {npf.name}"
        items_v2 = pd.read_csv(R / "items.csv")
        assert (items_v2.prompt.to_numpy() == itemsS.prompt.to_numpy()).all(), f"stored items differ at {s}"
        folds_df = pd.read_csv(R / "pairs_folds.csv")
        v2b = {k: v.float().cpu() for k, v in torch.load(R / "bases.pt", map_location="cpu").items()
               if k.startswith("r1_")}
        old = {k: v.float().cpu() for k, v in torch.load(old_root / f"umd_site{s}" / "bases.pt",
                                                         map_location="cpu").items()}
        XP = repsP[:, s].double().cpu().numpy()
        XS = repsS[:, s].double().cpu().numpy()
        # v2's own delta, recomputed from its stored held-out swaps by the stored rule
        dv2 = delta_from(pd.read_csv(R / "heldout_swaps.csv.gz"))
        frozen = json.loads((v2root / ("frozen_config_final.json" if s == cfg["primary"]
                                       else f"frozen_config_site{s}.json")).read_text())["tost"]["delta"]
        assert abs(dv2["delta"] - frozen) < 1e-3, (s, dv2["delta"], frozen)
        bases, details, summ, cs = {}, [], [], {"reproduce": [], "v2": [], "old": [], "v2_old": [], "pool_vs_S": []}
        pool_rows = []
        for k in range(sa["n_splits"]):
            assign = dict(zip(folds_df.pair_id, folds_df[f"fold_split{k}"]))
            assert assign == d2.folds(pairsS, sa["n_folds"], k), f"stored folds do not reproduce at {s}"
            for f in range(sa["n_folds"]):
                if a.smoke and (k, f) != (0, 0):
                    continue
                key = f"r1_s{k}_f{f}"
                trP, _ = d2.fold_indices(itemsP, assign, f)
                trS, teS = d2.fold_indices(itemsS, assign, f)
                want = {p for p in stored_ids if assign[p] != f} | new_ids
                got = set(itemsP.pair_id.values[trP])
                assert got == want, (s, k, f, sorted(got ^ want)[:5])
                # stored items inside the pool's training set are exactly the stored fold's training items
                stP = trP[itemsP.pair_id.isin(stored_ids).to_numpy()[trP]]
                assert sorted(itemsP.prompt.values[stP]) == sorted(itemsS.prompt.values[trS]), (s, k, f)
                u = class_md(XP, labelsP, trP)
                # ---- check 1: reproduction of the stored u_md (stored items, stored states)
                u29 = class_md(XS, labelsS, trS)
                o = old[key][:, 0].double().numpy()
                cs["reproduce"].append(abs(float(u29 @ o)))
                cs["pool_vs_S"].append(abs(float(class_md(XP, labelsP, stP) @ u29)))
                v = v2b[key][:, 0].double().numpy()
                v = v / np.linalg.norm(v)
                cs["v2"].append(abs(float(u @ v)))
                cs["old"].append(abs(float(u @ o)))
                cs["v2_old"].append(abs(float(v @ o)))
                pool_rows.append({"site": s, "split": k, "fold": f, "train_pairs": len(got),
                                  "train_pairs_stored": len(got & stored_ids), "train_items": len(trP),
                                  "train_items_T": int((labelsP[trP] == 1).sum()),
                                  "train_items_I": int((labelsP[trP] == 0).sum())})
                geo.append({"site": s, "split": k, "fold": f, "abs_cos_umdv2_v2": cs["v2"][-1],
                            "abs_cos_umdv2_umd29": cs["old"][-1], "abs_cos_v2_umd29": cs["v2_old"][-1],
                            "abs_cos_reproduced_umd29": cs["reproduce"][-1]})
                ut = torch.tensor(u, dtype=torch.float32)[:, None]
                bases[key] = ut
                npz[f"das_site{s}_s{k}_f{f}"] = u.astype(np.float32)
                # held-out active swaps along u_md^v2 (v2's held-out items, stored order and natural readouts)
                df = d2.evaluate(runner, itemsS, repsS, natS, teS, s, ut.to(runner.device), detail=True)
                df["rank"], df["split"], df["fold"], df["control"] = 1, k, f, "umd_v2"
                details.append(df)
                summ.append({"split": k, "fold": f, **d2.summarize(df, itemsS)})
                log(f"site {s} ({k},{f}): pairs {len(got)}, |cos| v2 {cs['v2'][-1]:.3f}, "
                    f"stored u_md {cs['old'][-1]:.3f}, reproduce {cs['reproduce'][-1]:.6f}, "
                    f"iia_cross {summ[-1]['iia_cross']:.3f}")
        n_want = 1 if a.smoke else sa["n_splits"] * sa["n_folds"]
        assert len(bases) == n_want, (s, len(bases))
        assert min(cs["reproduce"]) >= 0.9999, (s, min(cs["reproduce"]))
        for b in bases.values():
            assert abs(float(b.norm()) - 1) < 1e-4
        det = pd.concat(details, ignore_index=True)
        for col in ("verb", "pair_id", "subject", "source", "tok"):
            det[f"base_{col}"] = itemsS[col].values[det.base]
            det[f"src_{col}"] = itemsS[col].values[det.src]
        for kk in ("O", "I", "det", "pron", "refl"):
            det[f"lp_{kk}_base"] = natS[kk][det.base]
            det[f"lp_{kk}_src"] = natS[kk][det.src]
        du = delta_from(det)
        d = out / f"umd_site{s}"
        d.mkdir(parents=True, exist_ok=True)
        torch.save(bases, d / "bases.pt")
        for fn in ("items.csv", "pairs_folds.csv"):
            shutil.copy(R / fn, d / fn)
            assert sha(d / fn) == sha(R / fn), (s, fn)
        det.to_csv(d / "heldout_swaps.csv.gz", index=False)
        pd.DataFrame(summ).to_csv(d / "summary.csv", index=False)
        pd.DataFrame(pool_rows).to_csv(d / "pool.csv", index=False)
        S_ = pd.DataFrame(summ)
        q = lambda x: [float(np.min(x)), float(np.median(x)), float(np.max(x))]
        checks[f"site{s}"] = {
            "v2_site_dir": str(R), "new_pairs_file": npf.name, "n_keys": len(bases),
            "train_pairs_min_max": [min(r["train_pairs"] for r in pool_rows), max(r["train_pairs"] for r in pool_rows)],
            "reproduce_abs_cos_min": min(cs["reproduce"]), "pool_stored_subset_vs_setup_abs_cos_min": min(cs["pool_vs_S"]),
            "abs_cos_umdv2_v2_min_med_max": q(cs["v2"]), "abs_cos_umdv2_umd29_min_med_max": q(cs["old"]),
            "abs_cos_v2_umd29_min_med_max": q(cs["v2_old"]),
            "iia_cross_mean": float(S_.iia_cross.mean()), "pc_frac_median_mean": float(S_.pc_frac_median.mean()),
            "delta_v2_recomputed": dv2, "delta_v2_frozen": frozen, "delta_umd_v2": du,
            "bases_sha256": sha(d / "bases.pt")}
        log(f"site {s}: {json.dumps(checks[f'site{s}'], default=str)}")
    np.savez(out / "bases_umd_v2.npz", **npz)
    checks["npz_sha256"] = sha(out / "bases_umd_v2.npz")
    pd.DataFrame(geo).to_csv(out / "geometry.csv", index=False)
    checks["args"] = vars(a)
    checks["minutes"] = (time.time() - t0) / 60
    (out / "fit_meta.json").write_text(json.dumps(checks, indent=2, default=str) + "\n")
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--m", required=True, choices=list(CFG))
    ap.add_argument("--sites", default="", help="default: the model's two rule sites")
    ap.add_argument("--eval-files", required=True, help="comma list of evaluation CSVs (as in jobs/v2_fin.sh)")
    ap.add_argument("--v2-root", default="")
    ap.add_argument("--old-umd", default="")
    ap.add_argument("--out-root", default="")
    ap.add_argument("--pairs", default="data/das_v2/train_pairs_v2.csv")
    ap.add_argument("--stored-pairs", default="data/das_round2/train_pairs.csv")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true", help="split 0 fold 0 only, writes *_smoke")
    ap.add_argument("--overwrite", action="store_true")
    run(ap.parse_args())
