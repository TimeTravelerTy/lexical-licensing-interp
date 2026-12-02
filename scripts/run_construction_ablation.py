#!/usr/bin/env python3
"""Per-construction mean ablation of the v2 coordinate (reports/graded_gating_scale_rules.md, FG-MA, extended to
Gemma and OLMo; Pythia rerun as a reproduction check). fp32.

Natural rows: the direct-path keys' unique (frame, pair, context) rows (run_v2_direct_path.build_keys, same seed):
T prompt (good) and I prompt (bad base) per row, every eval plain pair. Mean ablation at the model's first rule site
along v2's split-0 basis of the row's fold and 3 random directions per fold (seed 41); mu = the occurrence-weighted
mean of h.u over the frame's T and I prompts per basis. Readouts: by, O, L_OR (MAIN - PREP), L_TC (END - PREP).
Output (--out-dir): natural.parquet, meta.json.

--site and --instruments (reports/construction_ablation_umd_rules.md): any rule site; instruments v2
(final_strict_site{s}), umd (u_md^v2, das_v2/umd_v2/umd_site{s}; sha256 must equal fit_meta.json's), shuffled
(c1_controls/bases/shuffled_site{s}), random (the seed-41 directions). umd's and shuffled's pairs_folds.csv must equal
v2's. Defaults reproduce FG-MA (first rule site, v2 and random).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import model_arch as ma
from run_construction_test import ConsRunner
from run_das_round2 import normalize_output, replace_output
from run_v2_direct_path import CFG, FRAMES, build_keys

RD = ("by", "O", "LOR", "LTC")
FCOLS = ["pair_id", "fold_split0", "fold_split1", "fold_split2"]


SCALE = {"6.9b": ("EleutherAI/pythia-6.9b", 11), "12b": ("EleutherAI/pythia-12b", 12)}


def inst_dirs(m, site, scale=""):
    if scale:  # the stored SC fits (reports/scale_constructions_rules.md); files, not directories
        b = f"results/pythia_{scale}/scale_umd/bases"
        return {n: f"{b}/{n}.pt" for n in ("das", "umd", "shuffled")}
    return {"v2": f"results/{m}/das_v2/final_strict_site{site}", "umd": f"results/{m}/das_v2/umd_v2/umd_site{site}",
            "shuffled": f"results/{m}/das_v2/c1_controls/bases/shuffled_site{site}"}


def run(a):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = CFG[a.model]
    a.model_name, a.model, a.dtype = a.model, cfg["hf"], "float32"
    if a.scale:  # Pythia-1.4B's data and keys, the larger model's weights and SC site
        assert a.model_name == "pythia" and not a.site, "--scale runs at SC's site on Pythia-1.4B's data"
        a.model, a.site = SCALE[a.scale]
    t0 = time.time()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runner = ConsRunner(a)
    model, dev = runner.model, runner.device
    site = a.site or cfg["site"]
    L = ma.layer_modules(model)
    ids = runner.ids
    insts = a.instruments.split(",")
    dirs = inst_dirs(a.model_name, site, a.scale)
    assert a.scale or site != cfg["site"] or Path(dirs["v2"]) == Path(cfg["v2"]), (dirs["v2"], cfg["v2"])
    checks, shas, B = {}, {}, {}
    fold0 = None if a.scale else \
        pd.read_csv(Path(dirs["v2"]) / "pairs_folds.csv")[FCOLS].sort_values("pair_id").reset_index(drop=True)
    for n in [i for i in insts if i != "random"]:
        d = Path(dirs[n])
        bf = d if a.scale else d / "bases.pt"
        raw = torch.load(bf)
        if a.scale:
            checks[f"keys15_{n}"] = sorted(k for k in raw if k.startswith("r1_")) == sorted(
                f"r1_s{k}_f{f}" for k in range(3) for f in range(5))
        B[n] = {int(k.split("_f")[1]): v.float().to(dev)[:, 0] for k, v in raw.items() if k.startswith("r1_s0_")}
        assert sorted(B[n]) == list(range(5)), (n, sorted(B[n]))
        checks[f"unit_norm_{n}"] = max(abs(float(v.norm()) - 1) for v in B[n].values()) <= 1e-4
        shas[n] = hashlib.sha256(bf.read_bytes()).hexdigest()
        if n != "v2" and not a.scale:
            fo = pd.read_csv(d / "pairs_folds.csv")[FCOLS].sort_values("pair_id").reset_index(drop=True)
            checks[f"folds_equal_v2_{n}"] = bool(fo.equals(fold0))
    if "umd" in B and not a.scale:
        fit = json.loads(Path(f"results/{a.model_name}/das_v2/umd_v2/fit_meta.json").read_text())
        checks["umd_sha_equals_fit_meta"] = shas["umd"] == fit[f"site{site}"]["bases_sha256"]
    bad = [k for k, v in checks.items() if v is False]
    if bad:
        raise SystemExit(f"INVALID: {bad}")
    a.clamp_check, mp_ = 256, a.max_pairs
    a.max_pairs = 0
    K, _ = build_keys(a, cfg, runner.tok)
    dpk = Path(f"results/{a.model_name}/das_v2/direct_path/keys.parquet")
    if dpk.exists():
        st = pd.read_parquet(dpk)
        cols = ["frame", "pair_id", "slot", "context_id", "base", "good", "fold", "donor_pair"]
        checks["keys_equal_dp"] = bool(len(st) == len(K) and st[cols].reset_index(drop=True).equals(K[cols].reset_index(drop=True)))
    NP = K.drop_duplicates(["frame", "pair_id", "context_id"]).reset_index(drop=True)
    if mp_:
        NP = NP[NP.pair_id.isin(sorted(NP.pair_id.unique())[:mp_])].reset_index(drop=True)

    def reads(z):
        lp = torch.log_softmax(z, -1)
        lse = lambda k: torch.logsumexp(lp[:, ids[k]], -1)
        return torch.stack([lp[:, ids["by"][0]], lse("O"), lse("MAIN") - lse("PREP"), lse("END") - lse("PREP")], 1)

    def fwd(prompts, site_set=None):
        enc, anc = runner.encode(prompts)
        r = torch.arange(len(anc), device=dev)
        cap = {}

        def at_site(m, i, o):
            h = normalize_output(o)
            cap["s"] = h[r, anc].float()
            if site_set is None:
                return None
            dv, mu = site_set
            h = h.clone()
            b = h[r, anc].float()
            h[r, anc] = (b + (mu[:, None] - (b * dv).sum(-1, keepdim=True)) * dv).to(h.dtype)
            return replace_output(o, h)

        hk = L[site - 1].register_forward_hook(at_site)
        try:
            with torch.no_grad():
                lo = model(**enc, use_cache=False).logits
        finally:
            hk.remove()
        return reads(lo[r, anc].float()), cap

    gen = torch.Generator(device="cpu").manual_seed(41)
    d = model.config.hidden_size
    RND = {(f, j): torch.nn.functional.normalize(torch.randn(d, generator=gen), dim=0).to(dev) for f in range(5) for j in range(3)}
    sstate, cols = {}, {}

    def put(name, ix, y):
        for j, rd in enumerate(RD):
            cols.setdefault(f"{name}|{rd}", np.full(len(NP), np.nan, np.float32))[ix] = y[:, j].cpu().numpy()

    for i in range(0, len(NP), a.batch):
        g = NP.iloc[i:i + a.batch]
        ix = np.arange(i, i + len(g))
        for nm, pp in (("T", g.good.tolist()), ("I", g.base.tolist())):
            y, cap = fwd(pp)
            put(nm, ix, y)
            for p_, fr, v in zip(pp, g.frame, cap["s"]):
                sstate[(fr, p_)] = v
    names = [n for n in insts if n != "random"] + ([f"random_{j}" for j in range(3)] if "random" in insts else [])
    vec = lambda n, f: RND[(f, int(n[-1]))] if n.startswith("random_") else B[n][f]
    mu = {}
    for fr in FRAMES:
        g = NP[NP.frame == fr]
        X = torch.stack([sstate[(fr, p_)] for p_ in list(g.good) + list(g.base)])
        for f in range(5):
            for n in names:
                mu[(fr, n, f)] = float((X @ vec(n, f)).mean())
    for i in range(0, len(NP), a.batch):
        g = NP.iloc[i:i + a.batch]
        ix = np.arange(i, i + len(g))
        for inst in names:
            dv = torch.stack([vec(inst, int(f)) for f in g.fold])
            m_ = torch.as_tensor([mu[(fr, inst, int(f))] for fr, f in zip(g.frame, g.fold)], device=dev)
            for nm, pp in (("T", g.good.tolist()), ("I", g.base.tolist())):
                y, _ = fwd(pp, site_set=(dv, m_))
                put(f"abl_{inst}_{nm}", ix, y)
    natural = NP[["frame", "pair_id", "context_id", "good", "base", "fold"]].assign(**cols)
    checks["finite"] = bool(np.isfinite(natural[list(cols)].to_numpy(float)).all())
    natural.to_parquet(out / "natural.parquet", index=False)
    meta = {"args": vars(a), "runner_settings": runner.settings, "site": site, "rows": len(NP), "checks": checks,
            "instruments": names, "bases_sha256": shas,
            "mu": {str(k): v for k, v in mu.items()}, "minutes": round((time.time() - t0) / 60, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(CFG))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--frozen", default="data/das_v2/expanded_eval_pairs.csv")
    ap.add_argument("--contexts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--site", type=int, default=0, help="0 = the model's first rule site (FG-MA)")
    ap.add_argument("--scale", choices=list(SCALE), default="",
                    help="Pythia-6.9B / 12B at SC's site with the stored SC fits (instruments das, umd, shuffled, random)")
    ap.add_argument("--instruments", default="v2,random", help="comma list of v2, umd, shuffled, random")
    ap.add_argument("--bos", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--fp32-unembed", action=argparse.BooleanOptionalAction, default=None)
    run(ap.parse_args())
