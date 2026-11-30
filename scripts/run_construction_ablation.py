#!/usr/bin/env python3
"""Per-construction mean ablation of the v2 coordinate (reports/graded_gating_scale_rules.md, FG-MA, extended to
Gemma and OLMo; Pythia rerun as a reproduction check). fp32.

Natural rows: the direct-path keys' unique (frame, pair, context) rows (run_v2_direct_path.build_keys, same seed):
T prompt (good) and I prompt (bad base) per row, every eval plain pair. Mean ablation at the model's first rule site
along v2's split-0 basis of the row's fold and 3 random directions per fold (seed 41); mu = the occurrence-weighted
mean of h.u over the frame's T and I prompts per basis. Readouts: by, O, L_OR (MAIN - PREP), L_TC (END - PREP).
Output (--out-dir): natural.parquet, meta.json.
"""

from __future__ import annotations

import argparse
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


def run(a):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = CFG[a.model]
    a.model_name, a.model, a.dtype = a.model, cfg["hf"], "float32"
    t0 = time.time()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runner = ConsRunner(a)
    model, dev, site = runner.model, runner.device, cfg["site"]
    L = ma.layer_modules(model)
    ids = runner.ids
    raw = torch.load(Path(cfg["v2"]) / "bases.pt")
    bases = {int(k.split("_f")[1]): v.float().to(dev)[:, 0] for k, v in raw.items() if k.startswith("r1_s0_")}
    a.clamp_check, mp_ = 256, a.max_pairs
    a.max_pairs = 0
    K, _ = build_keys(a, cfg, runner.tok)
    checks = {}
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
    mu = {}
    for fr in FRAMES:
        g = NP[NP.frame == fr]
        X = torch.stack([sstate[(fr, p_)] for p_ in list(g.good) + list(g.base)])
        for f in range(5):
            mu[(fr, "v2", f)] = float((X @ bases[f]).mean())
            for j in range(3):
                mu[(fr, f"random_{j}", f)] = float((X @ RND[(f, j)]).mean())
    for i in range(0, len(NP), a.batch):
        g = NP.iloc[i:i + a.batch]
        ix = np.arange(i, i + len(g))
        for inst in ["v2"] + [f"random_{j}" for j in range(3)]:
            dv = torch.stack([bases[int(f)] if inst == "v2" else RND[(int(f), int(inst[-1]))] for f in g.fold])
            m_ = torch.as_tensor([mu[(fr, inst, int(f))] for fr, f in zip(g.frame, g.fold)], device=dev)
            for nm, pp in (("T", g.good.tolist()), ("I", g.base.tolist())):
                y, _ = fwd(pp, site_set=(dv, m_))
                put(f"abl_{inst}_{nm}", ix, y)
    natural = NP[["frame", "pair_id", "context_id", "good", "base", "fold"]].assign(**cols)
    checks["finite"] = bool(np.isfinite(natural[list(cols)].to_numpy(float)).all())
    natural.to_parquet(out / "natural.parquet", index=False)
    meta = {"args": vars(a), "runner_settings": runner.settings, "site": site, "rows": len(NP), "checks": checks,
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
    ap.add_argument("--bos", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--fp32-unembed", action=argparse.BooleanOptionalAction, default=None)
    run(ap.parse_args())
