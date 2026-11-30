#!/usr/bin/env python3
"""Readers of the coordinate in each construction, Pythia (reports/graded_gating_scale_rules.md, FG; revised Nov 30
before any run). v2 at site 8, fp32.

Each frame is read on its own natural readout R_F: passive log P(" by"); active log P(O) (object set); object relative
L_OR = log P(MAIN) - log P(PREP); tough construction L_TC = log P(END) - log P(PREP) (the construction test's sets).
All four readouts are saved for every row.
Keys: run_v2_direct_path.build_keys (same seed; checked equal to the stored DP keys). Halves: the phase-1 pair halves.
1. Single clamps, every key: TT, II, and TT with each of the 32 components (attention.dense and mlp outputs of
   layers 8-23 at the anchor) set to II's value.
2. Selection on half A: per frame, S_4(F) = the 4 components with the largest m_c(F) = D_F - D_F,-c on R_F; the
   shared set S_4(shared) = the 4 largest by the mean over frames of m_c(F) / D_F; top 1 / 2 / 8 per frame; 50 random
   4-sets (seed 31).
3. Joint clamps, half B, every frame: every set above, all 32, and the empty set.
4. Natural swap, half B, every frame: the T prompt with S's anchor outputs set to the I prompt's (S_4(F), S_4(shared),
   all 32, random 4-sets), and the converse for S_4(F).
5. Mean ablation of the v2 coordinate, every frame's natural T and I prompts (both halves): v2 (split-0 basis of the
   key's fold) and 3 random directions per fold; mu = the mean of h.u over the frame's T and I prompts per basis.
6. Heads of the attention layers in the union of the S_4(F): per-head clamps (attention.dense input slices), keys with
   slot < 4; attention from the anchor in natural half-B bases (eager).
Outputs (--out-dir): singles / joint / natural / ablation / heads / attention .parquet, selection.json, meta.json.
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

KEYCOLS = ["frame", "pair_id", "slot", "context_id", "base", "good", "fold", "donor_pair", "donor_subject", "T", "I"]
RD = ("by", "O", "LOR", "LTC")
OWN = {"passive": "by", "active": "O", "OR": "LOR", "TC": "LTC"}


def run(a):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = CFG["pythia"]
    a.model, a.dtype = cfg["hf"], "float32"
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runner = ConsRunner(a)
    model, dev, site = runner.model, runner.device, cfg["site"]
    L = ma.layer_modules(model)
    NL = len(L)
    comps = {(l, c): (L[l].attention.dense if c == 0 else L[l].mlp) for l in range(site, NL) for c in (0, 1)}
    cnames = {k: f"{'attn' if k[1] == 0 else 'mlp'}{k[0]}" for k in comps}
    name2key = {v: k for k, v in cnames.items()}
    nh = model.config.num_attention_heads
    hd = model.config.hidden_size // nh
    ids = runner.ids
    raw = torch.load(Path(cfg["v2"]) / "bases.pt")
    bases = {int(k.split("_f")[1]): v.float().to(dev)[:, 0] for k, v in raw.items() if k.startswith("r1_s0_")}
    a.clamp_check, mp_ = 256, a.max_pairs
    a.max_pairs = 0
    K, _ = build_keys(a, cfg, runner.tok)  # the full key set, as DP built it
    a.max_pairs = mp_
    checks = {}
    if a.dp_keys and Path(a.dp_keys).exists():
        st = pd.read_parquet(a.dp_keys)
        checks["keys_equal_dp"] = bool(len(st) == len(K) and st[KEYCOLS].reset_index(drop=True)
                                       .equals(K[KEYCOLS].reset_index(drop=True)))
    sel = np.load(a.selection, allow_pickle=True)
    half = dict(zip(np.asarray(sel["pairs"]), np.asarray(sel["halves"])))
    K["half"] = K.pair_id.map(half)
    assert K.half.notna().all(), "pairs missing from the halves file"
    if a.max_pairs:
        keep = sorted(K[K.half == 0].pair_id.unique())[:a.max_pairs] + sorted(K[K.half == 1].pair_id.unique())[:a.max_pairs]
        K = K[K.pair_id.isin(keep)].reset_index(drop=True)
    log(f"{len(K)} keys")
    dstate = {}
    with torch.no_grad():
        dp = sorted(set(K["T"]) | set(K["I"]))
        for i in range(0, len(dp), a.batch):
            pp = dp[i:i + a.batch]
            enc, anc = runner.encode(pp)
            o = model(**enc, output_hidden_states=True, use_cache=False)
            for p_, v in zip(pp, o.hidden_states[site][torch.arange(len(anc), device=dev), anc].float()):
                dstate[p_] = v

    def reads(z):
        lp = torch.log_softmax(z, -1)
        lse = lambda k: torch.logsumexp(lp[:, ids[k]], -1)
        return torch.stack([lp[:, ids["by"][0]], lse("O"), lse("MAIN") - lse("PREP"), lse("END") - lse("PREP")], 1)

    def fwd(prompts, src=None, dvec=None, capture=False, clamp=None, head_clamp=None, attn=False, site_set=None):
        """src / dvec: interchange at the site; site_set: (dvec, target coordinate) for mean ablation.
        capture: component outputs ("heads": also attention.dense inputs) at the anchor. clamp: {key: [B, d]}.
        head_clamp: (layer, head, [B, hd]). Returns readouts [B, 4] and the capture dict."""
        enc, anc = runner.encode(prompts)
        r = torch.arange(len(anc), device=dev)
        cap, hs = {}, []

        def at_site(m, i, o):
            h = normalize_output(o)
            cap["s"] = h[r, anc].float()
            if src is None and site_set is None:
                return None
            h = h.clone()
            b = h[r, anc].float()
            if src is not None:
                h[r, anc] = (b + ((src - b) * dvec).sum(-1, keepdim=True) * dvec).to(h.dtype)
            else:
                dv, mu = site_set
                h[r, anc] = (b + (mu[:, None] - (b * dv).sum(-1, keepdim=True)) * dv).to(h.dtype)
            return replace_output(o, h)

        hs.append(L[site - 1].register_forward_hook(at_site))
        if capture or clamp:
            for key, mod in comps.items():
                def post(m, i, o, key=key):
                    h = normalize_output(o)
                    if capture:
                        cap[key] = h[r, anc].float()
                    if clamp and key in clamp:
                        h = h.clone()
                        h[r, anc] = clamp[key].to(h.dtype)
                        return replace_output(o, h)
                    return None
                hs.append(mod.register_forward_hook(post))
        if capture == "heads" or head_clamp is not None:
            for l in range(site, NL):
                def pre(m, i, l=l):
                    x = i[0]
                    if capture == "heads":
                        cap[("din", l)] = x[r, anc].float()
                    if head_clamp is not None and head_clamp[0] == l:
                        x = x.clone()
                        x[r, anc, head_clamp[1] * hd:(head_clamp[1] + 1) * hd] = head_clamp[2].to(x.dtype)
                        return (x,) + tuple(i[1:])
                    return None
                hs.append(L[l].attention.dense.register_forward_pre_hook(pre))
        try:
            with torch.no_grad():
                o = model(**enc, use_cache=False, output_attentions=attn)
        finally:
            for h in hs:
                h.remove()
        if attn:
            cap["attn"], cap["anc"] = o.attentions, anc
        return reads(o.logits[r, anc].float()), cap

    def edit(g):
        dv = torch.stack([bases[int(f)] for f in g.fold])
        return dv, torch.stack([dstate[p] for p in g["T"]]), torch.stack([dstate[p] for p in g["I"]])

    def put(store, name, ix, y, n):
        for j, rd in enumerate(RD):
            store.setdefault(f"{name}|{rd}", np.full(n, np.nan, np.float32))[ix] = y[:, j].cpu().numpy()

    # ---- 1. single clamps
    ckeys = sorted(comps)
    S1 = {}
    order = K.sort_values(["frame", "pair_id"]).index.to_numpy()
    with torch.no_grad():
        for i in range(0, len(order), a.batch):
            ix = order[i:i + a.batch]
            g = K.loc[ix]
            dv, sT, sI = edit(g)
            base = g.base.tolist()
            yT, _ = fwd(base, sT, dv)
            yI, cI = fwd(base, sI, dv, capture=True)
            put(S1, "TT", ix, yT, len(K))
            put(S1, "II", ix, yI, len(K))
            for k in ckeys:
                y, _ = fwd(base, sT, dv, clamp={k: cI[k]})
                put(S1, cnames[k], ix, y, len(K))
            if (i // a.batch) % 20 == 0:
                log(f"singles {i + len(ix)} / {len(K)}")
    singles = K[KEYCOLS + ["half"]].assign(**S1)
    singles.to_parquet(out / "singles.parquet", index=False)

    # ---- 2. selection on half A (own readout per frame)
    A = singles[singles.half == 0]
    msel, Dsel = {}, {}
    for f in FRAMES:
        g = A[A.frame == f]
        rd = OWN[f]
        D = g[f"TT|{rd}"] - g[f"II|{rd}"]
        Dsel[f] = float(D.groupby(g.pair_id).mean().mean())
        msel[f] = {cnames[k]: float((D - (g[f"{cnames[k]}|{rd}"] - g[f"II|{rd}"])).groupby(g.pair_id).mean().mean())
                   for k in ckeys}
    sets = {}
    for f in FRAMES:
        rk = sorted(msel[f], key=lambda c: -msel[f][c])
        for k in (1, 2, 4, 8):
            sets[f"top{k}_{f}"] = rk[:k]
    share = {c: float(np.mean([msel[f][c] / Dsel[f] for f in FRAMES])) for c in cnames.values()}
    sets["top4_shared"] = sorted(share, key=lambda c: -share[c])[:4]
    rng = np.random.default_rng(31)
    for j in range(50):
        sets[f"rand4_{j}"] = sorted(rng.choice(sorted(cnames.values()), 4, replace=False).tolist())
    sets["all"], sets["empty"] = sorted(cnames.values()), []
    (out / "selection.json").write_text(json.dumps({"m_halfA": msel, "D_halfA": Dsel, "mean_share": share,
                                                    "sets": sets}, indent=1) + "\n")
    log("S_4: " + "; ".join(f"{f} {sets[f'top4_{f}']}" for f in FRAMES) + f"; shared {sets['top4_shared']}")

    # ---- 3. joint clamps, half B
    Bk = K[K.half == 1]
    J = {}
    with torch.no_grad():
        for i in range(0, len(Bk), a.batch):
            g = Bk.iloc[i:i + a.batch]
            ix = g.index.to_numpy()
            dv, sT, sI = edit(g)
            base = g.base.tolist()
            _, cI = fwd(base, sI, dv, capture=True)
            for sname, S in sets.items():
                y, _ = fwd(base, sT, dv, clamp={name2key[c]: cI[name2key[c]] for c in S})
                put(J, sname, ix, y, len(K))
            if (i // a.batch) % 10 == 0:
                log(f"joint {i + len(g)} / {len(Bk)}")
    joint = singles.loc[Bk.index, KEYCOLS + ["half"] + [f"{n}|{rd}" for n in ("TT", "II") for rd in RD]] \
        .assign(**{k: v[Bk.index] for k, v in J.items()})
    joint.to_parquet(out / "joint.parquet", index=False)

    # ---- 4. natural swaps, half B; 5. mean ablation, both halves
    NP = K.drop_duplicates(["frame", "pair_id", "context_id"]).reset_index(drop=True)
    NS = {}
    nat_sets = ["top4_shared", "all"] + [f"top4_{f}" for f in FRAMES] + [s for s in sets if s.startswith("rand")]
    gen = torch.Generator(device="cpu").manual_seed(41)
    RND = {(f, j): torch.nn.functional.normalize(torch.randn(model.config.hidden_size, generator=gen), dim=0).to(dev)
           for f in range(5) for j in range(3)}
    # mu per frame and basis over the frame's T and I prompts (states from an unedited pass)
    sstate = {}
    with torch.no_grad():
        for fr in FRAMES:
            g = NP[NP.frame == fr]
            pp = sorted(set(g.good) | set(g.base))
            for i in range(0, len(pp), a.batch):
                _, cap = fwd(pp[i:i + a.batch])
                for p_, v in zip(pp[i:i + a.batch], cap["s"]):
                    sstate[(fr, p_)] = v
    mu = {}
    for fr in FRAMES:  # occurrence-weighted: each natural row's T and I prompt once
        g = NP[NP.frame == fr]
        X = torch.stack([sstate[(fr, p_)] for p_ in list(g.good) + list(g.base)])
        for f in range(5):
            mu[(fr, "v2", f)] = float((X @ bases[f]).mean())
            for j in range(3):
                mu[(fr, f"random_{j}", f)] = float((X @ RND[(f, j)]).mean())
    with torch.no_grad():
        for i in range(0, len(NP), a.batch):
            g = NP.iloc[i:i + a.batch]
            ix = np.arange(i, i + len(g))
            Tp, Ip = g.good.tolist(), g.base.tolist()
            yT, cT = fwd(Tp, capture=True)
            yI, cI = fwd(Ip, capture=True)
            put(NS, "T", ix, yT, len(NP))
            put(NS, "I", ix, yI, len(NP))
            hb = (g.half == 1).to_numpy()
            if hb.any():
                own = [f"top4_{f}" for f in g.frame]
                for sname in nat_sets:
                    y, _ = fwd(Tp, clamp={name2key[c]: cI[name2key[c]] for c in sets[sname]})
                    put(NS, f"T<-I:{sname}", ix, y, len(NP))
                # converse for each row's own frame set
                for fr in g.frame.unique():
                    m_ = (g.frame == fr).to_numpy()
                    y, _ = fwd([p for p, mm in zip(Ip, m_) if mm],
                               clamp={name2key[c]: cT[name2key[c]][torch.as_tensor(m_, device=dev)] for c in sets[f"top4_{fr}"]})
                    put(NS, "I<-T:own", ix[m_], y, len(NP))
            for inst in ["v2"] + [f"random_{j}" for j in range(3)]:
                dv = torch.stack([bases[int(f)] if inst == "v2" else RND[(int(f), int(inst[-1]))] for f in g.fold])
                m_ = torch.as_tensor([mu[(fr, inst, int(f))] for fr, f in zip(g.frame, g.fold)], device=dev)
                for nm_, pp in (("T", Tp), ("I", Ip)):
                    y, _ = fwd(pp, site_set=(dv, m_))
                    put(NS, f"abl_{inst}_{nm_}", ix, y, len(NP))
    natural = NP[["frame", "pair_id", "context_id", "good", "base", "fold", "half"]].assign(**NS)
    natural.to_parquet(out / "natural.parquet", index=False)
    log("natural swaps and mean ablation done")

    # ---- 6. heads of the attention layers in the union of S_4(F)
    hl = sorted({int(c[4:]) for f in FRAMES for c in sets[f"top4_{f}"] if c.startswith("attn")})
    H = {}
    hk = K[K.slot < 4]
    with torch.no_grad():
        for i in range(0, len(hk), a.batch):
            g = hk.iloc[i:i + a.batch]
            ix = g.index.to_numpy()
            dv, sT, sI = edit(g)
            base = g.base.tolist()
            _, cI = fwd(base, sI, dv, capture="heads")
            for l in hl:
                for h_ in range(nh):
                    y, _ = fwd(base, sT, dv, head_clamp=(l, h_, cI[("din", l)][:, h_ * hd:(h_ + 1) * hd]))
                    put(H, f"attn{l}.h{h_}", ix, y, len(K))
    heads = singles.loc[hk.index, KEYCOLS + ["half"] + [f"{n}|{rd}" for n in ("TT", "II") for rd in RD]] \
        .assign(**{k: v[hk.index] for k, v in H.items()})
    heads.to_parquet(out / "heads.parquet", index=False)
    arows = []
    if hl:
        model.config._attn_implementation = "eager"
        ub = K[K.half == 1].drop_duplicates(["frame", "base"])[["frame", "base"]]
        for i in range(0, len(ub), a.batch):
            g = ub.iloc[i:i + a.batch]
            _, cap = fwd(g.base.tolist(), attn=True)
            assert cap["attn"] is not None and cap["attn"][hl[0]] is not None, "attention weights not returned"
            for j, (fr, p_) in enumerate(zip(g.frame, g.base)):
                n = int(cap["anc"][j]) + 1
                off = len(runner.bos)
                strs = [runner.tok.decode([t]) for t in runner.tok(p_, add_special_tokens=False).input_ids]
                for l in hl:
                    w = cap["attn"][l][j, :, n - 1, :n].float().cpu().numpy()
                    for h_ in range(nh):
                        arows.append({"frame": fr, "base": p_, "layer": l, "head": h_, "tokens": json.dumps(strs),
                                      "weights": json.dumps(w[h_, off:].round(4).tolist())})
    pd.DataFrame(arows).to_parquet(out / "attention.parquet", index=False)
    checks["finite_singles"] = bool(np.isfinite(singles[list(S1)].to_numpy(float)).all())
    checks["head_layers"] = hl
    meta = {"args": vars(a), "keys": len(K), "checks": checks, "mu": {str(k): v for k, v in mu.items()},
            "minutes": round((time.time() - t0) / 60, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    log(json.dumps(checks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dp-keys", default="results/pythia/das_v2/direct_path/keys.parquet")
    ap.add_argument("--selection", default="results/pythia/das_v2/mech/conj_v2/conjunction_selection.npz")
    ap.add_argument("--frozen", default="data/das_v2/expanded_eval_pairs.csv")
    ap.add_argument("--contexts", type=int, default=8)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--bos", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--fp32-unembed", action=argparse.BooleanOptionalAction, default=None)
    run(ap.parse_args())
