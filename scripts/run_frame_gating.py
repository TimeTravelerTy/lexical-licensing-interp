#!/usr/bin/env python3
"""Frame gating in Pythia (reports/graded_gating_scale_rules.md, FG). v2 at site 8, fp32.

Keys: run_v2_direct_path.build_keys (same seed; checked equal to the stored DP keys). Halves: the phase-1 pair halves
(half A selects, half B evaluates).
1. Single clamps, every key: TT, II, and for each of the 32 components c (attention.dense and mlp outputs of layers
   8-23 at the anchor) TT with c set to II's value -> m_c(F) = D(F) - D_-c(F).
2. Selection on half A: gamma_c = |m_c(passive) - m_c(active)|; S_k = top k (k = 1, 2, 4, 8); 50 random 4-sets
   (seed 31).
3. Joint clamps, half B, every frame: S_k, the random 4-sets (passive and active only) and all 32 (check against DP's Dr).
4. Natural swap, half B, passive and active: the T prompt with S's anchor outputs set to the I prompt's (S_4, random
   4-sets) and the converse (S_4).
5. Heads of the attention layers in S_4: per-head clamps (attention.dense input slices), passive and active keys, both
   halves; attention from the anchor in natural prompts of every frame (eager attention), half B bases.
Outputs (--out-dir): singles.parquet, joint.parquet, natural.parquet, heads.parquet, attention.parquet, selection.json,
meta.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import model_arch as ma
from run_das_round2 import normalize_output, replace_output
from run_passive_test import PassiveRunner
from run_v2_direct_path import CFG, FRAMES, build_keys

KEYCOLS = ["frame", "pair_id", "slot", "context_id", "base", "good", "fold", "donor_pair", "donor_subject", "T", "I"]


def run(a):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = CFG["pythia"]
    a.model, a.dtype = cfg["hf"], "float32"
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runner = PassiveRunner(a)
    model, dev, site = runner.model, runner.device, cfg["site"]
    L = ma.layer_modules(model)
    NL = len(L)
    comps = {(l, c): (L[l].attention.dense if c == 0 else L[l].mlp) for l in range(site, NL) for c in (0, 1)}
    cnames = {k: f"{'attn' if k[1] == 0 else 'mlp'}{k[0]}" for k in comps}
    nh = model.config.num_attention_heads
    hd = model.config.hidden_size // nh
    by = int(runner.ids["by"][0])
    raw = torch.load(Path(cfg["v2"]) / "bases.pt")
    bases = {int(k.split("_f")[1]): v.float().to(dev)[:, 0] for k, v in raw.items() if k.startswith("r1_s0_")}
    a.clamp_check, mp_ = 256, a.max_pairs
    a.max_pairs = 0
    K, _ = build_keys(a, cfg, runner.tok)  # the full key set, as DP built it
    a.max_pairs = mp_
    checks = {}
    if a.dp_keys and Path(a.dp_keys).exists():
        st = pd.read_parquet(a.dp_keys)
        checks["keys_equal_dp"] = bool(len(st) == len(K) and (st[KEYCOLS].reset_index(drop=True)
                                                              .equals(K[KEYCOLS].reset_index(drop=True))))
        checks["nat_by_vs_dp_max"] = None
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

    def fwd(prompts, src=None, dvec=None, capture=False, clamp=None, head_clamp=None, attn=False):
        """capture: component outputs (and attention.dense inputs) at the anchor. clamp: {comp key: [B, d]} set at the
        anchor. head_clamp: (layer, head, [B, hd]) set in attention.dense's input slice at the anchor."""
        enc, anc = runner.encode(prompts)
        r = torch.arange(len(anc), device=dev)
        cap, hs = {}, []

        def at_site(m, i, o):
            if src is None:
                return None
            h = normalize_output(o).clone()
            b = h[r, anc].float()
            h[r, anc] = (b + ((src - b) * dvec).sum(-1, keepdim=True) * dvec).to(h.dtype)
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
                        h_ = head_clamp[1]
                        x[r, anc, h_ * hd:(h_ + 1) * hd] = head_clamp[2].to(x.dtype)
                        return (x,) + tuple(i[1:])
                    return None
                hs.append(L[l].attention.dense.register_forward_pre_hook(pre))
        try:
            with torch.no_grad():
                o = model(**enc, use_cache=False, output_attentions=attn)
        finally:
            for h in hs:
                h.remove()
        z = o.logits[r, anc].float()
        lp = torch.log_softmax(z, -1)[:, by]
        if attn:
            cap["attn"] = o.attentions
            cap["anc"] = anc
        return lp, cap

    def edit(g):
        dv = torch.stack([bases[int(f)] for f in g.fold])
        return dv, torch.stack([dstate[p] for p in g["T"]]), torch.stack([dstate[p] for p in g["I"]])

    # ---- 1. single clamps, every key
    ckeys = sorted(comps)
    S1 = {c: np.full(len(K), np.nan, np.float32) for c in ["TT", "II"] + [cnames[k] for k in ckeys]}
    order = K.sort_values(["frame", "pair_id"]).index.to_numpy()
    for i in range(0, len(order), a.batch):
        ix = order[i:i + a.batch]
        g = K.loc[ix]
        dv, sT, sI = edit(g)
        base = g.base.tolist()
        yT, _ = fwd(base, sT, dv)
        yI, cI = fwd(base, sI, dv, capture=True)
        S1["TT"][ix], S1["II"][ix] = yT.cpu().numpy(), yI.cpu().numpy()
        for k in ckeys:
            y, _ = fwd(base, sT, dv, clamp={k: cI[k]})
            S1[cnames[k]][ix] = y.cpu().numpy()
        if (i // a.batch) % 20 == 0:
            log(f"singles {i + len(ix)} / {len(K)}")
    singles = K[KEYCOLS + ["half"]].assign(**S1)
    singles.to_parquet(out / "singles.parquet", index=False)

    # ---- 2. selection on half A
    A = singles[singles.half == 0]
    D = A.TT - A.II
    m = {cnames[k]: (D - (A[cnames[k]] - A.II)) for k in ckeys}
    mp = {c: float(v[A.frame == "passive"].groupby(A.pair_id).mean().mean()) for c, v in m.items()}
    ma_ = {c: float(v[A.frame == "active"].groupby(A.pair_id).mean().mean()) for c, v in m.items()}
    gamma = {c: abs(mp[c] - ma_[c]) for c in m}
    rank = sorted(gamma, key=lambda c: -gamma[c])
    name2key = {cnames[k]: k for k in ckeys}
    sets = {f"top{k}": rank[:k] for k in (1, 2, 4, 8)}
    rng = np.random.default_rng(31)
    for j in range(50):
        sets[f"rand4_{j}"] = sorted(rng.choice(list(cnames.values()), 4, replace=False).tolist())
    sets["all"] = list(cnames.values())
    sets["empty"] = []
    (out / "selection.json").write_text(json.dumps({"gamma": gamma, "m_passive": mp, "m_active": ma_, "rank": rank,
                                                    "sets": sets}, indent=1) + "\n")
    log(f"top4 {sets['top4']}")

    # ---- 3. joint clamps, half B
    Bk = K[K.half == 1]
    J = {}
    for i in range(0, len(Bk), a.batch):
        g = Bk.iloc[i:i + a.batch]
        ix = g.index.to_numpy()
        dv, sT, sI = edit(g)
        base = g.base.tolist()
        _, cI = fwd(base, sI, dv, capture=True)
        pa = g.frame.isin(["passive", "active"]).to_numpy()
        for sname, S in sets.items():
            if sname.startswith("rand") and not pa.any():
                continue
            y, _ = fwd(base, sT, dv, clamp={name2key[c]: cI[name2key[c]] for c in S})
            J.setdefault(sname, np.full(len(K), np.nan, np.float32))[ix] = y.cpu().numpy()
        if (i // a.batch) % 10 == 0:
            log(f"joint {i + len(g)} / {len(Bk)}")
    joint = K.loc[Bk.index, KEYCOLS + ["half"]].assign(TT=singles.loc[Bk.index, "TT"], II=singles.loc[Bk.index, "II"],
                                                       **{s: v[Bk.index] for s, v in J.items()})
    rand_names = [s for s in sets if s.startswith("rand")]
    joint.loc[~joint.frame.isin(["passive", "active"]), rand_names] = np.nan
    joint.to_parquet(out / "joint.parquet", index=False)

    # ---- 4. natural swap, half B, passive and active
    nat = Bk[Bk.frame.isin(["passive", "active"])].drop_duplicates(["frame", "pair_id", "context_id"]).reset_index(drop=True)
    NS = {}
    for i in range(0, len(nat), a.batch):
        g = nat.iloc[i:i + a.batch]
        ix = np.arange(i, i + len(g))
        Tp, Ip = g.good.tolist(), g.base.tolist()
        yT, cT = fwd(Tp, capture=True)
        yI, cI = fwd(Ip, capture=True)
        NS.setdefault("T", np.full(len(nat), np.nan, np.float32))[ix] = yT.cpu().numpy()
        NS.setdefault("I", np.full(len(nat), np.nan, np.float32))[ix] = yI.cpu().numpy()
        for sname in ["top4", "all"] + rand_names:
            S = sets[sname]
            y, _ = fwd(Tp, clamp={name2key[c]: cI[name2key[c]] for c in S})
            NS.setdefault(f"T<-I:{sname}", np.full(len(nat), np.nan, np.float32))[ix] = y.cpu().numpy()
        y, _ = fwd(Ip, clamp={name2key[c]: cT[name2key[c]] for c in sets["top4"]})
        NS.setdefault("I<-T:top4", np.full(len(nat), np.nan, np.float32))[ix] = y.cpu().numpy()
    natural = nat[["frame", "pair_id", "context_id", "good", "base", "half"]].assign(**NS)
    natural.to_parquet(out / "natural.parquet", index=False)
    log("natural swaps done")

    # ---- 5. heads of the attention layers in S_4
    hl = sorted(int(c[4:]) for c in sets["top4"] if c.startswith("attn"))
    H = {}
    hk = K[K.frame.isin(["passive", "active"])]
    for i in range(0, len(hk), a.batch):
        g = hk.iloc[i:i + a.batch]
        ix = g.index.to_numpy()
        dv, sT, sI = edit(g)
        base = g.base.tolist()
        _, cI = fwd(base, sI, dv, capture="heads")
        for l in hl:
            for h_ in range(nh):
                y, _ = fwd(base, sT, dv, head_clamp=(l, h_, cI[("din", l)][:, h_ * hd:(h_ + 1) * hd]))
                H.setdefault(f"attn{l}.h{h_}", np.full(len(K), np.nan, np.float32))[ix] = y.cpu().numpy()
    heads = K.loc[hk.index, KEYCOLS + ["half"]].assign(TT=singles.loc[hk.index, "TT"], II=singles.loc[hk.index, "II"],
                                                       **{s: v[hk.index] for s, v in H.items()})
    heads.to_parquet(out / "heads.parquet", index=False)
    # attention patterns (eager) of every head in those layers, natural half-B bases of every frame
    arows = []
    if hl:
        model.config._attn_implementation = "eager"
        for l_ in L:
            if hasattr(l_.attention, "config"):
                l_.attention.config._attn_implementation = "eager"
        ub = K[K.half == 1].drop_duplicates(["frame", "base"])[["frame", "base"]]
        for i in range(0, len(ub), a.batch):
            g = ub.iloc[i:i + a.batch]
            _, cap = fwd(g.base.tolist(), attn=True)
            assert cap["attn"] is not None and cap["attn"][hl[0]] is not None, "attention weights not returned"
            for j, (fr, p_) in enumerate(zip(g.frame, g.base)):
                toks = runner.tok(p_, add_special_tokens=False).input_ids
                off = len(runner.bos)
                n = int(cap["anc"][j]) + 1
                strs = [runner.tok.decode([t]) for t in toks]
                for l in hl:
                    w = cap["attn"][l][j, :, n - 1, :n].float().cpu().numpy()  # [heads, n]
                    for h_ in range(nh):
                        arows.append({"frame": fr, "base": p_, "layer": l, "head": h_,
                                      "tokens": json.dumps(strs), "weights": json.dumps(w[h_, off:].round(4).tolist())})
    pd.DataFrame(arows).to_parquet(out / "attention.parquet", index=False)
    checks["finite_singles"] = bool(np.isfinite(singles[list(S1)].to_numpy(float)).all())
    checks["head_layers"] = hl
    meta = {"args": vars(a), "keys": len(K), "checks": checks, "minutes": round((time.time() - t0) / 60, 1)}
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
