#!/usr/bin/env python3
"""Direct path vs components of the v2 edit in four frames (reports/v2_mean_ablation_direct_path_rules.md, DP).

For one model at its first rule site, on eval plain pairs, bad bases (the intransitive verb) in four frames:
passive ("The N was V-ed"), object relative and tough construction (construction plan items), and active
("SUBJ has V-ed", construction prompts). Same donors in every frame: the 29 DAS donor pairs' active prompts, with one
subject drawn per (base, donor pair).

Per key: TT and II (full interchange edits along v2's split-0 basis); R_I = head(final_norm(x_II + delta)) and
R_T = head(final_norm(x_TT - delta)), with x the final-norm input at the anchor and delta = s_T - s_I the difference
of the edited site states (equal to TT with every residual-added component output at the anchor, from the site's
layer on, set to II's: checked against a real clamped forward). Also the unedited base and the frame's good prompt.
fp32. Readouts: log P(" by"), logit(" by"), log Z, and log P(O) (the object set).

Outputs (--out-dir): keys.parquet (one row per key with all readouts), meta.json (checks).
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
from run_das_round2 import normalize_output, replace_output
from run_passive_test import PassiveRunner

CFG = {
    "pythia": dict(hf="EleutherAI/pythia-1.4b", passive="data/verb_expansion/eval/passive_test",
                   cons="data/verb_expansion/eval/constructions", site=8,
                   folds="results/das_round2/final_strict/pairs_folds.csv",
                   v2="results/pythia/das_v2/final_strict_site8"),
    "gemma": dict(hf="google/gemma-3-1b-pt", passive="results/gemma/expanded_eval/passive_test",
                  cons="results/gemma/expanded_eval/constructions_data", site=5,
                  folds="results/gemma/das/transfer/final_strict/pairs_folds.csv",
                  v2="results/gemma/das_v2/final_strict_site5"),
    "olmo": dict(hf="allenai/OLMo-2-0425-1B", passive="results/olmo/expanded_eval/passive_test",
                 cons="results/olmo/expanded_eval/constructions_data", site=9,
                 folds="results/olmo/das/transfer/final_strict/pairs_folds.csv",
                 v2="results/olmo/das_v2/final_strict_site9"),
}
FRAMES = ("passive", "OR", "TC", "active")


def clamp_modules(model):
    """Per layer, the modules whose outputs are added to the residual stream."""
    mt = model.config.model_type
    L = ma.layer_modules(model)
    if mt == "gpt_neox":
        return [(l.attention.dense, l.mlp) for l in L]
    if mt in ("gemma3_text", "olmo2"):
        return [(l.post_attention_layernorm, l.post_feedforward_layernorm) for l in L]
    raise SystemExit(f"no clamp points for {mt}")


def build_keys(a, cfg, tok):
    """Keys matched across frames: per (pair, slot j), one fold f (the das_pair's split-0 fold for fold-protected
    pairs, else drawn), the DAS pairs held out in fold f (minus the pair's own das_pair) as donor pairs, and one
    subject per (pair, j, donor pair). Slot j of every frame gets the same fold, donors and subjects."""
    rng = np.random.default_rng(a.seed)
    fz = pd.read_csv(a.frozen)
    ev = set(fz[fz.eval_v2.astype(bool)].pair_id)
    pit = pd.read_csv(Path(cfg["passive"]) / "items.csv", low_memory=False)
    pP = pd.read_csv(Path(cfg["passive"]) / "prompts.csv")
    pplan = pd.read_csv(Path(cfg["passive"]) / "plan.csv.gz", usecols=["side", "cond", "donor", "donor_pair"])
    cit = pd.read_csv(Path(cfg["cons"]) / "items.csv")
    cP = pd.read_csv(Path(cfg["cons"]) / "prompts.csv")
    folds = pd.read_csv(cfg["folds"]).set_index("pair_id").fold_split0
    nf = int(folds.max()) + 1
    pit = pit[(pit.bad_class == "plain") & pit.pair_id.isin(ev)]
    pairs = sorted(pit.pair_id.unique())
    if a.max_pairs:
        pairs = pairs[:a.max_pairs]
    pr = pit.drop_duplicates("pair_id").set_index("pair_id").loc[pairs]
    # donor pairs: the plan's DAS donor pairs; their active prompts (every subject) from the construction prompts
    dp = pplan[(pplan.side == "bad") & pplan.cond.isin(["T", "I"])][["cond", "donor", "donor_pair"]].drop_duplicates()
    dlem = dp.assign(lemma=pP.lemma.values[dp.donor.to_numpy()]).groupby(["donor_pair", "cond"]).lemma.unique()
    act = cP[cP.kind == "active"]
    actd = {(r.lemma, r.subject): r.prompt for r in act.itertuples()}
    subjects = sorted(act.subject.unique())
    qs = sorted(dp.donor_pair.astype(str).unique())
    assert set(qs) <= set(folds.index), "donor pairs missing from the fold file"
    donors = {}
    for q in qs:
        lt, li = dlem[(q, "T")], dlem[(q, "I")]
        assert len(lt) == 1 and len(li) == 1, (q, lt, li)
        donors[q] = {s: (actd[(lt[0], s)], actd[(li[0], s)]) for s in subjects}
    nslot = max(a.contexts, len(subjects))
    slot = {}
    for p in pairs:
        own = pr.loc[p, "das_pair"]
        own = own if isinstance(own, str) and own in folds.index else None
        for j in range(nslot):
            f = int(folds[own]) if own else int(rng.integers(nf))
            held = [q for q in qs if int(folds[q]) == f and q != own]
            slot[(p, j)] = (f, {q: subjects[int(rng.integers(len(subjects)))] for q in held})
    rows = []
    for fr in FRAMES:
        for p in pairs:
            band = pr.loc[p, "band"]
            if fr == "passive":
                g = pit[pit.pair_id == p]
                g = g.iloc[np.sort(rng.choice(len(g), min(a.contexts, len(g)), replace=False))]
                bases = [(r.context_id, r.bad_prompt, r.good_prompt) for r in g.itertuples()]
            elif fr in ("OR", "TC"):
                g = cit[(cit.pair_id == p) & (cit.construction == fr) & (cit.bad_class == "plain")]
                assert len(g), (fr, p)
                g = g.iloc[np.sort(rng.choice(len(g), min(a.contexts, len(g)), replace=False))]
                bases = [(r.context_id, r.bad_prompt, r.good_prompt) for r in g.itertuples()]
            else:
                gl, bl = pr.loc[p, "good_lemma"], pr.loc[p, "bad_lemma"]
                bases = [(f"active/{s}", actd[(bl, s)], actd[(gl, s)]) for s in subjects]
            for j, (ctx, bad, good) in enumerate(bases):
                f, held = slot[(p, j)]
                for q, s in held.items():
                    tp, ip = donors[q][s]
                    rows.append({"frame": fr, "pair_id": p, "band": band, "slot": j, "context_id": ctx, "base": bad,
                                 "good": good, "fold": f, "donor_pair": q, "donor_subject": s, "T": tp, "I": ip})
    K = pd.DataFrame(rows)
    K["ntok"] = [len(tok(x, add_special_tokens=False).input_ids) for x in K.base]
    K["clamp_check"] = False
    for fr in FRAMES:  # random keys per frame (all lengths and folds) for the real-clamp check
        ix = K.index[K.frame == fr].to_numpy()
        K.loc[rng.choice(ix, min(a.clamp_check, len(ix)), replace=False), "clamp_check"] = True
    return K, qs


def run(a):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = CFG[a.model]
    a.model_name = a.model
    a.model = cfg["hf"]
    a.dtype = "float32"
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runner = PassiveRunner(a)
    model, dev, site = runner.model, runner.device, cfg["site"]
    ma.check_no_softcap(model)
    fnorm, head = ma.final_norm(model), model.get_output_embeddings()
    layers = ma.layer_modules(model)
    comps = clamp_modules(model)
    by = int(runner.ids["by"][0])
    Oids = runner.ids["O"]
    raw = torch.load(Path(cfg["v2"]) / "bases.pt")
    bases = {int(k.split("_f")[1]): v.float().to(dev)[:, 0] for k, v in raw.items() if k.startswith("r1_s0_")}
    assert sorted(bases) == list(range(5))
    K, qs = build_keys(a, cfg, runner.tok)
    log(f"{len(K)} keys: {K.frame.value_counts().to_dict()}")
    # donor site states
    dprompts = sorted(set(K["T"]) | set(K["I"]))
    dstate = {}
    with torch.no_grad():
        for i in range(0, len(dprompts), a.batch):
            pp = dprompts[i:i + a.batch]
            enc, anc = runner.encode(pp)
            o = model(**enc, output_hidden_states=True, use_cache=False)
            for p_, v in zip(pp, o.hidden_states[site][torch.arange(len(anc), device=dev), anc].float()):
                dstate[p_] = v

    def fwd(prompts, src=None, dvec=None, capture=False, clamp=None):
        """One forward. src [B, d] donor states, dvec [B, d] basis vectors: interchange at the site.
        capture: also return the final-norm input at the anchor and, if 'comps', component outputs.
        clamp: list over layers >= site of (attn_tgt, mlp_tgt) [B, d] to set at the anchor."""
        enc, anc = runner.encode(prompts)
        r = torch.arange(len(anc), device=dev)
        cap, hs = {}, []

        def at_site(m, i, o):
            h = normalize_output(o)
            cap["s"] = h[r, anc].float()
            if src is None:
                return None
            h = h.clone()
            b = h[r, anc].float()
            h[r, anc] = (b + ((src - b) * dvec).sum(-1, keepdim=True) * dvec).to(h.dtype)
            return replace_output(o, h)

        hs.append(layers[site - 1].register_forward_hook(at_site))
        hs.append(fnorm.register_forward_pre_hook(lambda m, i: cap.__setitem__("x", i[0][r, anc].float())))
        if capture == "comps" or clamp is not None:
            for li in range(site, len(layers)):
                for ci, mod in enumerate(comps[li]):
                    def post(m, i, o, key=(li, ci)):
                        h = normalize_output(o)
                        cap[key] = h[r, anc].float()
                        if clamp is None:
                            return None
                        h = h.clone()
                        h[r, anc] = clamp[key].to(h.dtype)
                        return replace_output(o, h)
                    hs.append(mod.register_forward_hook(post))
        try:
            with torch.no_grad():
                logits = model(**enc, use_cache=False).logits
        finally:
            for h in hs:
                h.remove()
        z = logits[r, anc].float()
        return z, cap

    def reads(z):
        lz = torch.logsumexp(z, -1)
        lp = z - lz[:, None]
        return {"by": lp[:, by], "logit": z[:, by], "logZ": lz, "O": torch.logsumexp(lp[:, Oids], -1)}

    def head_of(x):
        return head(fnorm(x[:, None, :].to(next(fnorm.parameters()).dtype)))[:, 0].float()

    cols = {f"{c}_{k}": np.full(len(K), np.nan, np.float32) for c in ("TT", "II", "RI", "RT", "nat", "good")
            for k in ("by", "logit", "logZ", "O")}
    cols["xnorm_II"] = np.full(len(K), np.nan, np.float32)
    cols["dc"] = np.full(len(K), np.nan, np.float32)
    checks = {"head_max_abs_by": 0.0, "self_patch_max_abs_by": {}, "clamp_max_abs_by": {}, "nat_vs_stored": None,
              "bases_sha256": hashlib.sha256((Path(cfg["v2"]) / "bases.pt").read_bytes()).hexdigest()}
    # unedited bases and good prompts: once per prompt; self-patch on the first batch of each frame's bases
    natr = {}
    with torch.no_grad():
        for fr in FRAMES:
            up = sorted(set(K.loc[K.frame == fr, "base"]) | set(K.loc[K.frame == fr, "good"]))
            for i in range(0, len(up), a.batch):
                pp = up[i:i + a.batch]
                zN, cN = fwd(pp)
                rN = {k: v.cpu().numpy() for k, v in reads(zN).items()}
                for j, p_ in enumerate(pp):
                    natr[p_] = {k: v[j] for k, v in rN.items()}
                if i == 0:
                    dv0 = bases[0][None].expand(len(pp), -1)
                    zS, _ = fwd(pp, cN["s"], dv0)
                    checks["self_patch_max_abs_by"][fr] = float((reads(zS)["by"] - reads(zN)["by"]).abs().max())
    for c, colname in (("nat", "base"), ("good", "good")):
        for k in ("by", "logit", "logZ", "O"):
            cols[f"{c}_{k}"][:] = [natr[p_][k] for p_ in K[colname]]
    log("natural pass done")
    order = K.sort_values(["frame", "ntok"]).index.to_numpy()

    def edit_inputs(g):
        dv = torch.stack([bases[int(f)] for f in g.fold])
        sT = torch.stack([dstate[p] for p in g["T"]])
        sI = torch.stack([dstate[p] for p in g["I"]])
        return dv, sT, sI

    with torch.no_grad():
        for i in range(0, len(order), a.batch):
            ix = order[i:i + a.batch]
            g = K.loc[ix]
            dv, sT, sI = edit_inputs(g)
            base = g.base.tolist()
            zT, cT = fwd(base, sT, dv)
            zI, cI = fwd(base, sI, dv)
            dc = ((sT - sI) * dv).sum(-1)
            delta = dc[:, None] * dv
            zRI, zRT = head_of(cI["x"] + delta), head_of(cT["x"] - delta)
            zIh = head_of(cI["x"])
            checks["head_max_abs_by"] = max(checks["head_max_abs_by"],
                                            float((reads(zIh)["by"] - reads(zI)["by"]).abs().max()))
            for c, z in (("TT", zT), ("II", zI), ("RI", zRI), ("RT", zRT)):
                for k, v in reads(z).items():
                    cols[f"{c}_{k}"][ix] = v.cpu().numpy()
            cols["xnorm_II"][ix] = cI["x"].norm(dim=-1).cpu().numpy()
            cols["dc"][ix] = dc.cpu().numpy()
            if (i // a.batch) % 20 == 0:
                log(f"{i + len(ix)} / {len(K)}")
        # real clamp on random keys of each frame: TT with every residual-added output at the anchor set to II's
        checks["clamp_x_rel_max"] = {}
        for fr in FRAMES:
            cix = K.index[(K.frame == fr) & K.clamp_check].to_numpy()
            for i in range(0, len(cix), a.batch):
                ix = cix[i:i + a.batch]
                g = K.loc[ix]
                dv, sT, sI = edit_inputs(g)
                base = g.base.tolist()
                _, cI = fwd(base, sI, dv, capture="comps")
                tgt = {k: v for k, v in cI.items() if isinstance(k, tuple)}
                zC, cC = fwd(base, sT, dv, clamp=tgt)
                delta = ((sT - sI) * dv).sum(-1)[:, None] * dv
                zRI = head_of(cI["x"] + delta)
                d_by = float((reads(zC)["by"] - reads(zRI)["by"]).abs().max())
                err = (cC["x"] - cI["x"] - delta).abs().max(-1).values
                d_x = float((err / cI["x"].abs().max(-1).values.clamp_min(1e-12)).max())
                d_xd = float((err / delta.abs().max(-1).values.clamp_min(1e-12)).max())
                checks["clamp_max_abs_by"][fr] = max(checks["clamp_max_abs_by"].get(fr, 0.0), d_by)
                checks["clamp_x_rel_max"][fr] = max(checks["clamp_x_rel_max"].get(fr, 0.0), d_x)
                checks.setdefault("clamp_x_rel_delta_max", {})[fr] = max(checks.get("clamp_x_rel_delta_max", {}).get(fr, 0.0), d_xd)
            checks.setdefault("clamp_keys", {})[fr] = {"n": int(len(cix)), "ntok": sorted(K.loc[cix, "ntok"].unique().tolist()),
                                                      "folds": sorted(K.loc[cix, "fold"].unique().tolist())}
    for k, v in cols.items():
        K[k] = v
    checks["finite"] = bool(np.isfinite(K[list(cols)].to_numpy(float)).all())
    st = Path(f"results/{a.model_name}/das_v2/expanded_eval/passive_rule/natural.parquet")
    if st.exists():
        nat = pd.read_parquet(st).set_index("pid").by
        P = pd.read_csv(Path(cfg["passive"]) / "prompts.csv")
        pid = dict(zip(P.prompt, P.pid))
        kp = K[K.frame == "passive"]
        dif = np.abs(kp.nat_by.to_numpy() - nat.reindex(kp.base.map(pid)).to_numpy())
        checks["nat_vs_stored"] = {"median_abs": float(np.nanmedian(dif)), "max_abs": float(np.nanmax(dif)),
                                   "missing": int(np.isnan(dif).sum())}
    K.drop(columns=["ntok"]).to_parquet(out / "keys.parquet", index=False)
    meta = {"args": vars(a), "runner_settings": runner.settings, "site": site, "keys": len(K),
            "donor_pairs": qs, "checks": checks, "minutes": round((time.time() - t0) / 60, 1)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    log(json.dumps(checks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(CFG))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--frozen", default="data/das_v2/expanded_eval_pairs.csv")
    ap.add_argument("--contexts", type=int, default=8)
    ap.add_argument("--clamp-check", type=int, default=256, help="keys per frame checked against a real clamp")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--bos", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--fp32-unembed", action=argparse.BooleanOptionalAction, default=None)
    run(ap.parse_args())
