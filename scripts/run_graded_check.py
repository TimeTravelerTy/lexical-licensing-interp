#!/usr/bin/env python3
"""Graded check, positions (reports/graded_gating_scale_rules.md, GC).

For one model at its first rule site: the 448 participles of the held-out eval pairs (T = good verb, I = bad verb;
contaminated_bad pairs' I verbs excluded) in "SUBJ AUX PART" for the 7 DAS subjects. Position along each basis of v2
and u_md, scaled per basis on that basis's training items (training I mean 0, T mean 1), averaged over the 15 bases and
the subjects. Also the model's own M = log P(O) - log P(I) in the same prompts (descriptive; circular).

Output (--out-dir): verbs.csv (participle, lemma, class, subtype, pair_id, z_v2, z_umd, M), meta.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_das_round2_prompts import SUBJECTS
from run_das_round2 import TRAIN_SUBJECTS
from run_passive_test import PassiveRunner

CFG = {
    "pythia": dict(hf="EleutherAI/pythia-1.4b", site=8, passive="data/verb_expansion/eval/passive_test",
                   v2="results/pythia/das_v2/final_strict_site8", umd="results/pythia/expanded_eval/umd_bases/umd_site8"),
    "gemma": dict(hf="google/gemma-3-1b-pt", site=5, passive="results/gemma/expanded_eval/passive_test",
                  v2="results/gemma/das_v2/final_strict_site5", umd="results/gemma/expanded_eval/umd_bases/umd_site5"),
    "olmo": dict(hf="allenai/OLMo-2-0425-1B", site=9, passive="results/olmo/expanded_eval/passive_test",
                 v2="results/olmo/das_v2/final_strict_site9", umd="results/olmo/expanded_eval/umd_bases/umd_site9"),
}


def eval_verbs(cfg, frozen):
    it = pd.read_csv(Path(cfg["passive"]) / "items.csv", low_memory=False)
    fz = pd.read_csv(frozen)
    ev = set(fz[fz.eval_v2.astype(bool)].pair_id)
    prot = set(fz[fz.eval_v2.astype(bool) & fz.fold_protected.astype(bool)].pair_id)  # in the stored fit inventory
    pr = it[it.pair_id.isin(ev - prot)].drop_duplicates("pair_id")
    T = pr[["good_part", "good_lemma", "pair_id"]].set_axis(["part", "lemma", "pair_id"], axis=1).assign(cls="T", subtype="T")
    I = pr[pr.bad_class != "contaminated_bad"][["bad_part", "bad_lemma", "pair_id", "bad_class"]] \
        .set_axis(["part", "lemma", "pair_id", "subtype"], axis=1).assign(cls="I")
    V = pd.concat([T, I], ignore_index=True)
    assert not V.part.duplicated().any(), "a participle in two eval pairs"
    return V


def run(a):
    import torch

    cfg = CFG[a.model]
    a.model_name, a.model = a.model, cfg["hf"]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runner = PassiveRunner(a)
    dev, site = runner.device, cfg["site"]
    V = eval_verbs(cfg, a.frozen)
    if a.verbs:  # alternating verbs (reports/alternators_rules.md) + 10 T and 10 I GC verbs as a rerun check
        A = pd.read_csv(a.verbs)
        A = A[A.use == "test"][["part", "lemma", "type"]].rename(columns={"type": "subtype"}).assign(cls="ALT", pair_id="")
        G = V.groupby("cls").head(10).assign(subtype=lambda d: "gc_check_" + d.cls)
        V = pd.concat([A, G], ignore_index=True)[["part", "lemma", "pair_id", "cls", "subtype"]]
        assert not V.part.duplicated().any(), "an alternating participle is also a GC verb"
    if a.max_verbs:
        V = V.groupby("cls").head(a.max_verbs).reset_index(drop=True)
    P = [(i, f"{s} {aux} {p}") for i, p in enumerate(V.part) for s, aux in SUBJECTS]
    vi = np.array([i for i, _ in P])
    prompts = [q for _, q in P]
    if a.umd_dir:  # u_md refit on v2's pool (reports/umd_v2pool_rules.md); scaled on the same stored items as v2
        cfg = {**cfg, "umd": a.umd_dir}
    train = {k: pd.read_csv(Path(cfg[k]) / "items.csv") for k in ("v2", "umd")}
    folds = {k: pd.read_csv(Path(cfg[k]) / "pairs_folds.csv").set_index("pair_id") for k in ("v2", "umd")}

    def states(pp):
        S, M = [], []
        with torch.no_grad():
            for i in range(0, len(pp), a.batch):
                enc, anc = runner.encode(pp[i:i + a.batch])
                o = runner.model(**enc, output_hidden_states=True, use_cache=False)
                m, _ = runner.readout(o.logits, anc)
                S.append(o.hidden_states[site][torch.arange(len(anc), device=dev), anc].float())
                M.append(m)
        return torch.cat(S), torch.cat(M).cpu().numpy()

    Sv, Mv = states(prompts)
    meta = {"args": vars(a), "runner_settings": runner.settings, "verbs": len(V), "prompts": len(prompts), "sha256": {},
            "scale": {}}
    for k in ("v2", "umd"):
        raw = torch.load(Path(cfg[k]) / "bases.pt")
        meta["sha256"][k] = hashlib.sha256((Path(cfg[k]) / "bases.pt").read_bytes()).hexdigest()
        St, _ = states(train[k].prompt.tolist())
        cls = train[k].cls.to_numpy()
        z = np.zeros(len(prompts))
        n = 0
        for key, b in sorted(raw.items()):
            if not key.startswith("r1_"):
                continue
            sp, f = int(key.split("_s")[1].split("_")[0]), int(key.split("_f")[1])
            u = b.float().to(dev)[:, 0]
            fo = train[k].pair_id.map(folds[k][f"fold_split{sp}"])
            # stored-reference scale: the stored pairs' training-fold items, fitting subjects (no David)
            tr = ((fo != f) & train[k].subject.isin(TRAIN_SUBJECTS)).to_numpy()
            pt = (St @ u).cpu().numpy()
            muT, muI = pt[tr & (cls == 1)].mean(), pt[tr & (cls == 0)].mean()
            sdp = np.sqrt((pt[tr & (cls == 1)].var() + pt[tr & (cls == 0)].var()) / 2)
            meta["scale"][f"{k}_{key}"] = {"muT": float(muT), "muI": float(muI), "n_train": int(tr.sum()),
                                           "separation_sd": float((muT - muI) / sdp)}
            z += ((Sv @ u).cpu().numpy() - muI) / (muT - muI)
            n += 1
        assert n == 15, (k, n)
        V[f"z_{k}"] = pd.Series(z / n).groupby(vi).mean().to_numpy()
    V["M"] = pd.Series(Mv).groupby(vi).mean().to_numpy()
    V.to_csv(out / "verbs.csv", index=False)
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    print(V.groupby("subtype")[["z_v2", "z_umd", "M"]].describe().T.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, choices=list(CFG))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--frozen", default="data/das_v2/expanded_eval_pairs.csv")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--max-verbs", type=int, default=0)
    ap.add_argument("--umd-dir", default="", help="u_md site dir override (default: the stored 29-pair u_md)")
    ap.add_argument("--verbs", default="", help="alternating-verb list (data/alternators/verbs.csv) instead of GC's")
    ap.add_argument("--bos", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--fp32-unembed", action=argparse.BooleanOptionalAction, default=None)
    run(ap.parse_args())
